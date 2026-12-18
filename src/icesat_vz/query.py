"""Global query stages over the cube's ``index`` group (see ``index_store``).

A query is a polygon, given as a lon/lat ring, and an optional time window:

1. ``track_intervals``: polygon → segment_id intervals per RGT. A cap test
   (``track_box`` against the polygon's bounding cap) picks candidate (rgt, region)
   paths; only those are loaded, then projected with the polygon to a local
   azimuthal-equidistant map centred on the polygon's cap. Staged slots extend their
   track's path (and cap) with their staged samples, merged as compaction will, and
   its segment extent with their labels.
   Tracks with no usable path (unavailable, or a staged merge that overflows) are
   returned as ``unpathed``: every one of their chunks is a candidate.
2. ``select_chunks``: integer comparisons on chunk labels, with staged slots
   (``bounds_recent``) overriding the compacted ``bounds``. No data read.
3. ``read_selection``: concurrent reads of the selected chunks, then an exact
   polygon and time mask in the same local map.

Polygon edges are straight in the local map. That approximates geodesics well for
polygons up to a few hundred km; larger polygons are out of scope.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path

from .cube import ALONG_TRACK, BEAM_SLOT_DIMS, CHUNK
from .geometry import LocalMap, bounding_cap, caps_overlap, distance_to_ring
from .index_store import CAPS, SEGMENT_M, grow_extent, label_extent, marker_spans, merge_path, track_cap
from .labels import FILL, TRACK_SPACING

BUFFER_M = 7_500
HALF_SPACING_M = TRACK_SPACING * SEGMENT_M / 2
EARTH_R = 6_371_000.0


def _polygon_frame(polygon: np.ndarray) -> tuple[tuple[float, float, float], LocalMap, np.ndarray]:
    """``(cap, local map at the cap centre, closed ring in map metres)`` for a lon/lat ring."""
    ring = np.asarray(polygon, dtype=float)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]  # a repeated closing vertex would pull the cap centre towards it
    cap = bounding_cap(ring[:, 0], ring[:, 1])
    local = LocalMap(cap[0], cap[1])
    x, y = local.forward(ring[:, 0], ring[:, 1])
    xy = np.column_stack([x, y])
    return cap, local, np.vstack([xy, xy[:1]])


def _load_paths(index: xr.Dataset, rgt_idx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(segment, lon, lat)`` paths, each ``(len(rgt_idx), region, sample)``, for the given RGT positions."""
    sub = index[["track_segment", "track_lon", "track_lat"]].isel(rgt=list(rgt_idx))
    return sub.track_segment.values, sub.track_lon.values, sub.track_lat.values


def _load_labels(index: xr.Dataset, rgt_idx) -> tuple[np.ndarray, np.ndarray]:
    """``(bounds, bounds_recent)`` for the given RGT positions only."""
    rgt_idx = list(rgt_idx)
    return index.bounds.isel(rgt=rgt_idx).values, index.bounds_recent.isel(rgt=rgt_idx).values


def _extents(index: xr.Dataset, staged) -> np.ndarray:
    """``track_extent`` ``(rgt, region, 2)`` grown by the labels of the ``staged`` slots (one chunk each)."""
    extent = index.track_extent.values.copy()
    for ci, ri, gi in staged:
        recent = index.bounds_recent.isel(cycle=int(ci), rgt=int(ri), region=int(gi)).values
        extent[ri, gi] = grow_extent(extent[ri, gi], label_extent(recent))
    return extent


def _effective_paths(index: xr.Dataset, staged, unavailable: np.ndarray) -> tuple[dict, list]:
    """Paths of tracks touched by ``staged`` slots, merged with their staged samples as compaction would.

    Returns ``({(ri, gi): path (m, 3)}, [(ri, gi) unpathed])``. A track is unpathed when
    the merge overflows ``n_samples`` or leaves it with no marker at all (no centre
    samples staged yet), so its chunks are never missed. Unavailable tracks are skipped
    (compaction leaves them pathless). Reads ``track_recent`` for the staged slots only.
    """
    by_track: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ci, ri, gi in staged:
        if not unavailable[ri, gi]:
            by_track[(int(ri), int(gi))].append(int(ci))
    ns = index.sizes["sample"]
    paths, unpathed = {}, []
    for (ri, gi), cis in sorted(by_track.items()):
        track = index[["track_segment", "track_lon", "track_lat"]].isel(rgt=ri, region=gi)
        existing = np.column_stack([track.track_segment.values, track.track_lon.values, track.track_lat.values])
        samples = [index.track_recent.isel(cycle=ci, rgt=ri, region=gi).values for ci in cis]
        path, _ = merge_path(existing, samples)
        if path is None:
            path = existing[np.isfinite(existing[:, 0])]
        if len(path) > ns or not len(path):
            unpathed.append((ri, gi))
        else:
            paths[(ri, gi)] = path
    return paths, unpathed


def _intervals(seg, lon, lat, extent, local: LocalMap, ring: np.ndarray, buffer_m: float) -> list[tuple[int, int]]:
    """``[(first, last)]`` segment intervals of one path whose markers are inside or near ``ring``.

    Marker *i* is a hit when it lies inside the polygon or within ``buffer_m`` +
    ``SEGMENT_M`` × ``span[i]`` of its edge (``index_store.marker_spans``: the arc the
    marker answers for, at least half a spacing, more next to a gap or an overhang). A
    run of hits gives the interval from the segment before its first marker (neighbour
    or extent start) to the one after its last (neighbour or extent end).
    """
    ok = np.isfinite(seg) & np.isfinite(lon) & np.isfinite(lat)
    if not ok.any():
        return []
    seg = seg[ok].astype(np.int64)
    lo, hi, span = marker_spans(seg, extent)
    x, y = local.forward(lon[ok], lat[ok])
    x, y = np.asarray(x), np.asarray(y)
    # Map distances overstate true ones by at most the aeqd scale ρ/sin ρ at the farther
    # end of the straight map segment (map radius is convex along it, so its ends bound it).
    rho = np.maximum(np.hypot(x, y), np.hypot(ring[:, 0], ring[:, 1]).max()) / EARTH_R
    scale = 1 / np.sinc(np.minimum(rho, np.pi / 2) / np.pi)  # ρ/sin ρ, 1 at ρ = 0
    hit = Path(ring).contains_points(np.column_stack([x, y]))
    hit |= distance_to_ring(x, y, ring) <= (buffer_m + SEGMENT_M * span) * scale
    # contiguous runs of hit markers → intervals (a track may cross a polygon more than once)
    edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))
    return [(int(lo[s]), int(hi[e])) for s, e in zip(edges[::2], edges[1::2] - 1)]


def track_intervals(index: xr.Dataset, polygon: np.ndarray, *, staged,
                    buffer_m: float = BUFFER_M) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """Stage 1: segment_id intervals per RGT whose buffered path passes through ``polygon``.

    ``polygon`` is a lon/lat ring ``(n, 2)``. ``staged`` (required) lists staged slot
    indices ``(ci, ri, gi)``, as ``index_store.staged_slots(session)`` returns them (a
    key listing); pass ``()`` only when nothing can be staged.

    Each (rgt, region) is tested on its effective path: the compacted path plus, for
    tracks touched by ``staged``, the markers of their staged ``track_recent`` samples,
    merged by ``index_store.merge_path`` exactly as compaction will, and on its
    effective extent: ``track_extent`` grown by the staged slots' labels. Those tracks
    get their cap recomputed (``index_store.track_cap``), so a staged extension outside
    the stored ``track_box`` is still found, and a never-compacted track gets intervals
    from its staged samples.

    Returns ``(intervals, unpathed)``: intervals has columns ``rgt``, ``first``,
    ``last``; unpathed lists ``(rgt, region)`` labels whose chunks must all be
    candidates: unavailable tracks (``track_box`` radius +inf, from ``track_box``
    alone) and staged tracks whose merge overflows ``n_samples`` or has no marker.

    Why nothing is missed: ``buffer_m`` must cover the farthest beam from the RGT
    (3.4 km pointed at it, up to 7.04 km off-pointed). Markers exist only where a
    centre beam had data, but every chunk label lies inside the track's extent
    ``[first, last]``, and every segment ``s`` of the extent is answered for by one
    marker ``i`` (``marker_spans``): ``|s − seg_i| ≤ span_i`` segments, where ``span_i``
    covers half the gap to each neighbour, or the whole overhang to the extent end for
    the end markers (at least half the 250-segment spacing). The RGT's arc from segment
    ``s`` to the marker is ``SEGMENT_M × |s − seg_i|`` long, and arc length ≥ geodesic
    distance, so a beam point inside the polygon at segment ``s`` puts marker ``i``
    within ``buffer_m + SEGMENT_M × span_i`` of the polygon: a hit. The hit's interval
    runs to its neighbouring markers (or the extent ends), which contains ``s``. The
    test runs in the local azimuthal-equidistant map, whose scale factors are ≥ 1
    (radial exactly 1, tangential ≈ ρ/sin ρ), so map distance may exceed true distance:
    the threshold is multiplied by that factor at the farther of the marker and the
    polygon. The converse (map distance ≥ true distance) and caps grown by
    ``SEGMENT_M`` × the largest span (``track_cap``) make the cap test with margin
    ``buffer_m`` + half a spacing keep every track that can produce a hit.

    Reads: all of ``track_box`` and ``track_extent`` (one small chunk per RGT each); the
    path arrays of cap candidates; path, ``track_recent`` and ``bounds_recent`` of staged
    slots. No other label arrays.
    """
    cap, local, ring = _polygon_frame(polygon)
    reach = buffer_m + HALF_SPACING_M
    box = index.track_box.values  # (rgt, region, cap)
    clon, clat, rad = (box[..., CAPS.index(k)].copy() for k in CAPS)
    unavailable = np.isposinf(rad)
    extent = _extents(index, staged)

    staged_paths, staged_unpathed = _effective_paths(index, staged, unavailable)
    for (ri, gi), path in staged_paths.items():
        clon[ri, gi], clat[ri, gi], rad[ri, gi] = track_cap(path, extent[ri, gi])
    candidate = caps_overlap((clon, clat, rad), cap, reach)  # NaN centre → False

    rgt_labels = index.rgt.values
    region_labels = index.region.values
    found: list[tuple[int, int, int]] = []  # (ri, first, last)
    for (ri, gi), path in staged_paths.items():
        if candidate[ri, gi]:
            found += [(ri, a, b) for a, b in
                      _intervals(path[:, 0], path[:, 1], path[:, 2], extent[ri, gi], local, ring, buffer_m)]
        candidate[ri, gi] = False  # already handled from its effective path
    c_rgts = np.flatnonzero(candidate.any(axis=1))
    if c_rgts.size:
        segs, lons, lats = _load_paths(index, c_rgts)
        for a, ri in enumerate(c_rgts):
            for gi in np.flatnonzero(candidate[ri]):
                found += [(ri, f, l) for f, l in
                          _intervals(segs[a, gi], lons[a, gi], lats[a, gi], extent[ri, gi], local, ring, buffer_m)]
    rows = [dict(rgt=int(rgt_labels[ri]), first=f, last=l) for ri, f, l in sorted(found)]
    unpathed_idx = sorted({*zip(*np.nonzero(unavailable)), *staged_unpathed})
    unpathed = [(int(rgt_labels[ri]), int(region_labels[gi])) for ri, gi in unpathed_idx]
    return pd.DataFrame(rows, columns=["rgt", "first", "last"]), unpathed


def select_chunks(index: xr.Dataset, intervals: pd.DataFrame, unpathed=(), start=None, end=None) -> xr.DataArray:
    """Stage 2: boolean ``(cycle, rgt, region, beam, chunk)`` of chunks to read. No data is read.

    Labels are read only for RGTs named in ``intervals`` or ``unpathed``. A slot
    (cycle, rgt, region) with any non-fill ``bounds_recent`` value is staged: its
    ``bounds_recent`` rows replace its ``bounds`` rows. A chunk is selected when its
    segment range overlaps an interval of its RGT, or its (rgt, region) is unpathed,
    and its time range overlaps ``[start, end]``. The result has the index's full
    shape (one bool per chunk).
    """
    dims = BEAM_SLOT_DIMS + ("chunk",)
    shape = tuple(index.sizes[d] for d in dims)
    hit = np.zeros(shape, dtype=bool)
    rgt_labels = index.rgt.values
    region_labels = list(index.region.values)
    wanted = {int(r) for r in intervals["rgt"]} | {int(r) for r, _ in unpathed}
    ri = np.flatnonzero(np.isin(rgt_labels, sorted(wanted)))
    if ri.size:
        fields = list(index.field.values)
        f = {k: fields.index(k) for k in ("segment_first", "segment_last", "time_min", "time_max")}
        bounds, recent = _load_labels(index, ri)
        staged = (recent != FILL).any(axis=(3, 4, 5), keepdims=True)
        labels = np.where(staged, recent, bounds)
        first, last = labels[..., f["segment_first"]], labels[..., f["segment_last"]]
        sub = np.zeros(first.shape, dtype=bool)
        pos = {int(r): a for a, r in enumerate(rgt_labels[ri])}
        for iv in intervals.itertuples():
            a = pos.get(int(iv.rgt))
            if a is not None:
                sub[:, a] |= (last[:, a] >= iv.first) & (first[:, a] <= iv.last)
        for r, g in unpathed:
            if int(r) in pos and g in region_labels:
                sub[:, pos[int(r)], region_labels.index(g)] = True
        sub &= first != FILL
        if start is not None:
            sub &= labels[..., f["time_max"]] >= np.datetime64(start, "ns").astype(np.int64)
        if end is not None:
            sub &= labels[..., f["time_min"]] <= np.datetime64(end, "ns").astype(np.int64)
        hit[:, ri] = sub
    return xr.DataArray(hit, dims=dims, coords={d: index[d].values for d in BEAM_SLOT_DIMS})


def read_selection(cube: xr.Dataset, selected: xr.DataArray, polygon: np.ndarray,
                   variables=("h_li", "atl06_quality_summary"), start=None, end=None,
                   max_workers: int = 32) -> pd.DataFrame:
    """Stage 3: read only the selected chunks, then keep points inside the polygon and time window.

    Each (chunk, variable) pair is one ranged request, and over HTTPS each costs about
    1.5 s of latency, so they are all issued together from a thread pool rather than
    one after another (``Dataset.load()`` reads its variables sequentially).

    Points are tested in the local azimuthal-equidistant map centred on the polygon's
    bounding cap; the ``x``/``y`` columns are metres in that map.
    """
    names = ["latitude", "longitude", "delta_time", "segment_id", *variables]
    chunks = [tuple(int(v) for v in idx) for idx in zip(*np.nonzero(selected.values))]

    def fetch(idx, name):
        *slot, k = idx
        region = {**dict(zip(BEAM_SLOT_DIMS, slot)), ALONG_TRACK: slice(k * CHUNK, (k + 1) * CHUNK)}
        return cube[name].isel(region).values

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {(idx, name): pool.submit(fetch, idx, name) for idx in chunks for name in names}
        values = {key: f.result() for key, f in futures.items()}

    _, local, ring = _polygon_frame(polygon)
    path = Path(ring)
    parts = []
    for idx in chunks:
        *slot, k = idx
        sel = dict(zip(BEAM_SLOT_DIMS, slot))
        df = pd.DataFrame({name: values[idx, name] for name in names})
        df = df[df.delta_time.notna()]
        x, y = local.forward(df.longitude.values, df.latitude.values)
        x, y = np.asarray(x), np.asarray(y)
        keep = path.contains_points(np.column_stack([x, y]))
        if start is not None:
            keep &= df.delta_time.values >= np.datetime64(start, "ns")
        if end is not None:
            keep &= df.delta_time.values <= np.datetime64(end, "ns")
        if keep.any():
            df = df[keep].assign(x=x[keep], y=y[keep], chunk=k,
                                 **{d_: selected[d_].values[i] for d_, i in sel.items()})
            parts.append(df)
    cols = list(BEAM_SLOT_DIMS) + ["chunk", *names, "x", "y"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)
