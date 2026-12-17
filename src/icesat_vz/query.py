"""Global query stages over the cube's ``index`` group (see ``index_store``).

A query is a polygon, given as a lon/lat ring, and an optional time window:

1. ``track_intervals``: polygon → segment_id intervals per RGT. A cap test
   (``track_box`` against the polygon's bounding cap) picks candidate (rgt, region)
   paths; only those are loaded, then projected with the polygon to a local
   azimuthal-equidistant map centred on the polygon's cap. Tracks with labels but no
   path (staged before their first compaction, or marked unavailable) are returned
   as ``unpathed``: every one of their chunks is a candidate.
2. ``select_chunks``: integer comparisons on chunk labels, with staged slots
   (``bounds_recent``) overriding the compacted ``bounds``. No data read.
3. ``read_selection``: concurrent reads of the selected chunks, then an exact
   polygon and time mask in the same local map.

Polygon edges are straight in the local map. That approximates geodesics well for
polygons up to a few hundred km; larger polygons are out of scope.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path

from .cube import ALONG_TRACK, BEAM_SLOT_DIMS, CHUNK
from .geometry import LocalMap, bounding_cap, caps_overlap, distance_to_ring
from .index_store import CAPS
from .labels import FILL, TRACK_SPACING

BUFFER_M = 7_500
HALF_SPACING_M = TRACK_SPACING * 20 / 2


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


def _labelled(index: xr.Dataset, rgt_idx) -> np.ndarray:
    """``(len(rgt_idx), region)``: any non-fill label in ``bounds`` or ``bounds_recent``."""
    out = np.zeros((len(rgt_idx), index.sizes["region"]), dtype=bool)
    if len(rgt_idx):
        for name in ("bounds", "bounds_recent"):
            v = index[name].isel(rgt=list(rgt_idx)).values
            out |= (v != FILL).any(axis=(0, 3, 4, 5))
    return out


def track_intervals(index: xr.Dataset, polygon: np.ndarray,
                    buffer_m: float = BUFFER_M) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """Stage 1: segment_id intervals per RGT whose buffered path passes through ``polygon``.

    ``polygon`` is a lon/lat ring ``(n, 2)``. ``buffer_m`` must cover the farthest beam
    from the RGT (3.4 km when pointed at it, up to 7.04 km off-pointed); half the
    marker spacing is added to it, both for the cap test and for the marker test.

    Returns ``(intervals, unpathed)``: intervals has columns ``rgt``, ``first``,
    ``last``; unpathed lists ``(rgt, region)`` labels that have chunk labels in
    ``bounds`` or ``bounds_recent`` but no path (``track_box`` centre NaN: not
    compacted yet, or unavailable with radius +inf).

    Reads: all of ``track_box`` (one ``(1, region, cap)`` chunk per RGT); the path
    arrays of cap candidates only; and ``bounds``/``bounds_recent`` of RGTs having a
    pathless region, reduced to "any non-fill". That last read touches every cycle
    block and staging chunk of those RGTs, almost all missing (fill, no object), which
    is cheap for this cube but grows with the number of never-written RGTs in a global
    cube.
    """
    cap, local, ring = _polygon_frame(polygon)
    reach = buffer_m + HALF_SPACING_M
    box = index.track_box.values  # (rgt, region, cap)
    clon, clat, rad = (box[..., CAPS.index(k)] for k in CAPS)
    candidate = caps_overlap((clon, clat, rad), cap, reach)  # NaN centre → False
    pathless = np.isnan(clon) | np.isnan(clat)

    rgt_labels = index.rgt.values
    region_labels = index.region.values
    unpathed_mask = np.zeros(pathless.shape, dtype=bool)
    p_rgts = np.flatnonzero(pathless.any(axis=1))
    unpathed_mask[p_rgts] = pathless[p_rgts] & _labelled(index, p_rgts)

    rows = []
    c_rgts = np.flatnonzero(candidate.any(axis=1))
    if c_rgts.size:
        segs, lons, lats = _load_paths(index, c_rgts)
        inside = Path(ring)
        for a, ri in enumerate(c_rgts):
            for gi in np.flatnonzero(candidate[ri]):
                seg, lon, lat = segs[a, gi], lons[a, gi], lats[a, gi]
                ok = np.isfinite(seg) & np.isfinite(lon) & np.isfinite(lat)
                if not ok.any():  # box without path: inconsistent, treat as pathless
                    unpathed_mask[ri, gi] |= _labelled(index, [ri])[0, gi]
                    continue
                seg = seg[ok].astype(np.int64)
                x, y = local.forward(lon[ok], lat[ok])
                x, y = np.asarray(x), np.asarray(y)
                hit = inside.contains_points(np.column_stack([x, y]))
                hit |= distance_to_ring(x, y, ring) <= reach
                # contiguous runs of hit markers → intervals (a track may cross a polygon more than once)
                edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))
                for s, e in zip(edges[::2], edges[1::2] - 1):
                    rows.append(dict(rgt=int(rgt_labels[ri]), first=int(seg[s]) - TRACK_SPACING,
                                     last=int(seg[e]) + TRACK_SPACING))
    unpathed = [(int(rgt_labels[r]), int(region_labels[g])) for r, g in zip(*np.nonzero(unpathed_mask))]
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
        bounds = index.bounds.isel(rgt=list(ri)).values
        recent = index.bounds_recent.isel(rgt=list(ri)).values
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
