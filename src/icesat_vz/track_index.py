"""Track-based spatial and time index for the ATL06 cube.

ATL06 ``segment_id`` counts 20 m steps along a reference ground track (RGT) from
its equator crossing, so ``(rgt, segment_id)`` is the same place in every cycle.
``segment_id`` strictly increases within a beam, so each chunk is bounded by its
first and last value. ``delta_time`` almost increases (adjacent segments can be out
of order by a few ms), so its bounds are the chunk min and max. The index stores
those four numbers per chunk, plus a sampled RGT path shared by every cycle:

    index/segment_range  (cycle, rgt, region, beam, chunk, bound)  int64
    index/time_range     (cycle, rgt, region, beam, chunk, bound)  datetime64
    index/track_segment  (rgt, sample)                             int64
    index/track_x        (rgt, sample)                             float64, EPSG:3031 m
    index/track_y        (rgt, sample)                             float64, EPSG:3031 m

A query is a polygon and a time window:

1. Polygon ∩ (RGT path widened by ``buffer_m``) gives segment_id intervals per RGT
   (computed once, valid for every cycle).
2. Chunks whose segment range overlaps an interval and whose time range overlaps
   the window are selected: integer and time comparisons only, no data read.
3. Only those chunks are read, then points are masked exactly.

The track path is projected to EPSG:3031 (south polar stereographic), which suits
this Antarctic demo cube. A global index would store a projection per region.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
from icechunk import Session
from matplotlib.path import Path
from pyproj import Transformer

from .cube import ALONG_TRACK, BEAM_SLOT_DIMS, CHUNK

GROUP = "index"
CRS = "EPSG:3031"
TRACK_SPACING = 250            # segments between track samples (5 km)
CENTRE_BEAMS = ("gt2l", "gt2r")
_TO_XY = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)


def to_xy(lon, lat):
    """Longitude/latitude to EPSG:3031 metres."""
    return _TO_XY.transform(np.asarray(lon), np.asarray(lat))


def square(lon: float, lat: float, size_km: float) -> np.ndarray:
    """A ``size_km`` square (EPSG:3031 metres, closed ring) centred on a point."""
    x, y = to_xy(lon, lat)
    h = size_km * 500.0
    return np.array([[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h], [x - h, y - h]])


def lonlat_polygon(coords) -> np.ndarray:
    """A polygon given as (lon, lat) vertices, projected to EPSG:3031 (edges straight in the projection)."""
    coords = np.asarray(coords, dtype=float)
    x, y = to_xy(coords[:, 0], coords[:, 1])
    ring = np.column_stack([x, y])
    return ring if np.allclose(ring[0], ring[-1]) else np.vstack([ring, ring[:1]])


# ---------------------------------------------------------------- build

def build_track_index(cube: xr.Dataset) -> xr.Dataset:
    """Compute the index from the cube's ``segment_id``, ``delta_time`` and centre-beam positions.

    Reads every chunk of those variables once. Run it from a session with fast
    access to the granules (a local mirror, or in us-west-2).
    """
    n_seg = cube["n_segments"].load()
    n_chunks = cube.sizes[ALONG_TRACK] // CHUNK
    shape = tuple(cube.sizes[d] for d in BEAM_SLOT_DIMS) + (n_chunks, 2)
    seg_range = np.full(shape, -1, dtype=np.int64)
    time_range = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    centre = []  # (rgt, segment_id, x, y) from the centre pair, all cycles

    for idx in np.ndindex(*n_seg.shape):
        n = int(n_seg.values[idx])
        if n == 0:
            continue
        sel = dict(zip(BEAM_SLOT_DIMS, idx))
        names = ["segment_id", "delta_time"]
        beam = str(cube.beam.values[idx[3]])
        if beam in CENTRE_BEAMS:
            names += ["latitude", "longitude"]
        d = cube[names].isel(**sel, **{ALONG_TRACK: slice(0, n)}).load()
        seg, t = d.segment_id.values.astype(np.int64), d.delta_time.values
        if not np.all(np.diff(seg) > 0):
            raise ValueError(f"segment_id not strictly increasing in slot {sel}")
        first = np.arange(0, n, CHUNK)
        last = np.minimum(first + CHUNK, n) - 1
        k = len(first)
        seg_range[idx][:k] = np.column_stack([seg[first], seg[last]])
        tv = t.astype("datetime64[ns]").view("int64")
        time_range[idx][:k] = np.column_stack([np.minimum.reduceat(tv, first), np.maximum.reduceat(tv, first)]).view("datetime64[ns]")
        if beam in CENTRE_BEAMS:
            x, y = to_xy(d.longitude.values, d.latitude.values)
            centre.append(pd.DataFrame(dict(rgt=int(cube.rgt.values[idx[1]]), seg=seg, x=x, y=y)))

    track = _track_samples(pd.concat(centre, ignore_index=True), cube.rgt.values)
    dims = BEAM_SLOT_DIMS + ("chunk", "bound")
    return xr.Dataset(
        {
            "segment_range": (dims, seg_range, {"description": "first/last segment_id in the chunk; -1 if empty"}),
            "time_range": (dims, time_range, {"description": "min/max delta_time in the chunk"}),
            **track,
        },
        coords={**{d: cube[d].values for d in BEAM_SLOT_DIMS}, "bound": ["first", "last"]},
        attrs={"crs": CRS, "chunk": CHUNK, "track_spacing_segments": TRACK_SPACING},
    )


def _track_samples(centre: pd.DataFrame, rgts) -> dict:
    """RGT path: median centre-pair position over all cycles, one sample every TRACK_SPACING segments.

    The median keeps the path on the RGT even when a cycle or two was pointed off it.
    """
    centre["bin"] = centre.seg // TRACK_SPACING
    per = {r: g.groupby("bin")[["seg", "x", "y"]].median() for r, g in centre.groupby("rgt")}
    n = max(len(p) for p in per.values())
    out = {k: np.full((len(rgts), n), np.nan) for k in ("seg", "x", "y")}
    for i, r in enumerate(rgts):
        if int(r) in per:
            p = per[int(r)]
            for k in out:
                out[k][i, : len(p)] = p[k].values
    seg = np.where(np.isnan(out["seg"]), -1, np.round(out["seg"])).astype(np.int64)
    return {
        "track_segment": (("rgt", "sample"), seg, {"description": "segment_id of each track sample; -1 = none"}),
        "track_x": (("rgt", "sample"), out["x"], {"units": "m", "crs": CRS}),
        "track_y": (("rgt", "sample"), out["y"], {"units": "m", "crs": CRS}),
    }


def write_track_index(session: Session, index: xr.Dataset) -> None:
    """Store the index as native (non-virtual) arrays in the ``index`` group."""
    index.to_zarr(session.store, group=GROUP, mode="w", consolidated=False, zarr_format=3)


def open_track_index(session: Session) -> xr.Dataset:
    """Load the index (a few kB) into memory."""
    return xr.open_zarr(session.store, group=GROUP, consolidated=False, zarr_format=3).load()


# ---------------------------------------------------------------- query

def _distance_to_ring(px, py, ring: np.ndarray) -> np.ndarray:
    """Distance from points to the polygon boundary."""
    a, b = ring[:-1], ring[1:]
    ab = b - a
    t = ((px[:, None] - a[:, 0]) * ab[:, 0] + (py[:, None] - a[:, 1]) * ab[:, 1]) / (ab ** 2).sum(1)
    t = np.clip(t, 0, 1)
    dx = px[:, None] - (a[:, 0] + t * ab[:, 0])
    dy = py[:, None] - (a[:, 1] + t * ab[:, 1])
    return np.sqrt(dx ** 2 + dy ** 2).min(1)


def track_intervals(index: xr.Dataset, polygon: np.ndarray, buffer_m: float = 7_500) -> pd.DataFrame:
    """Step 1: segment_id intervals per RGT whose (buffered) track passes through ``polygon``.

    ``buffer_m`` must cover the farthest beam from the RGT: 3.4 km when pointed at the
    RGT, up to 7.04 km in the off-pointed passes of this cube.
    """
    half_step = TRACK_SPACING * 20 / 2
    rows = []
    for i, rgt in enumerate(index.rgt.values):
        seg = index.track_segment.values[i]
        ok = seg >= 0
        x, y, seg = index.track_x.values[i][ok], index.track_y.values[i][ok], seg[ok]
        hit = Path(polygon).contains_points(np.column_stack([x, y]))
        hit |= _distance_to_ring(x, y, polygon) <= buffer_m + half_step
        # contiguous runs of hit samples → intervals (a track may cross a polygon more than once)
        edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2] - 1):
            rows.append(dict(rgt=int(rgt), first=int(seg[a]) - TRACK_SPACING, last=int(seg[b]) + TRACK_SPACING))
    return pd.DataFrame(rows, columns=["rgt", "first", "last"])


def select_chunks(index: xr.Dataset, intervals: pd.DataFrame, start=None, end=None) -> xr.DataArray:
    """Step 2: boolean (cycle, rgt, region, beam, chunk) of chunks to read. No data is read."""
    first = index.segment_range.sel(bound="first")
    last = index.segment_range.sel(bound="last")
    hit = xr.zeros_like(first, dtype=bool)
    for iv in intervals.itertuples():
        on_rgt = index.rgt == iv.rgt
        hit = hit | (on_rgt & (last >= iv.first) & (first <= iv.last))
    hit = hit & (first >= 0)
    if start is not None:
        hit = hit & (index.time_range.sel(bound="last") >= np.datetime64(start, "ns"))
    if end is not None:
        hit = hit & (index.time_range.sel(bound="first") <= np.datetime64(end, "ns"))
    return hit


def read_selection(cube: xr.Dataset, selected: xr.DataArray, polygon: np.ndarray,
                   variables=("h_li", "atl06_quality_summary"), start=None, end=None,
                   max_workers: int = 32) -> pd.DataFrame:
    """Step 3: read only the selected chunks, then keep points inside the polygon and time window.

    Each (chunk, variable) pair is one ranged request, and over HTTPS each costs about
    1.5 s of latency, so they are all issued together from a thread pool rather than
    one after another (``Dataset.load()`` reads its variables sequentially).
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

    path = Path(polygon)
    parts = []
    for idx in chunks:
        *slot, k = idx
        sel = dict(zip(BEAM_SLOT_DIMS, slot))
        df = pd.DataFrame({name: values[idx, name] for name in names})
        df = df[df.delta_time.notna()]
        x, y = to_xy(df.longitude.values, df.latitude.values)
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
