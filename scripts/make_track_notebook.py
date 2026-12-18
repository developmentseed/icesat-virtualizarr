"""Generate notebooks/atl06_track_selection.ipynb: every step written out, no project imports."""
import sys
import nbformat as nbf

from nb_portable import COMMON, CORE, LOGIN_CELL, LOGIN_MD, install_cell, running_on_a_hub

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Selecting by track position and time

The ATL06 cube built in `atl06_virtual_cube.ipynb` (`data/atl06_rgt0188.icechunk`) has one slot per granule, `(cycle, rgt, region, beam, along_track)`, and a **track index** stored next to it in an `index` group. The cube notebook writes the index: each granule stages its own entries in the same commit as its references, and compaction merges them. This notebook only reads it, to select data with a polygon and a time window while reading only the chunks that can hold matching points. Every step is written out here. The same code is packaged in `src/icesat_vz/` (`geometry.py`, `index_store.py`, `query.py`).

The idea:

* `segment_id` counts 20 m steps along a reference ground track (RGT) from the equator, so `(rgt, segment_id)` is **the same place in every cycle**. It strictly increases within a beam.
* So each 10,000-segment chunk is bounded by its first and last `segment_id`, and by its earliest and latest time. That's 4 numbers per chunk: its *labels*.
* The RGT's path is fixed: a point every 5 km along it, shared by every cycle, and a bounding cap around each region's path.

A query then runs in three steps:

1. **Polygon → `segment_id` intervals.** A cap test picks the tracks that pass near the polygon; only the candidate RGTs' paths are loaded and tested, in a map centred on the polygon. Done once for all cycles.
2. **Intervals + time window → chunks**, by comparing numbers in the labels. No data is read.
3. **Read those chunks**, then keep the points that are really inside the polygon and window.
""")

md(running_on_a_hub(
    "* **The cube.** Run `atl06_virtual_cube.ipynb` first. It writes the store to `data/atl06_rgt0188.icechunk`, in the repo's `data/` folder inside a copy of this repo, otherwise next to the notebook, "
    "or to `ATL06_CUBE` if that is set. This notebook reads it from the same place."
))

md("## Setup")
code(install_cell(CORE + COMMON))
code(r"""
import os, time, warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import icechunk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import xarray as xr
from matplotlib.path import Path as PolygonPath
from zarr.core.sync import sync

# In a copy of this repo the cube goes in <repo>/data; anywhere else (e.g. a notebook
# uploaded on its own to a hub) in ./data next to the notebook. ATL06_CUBE overrides both.
NOTEBOOK_DIR = Path.cwd()
DATA_DIR = NOTEBOOK_DIR.parent / "data" if (NOTEBOOK_DIR.parent / "pyproject.toml").exists() else NOTEBOOK_DIR / "data"
REPO_PATH = Path(os.environ.get("ATL06_CUBE", DATA_DIR / "atl06_rgt0188.icechunk")).resolve()
# How chunk bytes are read: "https" anywhere, "s3" only in AWS us-west-2,
# "local" for a copy of the granules in ATL06_MIRROR.
MIRROR = os.environ.get("ATL06_MIRROR")
ACCESS = os.environ.get("ATL06_ACCESS", "local" if MIRROR else "https")
if ACCESS == "local" and not MIRROR:
    raise ValueError("ATL06_ACCESS=local reads the granules from a local copy: set ATL06_MIRROR to its folder")
# Icechunk logs warnings about its local-filesystem storage (unsafe for concurrent commits, and
# conditional-write settings) on every open. One writer at a time here, so show only its errors.
icechunk.set_logs_filter("error")
assert REPO_PATH.exists(), f"no cube at {REPO_PATH}: run atl06_virtual_cube.ipynb first, or set ATL06_CUBE"
CHUNK = 10_000                      # cube chunk length along track
ALONG_TRACK = "along_track"
BEAM_SLOT_DIMS = ("cycle", "rgt", "region", "beam")
""")
md(LOGIN_MD + "\n\nWith `ACCESS = \"local\"` no login is needed, and this cell does nothing.")
code("if ACCESS == \"local\":\n    print(\"reading a local copy: no Earthdata login needed\")\nelse:\n" + "\n".join("    " + line if line else line for line in LOGIN_CELL.splitlines()))
md(r"""
Open the repository. Chunk references in the store are relative (`vcc://atl06/…`), and the container named `atl06` decides where they resolve:

| `ACCESS` | where `vcc://atl06/…` points | credential |
|---|---|---|
| `"https"` | NSIDC's HTTPS endpoint | Earthdata bearer token from `http_client_options(auth)` |
| `"s3"` | `s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/` | temporary S3 keys from `earthdata_s3_credentials(...)`, refreshed before they expire. Only from AWS us-west-2 |
| `"local"` | `ATL06_MIRROR`, a folder laid out like `<mirror>/007/YYYY/MM/DD/<granule>.h5` | none. File times must not be newer than the cube's references: each reference records when it was written, and Icechunk refuses a file that changed after that |
""")
code(r"""
ATL06_HTTPS = "https://data.nsidc.earthdatacloud.nasa.gov/nsidc-cumulus-prod-protected/ATLAS/ATL06/"
ATL06_S3 = "s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/"

if ACCESS == "local":
    root = Path(MIRROR).resolve()
    container = icechunk.VirtualChunkContainer(root.as_uri() + "/", icechunk.local_filesystem_store(str(root)), name="atl06")
    credential = icechunk.Credentials.LocalFileSystemAccess()
elif ACCESS == "s3":
    from earthaccess_auth.adapters.icechunk import earthdata_s3_credentials
    container = icechunk.VirtualChunkContainer(ATL06_S3, icechunk.s3_store(region="us-west-2"), name="atl06")
    credential = earthdata_s3_credentials("nsidc-cumulus-prod-protected")
elif ACCESS == "https":
    from earthaccess_auth.adapters.obstore import http_client_options
    headers = http_client_options(auth)["default_headers"]
    container = icechunk.VirtualChunkContainer(ATL06_HTTPS, icechunk.http_store(headers=headers), name="atl06")
    credential = icechunk.Credentials.HttpAccess()
else:
    raise ValueError(f"ACCESS must be 'https', 's3' or 'local', not {ACCESS!r}")

config = icechunk.RepositoryConfig.default()
config.set_virtual_chunk_container(container)
repo = icechunk.Repository.open(
    icechunk.local_filesystem_storage(str(REPO_PATH)), config=config,
    authorize_virtual_chunk_access=icechunk.containers_credentials({container.url_prefix: credential}),
)
open_cube = lambda session: xr.open_datatree(session.store, engine="zarr", consolidated=False, chunks=None)
print("reading chunks with access =", repr(ACCESS))
""")

md("""
## Explore the store

The root group holds the cube. Slot metadata (`granule`, `t_start`, `t_end`, `n_segments`) is stored as ordinary small arrays, so the questions below read no granule data.
""")
code(r"""
session = repo.readonly_session("main")
tree = open_cube(session)
if "/index" not in tree.groups or "track_extent" not in tree["index"]:
    raise RuntimeError(f"{REPO_PATH} has no index, or an index from an older version: "
                       "re-run atl06_virtual_cube.ipynb first")
cube = tree.to_dataset()
print("groups:", list(tree.groups))
print("dims:", dict(cube.sizes))
print(f"{len(cube.data_vars)} variables, e.g. h_li {cube.h_li.dtype}, chunks {cube.h_li.encoding['chunks']}")
""")
code(r"""
# When each filled slot's granule was acquired
filled = (cube.granule.sel(rgt=188) != "").any("region")
cube.t_start.sel(rgt=188).sel(cycle=filled).to_series().dt.strftime("%Y-%m-%d %H:%M").unstack("region")
""")
code(r"""
# Valid segments per beam (the cube pads each beam to 250,000)
cube.n_segments.sel(rgt=188, region=11).sel(cycle=filled).to_pandas()
""")

md(r"""
## The stored track index

The `index` group holds plain (non-virtual) arrays, laid out on the cube's own slot dimensions:

```
index/
  bounds         (cycle, rgt, region, beam, chunk, field)  compacted labels: one chunk per 8 cycles × 1 RGT
  bounds_recent  (cycle, rgt, region, beam, chunk, field)  staged labels: one small chunk per granule slot
  track_recent   (cycle, rgt, region, sample, pfield)      staged path points of each granule
  track_segment, track_lon, track_lat  (rgt, region, sample)   the path: a point every 250 segments (5 km)
  track_box      (rgt, region, cap)                            the path's bounding cap: centre lon, lat, radius in m
  track_extent   (rgt, region, end)                            first and last segment_id over all the track's labels
```

**Labels.** For every 10,000-segment chunk: first and last `segment_id`, and earliest and latest time in ns (`-1` = no chunk). Min/max rather than first/last for time, because adjacent segments can be out of order by a few milliseconds.

**Path.** The point halfway between the two centre beams (`gt2l`, `gt2r`) at every `segment_id` that is a multiple of 250, each at its median position over the cycles. That is close to the RGT itself, even though two cycles here were pointed off it. Positions are lon/lat, and the cap is a centre and a radius, so it works anywhere on the globe, including at the poles and across ±180°.

**Extent.** Path points exist only where both centre beams have data. The other beams can start earlier, end later, or have data across a gap in the centre beams. `track_extent` records the first and last `segment_id` over all of a track's labels (every beam and cycle), so a query knows how far the track reaches beyond its path points. Compaction only ever grows it.

**Staged and compacted.** Adding a granule writes its labels and path points to the staging arrays (`bounds_recent`, `track_recent`), in the same commit as its references. Compaction later merges them into the 8-cycle `bounds` blocks and builds or extends the path and its cap. A query reads both: a staged slot's labels replace its compacted ones, and a staged granule's path points are merged into its track's path exactly as compaction will merge them. So a granule can be found as soon as it is committed, as long as the query is given the staged slots. Finding them is a key listing, `staged_slots`, which reads nothing.
""")
code(r"""
GROUP = "index"
FIELDS = ("segment_first", "segment_last", "time_min", "time_max")
FILL = -1
TRACK_SPACING = 250                 # a path point every 250 segments (5 km)
PFIELDS = ("segment", "lon", "lat")
CAPS = ("lon", "lat", "radius_m")


def open_index(session):
    return xr.open_zarr(session.store, group=GROUP, consolidated=False, chunks=None)


def staged_slots(session):
    # (ci, ri, gi) positions of every slot with a staged bounds_recent chunk, sorted
    async def collect():
        return [k async for k in session.store.list_prefix(f"{GROUP}/bounds_recent")]

    marker = f"{GROUP}/bounds_recent/c/"
    slots = set()
    for key in sync(collect()):
        if key.startswith(marker):
            ci, ri, gi = key[len(marker):].split("/")[:3]
            slots.add((int(ci), int(ri), int(gi)))
    return sorted(slots)


index = open_index(session)
staged = staged_slots(session)
print(f"index: {index.nbytes / 1e6:.1f} MB if fully loaded; staged slots: {len(staged)}")
index
""")
code(r"""
def current_labels(index):
    # Labels as a query sees them: a staged slot's bounds_recent rows replace its bounds rows.
    bounds, recent = index.bounds.values, index.bounds_recent.values
    is_staged = (recent != FILL).any(axis=(3, 4, 5), keepdims=True)
    return xr.DataArray(np.where(is_staged, recent, bounds), dims=index.bounds.dims, coords=index.bounds.coords)


labels = current_labels(index)
# The labels of one beam: each row is a chunk
one = labels.sel(rgt=188, region=11, beam="gt1l", cycle=6).to_pandas()
one = one[one.segment_first != FILL]
one.assign(time_min=pd.to_datetime(one.time_min), time_max=pd.to_datetime(one.time_max))
""")
code(r"""
# Each region's path and its bounding cap
pd.DataFrame({
    "path points": np.isfinite(index.track_segment.sel(rgt=188)).sum("sample").values,
    "first segment": index.track_segment.sel(rgt=188).min("sample").values,
    "last segment": index.track_segment.sel(rgt=188).max("sample").values,
    "extent first": index.track_extent.sel(rgt=188, end="first").values,
    "extent last": index.track_extent.sel(rgt=188, end="last").values,
    "cap lon": index.track_box.sel(rgt=188, cap="lon").values,
    "cap lat": index.track_box.sel(rgt=188, cap="lat").values,
    "cap radius (km)": index.track_box.sel(rgt=188, cap="radius_m").values / 1e3,
}, index=pd.Index(index.region.values, name="region")).round(2)
""")

md(r"""
## Geometry helpers

Positions are turned into 3-D unit vectors to average them (or take a median across cycles), because averaging lon/lat breaks across ±180° and near the poles. The cap's centre is the mean vector and its radius the largest distance from it, measured on the WGS84 ellipsoid. Two caps can only hold points within `margin` of each other if their centres are closer than both radii plus `margin`.
""")
code(r"""
GEOD = pyproj.Geod(ellps="WGS84")


def to_unit(lon, lat):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def from_unit(v):
    v = np.asarray(v, float)
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return lon, lat


def normalise(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, v / n, np.nan)


def unit_median(lon, lat, axis):
    # Component-wise median of unit vectors along `axis`, renormalised; NaNs ignored.
    v = to_unit(lon, lat)
    ax = axis if axis >= 0 else np.ndim(lon) + axis
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(v, axis=ax)
    return from_unit(normalise(med))


def geodesic_m(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = np.broadcast_arrays(*(np.asarray(a, float) for a in (lon1, lat1, lon2, lat2)))
    return np.asarray(GEOD.inv(lon1, lat1, lon2, lat2)[2])


def bounding_cap(lon, lat):
    # (centre lon, centre lat, radius m): mean-vector centre, largest geodesic distance from it.
    lon, lat = np.asarray(lon, float).ravel(), np.asarray(lat, float).ravel()
    ok = np.isfinite(lon) & np.isfinite(lat)
    lon, lat = lon[ok], lat[ok]
    if lon.size == 0:
        return (np.nan, np.nan, np.nan)
    clon, clat = from_unit(normalise(to_unit(lon, lat).mean(axis=0)))
    r = float(geodesic_m(np.full(lon.shape, clon), np.full(lon.shape, clat), lon, lat).max())
    return (float(clon), float(clat), r)


def caps_overlap(cap_a, cap_b, margin_m):
    # True where the two caps, grown by margin_m, intersect (broadcasts over arrays of caps).
    lon_a, lat_a, r_a = cap_a
    lon_b, lat_b, r_b = cap_b
    return geodesic_m(lon_a, lat_a, lon_b, lat_b) <= np.asarray(r_a) + np.asarray(r_b) + margin_m
""")
md(r"""
`merge_path` is the step compaction uses to add staged path points to a track's path: points the path doesn't have yet are added at their median position over the staged cycles, and points already on it never move. The query uses the same function, so a staged track is searched on exactly the path it will have after compaction.
""")
code(r"""
def staged_markers(samples):
    # Union of the path points in per-cycle samples, each at its unit-vector median across cycles.
    segs = np.unique(np.concatenate([s[np.isfinite(s[:, 0]), 0] for s in samples]))
    lon = np.full((len(samples), segs.size), np.nan)
    lat = np.full((len(samples), segs.size), np.nan)
    for i, s in enumerate(samples):
        ok = np.isfinite(s[:, 0])
        j = np.searchsorted(segs, s[ok, 0])
        lon[i, j], lat[i, j] = s[ok, 1], s[ok, 2]
    if not segs.size:
        return segs, segs.copy(), segs.copy()
    mlon, mlat = unit_median(lon, lat, axis=0)
    return segs, np.asarray(mlon), np.asarray(mlat)


def merge_path(existing, samples):
    # Existing path (NaN rows ignored) plus staged points it doesn't have yet.
    # Returns (path, "built" | "extended") or (None, "unchanged"). Queries use it too (section 11).
    old = existing[np.isfinite(existing[:, 0])]
    segs, lon, lat = staged_markers(samples)
    new = ~np.isin(segs, old[:, 0])
    if not new.any():
        return None, "unchanged"
    path = np.concatenate([old, np.column_stack([segs[new], lon[new], lat[new]])])
    path = path[np.argsort(path[:, 0], kind="stable")]
    return path, ("extended" if old.size else "built")


SEGMENT_M = 20.0                    # along-track length of one segment_id step


def label_extent(labels):
    # [min segment_first, max segment_last] over the non-fill chunk labels; [FILL, FILL] if none
    labels = np.asarray(labels)
    ok = labels[..., 0] != FILL
    if not ok.any():
        return np.array([FILL, FILL], dtype=np.int64)
    return np.array([labels[..., 0][ok].min(), labels[..., 1][ok].max()], dtype=np.int64)


def grow_extent(extent, *others):
    # Union of [first, last] segment extents; unknown ones ([FILL, FILL]) are ignored.
    known = [np.asarray(e, dtype=np.int64) for e in (extent, *others) if np.asarray(e)[0] != FILL]
    if not known:
        return np.array([FILL, FILL], dtype=np.int64)
    return np.array([min(e[0] for e in known), max(e[1] for e in known)], dtype=np.int64)


def marker_spans(seg, extent):
    # Per path point: (lo, hi, span). Every segment of the extent is answered for by one point:
    # an interior segment by the nearer neighbouring point (up to half the gap), a segment past
    # either end by the end point (the whole overhang). span = the most segments a point answers
    # for on either side, at least half a spacing; [lo, hi] = its neighbours, or the extent ends.
    seg = np.asarray(seg, dtype=np.int64)
    first, last = (int(v) for v in extent)
    start = min(first, int(seg[0])) if first != FILL else int(seg[0]) - TRACK_SPACING
    stop = max(last, int(seg[-1])) if last != FILL else int(seg[-1]) + TRACK_SPACING
    half_gap = np.diff(seg) / 2
    left = np.r_[seg[0] - start, half_gap]
    right = np.r_[half_gap, stop - seg[-1]]
    span = np.maximum(np.maximum(left, right), TRACK_SPACING / 2)
    return np.r_[start, seg[:-1]], np.r_[seg[1:], stop], span


def track_cap(path, extent):
    # The path's bounding cap, its radius grown by SEGMENT_M x the largest span (overhang or half gap),
    # so the cap test keeps every path whose points the query could count as hits.
    lon, lat, radius = bounding_cap(path[:, 1], path[:, 2])
    return lon, lat, radius + SEGMENT_M * float(marker_spans(path[:, 0], extent)[2].max())
""")

md(r"""
## The query

A 50 km square where the track leaves region 10 for region 11 (79° S), from October 2019 to March 2020. Each region has its own path, so the square gives one interval per region. `segment_id` runs on across the granule boundary, so the two intervals meet, and each selects chunks of both regions where they overlap.

**A local map per query.** Distances and inside tests are done in an *azimuthal equidistant* map centred on the polygon's cap: distances from the centre are true, and nearby distances are very close to true, wherever on Earth the polygon is. Polygon edges are straight lines in this map, which is a good approximation for polygons up to a few hundred km. Larger polygons are out of scope.
""")
code(r"""
class LocalMap:
    # Azimuthal-equidistant map (metres) centred on (lon0, lat0), WGS84.
    def __init__(self, lon0, lat0):
        crs = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
        self._fwd = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self._inv = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def forward(self, lon, lat):
        return self._fwd.transform(lon, lat)

    def inverse(self, x, y):
        return self._inv.transform(x, y)


def square(lon, lat, size_km):
    # Closed lon/lat ring (5, 2) of a square of side size_km centred on (lon, lat).
    h = size_km * 500.0
    x, y = np.array([-h, h, h, -h, -h]), np.array([-h, -h, h, h, -h])
    lo, la = LocalMap(lon, lat).inverse(x, y)
    return np.column_stack([lo, la])


def distance_to_ring(x, y, ring_xy):
    # Planar distance from points to the polygon's edges.
    px, py = np.asarray(x, float), np.asarray(y, float)
    ring = np.asarray(ring_xy, float)
    a, b = ring[:-1], ring[1:]
    ab = b - a
    t = np.clip(((px[:, None] - a[:, 0]) * ab[:, 0] + (py[:, None] - a[:, 1]) * ab[:, 1]) / (ab ** 2).sum(1), 0, 1)
    dx = px[:, None] - (a[:, 0] + t * ab[:, 0])
    dy = py[:, None] - (a[:, 1] + t * ab[:, 1])
    return np.sqrt(dx ** 2 + dy ** 2).min(1)


def polygon_frame(polygon):
    # (the polygon's cap, the local map at its centre, the closed ring in map metres)
    ring = np.asarray(polygon, dtype=float)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]          # a repeated closing vertex would pull the cap centre towards it
    cap = bounding_cap(ring[:, 0], ring[:, 1])
    local = LocalMap(cap[0], cap[1])
    x, y = local.forward(ring[:, 0], ring[:, 1])
    xy = np.column_stack([x, y])
    return cap, local, np.vstack([xy, xy[:1]])


polygon = square(55.8, -79.0, 50)
start, end = np.datetime64("2019-10-01", "ns"), np.datetime64("2020-03-31", "ns")
""")

md(r"""
### Step 1: polygon → `segment_id` intervals

**Cap prefilter.** Every track's cap (`track_box`, a few numbers per RGT) is compared with the polygon's cap. Only tracks whose caps come within `reach` of it are candidates, and only the candidate RGTs' paths are loaded (all regions of each such RGT, one chunk per RGT).

**Path test.** Each candidate's path points are projected to the local map. A point counts if it is inside the polygon or near its edge: within the buffer plus 20 m for each segment of the stretch of track the point answers for (`marker_spans`). Between path points that is half the gap to the neighbour (2.5 km with the usual 5 km spacing); for the first and last points it is the whole overhang to the ends of the track's extent. The buffer must reach the beam farthest from the RGT: 3.4 km when the spacecraft points at the RGT, but up to 7.04 km in two off-pointed passes in this cube (cycle 2, and cycle 4 on 10 July 2019), hence 7.5 km. Consecutive hit points form one interval, from the point before the run to the point after it (or to the extent's ends), so a track that crosses a polygon twice gives two intervals.

**Staging overlay.** `staged` lists the slots with staged labels. For each track they touch, the staged path points are merged into the path with `merge_path`, the extent grows to cover the staged labels, and the cap is recomputed from both (`track_cap`). So a granule that reaches past the stored path, or a track with no path yet, is still found before compaction. `staged` is a required argument: without it, granules added since the last compaction would be invisible.

**Unpathed tracks.** A track whose cap radius is +inf has no usable path ("unavailable": its path would overflow the array, or its granules have labels but no centre-beam points). So does a staged track whose merge overflows or has no point at all. These are returned as `unpathed`, and step 2 selects all their chunks: slower, but never wrong.

**Why nothing is missed.** A beam point inside the polygon is within the buffer of its RGT position. That position's segment lies in the track's extent, so one path point answers for it, *n* segments away at most, where *n* is that point's span. The RGT between them is 20 m × *n* long, and the straight distance is never longer than the track, so the path point is within the buffer plus 20 m × *n* of the polygon: a hit, whose interval reaches its neighbouring points (or the extent's ends) and so holds the segment. Distances in the local map can be slightly longer than true ones away from its centre, so the threshold is scaled up by the map's largest stretch (ρ / sin ρ at angular distance ρ from the centre). Caps are grown at compaction by 20 m × the largest span, so the cap test with margin `reach` never drops a track that could produce a hit.
""")
code(r"""
BUFFER_M = 7_500
HALF_SPACING_M = TRACK_SPACING * SEGMENT_M / 2      # 2.5 km
EARTH_R = 6_371_000.0


def effective_extents(index, staged):
    # track_extent grown by the labels of the staged slots (one bounds_recent chunk each)
    extent = index.track_extent.values.copy()
    for ci, ri, gi in staged:
        recent = index.bounds_recent.isel(cycle=int(ci), rgt=int(ri), region=int(gi)).values
        extent[ri, gi] = grow_extent(extent[ri, gi], label_extent(recent))
    return extent


def effective_paths(index, staged, unavailable):
    # {(ri, gi): path} for tracks touched by staged slots, merged as compaction will; plus unpathed ones
    by_track = defaultdict(list)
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


def path_intervals(seg, lon, lat, extent, local, ring, buffer_m):
    # [(first, last)] segment intervals of one path whose points are inside or near the ring
    ok = np.isfinite(seg) & np.isfinite(lon) & np.isfinite(lat)
    if not ok.any():
        return []
    seg = seg[ok].astype(np.int64)
    lo, hi, span = marker_spans(seg, extent)
    x, y = local.forward(lon[ok], lat[ok])
    x, y = np.asarray(x), np.asarray(y)
    # map distances overstate true ones by at most rho/sin(rho), at the farther of the point and the polygon
    rho = np.maximum(np.hypot(x, y), np.hypot(ring[:, 0], ring[:, 1]).max()) / EARTH_R
    scale = 1 / np.sinc(np.minimum(rho, np.pi / 2) / np.pi)
    hit = PolygonPath(ring).contains_points(np.column_stack([x, y]))
    hit |= distance_to_ring(x, y, ring) <= (buffer_m + SEGMENT_M * span) * scale
    edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))      # contiguous runs of hits
    return [(int(lo[s]), int(hi[e])) for s, e in zip(edges[::2], edges[1::2] - 1)]


def track_intervals(index, polygon, *, staged, buffer_m=BUFFER_M):
    # staged: staged_slots(session), required, so a query can't silently miss staged granules
    cap, local, ring = polygon_frame(polygon)
    reach = buffer_m + HALF_SPACING_M
    box = index.track_box.values                                        # (rgt, region, cap)
    clon, clat, rad = (box[..., CAPS.index(k)].copy() for k in CAPS)
    unavailable = np.isposinf(rad)
    extent = effective_extents(index, staged)                           # (rgt, region, 2)

    staged_paths, staged_unpathed = effective_paths(index, staged, unavailable)
    for (ri, gi), path in staged_paths.items():
        clon[ri, gi], clat[ri, gi], rad[ri, gi] = track_cap(path, extent[ri, gi])
    candidate = caps_overlap((clon, clat, rad), cap, reach)              # NaN centre -> False

    found = []                                                          # (ri, first, last)
    for (ri, gi), path in staged_paths.items():
        if candidate[ri, gi]:
            found += [(ri, a, b) for a, b in
                      path_intervals(path[:, 0], path[:, 1], path[:, 2], extent[ri, gi], local, ring, buffer_m)]
        candidate[ri, gi] = False                                       # done from its effective path
    c_rgts = np.flatnonzero(candidate.any(axis=1))
    if c_rgts.size:
        sub = index[["track_segment", "track_lon", "track_lat"]].isel(rgt=list(c_rgts))   # candidate paths only
        segs, lons, lats = sub.track_segment.values, sub.track_lon.values, sub.track_lat.values
        for a, ri in enumerate(c_rgts):
            for gi in np.flatnonzero(candidate[ri]):
                found += [(ri, f, l) for f, l in
                          path_intervals(segs[a, gi], lons[a, gi], lats[a, gi], extent[ri, gi], local, ring, buffer_m)]
    rgt_labels, region_labels = index.rgt.values, index.region.values
    rows = [dict(rgt=int(rgt_labels[ri]), first=f, last=l) for ri, f, l in sorted(found)]
    unpathed_idx = sorted({*zip(*np.nonzero(unavailable)), *staged_unpathed})
    unpathed = [(int(rgt_labels[ri]), int(region_labels[gi])) for ri, gi in unpathed_idx]
    return pd.DataFrame(rows, columns=["rgt", "first", "last"]), unpathed
""")
code(r"""
# The cap prefilter on its own: which (rgt, region) paths would be loaded
cap, local, ring = polygon_frame(polygon)
reach = BUFFER_M + HALF_SPACING_M
box = index.track_box.sel(rgt=188)
pd.DataFrame({
    "cap radius (km)": box.sel(cap="radius_m").values / 1e3,
    "centre to polygon centre (km)": geodesic_m(box.sel(cap="lon").values, box.sel(cap="lat").values,
                                                 cap[0], cap[1]) / 1e3,
    "candidate": caps_overlap((box.sel(cap="lon").values, box.sel(cap="lat").values,
                               box.sel(cap="radius_m").values), cap, reach),
}, index=pd.Index(index.region.values, name="region")).round(1)
""")
code(r"""
intervals, unpathed = track_intervals(index, polygon, staged=staged)
print("unpathed tracks:", unpathed)
intervals
""")

md(r"""
### Step 2: intervals + time window → chunks

A chunk is selected if its `[first, last]` `segment_id` range overlaps an interval on its RGT (or its track is unpathed), and its `[min, max]` time overlaps the window. Labels are read only for the RGTs that step 1 named, and a staged slot's labels replace its compacted ones. No data is read.
""")
code(r"""
def select_chunks(index, intervals, unpathed=(), start=None, end=None):
    dims = BEAM_SLOT_DIMS + ("chunk",)
    hit = np.zeros(tuple(index.sizes[d] for d in dims), dtype=bool)
    rgt_labels, region_labels = index.rgt.values, list(index.region.values)
    wanted = {int(r) for r in intervals["rgt"]} | {int(r) for r, _ in unpathed}
    ri = np.flatnonzero(np.isin(rgt_labels, sorted(wanted)))
    if ri.size:
        fields = list(index.field.values)
        f = {k: fields.index(k) for k in FIELDS}
        bounds = index.bounds.isel(rgt=list(ri)).values
        recent = index.bounds_recent.isel(rgt=list(ri)).values
        staged = (recent != FILL).any(axis=(3, 4, 5), keepdims=True)      # per slot: staged wins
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


in_space = select_chunks(index, intervals, unpathed)
in_both = select_chunks(index, intervals, unpathed, start, end)
pd.Series({
    "chunks in the cube": int((labels.sel(field="segment_first") != FILL).sum()),
    "on the track inside the polygon": int(in_space.sum()),
    "...and inside the time window": int(in_both.sum()),
    "...of which from staged slots": sum(int(in_both.values[ci, ri, gi].sum()) for ci, ri, gi in staged),
}).to_frame("chunks")
""")

md(r"""
### Step 3: read only those chunks, then mask exactly

For each selected chunk, read its 10,000 positions in `along_track` for each variable, then keep the points inside the polygon (in the same local map) and the time window. Padding drops out on its own, because its `latitude` and `delta_time` read as NaN / NaT. The `x` / `y` columns are metres in the local map.

Every (chunk, variable) pair is a separate ranged request, and over HTTPS each one waits about 1.5 s (NSIDC's redirect plus the CloudFront fetch). Reading them one after another, as `Dataset.load()` does variable by variable, makes 24 chunks × 6 variables take over 3 minutes, so all the requests are issued at once from a thread pool.
""")
code(r"""
# xarray turns padding's NaN delta_time into NaT by casting to int64, and hides numpy's cast warning
# with warnings.catch_warnings(), which is not thread-safe. With reads in threads the warning can leak.
warnings.filterwarnings("ignore", "invalid value encountered in cast", RuntimeWarning)


def read_selection(cube, selected, polygon, variables=("h_li", "atl06_quality_summary"),
                   start=None, end=None, max_workers=32):
    names = ["latitude", "longitude", "delta_time", "segment_id", *variables]
    chunks = [tuple(int(v) for v in idx) for idx in zip(*np.nonzero(selected.values))]

    def fetch(idx, name):
        *slot, k = idx
        region = {**dict(zip(BEAM_SLOT_DIMS, slot)), ALONG_TRACK: slice(k * CHUNK, (k + 1) * CHUNK)}
        return cube[name].isel(region).values

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {(idx, name): pool.submit(fetch, idx, name) for idx in chunks for name in names}
        values = {key: f.result() for key, f in futures.items()}

    _, local, ring = polygon_frame(polygon)
    inside = PolygonPath(ring)
    parts = []
    for idx in chunks:
        *slot, k = idx
        sel = dict(zip(BEAM_SLOT_DIMS, slot))
        df = pd.DataFrame({name: values[idx, name] for name in names})
        df = df[df.delta_time.notna()]
        x, y = local.forward(df.longitude.values, df.latitude.values)
        x, y = np.asarray(x), np.asarray(y)
        keep = inside.contains_points(np.column_stack([x, y]))
        if start is not None:
            keep &= df.delta_time.values >= np.datetime64(start, "ns")
        if end is not None:
            keep &= df.delta_time.values <= np.datetime64(end, "ns")
        if keep.any():
            parts.append(df[keep].assign(x=x[keep], y=y[keep], chunk=k,
                                         **{d: selected[d].values[i] for d, i in sel.items()}))
    cols = list(BEAM_SLOT_DIMS) + ["chunk", *names, "x", "y"]
    return pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)


t = time.time()
points = read_selection(cube, in_both, polygon, start=start, end=end)
print(f"{len(points):,} points from {int(in_both.sum())} chunks in {time.time() - t:.1f} s")
points.groupby(["cycle", "region", "beam"]).agg(points=("h_li", "size"), first=("delta_time", "min"),
                                                last=("delta_time", "max"))
""")

md("## What was selected")
code(r"""
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1.5]))

# Local map of the query: the RGT path, the query square, and the points kept
for r in index.region.values:
    seg = index.track_segment.sel(rgt=188, region=r).values
    ok = np.isfinite(seg)
    px, py = local.forward(index.track_lon.sel(rgt=188, region=r).values[ok],
                           index.track_lat.sel(rgt=188, region=r).values[ok])
    ax0.plot(np.asarray(px) / 1e3, np.asarray(py) / 1e3, ".", ms=2, color="0.6",
             label="RGT 188 path (5 km points)" if r == index.region.values[0] else None)
ax0.plot(ring[:, 0] / 1e3, ring[:, 1] / 1e3, color="#ff2e7e", lw=2, label="query")
for c, g in points.groupby("cycle"):
    ax0.plot(g.x / 1e3, g.y / 1e3, ".", ms=1, label=f"cycle {c}")
ax0.set(xlim=(-60, 60), ylim=(-60, 60), aspect="equal",
        xlabel="x (km, local map)", ylabel="y (km)", title="Points kept (cycle 6 lies exactly on cycle 5)")
ax0.legend(markerscale=6, fontsize=8, loc="lower left")

# Index view: every chunk of gt1l, drawn by segment_id range, for the cycles in the cube
gt1l = labels.sel(rgt=188, beam="gt1l")
first, last = gt1l.sel(field="segment_first"), gt1l.sel(field="segment_last")
cycles = [c for c in index.cycle.values if (first.sel(cycle=c) != FILL).any()]
for i, c in enumerate(cycles):
    for r in index.region.values:
        f, l = first.sel(cycle=c, region=r).values, last.sel(cycle=c, region=r).values
        for k in np.flatnonzero(f != FILL):
            if in_both.sel(rgt=188, beam="gt1l", cycle=c, region=r)[k]:
                colour = "#ff2e7e"
            elif in_space.sel(rgt=188, beam="gt1l", cycle=c, region=r)[k]:
                colour = "#f6b3cc"
            else:
                colour = "#9cc7d6" if k % 2 else "#c9e1ea"
            ax1.barh(i, l[k] - f[k], left=f[k], height=0.7, color=colour, edgecolor="white", lw=0.5)
for iv in intervals.itertuples():
    ax1.axvspan(iv.first, iv.last, color="#ff2e7e", alpha=0.12)
ax1.set(yticks=range(len(cycles)), yticklabels=[f"cycle {c}" for c in cycles],
        xlabel="segment_id", title="gt1l chunks by segment_id: pink = read; pale pink = right place, wrong time")
ax1.invert_yaxis()
plt.tight_layout()
""")

md("""
## Repeat track for free

Because a `segment_id` interval is the same ground in every cycle, the same query without a time window lines up every pass over the square. Here is mean height per cycle, for good-quality points only. Cycles 2 and 4 were pointed slightly off the track, so they sample a little different ground.
""")
code(r"""
all_cycles = read_selection(cube, select_chunks(index, intervals, unpathed), polygon)
good = all_cycles[all_cycles.atl06_quality_summary == 0]
good.groupby("cycle").agg(date=("delta_time", "min"), points=("h_li", "size"),
                          mean_h_li=("h_li", "mean")).round({"mean_h_li": 2})
""")

md("""
## Notes

* **Precision.** Selection can't be finer than a chunk, which covers a median 200 km of track. On 11 test queries against this cube (`tests/test_rgt188.py`: this square and 10 random 30 km squares on the track), the index never missed a chunk holding a point inside the polygon, checked by brute force over every point, and it read about a fifth more chunks than strictly needed. The same test also runs 348 squares of 0.5 km on real points of every beam: each beam's first and last point in every granule, where the outer beams reach past the centre-beam path, and 60 random ones. None missed a chunk.
* **Buffer.** The 7.5 km buffer covers the off-pointing seen on RGT 188. Early-mission off-pointing elsewhere may need more. A per-chunk cross-track range in the labels (from `y_atc`) would allow a per-track buffer, and a tighter one.
* **Keeping it current.** Each granule stages its index entries in the same commit as its references, so the index is never behind the cube. Queries must pass `staged=staged_slots(session)` (a required argument) to see granules added since the last compaction.
* **Compaction and storage.** Every compaction rewrites `bounds` chunks. The old versions stay in Icechunk until snapshots are expired and garbage-collected, so run that after compactions.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
