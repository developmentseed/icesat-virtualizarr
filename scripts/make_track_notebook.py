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

The ATL06 cube built in `atl06_virtual_cube.ipynb` (`data/atl06_rgt0188.icechunk`) has one slot per granule, `(cycle, rgt, region, beam, along_track)`. This notebook adds a small index to it, then selects data with a polygon and a time window, reading only the chunks that can hold matching points. Every step is written out here. The same code is packaged in `src/icesat_vz/track_index.py`.

The idea:

* `segment_id` counts 20 m steps along a reference ground track (RGT) from the equator, so `(rgt, segment_id)` is **the same place in every cycle**. It strictly increases within a beam.
* So each 10,000-segment chunk is bounded by its first and last `segment_id`, and by its earliest and latest `delta_time`. That's 4 numbers per chunk.
* The RGT's path is fixed: sample it once (every 5 km) and every cycle shares it.

A query then runs in three steps:

1. **Polygon → `segment_id` intervals**, from the RGT path widened by a buffer that covers every beam. Done once for all cycles.
2. **Intervals + time window → chunks**, by comparing numbers in the index. No data is read.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import icechunk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.path import Path as Polygon
from pyproj import Transformer

# In a copy of this repo the cube goes in <repo>/data; anywhere else (e.g. a notebook
# uploaded on its own to a hub) in ./data next to the notebook. ATL06_CUBE overrides both.
NOTEBOOK_DIR = Path.cwd()
DATA_DIR = NOTEBOOK_DIR.parent / "data" if (NOTEBOOK_DIR.parent / "pyproject.toml").exists() else NOTEBOOK_DIR / "data"
REPO_PATH = Path(os.environ.get("ATL06_CUBE", DATA_DIR / "atl06_rgt0188.icechunk")).resolve()
# How chunk bytes are read: "https" anywhere, "s3" only in AWS us-west-2,
# "local" for a copy of the granules in ATL06_MIRROR.
MIRROR = os.environ.get("ATL06_MIRROR")
ACCESS = os.environ.get("ATL06_ACCESS", "local" if MIRROR else "https")
assert REPO_PATH.exists(), f"no cube at {REPO_PATH}: run atl06_virtual_cube.ipynb first, or set ATL06_CUBE"
CHUNK = 10_000                      # cube chunk length along track
SLOT_BEAM_DIMS = ("cycle", "rgt", "region", "beam")
""")
md(LOGIN_MD + "\n\nWith `ACCESS = \"local\"` no login is needed, and this cell does nothing.")
code("if ACCESS == \"local\":\n    print(\"reading a local copy: no Earthdata login needed\")\nelse:\n" + "\n".join("    " + line if line else line for line in LOGIN_CELL.splitlines()))
md(r"""
Open the repository. Chunk references in the store are relative (`vcc://atl06/…`), and the container named `atl06` decides where they resolve:

| `ACCESS` | where `vcc://atl06/…` points | credential |
|---|---|---|
| `"https"` | NSIDC's HTTPS endpoint | Earthdata bearer token from `http_client_options(auth)` |
| `"s3"` | `s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/` | temporary S3 keys from `earthdata_s3_credentials(...)`, refreshed before they expire. Only from AWS us-west-2 |
| `"local"` | `ATL06_MIRROR`, a folder laid out like `<mirror>/007/YYYY/MM/DD/<granule>.h5` | none. File times must not be newer than at NSIDC, because each reference records the source's last-modified time |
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
cube = tree.to_dataset()
print("groups:", list(tree.groups))
print("dims:", dict(cube.sizes))
print(f"{len(cube.data_vars)} variables, e.g. h_li {cube.h_li.dtype}, chunks {cube.h_li.encoding['chunks']}")
""")
code(r"""
# When each slot's granule was acquired
cube.t_start.sel(rgt=188).to_series().dt.strftime("%Y-%m-%d %H:%M").unstack("region")
""")
code(r"""
# Valid segments per beam (the cube pads each beam to 250,000)
cube.n_segments.sel(rgt=188, region=11).to_pandas()
""")

md(r"""
## Build the track index

The index has two parts.

**Per chunk**: first and last `segment_id`, and min and max `delta_time`. They come from reading `segment_id` and `delta_time` once per beam. `segment_id` must strictly increase, and the code checks it. `delta_time` *almost* increases: adjacent segments can be out of order by a few milliseconds (each segment's time is an average over its photons). So a chunk's time bounds are its min and max, not its first and last values.

**The RGT path**: the median position of the centre beam pair (`gt2l`, `gt2r`) over all cycles, one sample every 250 segments (5 km). The median keeps the path on the RGT even though two cycles here were pointed off it. Positions are in EPSG:3031 (south polar stereographic) metres, which suits this Antarctic cube. A global index would store each region's path in a fitting projection.
""")
code(r"""
TRACK_SPACING = 250                 # segments between path samples = 5 km
CENTRE_BEAMS = ("gt2l", "gt2r")
to_3031 = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)


def build_track_index(cube):
    n_seg = cube.n_segments.load()
    n_chunks = cube.sizes["along_track"] // CHUNK
    shape = n_seg.shape + (n_chunks, 2)
    seg_range = np.full(shape, -1, dtype=np.int64)
    time_range = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    centre = []

    for idx in np.ndindex(*n_seg.shape):            # every (cycle, rgt, region, beam)
        n = int(n_seg.values[idx])
        if n == 0:
            continue
        beam = str(cube.beam.values[idx[3]])
        names = ["segment_id", "delta_time"] + (["latitude", "longitude"] if beam in CENTRE_BEAMS else [])
        d = cube[names].isel({**dict(zip(SLOT_BEAM_DIMS, idx)), "along_track": slice(0, n)}).load()
        seg = d.segment_id.values.astype(np.int64)
        if not np.all(np.diff(seg) > 0):
            raise ValueError(f"segment_id not strictly increasing at {idx}")
        first = np.arange(0, n, CHUNK)                      # first index of each chunk
        last = np.minimum(first + CHUNK, n) - 1             # last real index of each chunk
        t = d.delta_time.values.astype("datetime64[ns]").view("int64")
        seg_range[idx][: len(first)] = np.column_stack([seg[first], seg[last]])
        time_range[idx][: len(first)] = np.column_stack(
            [np.minimum.reduceat(t, first), np.maximum.reduceat(t, first)]).view("datetime64[ns]")
        if beam in CENTRE_BEAMS:
            x, y = to_3031.transform(d.longitude.values, d.latitude.values)
            centre.append(pd.DataFrame(dict(rgt=int(cube.rgt.values[idx[1]]), seg=seg, x=x, y=y)))

    # RGT path: median centre-pair position per 5 km bin of segment_id, over every cycle
    centre = pd.concat(centre, ignore_index=True)
    centre["bin"] = centre.seg // TRACK_SPACING
    per_rgt = {r: g.groupby("bin")[["seg", "x", "y"]].median() for r, g in centre.groupby("rgt")}
    n_samples = max(len(p) for p in per_rgt.values())
    track = {k: np.full((cube.sizes["rgt"], n_samples), np.nan) for k in ("seg", "x", "y")}
    for i, r in enumerate(cube.rgt.values):
        p = per_rgt.get(int(r))
        if p is not None:
            for k in track:
                track[k][i, : len(p)] = p[k].values

    dims = SLOT_BEAM_DIMS + ("chunk", "bound")
    return xr.Dataset(
        {
            "segment_range": (dims, seg_range, {"description": "first/last segment_id in the chunk; -1 if empty"}),
            "time_range": (dims, time_range, {"description": "min/max delta_time in the chunk"}),
            "track_segment": (("rgt", "sample"), np.where(np.isnan(track["seg"]), -1, np.round(track["seg"])).astype(np.int64)),
            "track_x": (("rgt", "sample"), track["x"], {"units": "m", "crs": "EPSG:3031"}),
            "track_y": (("rgt", "sample"), track["y"], {"units": "m", "crs": "EPSG:3031"}),
        },
        coords={**{d: cube[d].values for d in SLOT_BEAM_DIMS}, "bound": ["first", "last"]},
    )
""")
md(r"""
The index is stored in the same repository as plain (non-virtual) arrays in an `index` group, in one commit. It's built once, and again after granules are added.
""")
code(r"""
if "index" not in tree.children:
    s = repo.writable_session("main")
    t = time.time()
    built = build_track_index(open_cube(s).to_dataset())
    built.to_zarr(s.store, group="index", mode="w", consolidated=False, zarr_format=3)
    print(f"built in {time.time() - t:.1f} s; commit", s.commit("Add track index"))
    session = repo.readonly_session("main")
    cube = open_cube(session).to_dataset()

index = xr.open_zarr(session.store, group="index", consolidated=False, zarr_format=3).load()
print(f"index size: {index.nbytes / 1e3:.0f} kB")
index
""")
code(r"""
# The index for one beam: each row is a chunk
one = index.sel(rgt=188, region=11, beam="gt1l", cycle=6)
n = int((one.segment_range.sel(bound="first") >= 0).sum())
pd.DataFrame({
    "first segment_id": one.segment_range.sel(bound="first").values[:n],
    "last segment_id": one.segment_range.sel(bound="last").values[:n],
    "earliest": one.time_range.sel(bound="first").values[:n],
    "latest": one.time_range.sel(bound="last").values[:n],
})
""")

md("""
## The query

A 50 km square where the track leaves region 10 for region 11 (79° S), from October 2019 to March 2020. `segment_id` runs on across the granule boundary, so one interval covers both regions.
""")
code(r"""
def square(lon, lat, size_km):
    # A size_km square in EPSG:3031 metres, centred on (lon, lat), as a closed ring.
    x, y = to_3031.transform(lon, lat)
    h = size_km * 500.0
    return np.array([[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h], [x - h, y - h]])


polygon = square(lon=55.8, lat=-79.0, size_km=50)
start, end = np.datetime64("2019-10-01", "ns"), np.datetime64("2020-03-31", "ns")
""")

md(r"""
### Step 1: polygon → `segment_id` intervals

A path sample counts if it is inside the polygon, or closer to its edge than `buffer_m` plus half the sample spacing. The buffer must reach the beam farthest from the RGT. That is 3.4 km when the spacecraft points at the RGT, but up to 7.04 km in two off-pointed passes in this cube (cycle 2, and cycle 4 on 10 July 2019), hence 7.5 km. Consecutive hit samples form one interval, so a track that crosses a polygon twice gives two.
""")
code(r"""
def distance_to_edge(px, py, ring):
    # Distance from each point to the nearest edge of a closed ring.
    a, b = ring[:-1], ring[1:]
    ab = b - a
    t = ((px[:, None] - a[:, 0]) * ab[:, 0] + (py[:, None] - a[:, 1]) * ab[:, 1]) / (ab ** 2).sum(1)
    t = np.clip(t, 0, 1)
    return np.hypot(px[:, None] - (a[:, 0] + t * ab[:, 0]), py[:, None] - (a[:, 1] + t * ab[:, 1])).min(1)


def track_intervals(index, polygon, buffer_m=7_500):
    half_step = TRACK_SPACING * 20 / 2
    rows = []
    for i, rgt in enumerate(index.rgt.values):
        seg = index.track_segment.values[i]
        ok = seg >= 0
        x, y, seg = index.track_x.values[i][ok], index.track_y.values[i][ok], seg[ok]
        hit = Polygon(polygon).contains_points(np.column_stack([x, y]))
        hit |= distance_to_edge(x, y, polygon) <= buffer_m + half_step
        edges = np.flatnonzero(np.diff(np.r_[0, hit.astype(int), 0]))    # starts and ends of runs of hits
        for a, b in zip(edges[::2], edges[1::2] - 1):
            rows.append(dict(rgt=int(rgt), first=int(seg[a]) - TRACK_SPACING, last=int(seg[b]) + TRACK_SPACING))
    return pd.DataFrame(rows, columns=["rgt", "first", "last"])


intervals = track_intervals(index, polygon)
intervals
""")

md(r"""
### Step 2: intervals + time window → chunks

A chunk is selected if its `[first, last]` `segment_id` range overlaps an interval on its RGT, and its `[min, max]` time overlaps the window. This uses only the index, so no data is read.
""")
code(r"""
def select_chunks(index, intervals, start=None, end=None):
    first = index.segment_range.sel(bound="first")
    last = index.segment_range.sel(bound="last")
    hit = xr.zeros_like(first, dtype=bool)
    for iv in intervals.itertuples():
        hit = hit | ((index.rgt == iv.rgt) & (last >= iv.first) & (first <= iv.last))
    hit = hit & (first >= 0)                                   # chunks that hold data
    if start is not None:
        hit = hit & (index.time_range.sel(bound="last") >= start)
    if end is not None:
        hit = hit & (index.time_range.sel(bound="first") <= end)
    return hit


in_space = select_chunks(index, intervals)
in_both = select_chunks(index, intervals, start, end)
pd.Series({
    "chunks in the cube": int((index.segment_range.sel(bound="first") >= 0).sum()),
    "on the track inside the polygon": int(in_space.sum()),
    "...and inside the time window": int(in_both.sum()),
}).to_frame("chunks")
""")

md(r"""
### Step 3: read only those chunks, then mask exactly

For each selected chunk, read its 10,000 positions in `along_track` for each variable, then keep the points inside the polygon and the time window. Padding drops out on its own, because its `latitude` and `delta_time` read as NaN / NaT.

Every (chunk, variable) pair is a separate ranged request, and over HTTPS each one waits about 1.5 s (NSIDC's redirect plus the CloudFront fetch). Reading them one after another, as `Dataset.load()` does variable by variable, makes 24 chunks × 6 variables take over 3 minutes, so all the requests are issued at once from a thread pool.
""")
code(r"""
# xarray turns padding's NaN delta_time into NaT by casting to int64, and hides numpy's cast warning
# with warnings.catch_warnings(), which is not thread-safe. With reads in threads the warning can leak.
warnings.filterwarnings("ignore", "invalid value encountered in cast", RuntimeWarning)


def read_selection(cube, selected, polygon, variables=("h_li", "atl06_quality_summary"), start=None, end=None,
                   max_workers=32):
    names = ["latitude", "longitude", "delta_time", "segment_id", *variables]
    chunks = [tuple(int(v) for v in idx) for idx in zip(*np.nonzero(selected.values))]

    # Each (chunk, variable) pair is one ranged request (~1.5 s over HTTPS), so issue them all at once.
    def fetch(idx, name):
        *slot, k = idx
        region = {**dict(zip(SLOT_BEAM_DIMS, slot)), "along_track": slice(k * CHUNK, (k + 1) * CHUNK)}
        return cube[name].isel(region).values

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {(idx, name): pool.submit(fetch, idx, name) for idx in chunks for name in names}
        values = {key: f.result() for key, f in futures.items()}

    parts = []
    for idx in chunks:
        *slot, k = idx
        sel = dict(zip(SLOT_BEAM_DIMS, slot))
        df = pd.DataFrame({name: values[idx, name] for name in names})
        df = df[df.delta_time.notna()]
        x, y = to_3031.transform(df.longitude.values, df.latitude.values)
        keep = Polygon(polygon).contains_points(np.column_stack([x, y]))
        if start is not None:
            keep &= df.delta_time.values >= start
        if end is not None:
            keep &= df.delta_time.values <= end
        if keep.any():
            labels = {dim: selected[dim].values[i] for dim, i in sel.items()}
            parts.append(df[keep].assign(x=x[keep], y=y[keep], chunk=k, **labels))
    return pd.concat(parts, ignore_index=True)


t = time.time()
points = read_selection(cube, in_both, polygon, start=start, end=end)
print(f"{len(points):,} points from {int(in_both.sum())} chunks in {time.time() - t:.1f} s")
points.groupby(["cycle", "region", "beam"]).agg(points=("h_li", "size"), first=("delta_time", "min"),
                                                last=("delta_time", "max"))
""")

md("## What was selected")
code(r"""
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw=dict(width_ratios=[1, 1.5]))

# Map (EPSG:3031): the RGT path, the query square, and the points kept
ax0.plot(index.track_x.sel(rgt=188) / 1e3, index.track_y.sel(rgt=188) / 1e3, ".", ms=2, color="0.6",
         label="RGT 188 path (5 km samples)")
ax0.plot(polygon[:, 0] / 1e3, polygon[:, 1] / 1e3, color="#ff2e7e", lw=2, label="query")
for c, g in points.groupby("cycle"):
    ax0.plot(g.x / 1e3, g.y / 1e3, ".", ms=1, label=f"cycle {c}")
cx, cy = polygon[:4].mean(0) / 1e3
ax0.set(xlim=(cx - 60, cx + 60), ylim=(cy - 60, cy + 60), aspect="equal",
        xlabel="x (km, EPSG:3031)", ylabel="y (km)", title="Points kept (cycle 6 lies exactly on cycle 5)")
ax0.legend(markerscale=6, fontsize=8, loc="lower left")

# Index view: every chunk of gt1l, drawn by segment_id range
first = index.segment_range.sel(bound="first", rgt=188, beam="gt1l")
last = index.segment_range.sel(bound="last", rgt=188, beam="gt1l")
for i, c in enumerate(index.cycle.values):
    for r in index.region.values:
        f, l = first.sel(cycle=c, region=r).values, last.sel(cycle=c, region=r).values
        for k in np.flatnonzero(f >= 0):
            if in_both.sel(rgt=188, beam="gt1l", cycle=c, region=r)[k]:
                colour = "#ff2e7e"
            elif in_space.sel(rgt=188, beam="gt1l", cycle=c, region=r)[k]:
                colour = "#f6b3cc"
            else:
                colour = "#9cc7d6" if k % 2 else "#c9e1ea"
            ax1.barh(i, l[k] - f[k], left=f[k], height=0.7, color=colour, edgecolor="white", lw=0.5)
for iv in intervals.itertuples():
    ax1.axvspan(iv.first, iv.last, color="#ff2e7e", alpha=0.12)
ax1.set(yticks=range(len(index.cycle)), yticklabels=[f"cycle {c}" for c in index.cycle.values],
        xlabel="segment_id", title="gt1l chunks by segment_id: pink = read; pale pink = right place, wrong time")
ax1.invert_yaxis()
plt.tight_layout()
""")

md("""
## Repeat track for free

Because a `segment_id` interval is the same ground in every cycle, the same query without a time window lines up every pass over the square. Here is mean height per cycle, for good-quality points only. Cycles 2 and 4 were pointed slightly off the track, so they sample a little different ground.
""")
code(r"""
all_cycles = read_selection(cube, select_chunks(index, intervals), polygon)
good = all_cycles[all_cycles.atl06_quality_summary == 0]
good.groupby("cycle").agg(date=("delta_time", "min"), points=("h_li", "size"),
                          mean_h_li=("h_li", "mean")).round({"mean_h_li": 2})
""")

md("""
## Notes

* **Precision.** Selection can't be finer than a chunk, which covers a median 200 km of track. On 30 random queries against this cube, the index read 11% more chunks than strictly needed and never missed one. The result matched a brute-force search exactly.
* **Buffer.** A per-slot cross-track range in the index (two numbers per beam, from `y_atc`) would allow a tighter buffer than one sized for the worst pass.
* **Keeping it current.** The index is rebuilt in full here. Because it has the cube's own slot dimensions, a granule write could update just that slot's rows in the same commit.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
