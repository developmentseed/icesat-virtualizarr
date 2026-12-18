# icesat-virtualizarr - Investigating ATL06 virtualization

This builds an [Icechunk](https://icechunk.io) store of **virtual references** to ICESat-2 ATL06 (v007) granules at NSIDC. It uses [VirtualiZarr](https://virtualizarr.readthedocs.io) and copies no elevation data.

```
h_li (cycle, rgt, region, beam, along_track)     chunks (1, 1, 1, 1, 10000)
```

The store is created as a full-size template whose chunks are all empty ("null chunks"). Each granule is then **region-written** into its `(cycle, rgt, region)` slot, which its filename identifies. Each beam starts at `along_track = 0`. ATL06 stores every dataset in 10,000-element HDF5 chunks, and the last, partial chunk is stored at full size, so all references fall on regular chunk boundaries. No rectilinear chunk grid is needed.

Small real arrays sit next to the virtual data: `granule`, `t_start`, `t_end`, `sc_orient` (per slot) and `n_segments` (per slot and beam).

## Layout

| Module | What it does |
|---|---|
| `granules.py` | CMR search, filename → slot labels, deduplication (highest version, then revision) |
| `auth.py` | Earthdata token, obstore HTTP store, Icechunk repo with a named `atl06` virtual-chunk container. References are relative (`vcc://atl06/…`) and resolve over HTTPS, S3 (us-west-2) or a local mirror, chosen at open time. Credentials are never saved |
| `parse.py` | Fetch a granule into memory once, parse each beam/subgroup with VirtualiZarr's `HDFParser` |
| `cube.py` | `CubeSpec`, `create_cube` (template), `write_granule` (clear slot + region write), `open_cube`, `valid_mask`, `slots_in_time` |
| `build.py` | `build_cube` and `add_granules` (idempotent, one commit per call; each granule's index labels are staged in the same commit as its references) |
| `geometry.py` | Global geometry: lon/lat ↔ unit vectors, unit-vector medians, bounding caps (centre + radius in m, WGS84 geodesics), cap overlap, and a local azimuthal-equidistant map per query |
| `labels.py` | Per-chunk labels (first/last `segment_id`, min/max time) and centre-beam path samples (every 250 segments), computed from a granule's arrays at write time; `labels_from_cube` recomputes them from the cube for verification |
| `index_store.py` | The `index` group: `create_index`, `stage_slot` / `staged_slots` (staging), `merge_path` and `compact_index` (compaction), `open_index` |
| `query.py` | `track_intervals` (cap prefilter, then path test in the local map, with the staging overlay) → `select_chunks` (label comparisons, no data read) → `read_selection` (concurrent chunk reads, exact mask) |

Both notebooks write out every step in their own cells and import nothing from `icesat_vz`, so they can be read top to bottom. The modules hold the same code.

`notebooks/atl06_virtual_cube.ipynb` goes through everything with 24 granules (RGT 188, cycles 2–9, regions 10–12). It builds the cube and its index, compacts the index, checks the cube against the source files, queries it, adds a new orbit (cycle 9) and queries it again before and after compaction, and fills a hole.

`notebooks/atl06_track_selection.ipynb` reads the stored index and selects by polygon and time window, reading only the chunks that can match. It writes nothing. Set `ATL06_MIRROR` to read granules from a local copy (see `ATL06_ACCESS` below).

### The track index

The cube carries an `index` group of plain arrays on its own slot dimensions:

- **Labels**: per 10,000-segment chunk, first and last `segment_id` and min and max time.
- **Path**: per (RGT, region), a point every 250 segments (5 km) between the centre beams, and a bounding cap around it (`track_box`).
- **Extent**: per (RGT, region), the first and last `segment_id` over all its labels (`track_extent`). Path points exist only where the centre beams have data; other beams can reach past the path's ends or across gaps in it, and the extent tells queries how far.

**Staging.** `add_granules` writes each granule's labels and path points to small per-slot staging arrays (`bounds_recent`, `track_recent`) in the same commit as its references, so the index is never behind the cube and an add never rewrites a chunk shared with other granules. Queries see staged granules straight away. `track_intervals` requires `staged=staged_slots(session)` (no default, so it can't be left out by accident): a staged slot's labels replace its compacted ones and grow its track's extent, and its path points are merged into the path with `merge_path`, as compaction will merge them.

**Compaction.** `compact_index(repo)` merges everything staged in one commit: labels into `bounds` chunks of 8 cycles × 1 RGT, path points into the paths (new points at their median over the staged cycles; existing points never move), and label ranges into `track_extent` (grown only), with caps recomputed and grown by 20 m per segment of the longest overhang or half gap. A path that would overflow, or a track with labels but no centre-beam points, is marked unavailable (cap radius +inf), and queries then read all its chunks. With nothing staged it makes no commit.

**Queries** (`track_intervals` → `select_chunks` → `read_selection`) work anywhere on the globe: caps for the prefilter, and a local azimuthal-equidistant map centred on each polygon for the exact tests. `tests/test_rgt188.py` checks the stored labels against the cube and checks queries against a brute-force search; it runs when `ATL06_MIRROR` is set and the cube exists (`ATL06_CUBE`).

Limits and operations:

- **Buffer.** Stage 1 keeps path points within 7.5 km of the polygon, plus 20 m per segment of the stretch of track each point answers for (half the gap to its neighbours, or the overhang to the extent's end). That covers the farthest beam on RGT 188, including two off-pointed passes (up to 7.04 km). Early-mission off-pointing elsewhere may need more; a per-chunk cross-track range would allow a per-track buffer.
- **Polygon size.** Polygon edges are straight in the local map, a good approximation up to a few hundred km. Larger polygons need true great-circle edges.
- **Expire and GC after compactions.** Every compaction rewrites `bounds` chunks, and the old versions stay in the repository until snapshots are expired and garbage-collected. Schedule `expire_snapshots` and `garbage_collect` after compactions.
- **One writer at a time.** A compaction running beside an add would conflict.

### Running the notebooks on a JupyterHub (e.g. VEDA's hub)

The notebooks run on any JupyterHub with Python 3.12 or newer, without this repo installed:

- **Packages.** Each notebook's first cell pip-installs any pinned package the kernel is missing, using the kernel's own Python. If it installs something that was already imported, restart the kernel.
- **Earthdata login.** The login cell tries `EARTHDATA_TOKEN` (or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`), then `~/.netrc`, then asks with `getpass`: a token, or blank for username and password. Secrets stay in kernel memory.

Settings, all optional environment variables:

| Variable | Default | Effect |
|---|---|---|
| `ATL06_ACCESS` | `https` (`local` if `ATL06_MIRROR` is set) | How granules are fetched for parsing and chunks are read back: `https` from anywhere, `s3` from AWS us-west-2 (where VEDA's hub runs; faster, and skips NSIDC's HTTPS redirect service), or `local`, which reads the mirror both for parsing and for read-back. The references written are the same (`vcc://atl06/…`) whichever source was parsed |
| `ATL06_CUBE` | `data/atl06_rgt0188.icechunk` in the repo, or next to the notebook outside a copy of the repo | Where the cube notebook writes the store and the track notebook reads it |
| `ATL06_MIRROR` | unset | A local copy of the granules, laid out as `<mirror>/007/YYYY/MM/DD/<granule>.h5`, for `local` access. Each reference records when it was written, and Icechunk refuses a file modified after that, so mirror files must be no newer than the cube's build |

## Use

Needs Earthdata credentials in `~/.netrc` (or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`). Discovery uses `earthaccess`, login and credentials use `earthaccess-auth` (`http_client_options` for HTTPS, `earthdata_s3_credentials` for S3), and each granule is fetched whole, once, through obspec-utils' `CachingReadableStore` with `EagerStoreReader` as the parser's file handler.

```bash
uv sync
uv run jupyter lab notebooks/atl06_virtual_cube.ipynb
uv run pytest
```

```python
import icesat_vz as iv

token = iv.earthdata_token()
granules = iv.deduplicate(iv.search(granule_name=["ATL06_*_0188??1?_007_*.h5"]))
spec = iv.CubeSpec.for_granules(granules, subgroups=("", "ground_track"))
repo = iv.build_cube("data/cube.icechunk", spec, reference=granules[0], token=token)
iv.add_granules(repo, spec, granules, token)

repo = iv.open_repo("data/cube.icechunk", token)   # or access="s3" / access="local", mirror=...
ds = iv.open_cube(repo.readonly_session("main")).to_dataset()
s = ds.sel(cycle=2, rgt=188, region=12, beam="gt1l")
h = s.h_li.isel(along_track=slice(0, int(s.n_segments)))

# Query by polygon and time; pass the staged slots so granules added since the last compaction count
from icesat_vz.index_store import staged_slots

iv.compact_index(repo)                              # optional: merges what add_granules staged
session = repo.readonly_session("main")
index, polygon = iv.open_index(session), iv.square(55.8, -79.0, 50)
intervals, unpathed = iv.track_intervals(index, polygon, staged=staged_slots(session))
selected = iv.select_chunks(index, intervals, unpathed, "2019-10-01", "2020-03-31")
points = iv.read_selection(iv.open_cube(session).to_dataset(), selected, polygon,
                           start="2019-10-01", end="2020-03-31")
```

## Things to know

- **Padding.** Past a beam's last segment, but still inside its last HDF5 chunk, values decode to the HDF5 fill value. That is real content of the source files, which normal HDF5 readers clip off. Most variables declare it as `_FillValue`, so it reads as NaN. The source declares none for `latitude`, `longitude` and `delta_time` (fill 0.0), so the template adds `_FillValue = 0.0` to them. **Five flags still pad with 0, a legitimate value**: `atl06_quality_summary` (0 means "good"), `fpb_warning_flag`, `dem/dem_flag`, `fit_statistics/signal_selection_source` and `…_status`. Select on location/time first, or trim with `n_segments` (`valid_mask`).
- **Index *i* is not the same place on the ground in different cycles.** Only segments with a valid fit are stored. Line cycles up with `segment_id`.
- **Open without Dask** (`chunks=None`, the default in `open_cube`). A full-mission cube would have tens of millions of chunks. Select, then load.
- **References are relative**: `vcc://atl06/<version>/<yyyy>/<mm>/<dd>/<file>.h5`. VirtualiZarr's container check doesn't recognize `vcc://`, so writes use `validate_containers=False`. The `s3` access mode is untested outside us-west-2.
- Parsing fetches each granule whole (3–7 s). Parsing straight over HTTPS takes minutes per granule because every piece of HDF5 metadata needs its own redirected request.
