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
| `build.py` | `build_cube` and `add_granules` (idempotent, one commit per call) |
| `track_index.py` | Spatial and time index: per-chunk `segment_id` and `delta_time` bounds plus a sampled RGT path, stored as native arrays in an `index` group. `track_intervals` → `select_chunks` → `read_selection` |

Both notebooks write out every step in their own cells and import nothing from `icesat_vz`, so they can be read top to bottom. The modules hold the same code.

`notebooks/atl06_virtual_cube.ipynb` goes through everything with 21 granules (RGT 188, cycles 2–8, regions 10–12). It checks the cube against the source files and shows an update.

`notebooks/atl06_track_selection.ipynb` builds the track index (123 kB for this cube) and selects by polygon and time window, reading only the chunks that can match. Set `ATL06_MIRROR` to read granules from a local copy, which must keep file times no newer than NSIDC's.

### Running the notebooks on a JupyterHub (e.g. VEDA's hub)

The notebooks run on any JupyterHub with Python 3.12 or newer, without this repo installed:

- **Packages.** Each notebook's first cell pip-installs any pinned package the kernel is missing, using the kernel's own Python. If it installs something that was already imported, restart the kernel.
- **Earthdata login.** The login cell tries `EARTHDATA_TOKEN` (or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD`), then `~/.netrc`, then asks with `getpass`: a token, or blank for username and password. Secrets stay in kernel memory.

Settings, all optional environment variables:

| Variable | Default | Effect |
|---|---|---|
| `ATL06_ACCESS` | `https` (`local` if `ATL06_MIRROR` is set) | How granules are fetched for parsing and chunks are read back: `https` from anywhere, `s3` from AWS us-west-2 (where VEDA's hub runs; faster, and skips NSIDC's HTTPS redirect service), or `local` (read-back only; building still fetches from NSIDC over HTTPS) |
| `ATL06_CUBE` | `data/atl06_rgt0188.icechunk` in the repo, or next to the notebook outside a copy of the repo | Where the cube notebook writes the store and the track notebook reads it |
| `ATL06_MIRROR` | unset | A local copy of the granules, for `local` access |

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
```

## Things to know

- **Padding.** Past a beam's last segment, but still inside its last HDF5 chunk, values decode to the HDF5 fill value. That is real content of the source files, which normal HDF5 readers clip off. Most variables declare it as `_FillValue`, so it reads as NaN. The source declares none for `latitude`, `longitude` and `delta_time` (fill 0.0), so the template adds `_FillValue = 0.0` to them. **Five flags still pad with 0, a legitimate value**: `atl06_quality_summary` (0 means "good"), `fpb_warning_flag`, `dem/dem_flag`, `fit_statistics/signal_selection_source` and `…_status`. Select on location/time first, or trim with `n_segments` (`valid_mask`).
- **Index *i* is not the same place on the ground in different cycles.** Only segments with a valid fit are stored. Line cycles up with `segment_id`.
- **Open without Dask** (`chunks=None`, the default in `open_cube`). A full-mission cube would have tens of millions of chunks. Select, then load.
- **References are relative**: `vcc://atl06/<version>/<yyyy>/<mm>/<dd>/<file>.h5`. VirtualiZarr's container check doesn't recognize `vcc://`, so writes use `validate_containers=False`. The `s3` access mode is untested outside us-west-2.
- Parsing fetches each granule whole (3–7 s). Parsing straight over HTTPS takes minutes per granule because every piece of HDF5 metadata needs its own redirected request.
