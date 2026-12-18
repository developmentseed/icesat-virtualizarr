"""Generate notebooks/atl06_virtual_cube.ipynb: every step written out, no project imports."""
import sys
import nbformat as nbf

from nb_portable import BUILD, COMMON, CORE, LOGIN_CELL, LOGIN_MD, install_cell, running_on_a_hub

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# A virtual ATL06 cube built by region-writing into null chunks

This notebook builds a small [Icechunk](https://icechunk.io) store of **virtual references** to ICESat-2 ATL06 (land ice height, version 007) granules. No elevation data is copied. The store holds byte ranges that point into the original HDF5 files at NSIDC.

Every step is written out here, so it can be read top to bottom. The same code is packaged as modules in `src/icesat_vz/`.

The layout is a cube with one slot per granule:

```
h_li (cycle, rgt, region, beam, along_track)
       │      │     │       │      └─ segment index, padded to a fixed length (250,000)
       │      │     │       └─ gt1l … gt3r
       │      │     └─ granule region (fixed latitude band of the orbit), 1–14
       │      └─ reference ground track, 1–1387
       └─ 91-day repeat cycle
```

How it works:

1. **Template.** Every variable is created at full size with an *empty* chunk manifest. Empty ("null") chunks hold no references and read as the fill value without any I/O.
2. **Region writes.** Each granule is parsed with VirtualiZarr and its references are written into its `(cycle, rgt, region)` slot. Each beam starts at `along_track = 0`.
3. **Per-slot metadata.** Small, real (not virtual) arrays record the granule name, its time span, the spacecraft orientation and how many segments each beam really has.
4. **A track index, kept up to date as granules are added.** While a granule is in memory for parsing, we also work out a small label per chunk (which `segment_id`s and times it holds) and a few points along the track. These are *staged* per granule, in the same commit as its references. A *compaction* step later merges them into a few large chunks and builds each track's path. A query uses the index to find the chunks it needs before reading any data.

The demo loads cycles 2–8 of one track, compacts, queries, then adds the next orbit (cycle 9) the way forward processing would, and queries it before and after the next compaction.

Libraries: [earthaccess](https://github.com/earthaccess-dev/earthaccess) for discovery, [earthaccess-auth](https://github.com/earthaccess-dev/earthaccess-auth) for Earthdata credentials, [obspec-utils](https://obspec-utils.readthedocs.io) for fetching whole files, VirtualiZarr for parsing, Icechunk for the store.
""")

md(running_on_a_hub(
    "\nThe cube is written to `data/atl06_rgt0188.icechunk`: in the repo's `data/` folder when the notebook runs inside a copy of this repo, otherwise in a `data/` folder next to the notebook. Set `ATL06_CUBE` to write it somewhere else; "
    "`atl06_track_selection.ipynb` reads it from the same place."
))

md("## 1. Setup")
code(install_cell(CORE + BUILD + COMMON))
code(r"""
from __future__ import annotations

import functools, io, os, re, shutil, time, warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import earthaccess
import h5py
import icechunk
import matplotlib.pyplot as plt
import numpy as np
import obstore
import pandas as pd
import pyproj
import xarray as xr
import zarr
from matplotlib.path import Path as PolygonPath
from earthaccess_auth.adapters.icechunk import earthdata_s3_credentials
from earthaccess_auth.adapters.obstore import EarthdataS3CredentialProvider, http_client_options
from obspec_utils.readers import EagerStoreReader
from obspec_utils.registry import ObjectStoreRegistry
from obspec_utils.wrappers import CachingReadableStore
from obstore.store import HTTPStore, LocalStore, S3Store
from virtualizarr import open_virtual_dataset
from virtualizarr.manifests import ChunkManifest, ManifestArray
from virtualizarr.parsers import HDFParser
from xarray.backends.zarr import FillValueCoder
from zarr.core.metadata.v3 import ArrayV3Metadata
from zarr.core.sync import sync

xr.set_options(display_expand_data=False)
# In a copy of this repo the cube goes in <repo>/data; anywhere else (e.g. a notebook
# uploaded on its own to a hub) in ./data next to the notebook. ATL06_CUBE overrides both.
NOTEBOOK_DIR = Path.cwd()
DATA_DIR = NOTEBOOK_DIR.parent / "data" if (NOTEBOOK_DIR.parent / "pyproject.toml").exists() else NOTEBOOK_DIR / "data"
REPO_PATH = Path(os.environ.get("ATL06_CUBE", DATA_DIR / "atl06_rgt0188.icechunk")).resolve()
# How granules are fetched for parsing and chunk bytes are read back: "https" anywhere,
# "s3" only in AWS us-west-2, "local" for a copy of the granules in ATL06_MIRROR.
ACCESS = os.environ.get("ATL06_ACCESS", "local" if os.environ.get("ATL06_MIRROR") else "https")
MIRROR = os.environ.get("ATL06_MIRROR")
if ACCESS == "local" and not MIRROR:
    raise ValueError("ATL06_ACCESS=local reads the granules from a local copy: set ATL06_MIRROR to its folder")
# Icechunk logs warnings about its local-filesystem storage (unsafe for concurrent commits, and
# conditional-write settings) on every open. One writer at a time here, so show only its errors.
icechunk.set_logs_filter("error")
""")

md(LOGIN_MD + "\n\nThen pick the obstore store that fetches whole granules for parsing. With `ACCESS = \"s3\"` it is an `S3Store` on NSIDC's bucket, whose `EarthdataS3CredentialProvider` gets temporary keys for this login and renews them before they expire. Otherwise it is an `HTTPStore`, where `http_client_options(auth)` turns the login into a bearer-token header. With `ACCESS = \"local\"` it is a `LocalStore` on the mirror: granule `…/ATLAS/ATL06/<rest>` is read from `<ATL06_MIRROR>/<rest>`. The references written into the cube are the same whichever source was used, because they are made relative (`vcc://atl06/<rest>`) before writing.")
code(LOGIN_CELL)
code(r"""
NSIDC = "https://data.nsidc.earthdatacloud.nasa.gov/"
NSIDC_BUCKET = "nsidc-cumulus-prod-protected"
NSIDC_S3 = f"s3://{NSIDC_BUCKET}/"

NSIDC_ATL06 = f"{NSIDC}{NSIDC_BUCKET}/ATLAS/ATL06/"

if ACCESS == "s3":
    SOURCE = NSIDC_S3
    source = S3Store(NSIDC_BUCKET, credential_provider=EarthdataS3CredentialProvider.for_bucket(NSIDC_BUCKET))
elif ACCESS == "local":   # a copy laid out as <mirror>/<version>/<yyyy>/<mm>/<dd>/<file>.h5
    SOURCE = Path(MIRROR).resolve().as_uri() + "/"
    source = LocalStore(Path(MIRROR).resolve())
else:
    SOURCE = NSIDC
    source = HTTPStore.from_url(NSIDC, client_options=http_client_options(auth))


def source_url(granule):
    # Where to fetch a granule: its HTTPS URL, the same object in NSIDC's bucket, or the mirror's copy.
    if ACCESS == "s3":
        return NSIDC_S3 + granule.url.removeprefix(f"{NSIDC}{NSIDC_BUCKET}/")
    if ACCESS == "local":
        return SOURCE + granule.url.removeprefix(NSIDC_ATL06)
    return granule.url


print("fetching granules from", "the local mirror (ATL06_MIRROR)" if ACCESS == "local" else SOURCE)
""")

md(r"""
## 2. Find granules

We use one reference ground track, RGT 188, over Antarctica (regions 10–12), for cycles 2–9. `earthaccess.search_data` queries NASA's CMR and needs no login.

Cycles 2–8 make the initial load. The cycle 9 granules are held back as `NEW`: in section 12 they arrive as the next orbit, the way forward processing would see them.

The ATL06 filename encodes the slot each granule belongs in:

```
ATL06_[yyyymmddhhmmss]_[tttt][cc][rr]_[vvv]_[ee].h5
       acquisition time  RGT cycle region version revision
```
""")
code(r"""
GRANULE_RE = re.compile(
    r"ATL06_(?P<time>\d{14})_(?P<rgt>\d{4})(?P<cycle>\d{2})(?P<region>\d{2})"
    r"_(?P<version>\d{3})_(?P<revision>\d{2})\.h5$"
)


@dataclass(frozen=True)
class Granule:
    # One ATL06 granule and the cube slot it belongs in.
    name: str
    url: str
    cycle: int
    rgt: int
    region: int
    version: int
    revision: int
    begin: np.datetime64
    end: np.datetime64

    @property
    def slot(self):
        return (self.cycle, self.rgt, self.region)


def parse_name(name):
    m = GRANULE_RE.search(name)
    if m is None:
        raise ValueError(f"not an ATL06 granule name: {name}")
    return {k: int(v) for k, v in m.groupdict().items() if k != "time"}


def to_dt64(s):
    return np.datetime64(datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None), "ns")


def from_cmr_result(result):
    name = result["umm"]["GranuleUR"]
    url = next(u for u in result.data_links(access="external") if u.endswith(".h5"))
    extent = result["umm"]["TemporalExtent"]["RangeDateTime"]
    return Granule(name=name, url=url, begin=to_dt64(extent["BeginningDateTime"]),
                   end=to_dt64(extent["EndingDateTime"]), **parse_name(name))
""")
md(r"""
A slot can hold only one granule. If a granule is reprocessed, NSIDC publishes a new revision under the same slot, so keep the highest version, then the highest revision.
""")
code(r"""
def deduplicate(granules):
    best = {}
    for g in granules:
        cur = best.get(g.slot)
        if cur is None or (g.version, g.revision) > (cur.version, cur.revision):
            best[g.slot] = g
    return sorted(best.values(), key=lambda g: g.begin)


CYCLES = range(2, 10)
results = earthaccess.search_data(
    short_name="ATL06", version="007",
    granule_name=[f"ATL06_*_0188{c:02d}1?_007_*.h5" for c in CYCLES],
)
granules = [g for g in deduplicate([from_cmr_result(r) for r in results]) if g.region in (10, 11, 12)]
NEW = [g for g in granules if g.cycle == 9]           # the next orbit, added in section 12
INITIAL = [g for g in granules if g.cycle != 9]

print(len(granules), "granules:", len(INITIAL), "for the initial load,", len(NEW), "held back (cycle 9)")
pd.DataFrame([dict(cycle=g.cycle, region=g.region, begin=g.begin) for g in granules]).pivot(
    index="cycle", columns="region", values="begin")
""")

md(r"""
## 3. Parse one granule

Parsing reads many small pieces of HDF5 metadata. Fetched one at a time, each would be a separate request (over HTTPS, redirected through Earthdata Login), which takes minutes per granule. Instead, obspec-utils fetches the **whole file once**:

* `CachingReadableStore` wraps the fetch store (`source`: HTTPS, S3 or the local mirror, set by `ACCESS`). The first read downloads the whole object into memory, and every later read (including the byte ranges VirtualiZarr asks for) is served from that copy.
* `EagerStoreReader` is the file handler VirtualiZarr's `HDFParser` opens the file with. Passing it the file size skips a HEAD request on every open: the cache doesn't cache HEAD requests, and a granule is opened 13 times (6 beams × 2 groups, plus `orbit_info`).

The references still point at the URL the granule was fetched from. Before writing, each one is made **relative**, `vcc://atl06/<version>/<yyyy>/<mm>/<dd>/<file>.h5`. Section 8 shows how that path gets resolved to HTTPS, S3 or a local copy when the store is opened.

While the file is in memory we also read four arrays per beam with h5py: `segment_id`, `delta_time`, `longitude` and `latitude`. They feed the track index (section 6). This costs no extra download: h5py reads from the same cached copy.
""")
code(r"""
BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
ALONG_TRACK = "along_track"

ATL06_HTTPS = f"{NSIDC}nsidc-cumulus-prod-protected/ATLAS/ATL06/"
ATL06_S3 = "s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/"
CONTAINER = "atl06"
RELATIVE = f"vcc://{CONTAINER}/"


def relative_path(url):
    # https://…/ATLAS/ATL06/007/…h5, s3://…/ATLAS/ATL06/007/…h5 or <mirror>/007/…h5  ->  vcc://atl06/007/…h5
    for prefix in (ATL06_HTTPS, ATL06_S3) + ((SOURCE,) if ACCESS == "local" else ()):
        if url.startswith(prefix):
            return RELATIVE + url[len(prefix):]
    raise ValueError(f"not an NSIDC ATL06 URL: {url}")


def hdf5_group(beam, subgroup=""):
    path = f"{beam}/land_ice_segments"
    return f"{path}/{subgroup}" if subgroup else path


def open_beam(url, registry, reader, beam, subgroup=""):
    # Virtual dataset for one beam, every variable along one `along_track` dim.
    # Returns None if the granule has no such beam (no land-ice segments for it).
    try:
        with warnings.catch_warnings():
            # Beams shorter than one HDF5 chunk trigger an "oversized chunk" notice.
            # That matters only for concatenation; the cube pads every slot instead.
            warnings.filterwarnings("ignore", message=".*chunk shape larger than their array shape")
            vds = open_virtual_dataset(url, registry=registry, loadable_variables=[],
                                       parser=HDFParser(group=hdf5_group(beam, subgroup), reader_factory=reader))
    except ValueError as e:
        if "is not an HDF Group" in str(e):
            return None
        raise
    (dim,) = vds.dims
    return vds.reset_coords().rename_dims({dim: ALONG_TRACK}).vz.rename_paths(relative_path)


ATLAS_EPOCH = np.datetime64("2018-01-01T00:00:00", "ns")


class BeamArrays(NamedTuple):
    segment_id: np.ndarray   # int64
    time_ns: np.ndarray      # int64, ns since 1970
    lon: np.ndarray
    lat: np.ndarray


def read_beam_arrays(url, registry, reader, beam_order=BEAMS):
    # The arrays the track index needs, per beam; None for a beam the granule doesn't have.
    store, path = registry.resolve(url)
    out = {}
    with h5py.File(reader(store, path), "r") as f:
        for beam in beam_order:
            group = hdf5_group(beam)
            if group not in f:
                out[beam] = None
                continue
            g = f[group]
            dt = np.asarray(g["delta_time"][:], dtype="float64")
            ns = np.rint(dt * 1e9).astype("int64") + ATLAS_EPOCH.astype("int64")
            out[beam] = BeamArrays(np.asarray(g["segment_id"][:]).astype("int64"), ns,
                                   np.asarray(g["longitude"][:], dtype="float64"),
                                   np.asarray(g["latitude"][:], dtype="float64"))
    return out


def parse_granule(granule, subgroups=("",)):
    # Fetch the file once; parse every beam and subgroup, read the spacecraft orientation
    # and the arrays for the track index, all from the cached copy.
    url = source_url(granule)
    size = obstore.head(source, url[len(SOURCE):])["size"]
    reader = functools.partial(EagerStoreReader, file_size=size)
    with CachingReadableStore(source, max_size=2 * size) as cached:
        registry = ObjectStoreRegistry({SOURCE: cached})
        beams = {sub: {b: open_beam(url, registry, reader, b, sub) for b in BEAMS} for sub in subgroups}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            orbit = open_virtual_dataset(url, registry=registry, loadable_variables=["sc_orient"],
                                         parser=HDFParser(group="orbit_info", reader_factory=reader))
        arrays = read_beam_arrays(url, registry, reader)
    # sc_orient (0 backward, 1 forward, 2 transition) decides which beam of each pair is strong
    return beams, int(orbit["sc_orient"].values.ravel()[0]), arrays


g0 = granules[0]
t0 = time.perf_counter()
parsed0, orient0, arrays0 = parse_granule(g0, subgroups=("", "ground_track"))
print(f"parsed {g0.name} in {time.perf_counter() - t0:.1f} s, sc_orient={orient0}")
parsed0[""]["gt1l"]
""")
md(r"""
Check the property the layout relies on: **every ATL06 dataset is stored in 10,000-element HDF5 chunks**. HDF5 also stores a dataset's last chunk at full size, even when the data ends partway through it. So if every beam starts at index 0 of its slot, every reference lands exactly on a chunk boundary of the cube. The grid stays regular, and no rectilinear chunk grid is needed.
""")
code(r"""
rows = []
for beam, ds in parsed0[""].items():
    meta = ds["h_li"].data.metadata.to_dict()
    rows.append(dict(beam=beam, segments=ds.sizes[ALONG_TRACK],
                     chunk_shape=meta["chunk_grid"]["configuration"]["chunk_shape"],
                     n_chunks=len(ds["h_li"].data.manifest.dict()),
                     codecs=[c["name"] for c in meta["codecs"]]))
print("one reference:", next(iter(parsed0[""]["gt1l"]["h_li"].data.manifest.dict().items())))
pd.DataFrame(rows).set_index("beam")
""")
md(r"""
The two beams of each pair (`gt1l`/`gt1r`, …) have the same length, but the three pairs differ. In one concatenated array the beams couldn't share chunk boundaries. In the cube each beam fills its own row.
""")

md(r"""
## 4. Define the cube

`CubeSpec` fixes the slot labels and the padded along-track length. In production you would preallocate every RGT (1–1387) and region (1–14). Here the RGTs and regions are just the ones we use.

**Cycles are preallocated, 1–40** (about ten years). A new cycle's granules then fill slots that already exist, and no array ever has to grow. Empty slots cost nothing: they are null chunks and fill-valued metadata.

`along_track = 250_000` must be at least the longest beam in any granule. The longest seen while testing was about 167,000 segments. Writing refuses a granule that doesn't fit.

We include the `land_ice_segments` group itself (`""`) and its `ground_track` subgroup, which becomes a child group of the store.
""")
code(r"""
CHUNK = 10_000
DIMS = ("cycle", "rgt", "region", "beam", ALONG_TRACK)
SLOT_DIMS, BEAM_SLOT_DIMS = DIMS[:3], DIMS[:4]


@dataclass(frozen=True)
class CubeSpec:
    cycles: tuple
    rgts: tuple
    regions: tuple
    beams: tuple = BEAMS
    along_track: int = 250_000
    chunk: int = CHUNK
    subgroups: tuple = ("",)        # "" is land_ice_segments itself

    @property
    def shape(self):
        return (len(self.cycles), len(self.rgts), len(self.regions), len(self.beams), self.along_track)

    @property
    def chunk_shape(self):
        return (1, 1, 1, 1, self.chunk)

    def slot_index(self, g):
        return self.cycles.index(g.cycle), self.rgts.index(g.rgt), self.regions.index(g.region)


CYCLES_ALLOCATED = range(1, 41)
spec = CubeSpec(cycles=tuple(CYCLES_ALLOCATED), rgts=(188,), regions=(10, 11, 12), subgroups=("", "ground_track"))
spec
""")

md(r"""
## 5. Write the empty template

The template has two parts:

* **Per-slot arrays**, real data: `granule`, `t_start`, `t_end`, `sc_orient` per `(cycle, rgt, region)`, and `n_segments` per beam. They start out "empty" (`""`, NaT, -1, 0).
* **Virtual arrays**, one per ATL06 variable, at full cube size, each holding a manifest with **no references**. Each variable's dtype, codecs, fill value and attributes come from the granule parsed above.

One deliberate change: `latitude`, `longitude` and `delta_time` have an HDF5 fill value of **0.0**, but the source files declare no `_FillValue` for them. Without one, padding and empty slots would read as points at 0° latitude on 2018-01-01. The template adds `_FillValue = 0.0` to these three virtual arrays, so xarray masks those values to NaN / NaT. A real segment never has exactly 0.0 latitude or time (2018-01-01 is before launch). Exactly 0.0 longitude doesn't occur in practice either: none of 2.1 million segments checked near the equator and prime meridian had it.
""")
code(r"""
ZERO_FILL_VARS = {"latitude", "longitude", "delta_time"}
TIME_ENCODING = {"units": "seconds since 2018-01-01", "dtype": "float64", "_FillValue": np.nan}


def manifest_array(meta, shape, chunk_shape, paths, offsets, lengths):
    # A ManifestArray with the given shape/chunking and the variable's dtype, codecs and fill value.
    meta = dict(meta, shape=shape, dimension_names=DIMS,
                chunk_grid={"name": "regular", "configuration": {"chunk_shape": chunk_shape}})
    manifest = ChunkManifest.from_arrays(paths=paths, offsets=offsets, lengths=lengths, validate_paths=False)
    return ManifestArray(metadata=ArrayV3Metadata.from_dict(meta), chunkmanifest=manifest)


def empty_refs(grid_shape):
    # paths "" = no reference = null chunk
    return (np.full(grid_shape, "", dtype=np.dtypes.StringDType()),
            np.zeros(grid_shape, dtype=np.uint64), np.zeros(grid_shape, dtype=np.uint64))


def slot_variables(spec):
    s3, s4 = spec.shape[:3], spec.shape[:4]
    nat = np.full(s3, np.datetime64("NaT", "ns"))
    return xr.Dataset(
        {
            "granule": (SLOT_DIMS, np.full(s3, "", dtype=object)),
            "t_start": (SLOT_DIMS, nat),
            "t_end": (SLOT_DIMS, nat.copy()),
            "sc_orient": (SLOT_DIMS, np.full(s3, -1, dtype=np.int8)),
            "n_segments": (BEAM_SLOT_DIMS, np.zeros(s4, dtype=np.int32)),
        },
        coords={"cycle": np.array(spec.cycles, dtype=np.int16), "rgt": np.array(spec.rgts, dtype=np.int16),
                "region": np.array(spec.regions, dtype=np.int16), "beam": np.array(spec.beams, dtype=object)},
        attrs={"along_track_chunk": spec.chunk, "product": "ATL06"},
    )


def create_cube(session, spec, reference):
    # reference: {subgroup: one parsed beam}, which supplies dtypes, codecs, fill values and attributes
    slot_variables(spec).to_zarr(session.store, mode="w", consolidated=False, zarr_format=3,
                                 encoding={"t_start": TIME_ENCODING, "t_end": TIME_ENCODING})
    grid = tuple(s // c for s, c in zip(spec.shape, spec.chunk_shape))
    for sub in spec.subgroups:
        ref = reference[sub]
        variables = {}
        for name, var in ref.data_vars.items():
            meta = var.data.metadata.to_dict()
            attrs = dict(var.attrs)
            if name in ZERO_FILL_VARS and "_FillValue" not in attrs:
                attrs["_FillValue"] = FillValueCoder.encode(meta["fill_value"], var.dtype)
            variables[name] = xr.Variable(DIMS, manifest_array(meta, spec.shape, spec.chunk_shape, *empty_refs(grid)),
                                          attrs=attrs)
        # validate_containers=False: VirtualiZarr's check doesn't understand vcc:// paths;
        # Icechunk resolves them by container name.
        xr.Dataset(variables, attrs=ref.attrs if sub else {}).vz.to_icechunk(
            session.store, group=sub or None, mode="w" if sub else "a", validate_containers=False)
    create_index(session, spec)     # the empty track index (next cell)
""")
md(r"""
The template also gets an empty **track index**, a group named `index`. It answers "which chunks can hold points inside this polygon, in this time window?" without reading any data. It has two kinds of content:

* **Chunk labels.** For every 10,000-segment chunk: its first and last `segment_id` and its earliest and latest time (4 numbers, `-1` = no chunk).
* **The track's path.** A point every 250 segments (5 km) along the centre of the track (`segment`, `lon`, `lat`), and a **bounding cap** around each region's path: a centre and a radius in metres. A cap works everywhere on the globe, including at the poles and across ±180°, where a lon/lat rectangle breaks.
* **The track's extent.** The first and last `segment_id` over all the track's chunk labels, every beam and cycle. Path points exist only where the centre beams have data, but other beams can reach further (or have data across a gap in the centre beams); the extent tells a query how far beyond its path points a track goes.

Each comes in two forms, *staged* and *compacted*:

```
index/
  bounds_recent  (cycle, rgt, region, beam, chunk, field)  staged labels: one small chunk per granule slot
  track_recent   (cycle, rgt, region, sample, pfield)      staged path points of each granule
  bounds         (cycle, rgt, region, beam, chunk, field)  compacted labels: one chunk per 8 cycles × 1 RGT
  track_segment, track_lon, track_lat  (rgt, region, sample)   the path, built by compaction
  track_box      (rgt, region, cap)                            the path's bounding cap
  track_extent   (rgt, region, end)                            first and last segment_id over all labels
```

Adding a granule writes only its own staged chunks, so it never rewrites a chunk shared with other granules. Compaction (section 7) later merges the staged chunks into the big ones, which keeps queries to a few reads. Every array starts empty: only its metadata is stored.
""")
code(r"""
GROUP = "index"
CYCLE_BLOCK = 8                     # cycles per compacted `bounds` chunk
FIELDS = ("segment_first", "segment_last", "time_min", "time_max")
FILL = -1
TRACK_SPACING = 250                 # a path point every 250 segments (5 km)
PFIELDS = ("segment", "lon", "lat")
CAPS = ("lon", "lat", "radius_m")


def n_chunks(spec):
    return spec.along_track // spec.chunk


def n_samples(spec):
    return spec.along_track // TRACK_SPACING


def create_index(session, spec):
    root = zarr.open_group(session.store, mode="a", zarr_format=3)
    g = root.require_group(GROUP)
    nc, ns = n_chunks(spec), n_samples(spec)
    ncy, nr, ng, nb = len(spec.cycles), len(spec.rgts), len(spec.regions), len(spec.beams)

    def make(name, shape, chunks, dims, dtype, fill):
        g.create_array(name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill, dimension_names=dims,
                       config={"write_empty_chunks": False}, overwrite=True)

    bdims = ("cycle", "rgt", "region", "beam", "chunk", "field")
    bshape = (ncy, nr, ng, nb, nc, len(FIELDS))
    make("bounds", bshape, (CYCLE_BLOCK, 1, ng, nb, nc, len(FIELDS)), bdims, "int64", FILL)
    make("bounds_recent", bshape, (1, 1, 1, nb, nc, len(FIELDS)), bdims, "int64", FILL)
    make("track_recent", (ncy, nr, ng, ns, len(PFIELDS)), (1, 1, 1, ns, len(PFIELDS)),
         ("cycle", "rgt", "region", "sample", "pfield"), "float64", np.nan)
    for name in ("track_segment", "track_lon", "track_lat"):
        make(name, (nr, ng, ns), (1, ng, ns), ("rgt", "region", "sample"), "float64", np.nan)
    make("track_box", (nr, ng, len(CAPS)), (1, ng, len(CAPS)), ("rgt", "region", "cap"), "float64", np.nan)
    make("track_extent", (nr, ng, 2), (1, ng, 2), ("rgt", "region", "end"), "int64", FILL)

    coords = {"cycle": np.array(spec.cycles, dtype=np.int16), "rgt": np.array(spec.rgts, dtype=np.int16),
              "region": np.array(spec.regions, dtype=np.int16), "beam": np.array(spec.beams, dtype=str),
              "field": np.array(FIELDS, dtype=str), "pfield": np.array(PFIELDS, dtype=str),
              "cap": np.array(CAPS, dtype=str), "end": np.array(["first", "last"], dtype=str)}
    for name, values in coords.items():
        arr = g.create_array(name, shape=values.shape, dtype=values.dtype if values.dtype.kind != "U" else str,
                             dimension_names=(name,), overwrite=True)
        arr[:] = values


def index_array(session, name, write_empty_chunks=False):
    return zarr.open_array(session.store, path=f"{GROUP}/{name}", mode="r+", zarr_format=3,
                           config={"write_empty_chunks": write_empty_chunks})


def open_index(session):
    return xr.open_zarr(session.store, group=GROUP, consolidated=False, chunks=None)
""")
md(r"""
The repository needs a **virtual chunk container** named `atl06`. Its `url_prefix` says where `vcc://atl06/…` paths point. The saved config names the HTTPS prefix **without** credentials, and section 8 shows the other ways to point it at read time.
""")
code(r"""
def atl06_container(access="https", headers=None, mirror=None):
    # The `atl06` container for one way of reading, and the credential that authorizes it.
    if access == "https":
        store = icechunk.http_store(headers=headers)
        return icechunk.VirtualChunkContainer(ATL06_HTTPS, store, name=CONTAINER), icechunk.Credentials.HttpAccess()
    if access == "s3":       # NSIDC's bucket; only reachable from AWS us-west-2
        store = icechunk.s3_store(region="us-west-2")
        return (icechunk.VirtualChunkContainer(ATL06_S3, store, name=CONTAINER),
                earthdata_s3_credentials("nsidc-cumulus-prod-protected"))
    if access == "local":    # a copy laid out as <mirror>/<version>/<yyyy>/<mm>/<dd>/<file>.h5
        root = Path(mirror).resolve()
        store = icechunk.local_filesystem_store(str(root))
        return (icechunk.VirtualChunkContainer(root.as_uri() + "/", store, name=CONTAINER),
                icechunk.Credentials.LocalFileSystemAccess())
    raise ValueError(access)


def repo_args(access="https", headers=None, mirror=None):
    container, credential = atl06_container(access, headers, mirror)
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(container)
    return dict(config=config,
                authorize_virtual_chunk_access=icechunk.containers_credentials({container.url_prefix: credential}))


if REPO_PATH.exists():
    shutil.rmtree(REPO_PATH)          # start fresh each time the notebook runs
REPO_PATH.parent.mkdir(parents=True, exist_ok=True)
repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(REPO_PATH)), **repo_args("https"))

t0 = time.perf_counter()
session = repo.writable_session("main")
reference = {sub: next(ds for ds in parsed0[sub].values() if ds is not None) for sub in spec.subgroups}
create_cube(session, spec, reference)
session.commit("Empty template")
print(f"template written in {time.perf_counter() - t0:.1f} s")
""")
code(r"""
# Nothing in the template points anywhere yet: every slot is a null chunk.
template = xr.open_datatree(repo.readonly_session("main").store, engine="zarr", consolidated=False, chunks=None)
du = lambda p: sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
print(f"store size on disk: {du(REPO_PATH) / 1e3:.0f} kB for a cube that would be "
      f"{template.to_dataset()['h_li'].nbytes / 1e9:.1f} GB of h_li alone if materialized")
template
""")

md(r"""
## 6. Region-write the granules

`write_granule` places one parsed granule in its slot:

1. **Clear the slot.** Writing an empty manifest entry does *not* remove a reference already there. So when a slot is rewritten (a reprocessed revision), a shorter replacement would keep the tail of the old granule. Deleting the slot's chunk keys first prevents that.
2. **Check** each variable's dtype, codecs and chunk shape against the cube.
3. **Region-write the references** for all six beams. Beam *b*'s HDF5 chunk *k* becomes cube chunk `(cycle, rgt, region, b, k)`.
4. **Region-write the slot metadata.**
""")
code(r"""
def cube_arrays(session, sub):
    # Metadata of the cube's virtual arrays in one group.
    group = zarr.open_group(session.store, path=sub or "", mode="r", zarr_format=3)
    return {name: arr.metadata.to_dict() for name, arr in group.arrays() if arr.metadata.dimension_names == DIMS}


def clear_slot(session, sub, names, ci, ri, gi, n_beams):
    base = f"{sub}/" if sub else ""
    for name in names:
        for b in range(n_beams):
            sync(session.store.delete_dir(f"{base}{name}/c/{ci}/{ri}/{gi}/{b}"))


def write_granule(session, spec, granule, beams, sc_orient=-1):
    ci, ri, gi = spec.slot_index(granule)
    nb = len(spec.beams)
    region = {"cycle": slice(ci, ci + 1), "rgt": slice(ri, ri + 1), "region": slice(gi, gi + 1),
              "beam": slice(0, nb), ALONG_TRACK: slice(0, spec.along_track)}
    grid = (1, 1, 1, nb, spec.along_track // spec.chunk)

    n_segments = {}
    for sub in spec.subgroups:
        targets = cube_arrays(session, sub)
        clear_slot(session, sub, targets, ci, ri, gi, nb)
        per_beam = beams[sub]
        for beam in spec.beams:
            n = 0 if per_beam.get(beam) is None else per_beam[beam].sizes[ALONG_TRACK]
            if n > spec.along_track:
                raise ValueError(f"{granule.name} {beam}: {n} segments > along_track={spec.along_track}")
            n_segments.setdefault(beam, n)

        variables = {}
        for name, target in targets.items():
            paths, offsets, lengths = empty_refs(grid)
            for b, beam in enumerate(spec.beams):
                ds = per_beam.get(beam)
                if ds is None or name not in ds:
                    continue
                src = ds[name].data.metadata.to_dict()
                if (src["data_type"], src["codecs"]) != (target["data_type"], target["codecs"]):
                    raise ValueError(f"{granule.name} {beam}/{name}: dtype or codecs differ from the cube")
                if src["chunk_grid"]["configuration"]["chunk_shape"] != (spec.chunk,):
                    raise ValueError(f"{granule.name} {beam}/{name}: chunk shape is not ({spec.chunk},)")
                for key, entry in ds[name].data.manifest.dict().items():
                    k = int(key)
                    paths[0, 0, 0, b, k], offsets[0, 0, 0, b, k], lengths[0, 0, 0, b, k] = (
                        entry["path"], entry["offset"], entry["length"])
            variables[name] = xr.Variable(
                DIMS, manifest_array(target, (1, 1, 1, nb, spec.along_track), spec.chunk_shape, paths, offsets, lengths))
        xr.Dataset(variables).vz.to_icechunk(session.store, group=sub or None, region=region,
                                             validate_containers=False)

    xr.Dataset({
        "granule": (SLOT_DIMS, np.array([[[granule.name]]], dtype=object)),
        "t_start": (SLOT_DIMS, np.array([[[granule.begin]]], dtype="datetime64[ns]")),
        "t_end": (SLOT_DIMS, np.array([[[granule.end]]], dtype="datetime64[ns]")),
        "sc_orient": (SLOT_DIMS, np.array([[[sc_orient]]], dtype=np.int8)),
        "n_segments": (BEAM_SLOT_DIMS, np.array([[[[n_segments[b] for b in spec.beams]]]], dtype=np.int32)),
    }).to_zarr(session.store, region={k: v for k, v in region.items() if k != ALONG_TRACK},
               consolidated=False, zarr_format=3)
    return n_segments
""")
md(r"""
### Index labels, staged with each granule

Each granule also writes its part of the track index, from the arrays read while parsing.

**Chunk labels.** For each beam and each 10,000-segment chunk, `chunk_labels` records the first and last `segment_id` and the earliest and latest time. Min/max rather than first/last, because `delta_time` can step back by a few milliseconds.

```
beam gt1l   | chunk 0          | chunk 1             | chunk 2 ...
segments    | 0 … 9,999        | 10,000 … 19,999     |
label       | (first id, last id, earliest, latest)  per chunk
```

**Path points.** `centre_samples` takes the two centre beams, `gt2l` and `gt2r`, at every `segment_id` that is a multiple of 250, and keeps the point halfway between them. That is close to the reference ground track itself.

Averaging positions as lon/lat breaks across ±180° and near the poles. So positions are turned into 3-D unit vectors, averaged (or, across cycles, the median taken per component), and turned back. The same helpers compute the bounding caps: the centre is the mean vector, the radius the largest distance from it, measured on the WGS84 ellipsoid with `pyproj.Geod`.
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
code(r"""
CENTRE_BEAMS = ("gt2l", "gt2r")


def chunk_labels(beams, beam_order, n_chunks, chunk=CHUNK):
    # (n_beams, n_chunks, 4) int64: first/last segment_id, min/max time (ns) per chunk; -1 = no chunk
    out = np.full((len(beam_order), n_chunks, len(FIELDS)), FILL, dtype=np.int64)
    for i, beam in enumerate(beam_order):
        b = beams.get(beam)
        if b is None:
            continue
        for k in range(n_chunks):
            seg = b.segment_id[k * chunk:(k + 1) * chunk]
            if seg.size == 0:
                break
            t = b.time_ns[k * chunk:(k + 1) * chunk]
            out[i, k] = (seg[0], seg[-1], t.min(), t.max())
    return out


def markers(b, spacing):
    idx = np.flatnonzero(b.segment_id % spacing == 0)
    return b.segment_id[idx], b.lon[idx], b.lat[idx]


def centre_samples(beams, n_samples, spacing=TRACK_SPACING):
    # (n_samples, 3) [segment, lon, lat] halfway between the centre beams, NaN-padded
    out = np.full((n_samples, 3), np.nan)
    present = [beams[b] for b in CENTRE_BEAMS if beams.get(b) is not None]
    if not present:
        return out
    if len(present) == 1:
        seg, lon, lat = markers(present[0], spacing)
    else:
        sa, loa, laa = markers(present[0], spacing)
        sb, lob, lab = markers(present[1], spacing)
        seg, ia, ib = np.intersect1d(sa, sb, return_indices=True)
        lon, lat = from_unit(to_unit(loa[ia], laa[ia]) + to_unit(lob[ib], lab[ib]))
    if seg.size > n_samples:
        raise ValueError(f"{seg.size} centre samples exceed n_samples={n_samples}")
    order = np.argsort(seg, kind="stable")
    out[: seg.size] = np.column_stack([seg[order], lon[order], lat[order]])
    return out


labels0 = chunk_labels(arrays0, spec.beams, n_chunks(spec))
samples0 = centre_samples(arrays0, n_samples(spec))
print(f"{g0.name}: {(labels0[..., 0] != FILL).sum()} labelled chunks, "
      f"{np.isfinite(samples0[:, 0]).sum()} path points")
pd.DataFrame(labels0[0, :5], columns=FIELDS).assign(
    time_min=lambda d: pd.to_datetime(d.time_min), time_max=lambda d: pd.to_datetime(d.time_max))
""")
md(r"""
`stage_slot` writes one slot's labels and path points to the staging arrays. Its `bounds_recent` chunk is written even when it holds only `-1` (a granule with no segments at all): the chunk's *existence* is what marks the slot as staged. `staged_slots` finds the staged slots by listing chunk keys, without reading anything.
""")
code(r"""
def stage_slot(session, spec, granule, labels, samples):
    ci, ri, gi = spec.slot_index(granule)
    labels, samples = np.asarray(labels, np.int64), np.asarray(samples, np.float64)
    if labels.shape != (len(spec.beams), n_chunks(spec), len(FIELDS)):
        raise ValueError(f"labels shape {labels.shape}")
    if samples.shape != (n_samples(spec), len(PFIELDS)):
        raise ValueError(f"samples shape {samples.shape}")
    # write_empty_chunks=True: an all -1 chunk is still written, so the slot shows up as staged
    index_array(session, "bounds_recent", write_empty_chunks=True)[ci, ri, gi] = labels
    index_array(session, "track_recent")[ci, ri, gi] = samples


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
""")
md(r"""
`add_granules` runs all of that for a batch and commits once, so a granule's references and its index entries always land in the same snapshot. A slot already holding the same or a newer version/revision is skipped, so re-running is a no-op. A slot holding an older one is replaced, and its new labels are staged the same way.

We leave out one granule (cycle 5, region 11) on purpose, so the cube has a visible hole that we fill in section 13.
""")
code(r"""
def add_granules(repo, spec, granules, message=None):
    session = repo.writable_session("main")
    names = xr.open_zarr(session.store, consolidated=False, zarr_format=3)["granule"].load()
    log = []
    for g in deduplicate(granules):
        current = str(names.sel(cycle=g.cycle, rgt=g.rgt, region=g.region).values)
        if current:
            have = parse_name(current)
            if (have["version"], have["revision"]) >= (g.version, g.revision):
                log.append(dict(granule=g.name, action="skipped", seconds=0.0))
                continue
        t0 = time.perf_counter()
        beams, orient, arrays = parse_granule(g, spec.subgroups)
        write_granule(session, spec, g, beams, orient)
        stage_slot(session, spec, g, chunk_labels(arrays, spec.beams, n_chunks(spec), spec.chunk),
                   centre_samples(arrays, n_samples(spec)))
        log.append(dict(granule=g.name, action="replaced" if current else "written",
                        seconds=round(time.perf_counter() - t0, 1)))
    if any(r["action"] != "skipped" for r in log):
        session.commit(message or "Add granules")
    return pd.DataFrame(log)


HOLE = (5, 188, 11)
t0 = time.perf_counter()
log = add_granules(repo, spec, [g for g in INITIAL if g.slot != HOLE], "Initial load, RGT 188 regions 10-12")
print(f"{len(log)} granules in {time.perf_counter() - t0:.0f} s")
print("staged slots:", len(staged_slots(repo.readonly_session("main"))))
log.head()
""")

md(r"""
## 7. Compaction

Staging keeps writes small, but a query over many cycles would have to read one chunk per granule. `compact_index` merges what is staged, in one commit:

1. **Labels.** Staged slots are grouped by (block of 8 cycles, RGT). For each group, the `bounds` chunk is read once, the staged rows are copied in, and it is written once.
2. **Paths.** For each staged (RGT, region), the extent (`track_extent`) grows to cover the staged labels; it never shrinks. Path points the track doesn't have yet are added, each at the median, across the staged cycles, of that point's position (unit-vector median). Points already on the path never move. The bounding cap (`track_box`) is recomputed over the whole path, its radius grown by 20 m for each segment of the longest stretch one path point answers for (the overhang past an end point, or half the largest gap between points; see section 11). The first compaction *builds* the paths; later ones only *extend* them where a new granule reaches further.
3. **Clean up.** The staged chunks are deleted.

```
staged (one chunk per granule)              compacted (one chunk per 8 cycles × RGT)
bounds_recent[c=2, rgt 188, region 10] ─┐
bounds_recent[c=3, rgt 188, region 10] ─┼──►  bounds[cycles 1–8,  rgt 188]
          …                             │
bounds_recent[c=8, rgt 188, region 12] ─┘
bounds_recent[c=9, rgt 188, region 10] ────►  bounds[cycles 9–16, rgt 188]
```

Two safety rules keep queries from missing chunks. A path that would need more points than the array holds is not stored at all, and neither is one for a track whose granules have labels but no centre-beam points. Such a track gets the cap `(NaN, NaN, +inf)`, "unavailable", and queries read all its chunks. That is slower but never wrong, and it sticks: compaction leaves an unavailable track without a path from then on.

With nothing staged, `compact_index` makes no commit. How often to run it is the batching dial: often keeps staging small; rarely means fewer rewrites of the big chunks.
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


def compact_index(repo, message="Compact index"):
    session = repo.writable_session("main")
    slots = staged_slots(session)
    if not slots:
        return None
    recent, track_recent = index_array(session, "bounds_recent"), index_array(session, "track_recent")
    bounds = index_array(session, "bounds")
    ns = track_recent.shape[3]

    # 1. labels: one read and one write of each (cycle block, rgt) chunk
    groups = defaultdict(list)
    for ci, ri, gi in slots:
        groups[(ci // CYCLE_BLOCK, ri)].append((ci, gi))
    for (blk, ri), members in groups.items():
        c0 = blk * CYCLE_BLOCK
        c1 = min(c0 + CYCLE_BLOCK, bounds.shape[0])
        block = bounds[c0:c1, ri]
        for ci, gi in members:
            block[ci - c0, gi] = recent[ci, ri, gi]
        bounds[c0:c1, ri] = block

    # 2. extents, paths and caps of the staged (rgt, region)s
    arrs = [index_array(session, f"track_{f}") for f in PFIELDS]
    box_arr, ext_arr = index_array(session, "track_box"), index_array(session, "track_extent")
    rgt_labels, region_labels = index_array(session, "rgt")[:], index_array(session, "region")[:]
    by_track = defaultdict(list)
    for ci, ri, gi in slots:
        by_track[(ri, gi)].append(ci)
    built, extended, unavailable = 0, 0, []
    for (ri, gi), cis in sorted(by_track.items()):
        staged_labels = [recent[ci, ri, gi] for ci in cis]
        old_ext = ext_arr[ri, gi]
        ext = grow_extent(old_ext, *map(label_extent, staged_labels))
        ext_grew = not np.array_equal(ext, old_ext)
        if ext_grew:
            ext_arr[ri, gi] = ext                       # grown only, unavailable tracks too
        if np.isposinf(box_arr[ri, gi, CAPS.index("radius_m")]):
            continue                                    # unavailable stays unavailable
        existing = np.column_stack([a[ri, gi] for a in arrs])
        old = existing[np.isfinite(existing[:, 0])]
        path, kind = merge_path(existing, [track_recent[ci, ri, gi] for ci in cis])
        if path is None:
            if len(old):                                # same path: its cap still grows with the extent
                if ext_grew:
                    box_arr[ri, gi] = track_cap(old, ext)
                continue
            if not any((lab != FILL).any() for lab in staged_labels):
                continue
        out = np.full((ns, len(PFIELDS)), np.nan)
        box = (np.nan, np.nan, np.inf)
        if path is None or len(path) > ns:             # labels but no points, or too many points
            unavailable.append((int(rgt_labels[ri]), int(region_labels[gi])))
        else:
            out[: len(path)] = path
            box = track_cap(path, ext)
            built += kind == "built"
            extended += kind == "extended"
        for k, a in enumerate(arrs):
            a[ri, gi] = out[:, k]
        box_arr[ri, gi] = box

    # 3. delete the staged chunks. delete_dir matches whole path components: c/1/0/2 never takes c/1/0/20
    for ci, ri, gi in slots:
        for name in ("bounds_recent", "track_recent"):
            sync(session.store.delete_dir(f"{GROUP}/{name}/c/{ci}/{ri}/{gi}"))
    session.commit(message)
    return {"slots": len(slots), "blocks": len(groups), "paths_built": built,
            "paths_extended": extended, "paths_unavailable": unavailable}
""")
md(r"""
`index_status` counts what is staged and what is compacted, and lists the `bounds` chunks that exist. Before the first compaction everything is staged:
""")
code(r"""
def chunk_keys(session, name):
    async def collect():
        return [k async for k in session.store.list_prefix(f"{GROUP}/{name}")]
    prefix = f"{GROUP}/{name}/c/"
    return sorted(k[len(prefix):] for k in sync(collect()) if k.startswith(prefix))


def index_status(repo):
    session = repo.readonly_session("main")
    idx = open_index(session)
    labelled = lambda a: int((a.isel(field=0) != FILL).sum())
    blocks = [f"cycles {int(k.split('/')[0]) * CYCLE_BLOCK + spec.cycles[0]}–"
              f"{int(k.split('/')[0]) * CYCLE_BLOCK + spec.cycles[0] + CYCLE_BLOCK - 1}"
              for k in chunk_keys(session, "bounds")]
    return pd.Series({"staged slots": len(staged_slots(session)),
                      "staged chunk labels": labelled(idx.bounds_recent),
                      "compacted chunk labels": labelled(idx.bounds),
                      "bounds chunks stored": blocks})


index_status(repo)
""")
code(r"""
t0 = time.perf_counter()
print(compact_index(repo, "Compact index: initial load"), f"in {time.perf_counter() - t0:.1f} s")
index_status(repo)
""")
md(r"""
The paths and caps that compaction built, one per region:
""")
code(r"""
idx = open_index(repo.readonly_session("main"))
caps = idx.track_box.sel(rgt=188).to_pandas()
caps["path points"] = np.isfinite(idx.track_segment.sel(rgt=188)).sum("sample").values
caps["last point"] = idx.track_segment.sel(rgt=188).max("sample").values.astype(int)
caps[["extent first", "extent last"]] = idx.track_extent.sel(rgt=188).values
display(caps.round(3))

fig, ax = plt.subplots(figsize=(5, 5))
for region in idx.region.values:
    p = idx.sel(rgt=188, region=region)
    x, y = pyproj.Transformer.from_crs(4326, 3031, always_xy=True).transform(p.track_lon.values, p.track_lat.values)
    ax.plot(np.asarray(x) / 1e3, np.asarray(y) / 1e3, ".", ms=2, label=f"region {region}")
ax.set(aspect="equal", xlabel="x (km, EPSG:3031, display only)", ylabel="y (km)", title="RGT 188 path points")
ax.legend()
""")

md("## 8. Open the cube")
md(r"""
Chunk references are stored relative to the container `atl06`. When the repo is opened, `repo_args` decides where that container points:

| `access=` | container `url_prefix` | credential |
|---|---|---|
| `"https"` | `https://data.nsidc.earthdatacloud.nasa.gov/nsidc-cumulus-prod-protected/ATLAS/ATL06/` | bearer header from `http_client_options(auth)` |
| `"s3"` | `s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/` | `earthdata_s3_credentials(...)`, refreshed before they expire. Only works in AWS us-west-2 |
| `"local"` | a local folder with the same `<version>/<yyyy>/<mm>/<dd>/` layout | none. File times must not be newer than the cube's references: each reference records when it was written, and Icechunk refuses a file that changed after that |

The notebook uses `ACCESS` from the setup cell. That config is only used for this session. The repo's saved config holds no credentials.

`chunks=None` opens without Dask. With all RGTs and regions the cube would have tens of millions of chunks, too many for a Dask graph. Select first, then load.
""")
code(r"""
headers = http_client_options(auth)["default_headers"]
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(str(REPO_PATH)), **repo_args(ACCESS, headers, MIRROR))
print("reading chunks with access =", repr(ACCESS))
dt = xr.open_datatree(repo.readonly_session("main").store, engine="zarr", consolidated=False, chunks=None)
ds = dt.to_dataset()
dt
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
(ds.granule != "").sel(rgt=188).plot(ax=axes[0], cmap="Greens", add_colorbar=False, vmin=0, vmax=1.4)
axes[0].set_title("slot filled (cycle × region)")
ds.n_segments.sel(rgt=188).max("beam").where(ds.granule.sel(rgt=188) != "").plot(
    ax=axes[1], cbar_kwargs={"label": "segments (longest beam)"})
axes[1].set_title("segments per slot")
plt.tight_layout()
""")

md(r"""
## 9. Check what comes back

### 9a. Values match the source files

Read every variable of every beam for two granules straight from the HDF5 file, and compare with what the cube returns through Icechunk. `EagerStoreReader` downloads the file with concurrent range requests and hands h5py a file-like object.
""")
code(r"""
def decoded(h5var):
    # apply the same CF decoding xarray applies to the cube
    attrs = {k: h5var.attrs[k] for k in ("_FillValue", "units") if k in h5var.attrs}
    if "units" in attrs and b"since" not in np.atleast_1d(attrs["units"])[0]:
        attrs.pop("units")
    return xr.decode_cf(xr.Dataset({"v": ("x", h5var[:], attrs)}))["v"].values


checks = []
for g in [INITIAL[0], INITIAL[-1]]:
    slot = dict(cycle=g.cycle, rgt=g.rgt, region=g.region)
    with h5py.File(EagerStoreReader(source, source_url(g)[len(SOURCE):]), "r") as h5:
        for beam in BEAMS:
            n = int(ds.n_segments.sel(**slot, beam=beam))
            for sub in spec.subgroups:
                node = dt[sub].to_dataset() if sub else ds
                for name in [v for v in node.data_vars if node[v].dims == DIMS]:
                    got = node[name].sel(**slot, beam=beam).isel(along_track=slice(0, n)).values
                    want = decoded(h5[hdf5_group(beam, sub)][name])
                    same = np.array_equal(got, want) if got.dtype.kind == "M" else np.array_equal(got, want, equal_nan=True)
                    checks.append(dict(granule=g.name, beam=beam, variable=f"{sub}/{name}".lstrip("/"), match=same))
checks = pd.DataFrame(checks)
print(f"{checks.match.sum()} of {len(checks)} variable × beam arrays match the source exactly")
checks[~checks.match]
""")

md(r"""
### 9b. Empty slots and padding

Three kinds of "nothing" can come back:

| Where | What it reads as |
|---|---|
| A slot with no granule (null chunks) | NaN / NaT, no I/O |
| Past a beam's last chunk | NaN / NaT, no I/O |
| Inside a beam's last chunk, past its last segment | **the HDF5 fill value**, which decodes to NaN / NaT wherever a `_FillValue` is declared |

The last row holds bytes that really are in the HDF5 file. Whole chunks are stored, and the unused end of the last one is set to each dataset's fill value. Normal HDF5 readers stop at the dataset's length and never return them. The cube shows them because every beam is padded to the same length.

56 of the 64 per-beam variables declare a matching `_FillValue` in the source, and the template adds one for `latitude`, `longitude` and `delta_time`. **Five flags still pad with 0, which is a legitimate value**: `atl06_quality_summary` (0 means good quality), `fpb_warning_flag`, `dem/dem_flag`, `fit_statistics/signal_selection_source` and `…_status`. Selecting on location or time drops padding by itself. Otherwise, trim with `n_segments`.
""")
code(r"""
hole = ds.sel(cycle=5, rgt=188, region=11, beam="gt1l").isel(along_track=slice(0, 3))
print("empty slot      h_li:", hole.h_li.values, " lat:", hole.latitude.values, " time:", hole.delta_time.values)

s = ds.sel(cycle=2, rgt=188, region=12, beam="gt1l")
n = int(s.n_segments)
pad = s.isel(along_track=slice(n, n + 3))
print(f"in-chunk pad    h_li: {pad.h_li.values}  lat: {pad.latitude.values}  time: {pad.delta_time.values}")
past = s.isel(along_track=slice(240_000, 240_003))
print("past last chunk h_li:", past.h_li.values, " lat:", past.latitude.values)
print("in-chunk pad    atl06_quality_summary:", pad.atl06_quality_summary.values, " <- looks like 'good quality'")

valid = xr.DataArray(np.arange(s.sizes[ALONG_TRACK]), dims=ALONG_TRACK) < s.n_segments
print(f"along_track < n_segments keeps {int(valid.sum())} of {s.sizes[ALONG_TRACK]}")
""")

md(r"""
## 10. A first time selection

Time works at two levels. `t_start` / `t_end` pick the granule slots that overlap a window, using only the small per-slot arrays. Then `delta_time` trims the points inside those slots. Section 11 adds the spatial selection with the index. Here we just plot where the selected points are.
""")
code(r"""
start, end = np.datetime64("2019-07-01", "ns"), np.datetime64("2020-03-31", "ns")
in_window = (ds.t_end >= start) & (ds.t_start <= end)
slots = in_window.to_dataframe(name="hit").query("hit").reset_index()[["cycle", "rgt", "region"]]
slots.assign(granule=[str(ds.granule.sel(**r).values) for r in slots.to_dict("records")])
""")
code(r"""
VARS = ["latitude", "longitude", "delta_time", "h_li", "atl06_quality_summary"]
parts = []
for r in slots.to_dict("records"):
    for beam in BEAMS:
        n = int(ds.n_segments.sel(**r, beam=beam))
        if n == 0:
            continue
        pts = ds[VARS].sel(**r, beam=beam).isel(along_track=slice(0, n)).load()   # only the real segments
        df = pts.to_dataframe().reset_index(drop=True)
        df = df[(df.delta_time >= start) & (df.delta_time <= end) & (df.atl06_quality_summary == 0)]
        parts.append(df.assign(**r, beam=beam))
points = pd.concat(parts, ignore_index=True)
print(f"{len(points):,} good-quality points from {len(slots)} granules")
points.head()
""")
code(r"""
from pyproj import Transformer

x, y = Transformer.from_crs(4326, 3031, always_xy=True).transform(points.longitude.values, points.latitude.values)
fig, ax = plt.subplots(figsize=(6, 6))
sc = ax.scatter(x[::20] / 1e3, y[::20] / 1e3, c=points.h_li.values[::20], s=0.5, cmap="viridis")
ax.set(aspect="equal", xlabel="x (km, EPSG:3031)", ylabel="y (km)", title="RGT 188, 2019-07-01 to 2020-03-31")
plt.colorbar(sc, ax=ax, label="h_li (m)", shrink=0.8)
""")

md(r"""
## 11. Query with the index

A query is a polygon (a lon/lat ring) and a time window. It runs in three stages, and only the last reads data:

```
polygon, time window
  │
  ├─ 1. track_intervals   which segment_id ranges of which tracks pass near the polygon?
  │                        reads: track_box (all), then only the paths whose cap is close enough
  ├─ 2. select_chunks     which chunks hold those segments, inside the time window?
  │                        reads: the labels of those RGTs only
  └─ 3. read_selection    read only those chunks; keep the points inside the polygon and window
```

**A local map per query.** Distances and inside tests are done in an *azimuthal equidistant* map centred on the polygon's cap: distances from the centre are true, and nearby distances are very close to true, wherever on Earth the polygon is. There is no fixed projection, so the same code works in Antarctica, Greenland or across ±180°. Polygon edges are straight lines in this map, which is a good approximation of the true edges for polygons up to a few hundred km. Larger polygons are out of scope.

**Why nothing is missed.** A beam can be up to about 7 km from the track's centre (more when the satellite points off-track), so stage 1 keeps path points within a 7.5 km buffer of the polygon, plus the stretch of track each point answers for. Path points exist only where the centre beams have data, but every segment of the track's extent is answered for by one point: between points by the nearer one (half the gap: 2.5 km with the usual 5 km spacing), past either end of the path by the end point (the whole overhang to the extent's end). A segment is 20 m of track, and a stretch of track is at least as long as the straight distance between its ends, so a point answering for *n* segments lies within 20 m × *n* of all of them. A run of hit points gives an interval from the point before it to the point after it (or to the extent's ends). The cap test uses the same margins, through caps grown at compaction.

**Staged granules count too.** A query must pass `staged=staged_slots(session)`: it is a required argument. For a track with staged granules, stage 1 merges their path points into the path exactly as compaction will (`merge_path`), and stage 2 uses a staged slot's labels in place of its compacted ones; their labels also grow the track's extent. So a granule is found as soon as it is committed, before any compaction. Without the staged slots, a granule added since the last compaction would be invisible until the next one.

First the local map and the polygon helpers:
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
""")
md(r"""
**Stage 1.** The cap test picks the candidate (RGT, region) paths, and only those are loaded. Tracks with staged granules are tested on their *effective* path and extent (compacted path plus staged points, extent grown by the staged labels, and a cap recomputed from both). Each candidate's path points are projected to the local map; runs of points inside or near the polygon become `segment_id` intervals. A track may cross a polygon more than once, so one track can give several intervals.

Tracks without a usable path are returned as `unpathed`: unavailable ones (cap radius +inf), and staged ones whose merged path would overflow or has no point at all. Stage 2 selects all their chunks.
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
md(r"""
**Stage 2.** Integer comparisons on the labels of the RGTs that stage 1 named. A slot with any staged label uses its `bounds_recent` rows in place of its `bounds` rows. A chunk is selected when its `segment_id` range overlaps an interval of its RGT (or its track is unpathed) and its time range overlaps the window. No data is read.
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
""")
md(r"""
**Stage 3.** Each (chunk, variable) pair is one ranged request. Over HTTPS each takes about 1.5 s, mostly waiting, so they are all sent at once from a thread pool. Then the exact test: points inside the polygon in the same local map, and inside the time window. The `x` / `y` columns are metres in that map.
""")
code(r"""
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
""")
md(r"""
`run_query` runs the three stages on the latest snapshot and reports what each one did. It always passes the staged slots.
""")
code(r"""
def run_query(repo, polygon, start, end, read=True):
    session = repo.readonly_session("main")
    index = open_index(session)
    staged = staged_slots(session)
    t0 = time.perf_counter()
    intervals, unpathed = track_intervals(index, polygon, staged=staged)
    selected = select_chunks(index, intervals, unpathed, start, end)
    from_staging = sum(int(selected.values[ci, ri, gi].sum()) for ci, ri, gi in staged)
    print(f"stage 1: {len(intervals)} segment interval(s), unpathed tracks: {unpathed}")
    print(f"stage 2: {int(selected.sum())} chunks selected ({from_staging} from staged slots) "
          f"in {time.perf_counter() - t0:.2f} s, no data read")
    per_cycle = selected.sum(("rgt", "region", "beam", "chunk")).to_series()
    print("         chunks per cycle:", per_cycle[per_cycle > 0].to_dict())
    if not read:
        return intervals, selected, None
    cube = xr.open_zarr(session.store, consolidated=False, zarr_format=3, chunks=None)
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        # xarray decodes the NaN padding of delta_time to NaT through an int cast and warns; harmless
        warnings.filterwarnings("ignore", "invalid value encountered in cast", RuntimeWarning)
        points = read_selection(cube, selected, polygon, start=start, end=end)
    print(f"stage 3: {len(points):,} points inside, read in {time.perf_counter() - t0:.1f} s")
    return intervals, selected, points


def plot_points(points, polygon, title):
    _, _, ring = polygon_frame(polygon)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(ring[:, 0] / 1e3, ring[:, 1] / 1e3, "k-", lw=1)
    for cycle, part in points.groupby("cycle"):
        ax.plot(part.x / 1e3, part.y / 1e3, ".", ms=1, label=f"cycle {cycle}")
    ax.set(aspect="equal", xlabel="x (km, local map)", ylabel="y (km)", title=title)
    ax.legend(markerscale=8, fontsize=8)
""")
md(r"""
A 50 km square on RGT 188, for October 2019 to March 2020:
""")
code(r"""
POLYGON = square(55.8, -79.0, 50)
intervals, selected_before, points = run_query(repo, POLYGON, "2019-10-01", "2020-03-31")
display(intervals)
plot_points(points, POLYGON, "2019-10-01 to 2020-03-31")
""")

md(r"""
## 12. A new orbit arrives: add cycle 9

Forward processing: the three cycle 9 granules of RGT 188 come in as one orbit and are added in **one commit**. The cube already has cycle 9 slots (cycles are preallocated), so nothing grows. Each granule's references and its staged labels and path points land in the same snapshot.
""")
code(r"""
t0 = time.perf_counter()
print(add_granules(repo, spec, NEW, "Add cycle 9 orbit, RGT 188"))
print(f"added in {time.perf_counter() - t0:.0f} s")
index_status(repo)
""")
md(r"""
Query again, with the window extended to the end of 2020 so it includes cycle 9. The new granules are not compacted yet: their chunks are found through staging (their labels in `bounds_recent`, their path points merged into the path).
""")
code(r"""
intervals, selected_staged, points = run_query(repo, POLYGON, "2019-10-01", "2020-12-31")
print("chunks selected before the add:", int(selected_before.sum()), "  now:", int(selected_staged.sum()))
plot_points(points, POLYGON, "2019-10-01 to 2020-12-31, cycle 9 still staged")
""")
md(r"""
Compact. The three staged slots go into the second `bounds` block (cycles 9–16), and staging is empty again. The query selects exactly the same chunks as through staging.
""")
code(r"""
print(compact_index(repo, "Compact index: cycle 9"))
display(index_status(repo))
_, selected_compacted, _ = run_query(repo, POLYGON, "2019-10-01", "2020-12-31", read=False)
print("same selection as through staging:", bool((selected_compacted == selected_staged).all()))
""")

md(r"""
## 13. Updating: fill the hole, then re-run

The same call handles new, late and reprocessed granules: it writes into the slot found by label and stages its labels. Re-running it with granules already present does nothing and makes no commit, and so does compacting with nothing staged.
""")
code(r"""
print(add_granules(repo, spec, [g for g in granules if g.slot == HOLE], "Fill cycle 5 region 11"))
print("staged slots:", len(staged_slots(repo.readonly_session("main"))))
print(compact_index(repo, "Compact index: cycle 5 region 11"))
print(add_granules(repo, spec, granules).action.value_counts())
print("compact with nothing staged:", compact_index(repo))

ds = xr.open_datatree(repo.readonly_session("main").store, engine="zarr", consolidated=False, chunks=None).to_dataset()
print("filled slots:", int((ds.granule != "").sum()), "of", ds.granule.size)
pd.DataFrame([dict(snapshot=s.id, written=s.written_at.strftime("%H:%M:%S"), message=s.message)
              for s in repo.ancestry(branch="main")])
""")

md(r"""
## 14. What this shows, and what's left

**Works here**
- ATL06 v007 granules map onto a regular `(cycle, rgt, region, beam, along_track)` grid of 10,000-element chunks, so no rectilinear chunks are needed. `write_granule` checks every variable's chunk shape, dtype and codecs against the cube and refuses anything different.
- Null chunks make empty slots and padding free, including the preallocated cycles 1–40.
- Rewrites replace a slot completely, and updates are idempotent.
- The track index is written with the references, in the same commit, from the file already in memory. Staged granules are visible to queries straight away; compaction merges them into 8-cycle blocks and builds or extends the paths and caps.
- Queries work anywhere on the globe: caps for the prefilter, a local map per polygon for the exact tests.

**Watch out for**
- Five flag variables pad with 0, a legitimate value. Select on lat/lon/time first, or trim with `n_segments`.
- Along-track index *i* is **not** the same place on the ground in different cycles: only segments with a valid fit are stored. Use `segment_id` to line cycles up (see `atl06_track_selection.ipynb`).
- References are relative (`vcc://atl06/...`). VirtualiZarr's container check doesn't recognize `vcc://`, so writes pass `validate_containers=False`, and Icechunk resolves the paths.
- Queries must pass `staged=staged_slots(session)` (a required argument), or granules added since the last compaction are missed.
- Every compaction rewrites `bounds` chunks. Older versions stay in Icechunk until snapshots are expired and garbage-collected; schedule that alongside compaction.
- One writer at a time: compaction running beside an add would conflict.

**Not done yet**
- Only `land_ice_segments` and `ground_track` are included. Other subgroups work the same way through `CubeSpec.subgroups`. `residual_histogram` and `segment_quality` have different dimensions and would need their own layout.
- `sc_orient` is taken at the start of each granule. A yaw flip in the middle of a granule isn't handled.
- The 7.5 km buffer covers RGT 188. Early-mission off-pointing elsewhere may need more; storing the largest across-track distance per chunk would allow a per-track buffer.
- Polygons larger than a few hundred km need true great-circle edges.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
