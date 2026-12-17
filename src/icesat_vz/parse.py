"""Parse one ATL06 granule into per-beam virtual datasets with VirtualiZarr."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from contextlib import contextmanager

import obstore
import xarray as xr
from obspec_utils.readers import EagerStoreReader
from obspec_utils.registry import ObjectStoreRegistry
from obspec_utils.wrappers import CachingReadableStore
from obstore.store import HTTPStore
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import HDFParser

from .auth import NSIDC_HTTPS_PREFIX, relative_path
from .granules import Granule

BEAMS = ("gt1l", "gt1r", "gt2l", "gt2r", "gt3l", "gt3r")
ALONG_TRACK = "along_track"


def hdf5_group(beam: str, subgroup: str = "") -> str:
    """HDF5 path of a beam's land_ice_segments group, or of one of its subgroups."""
    path = f"{beam}/land_ice_segments"
    return f"{path}/{subgroup}" if subgroup else path


def open_beam(
    url: str, registry: ObjectStoreRegistry, beam: str, subgroup: str = "", reader: Callable | None = None
) -> xr.Dataset | None:
    """Virtual dataset for one beam, every variable along a single ``along_track`` dim.

    Chunk paths are made relative (``vcc://atl06/…``) so the store can be read over
    HTTPS, S3 or from a local mirror. Returns None when the granule has no such beam
    (no land-ice segments for it). Nothing is loaded: coordinates stay virtual too.
    """
    try:
        with warnings.catch_warnings():
            # Beams shorter than one HDF5 chunk trigger an "oversized chunk" notice.
            # That only matters for concatenation; the cube pads every slot instead.
            warnings.filterwarnings("ignore", message=".*chunk shape larger than their array shape")
            vds = open_virtual_dataset(
                url,
                registry=registry,
                parser=HDFParser(group=hdf5_group(beam, subgroup), **_reader_kw(reader)),
                loadable_variables=[],
            )
    except ValueError as e:
        if "is not an HDF Group" in str(e):
            return None
        raise
    if len(vds.dims) != 1:
        raise ValueError(f"{beam}/{subgroup}: expected one dimension, got {dict(vds.sizes)}")
    (dim,) = vds.dims
    # Every variable becomes a plain data variable along one anonymous track axis.
    return vds.reset_coords().rename_dims({dim: ALONG_TRACK}).vz.rename_paths(relative_path)


def _reader_kw(reader):
    return {"reader_factory": reader} if reader is not None else {}


@contextmanager
def fetch_granule(granule: Granule, store: HTTPStore):
    """Fetch one granule whole, once, and yield ``(registry, reader)`` for parsing it.

    Parsing reads many small pieces of HDF5 metadata. Over HTTPS each would be a
    separate (redirected) request, which takes minutes per granule. obspec-utils'
    ``CachingReadableStore`` downloads the whole object on first read and serves
    every later range from memory. ``EagerStoreReader`` (the file handler given to
    ``HDFParser``) is passed the file size so it skips a HEAD request on each of
    the ~13 opens; the cache doesn't cache HEAD. References still point at the
    NSIDC URL. The cache is dropped when the block exits.
    """
    if not granule.url.startswith(NSIDC_HTTPS_PREFIX):
        raise ValueError(f"unexpected URL: {granule.url}")
    size = obstore.head(store, granule.url[len(NSIDC_HTTPS_PREFIX):])["size"]
    with CachingReadableStore(store, max_size=2 * size) as cached:
        yield (ObjectStoreRegistry({NSIDC_HTTPS_PREFIX: cached}),
               functools.partial(EagerStoreReader, file_size=size))


def open_granule(
    granule: Granule,
    registry: ObjectStoreRegistry,
    subgroups: tuple[str, ...] = ("",),
    beams: tuple[str, ...] = BEAMS,
    reader: Callable | None = None,
) -> dict[str, dict[str, xr.Dataset | None]]:
    """``{subgroup: {beam: virtual dataset or None}}`` for one granule."""
    return {
        sub: {beam: open_beam(granule.url, registry, beam, sub, reader) for beam in beams}
        for sub in subgroups
    }


def read_sc_orient(granule: Granule, registry: ObjectStoreRegistry, reader: Callable | None = None) -> int:
    """Spacecraft orientation (0 backward, 1 forward, 2 transition) at the start of the granule.

    It decides which beam of each pair is the strong one.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # oversized-chunk notice for unrelated vars
        ds = open_virtual_dataset(
            granule.url,
            registry=registry,
            parser=HDFParser(group="orbit_info", **_reader_kw(reader)),
            loadable_variables=["sc_orient"],
        )
    return int(ds["sc_orient"].values.ravel()[0])
