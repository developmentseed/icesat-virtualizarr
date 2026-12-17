import icechunk
import numpy as np
import zarr
from zarr.core.sync import sync

from icesat_vz.cube import CubeSpec
from icesat_vz.granules import Granule, parse_name
from icesat_vz.index_store import create_index

SPEC = CubeSpec(cycles=tuple(range(1, 41)), rgts=(188, 189), regions=(10, 11, 12))


def fresh_session():
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    return repo.writable_session("main")


def keys(session, prefix):
    async def collect():
        return [k async for k in session.store.list_prefix(prefix)]
    return sync(collect())


def test_create_index_shapes_and_chunks():
    session = fresh_session()
    create_index(session, SPEC)
    g = zarr.open_group(session.store, path="index", mode="r", zarr_format=3)
    assert g["bounds"].shape == (40, 2, 3, 6, 25, 4)
    assert g["bounds"].chunks == (8, 1, 3, 6, 25, 4)
    assert g["bounds_recent"].chunks == (1, 1, 1, 6, 25, 4)
    assert g["track_recent"].shape == (40, 2, 3, 1000, 3)
    assert g["track_box"].shape == (2, 3, 3)
    assert g["track_segment"].chunks == (1, 3, 1000)
    assert g["bounds"].fill_value == -1
    assert np.isnan(g["track_lon"].fill_value)


def test_create_index_stores_no_chunks():
    session = fresh_session()
    create_index(session, SPEC)
    for name in ("bounds", "bounds_recent", "track_recent", "track_box",
                 "track_segment", "track_lon", "track_lat"):
        found = keys(session, f"index/{name}")
        assert f"index/{name}/zarr.json" in found
        assert [k for k in found if "/c/" in k] == []


def test_index_opens_with_xarray():
    import xarray as xr
    session = fresh_session()
    create_index(session, SPEC)
    ds = xr.open_zarr(session.store, group="index", consolidated=False)
    assert ds["bounds"].dims == ("cycle", "rgt", "region", "beam", "chunk", "field")
    assert list(ds["field"].values)[0] == "segment_first"


def test_for_granules_cycles_override():
    name = "ATL06_20190109190534_01880312_007_01.h5"
    t = np.datetime64("2019-01-09", "ns")
    g = Granule(name=name, url="https://x/" + name, begin=t, end=t, **parse_name(name))
    assert g.cycle == 3
    spec = CubeSpec.for_granules([g], cycles=tuple(range(1, 41)))
    assert spec.cycles == tuple(range(1, 41))


def test_create_cube_creates_index():
    from icesat_vz.cube import create_cube
    session = fresh_session()
    spec = CubeSpec(cycles=(1, 2), rgts=(188,), regions=(10,), subgroups=())
    create_cube(session, spec, {})
    g = zarr.open_group(session.store, path="index", mode="r", zarr_format=3)
    assert g["bounds"].shape == (2, 1, 1, 6, 25, 4)
