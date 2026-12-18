import icechunk
import numpy as np
import zarr
from zarr.core.sync import sync

from icesat_vz.cube import CubeSpec
from icesat_vz.granules import Granule, parse_name
from icesat_vz.geometry import bounding_cap
from icesat_vz.index_store import (SEGMENT_M, compact_index, create_index, open_index, stage_slot,
                                   staged_slots)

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
    assert g["track_extent"].shape == (2, 3, 2) and g["track_extent"].chunks == (1, 3, 2)
    assert g["track_extent"].dtype == np.int64 and g["track_extent"].fill_value == -1
    assert g["track_segment"].chunks == (1, 3, 1000)
    assert g["bounds"].fill_value == -1
    assert np.isnan(g["track_lon"].fill_value)


def test_create_index_stores_no_chunks():
    session = fresh_session()
    create_index(session, SPEC)
    for name in ("bounds", "bounds_recent", "track_recent", "track_box", "track_extent",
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


def _granule(cycle, rgt=188, region=11):
    t = np.datetime64("2019-01-09", "ns")
    name = f"ATL06_20190109190534_{rgt:04d}{cycle:02d}{region:02d}_007_01.h5"
    return Granule(name=name, url="https://x/" + name, cycle=cycle, rgt=rgt, region=region,
                   version=7, revision=1, begin=t, end=t)


def _labels(first_segment, n_chunks_used):
    out = np.full((6, 25, 4), -1, dtype=np.int64)
    for k in range(n_chunks_used):
        s0 = first_segment + k * 10_000
        out[:, k] = (s0, s0 + 9_999, 1_000 + k, 2_000 + k)
    return out


def _samples(shift=0.0, n=5, start=1_000_000):
    out = np.full((1000, 3), np.nan)
    seg = start + 250 * np.arange(n)
    out[:n] = np.column_stack([seg, -45.0 + 0.01 * np.arange(n) + shift, 70.0 + 0.02 * np.arange(n) + shift])
    return out


def _repo_with_index():
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    s = repo.writable_session("main")
    create_index(s, SPEC)
    s.commit("index")
    return repo


def _stage(repo, cycle, labels, samples, rgt=188):
    s = repo.writable_session("main")
    stage_slot(s, SPEC, _granule(cycle, rgt=rgt), labels, samples)
    s.commit(f"stage {cycle}")


def _index(repo):
    return zarr.open_group(repo.readonly_session("main").store, path="index", mode="r", zarr_format=3)


def test_stage_then_compact_moves_rows_to_block():
    repo = _repo_with_index()
    labels = _labels(1_000_000, 3)
    _stage(repo, 9, labels, _samples())
    s = repo.readonly_session("main")
    assert staged_slots(s) == [(8, 0, 1)]
    result = compact_index(repo)
    assert result == {"slots": 1, "blocks": 1, "paths_built": 1, "paths_extended": 0,
                      "paths_unavailable": []}
    g = _index(repo)
    np.testing.assert_array_equal(g["bounds"][8, 0, 1], labels)
    assert staged_slots(repo.readonly_session("main")) == []
    assert np.isfinite(g["track_box"][0, 1, 2])
    assert g["track_box"][0, 1, 2] > 0
    np.testing.assert_allclose(g["track_segment"][0, 1, :5], 1_000_000 + 250 * np.arange(5))
    assert np.isnan(g["track_segment"][0, 1, 5:]).all()
    ks = keys(repo.readonly_session("main"), "index/track_recent")
    assert [k for k in ks if "/c/" in k] == []


def test_compact_twice_is_noop():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 3), _samples())
    assert compact_index(repo) is not None
    before = repo.lookup_branch("main")
    assert compact_index(repo) is None
    assert repo.lookup_branch("main") == before


def test_compact_with_nothing_staged_returns_none():
    repo = _repo_with_index()
    before = repo.lookup_branch("main")
    assert compact_index(repo) is None
    assert repo.lookup_branch("main") == before


def test_replace_shorter_granule():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 3), _samples())
    compact_index(repo)
    _stage(repo, 9, _labels(1_000_000, 1), _samples())
    r = compact_index(repo)
    assert (r["slots"], r["blocks"], r["paths_built"], r["paths_extended"]) == (1, 1, 0, 0)
    b = _index(repo)["bounds"][8, 0, 1]
    np.testing.assert_array_equal(b[:, 0], _labels(1_000_000, 1)[:, 0])
    assert (b[:, 1:3] == -1).all()


def test_compact_keeps_other_slots_in_block():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 2), _samples())
    compact_index(repo)
    _stage(repo, 10, _labels(2_000_000, 1), _samples())
    compact_index(repo)
    g = _index(repo)
    np.testing.assert_array_equal(g["bounds"][8, 0, 1], _labels(1_000_000, 2))
    np.testing.assert_array_equal(g["bounds"][9, 0, 1], _labels(2_000_000, 1))


def test_path_is_median_across_staged_cycles():
    repo = _repo_with_index()
    for cycle, shift in ((2, 0.0), (3, 0.1), (4, 0.2)):
        _stage(repo, cycle, _labels(1_000_000, 1), _samples(shift))
    r = compact_index(repo)
    assert (r["slots"], r["blocks"], r["paths_built"]) == (3, 1, 1)
    g = _index(repo)
    np.testing.assert_allclose(g["track_lat"][0, 1, :5], 70.1 + 0.02 * np.arange(5), atol=1e-6)


def test_existing_path_not_rebuilt():
    repo = _repo_with_index()
    _stage(repo, 2, _labels(1_000_000, 1), _samples())
    compact_index(repo)
    lat = _index(repo)["track_lat"][0, 1]
    _stage(repo, 3, _labels(1_000_000, 1), _samples(0.1))
    r = compact_index(repo)
    assert (r["paths_built"], r["paths_extended"]) == (0, 0)
    np.testing.assert_array_equal(_index(repo)["track_lat"][0, 1], lat)


def test_staged_empty_granule_counts_as_staged():
    repo = _repo_with_index()
    _stage(repo, 9, np.full((6, 25, 4), -1, dtype=np.int64), np.full((1000, 3), np.nan))
    assert staged_slots(repo.readonly_session("main")) == [(8, 0, 1)]
    r = compact_index(repo)
    assert (r["slots"], r["blocks"], r["paths_built"]) == (1, 1, 0)
    assert staged_slots(repo.readonly_session("main")) == []


def test_too_many_markers_marks_path_unavailable():
    repo = _repo_with_index()
    labels = _labels(1_000_000, 1)
    _stage(repo, 2, labels, _samples(n=1000))
    _stage(repo, 3, labels, _samples(n=1000, start=1_000_000 + 250 * 1000))
    r = compact_index(repo)
    assert r["paths_unavailable"] == [(188, 11)]
    assert (r["paths_built"], r["paths_extended"]) == (0, 0)
    g = _index(repo)
    for name in ("track_segment", "track_lon", "track_lat"):
        assert np.isnan(g[name][0, 1]).all()
    assert np.isnan(g["track_box"][0, 1, :2]).all() and np.isposinf(g["track_box"][0, 1, 2])
    np.testing.assert_array_equal(g["bounds"][1, 0, 1], labels)
    np.testing.assert_array_equal(g["bounds"][2, 0, 1], labels)
    assert staged_slots(repo.readonly_session("main")) == []


def test_extension_overflow_clears_existing_path():
    repo = _repo_with_index()
    _stage(repo, 2, _labels(1_000_000, 1), _samples(n=600))
    compact_index(repo)
    assert np.isfinite(_index(repo)["track_box"][0, 1]).all()
    _stage(repo, 3, _labels(1_000_000, 1), _samples(n=600, start=1_000_000 + 250 * 600))
    r = compact_index(repo)
    assert r["paths_unavailable"] == [(188, 11)]
    g = _index(repo)
    assert np.isnan(g["track_segment"][0, 1]).all()
    assert np.isnan(g["track_box"][0, 1, :2]).all() and np.isposinf(g["track_box"][0, 1, 2])


def test_unavailable_track_is_sticky():
    repo = _repo_with_index()
    labels = _labels(1_000_000, 1)
    _stage(repo, 2, labels, _samples(n=1000))
    _stage(repo, 3, labels, _samples(n=1000, start=1_000_000 + 250 * 1000))
    assert compact_index(repo)["paths_unavailable"] == [(188, 11)]
    box = _index(repo)["track_box"][0, 1]
    assert np.isnan(box[:2]).all() and np.isposinf(box[2])
    short = _labels(3_000_000, 1)
    _stage(repo, 4, short, _samples(n=5))
    r = compact_index(repo)
    assert (r["paths_built"], r["paths_extended"], r["paths_unavailable"]) == (0, 0, [])
    g = _index(repo)
    for name in ("track_segment", "track_lon", "track_lat"):
        assert np.isnan(g[name][0, 1]).all()
    box = g["track_box"][0, 1]
    assert np.isnan(box[:2]).all() and np.isposinf(box[2])
    np.testing.assert_array_equal(g["bounds"][3, 0, 1], short)
    assert staged_slots(repo.readonly_session("main")) == []


def test_existing_path_is_extended_with_new_markers():
    repo = _repo_with_index()
    _stage(repo, 2, _labels(0, 1), _samples(n=12, start=0))  # markers 0..2,750
    compact_index(repo)
    g = _index(repo)
    seg0, lon0, lat0 = (g[n][0, 1].copy() for n in ("track_segment", "track_lon", "track_lat"))
    r0 = g["track_box"][0, 1, 2]
    _stage(repo, 3, _labels(0, 1), _samples(shift=0.1, n=21, start=0))  # markers 0..5,000, shifted
    r = compact_index(repo)
    assert (r["paths_built"], r["paths_extended"], r["paths_unavailable"]) == (0, 1, [])
    g = _index(repo)
    seg, lon, lat = (g[n][0, 1] for n in ("track_segment", "track_lon", "track_lat"))
    np.testing.assert_array_equal(seg[:21], 250 * np.arange(21))
    assert np.isnan(seg[21:]).all()
    np.testing.assert_array_equal(lon[:12], lon0[:12])
    np.testing.assert_array_equal(lat[:12], lat0[:12])
    np.testing.assert_allclose(lat[12:21], 70.1 + 0.02 * np.arange(12, 21), atol=1e-9)
    radius = bounding_cap(lon[:21], lat[:21])[2] + SEGMENT_M * (9_999 - 5_000)   # recomputed, overhang shrank
    np.testing.assert_allclose(g["track_box"][0, 1, 2], radius)
    assert radius - SEGMENT_M * 4_999 > r0 - SEGMENT_M * 7_249                  # the path itself reaches further


def test_compaction_spanning_blocks_and_rgts():
    repo = _repo_with_index()
    placed = {}
    for k, (cycle, rgt) in enumerate([(8, 188), (9, 188), (8, 189), (9, 189)]):
        labels = _labels(1_000_000 * (k + 1), k + 1)
        _stage(repo, cycle, labels, _samples(), rgt=rgt)
        placed[(cycle - 1, SPEC.rgts.index(rgt))] = labels
    r = compact_index(repo)
    assert (r["slots"], r["blocks"], r["paths_built"]) == (4, 4, 2)
    g = _index(repo)
    for (ci, ri), labels in placed.items():
        np.testing.assert_array_equal(g["bounds"][ci, ri, 1], labels)
    assert (g["bounds"][:, :, [0, 2]] == -1).all()
    assert staged_slots(repo.readonly_session("main")) == []


def test_open_index_is_lazy():
    repo = _repo_with_index()
    ds = open_index(repo.readonly_session("main"))
    assert ds["bounds"].dims == ("cycle", "rgt", "region", "beam", "chunk", "field")
    assert ds["bounds"].chunks is None


def test_labels_without_samples_mark_track_unavailable():
    repo = _repo_with_index()
    labels = _labels(1_000_000, 2)
    _stage(repo, 9, labels, np.full((1000, 3), np.nan))          # no centre beams: no samples
    r = compact_index(repo)
    assert r["paths_unavailable"] == [(188, 11)] and r["paths_built"] == 0
    g = _index(repo)
    box = g["track_box"][0, 1]
    assert np.isnan(box[:2]).all() and np.isposinf(box[2])
    assert np.isnan(g["track_segment"][0, 1]).all()
    np.testing.assert_array_equal(g["bounds"][8, 0, 1], labels)


def test_query_after_compaction_selects_sampleless_track():
    from icesat_vz.geometry import square
    from icesat_vz.query import select_chunks, track_intervals
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 2), np.full((1000, 3), np.nan))
    compact_index(repo)
    index = open_index(repo.readonly_session("main"))
    iv, unpathed = track_intervals(index, square(10.0, -40.0, 5), staged=())   # anywhere
    assert unpathed == [(188, 11)]
    hit = select_chunks(index, iv, unpathed)
    assert hit.sel(cycle=9, rgt=188, region=11).values[:, :2].all()
    assert int(hit.values.sum()) == 6 * 2


def test_empty_granule_does_not_mark_track_unavailable():
    repo = _repo_with_index()
    _stage(repo, 9, np.full((6, 25, 4), -1, dtype=np.int64), np.full((1000, 3), np.nan))
    r = compact_index(repo)
    assert r["paths_unavailable"] == []
    assert np.isnan(_index(repo)["track_box"][0, 1]).all()


def test_compaction_writes_and_only_grows_track_extent():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 3), _samples())             # segments 1,000,000–1,029,999
    compact_index(repo)
    np.testing.assert_array_equal(_index(repo)["track_extent"][0, 1], [1_000_000, 1_029_999])
    _stage(repo, 10, _labels(990_000, 2), _samples())               # reaches further back
    compact_index(repo)
    np.testing.assert_array_equal(_index(repo)["track_extent"][0, 1], [990_000, 1_029_999])
    _stage(repo, 9, _labels(1_000_000, 1), _samples())              # replaced by a shorter granule
    compact_index(repo)
    np.testing.assert_array_equal(_index(repo)["track_extent"][0, 1], [990_000, 1_029_999])
    assert (_index(repo)["track_extent"][:, [0, 2]] == -1).all()


def test_cap_grows_by_overhang():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 3), _samples())             # markers 1,000,000–1,001,000
    compact_index(repo)
    g = _index(repo)
    path = np.column_stack([g[f"track_{f}"][0, 1, :5] for f in ("segment", "lon", "lat")])
    overhang = 1_029_999 - 1_001_000
    np.testing.assert_allclose(g["track_box"][0, 1, 2], bounding_cap(path[:, 1], path[:, 2])[2] + SEGMENT_M * overhang)


def test_cap_regrown_when_only_extent_grows():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 1), _samples())
    compact_index(repo)
    r0 = _index(repo)["track_box"][0, 1, 2]
    _stage(repo, 10, _labels(1_000_000, 3), _samples())             # same markers, labels 20,000 further
    r = compact_index(repo)
    assert (r["paths_built"], r["paths_extended"]) == (0, 0)
    np.testing.assert_allclose(_index(repo)["track_box"][0, 1, 2], r0 + SEGMENT_M * 20_000)


def test_extent_written_for_unavailable_track():
    repo = _repo_with_index()
    _stage(repo, 9, _labels(1_000_000, 2), np.full((1000, 3), np.nan))
    assert compact_index(repo)["paths_unavailable"] == [(188, 11)]
    np.testing.assert_array_equal(_index(repo)["track_extent"][0, 1], [1_000_000, 1_019_999])
    assert np.isposinf(_index(repo)["track_box"][0, 1, 2])
