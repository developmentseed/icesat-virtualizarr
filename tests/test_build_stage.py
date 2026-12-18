import icechunk
import numpy as np

import icesat_vz.build as build
from icesat_vz.cube import CubeSpec, _slot_variables
from icesat_vz.granules import Granule, parse_name
from icesat_vz.index_store import create_index, staged_slots
from icesat_vz.labels import BeamArrays

SPEC = CubeSpec(cycles=(2, 3), rgts=(188,), regions=(12,), along_track=2500, chunk=500)


def granule(name="ATL06_20190109190534_01880312_007_01.h5"):
    t = np.datetime64("2019-01-09", "ns")
    return Granule(name=name, url="https://x/" + name, begin=t, end=t, **parse_name(name))


def test_add_granules_stages_in_same_commit(monkeypatch):
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    _slot_variables(SPEC).to_zarr(session.store, mode="w", consolidated=False, zarr_format=3)
    create_index(session, SPEC)
    session.commit("template")
    before = len(list(repo.ancestry(branch="main")))

    seg = np.arange(0, 1000, dtype=np.int64)
    arrays = {b: None for b in SPEC.beams}
    arrays["gt2l"] = BeamArrays(seg, seg * 10, seg * 0.001, seg * 0.001)
    written = []
    monkeypatch.setattr(build, "http_store", lambda token: None)
    monkeypatch.setattr(build, "_parse", lambda g, store, sub: ({}, 0, arrays))
    monkeypatch.setattr(build, "write_granule", lambda *a: written.append(a[2].name))

    g = granule()
    results = build.add_granules(repo, SPEC, [g], "tok")

    assert [r.action for r in results] == ["written"]
    assert written == [g.name]
    assert len(list(repo.ancestry(branch="main"))) == before + 1
    ro = repo.readonly_session(branch="main")
    assert staged_slots(ro) == [SPEC.slot_index(g)]


def test_replaced_granule_is_restaged_and_queried(monkeypatch):
    """A newer revision replaces its slot in place: its labels are staged again, a query sees the
    replacement before compaction, and compaction keeps it."""
    import pyproj
    import zarr

    from icesat_vz.geometry import square
    from icesat_vz.index_store import compact_index, open_index
    from icesat_vz.query import select_chunks, track_intervals

    geod = pyproj.Geod(ellps="WGS84")
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    session = repo.writable_session("main")
    _slot_variables(SPEC).to_zarr(session.store, mode="w", consolidated=False, zarr_format=3)
    create_index(session, SPEC)
    session.commit("template")

    def beams(n):
        seg = np.arange(n, dtype=np.int64)
        lon, lat, _ = geod.fwd(np.full(n, 55.8), np.full(n, -78.5), np.full(n, 180.0), seg * 20.0)
        b = BeamArrays(seg, seg * 10, np.asarray(lon), np.asarray(lat))
        return {beam: (b if beam in ("gt2l", "gt2r") else None) for beam in SPEC.beams}

    def fake_write(session, spec, g, parsed, orient):
        ci, ri, gi = spec.slot_index(g)
        names = zarr.open_array(session.store, path="granule", mode="r+", zarr_format=3)
        names[ci, ri, gi] = g.name

    current = {}
    monkeypatch.setattr(build, "http_store", lambda token: None)
    monkeypatch.setattr(build, "_parse", lambda g, store, sub: ({}, 0, current["arrays"]))
    monkeypatch.setattr(build, "write_granule", fake_write)

    old, new = granule("ATL06_20190109190534_01880312_007_01.h5"), granule("ATL06_20190109190534_01880312_007_02.h5")
    current["arrays"] = beams(1_000)                                   # segments 0–999: chunks 0, 1
    assert [r.action for r in build.add_granules(repo, SPEC, [old], "tok")] == ["written"]
    compact_index(repo)

    lon, lat, _ = geod.fwd(55.8, -78.5, 180.0, 1_800 * 20.0)          # segment 1,800: chunk 3
    polygon = square(float(lon), float(lat), 0.5)

    def chunk3_selected():
        s = repo.readonly_session("main")
        index = open_index(s)
        iv, unpathed = track_intervals(index, polygon, staged=staged_slots(s))
        return bool(select_chunks(index, iv, unpathed).values[SPEC.slot_index(new)][2, 3])

    assert not chunk3_selected()
    current["arrays"] = beams(2_000)                                   # the new revision is longer
    assert [r.action for r in build.add_granules(repo, SPEC, [new], "tok")] == ["replaced"]
    assert staged_slots(repo.readonly_session("main")) == [SPEC.slot_index(new)]
    assert chunk3_selected()                                           # through staging
    compact_index(repo)
    assert staged_slots(repo.readonly_session("main")) == []
    assert chunk3_selected()                                           # after compaction
