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
