import functools

import h5py
import numpy as np
import pytest
import xarray as xr
from obspec_utils.readers import EagerStoreReader
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore

from icesat_vz.labels import (ATLAS_EPOCH, FILL, BeamArrays, centre_samples,
                              chunk_labels, labels_from_cube, read_beam_arrays)
from icesat_vz.parse import BEAMS


def arrays(n, seg0=0, lat=-70.0, lon=10.0, time=None):
    seg = seg0 + np.arange(n, dtype=np.int64)
    t = np.arange(n, dtype=np.int64) if time is None else np.asarray(time, np.int64)
    return BeamArrays(seg, t, np.full(n, lon), np.full(n, lat))


def test_chunk_labels_boundaries():
    out = chunk_labels({"gt1l": arrays(25_000, 1_000_000)}, BEAMS, 25)
    assert out.shape == (6, 25, 4)
    assert out[0, 0, :2].tolist() == [1_000_000, 1_009_999]
    assert out[0, 1, :2].tolist() == [1_010_000, 1_019_999]
    assert out[0, 2, :2].tolist() == [1_020_000, 1_024_999]
    assert (out[0, 3:] == FILL).all()


def test_chunk_labels_time_min_max_not_first_last():
    b = arrays(3, time=[10, 5, 20])
    out = chunk_labels({"gt1l": b}, BEAMS, 1)
    assert out[0, 0, 2] == 5 and out[0, 0, 3] == 20


def test_chunk_labels_missing_beam():
    beams = {"gt1l": arrays(10), "gt3r": None}
    out = chunk_labels(beams, BEAMS, 2)
    assert (out[BEAMS.index("gt3r")] == FILL).all()


def test_centre_samples_midpoint_and_padding():
    beams = {"gt2l": arrays(3000, lat=-70.0), "gt2r": arrays(3000, lat=-70.2)}
    out = centre_samples(beams, 1000)
    assert out.shape == (1000, 3)
    assert np.isfinite(out[:, 0]).sum() == 12
    assert np.allclose(out[:12, 2], -70.1, atol=1e-3)
    assert np.isnan(out[12:]).all()


def test_centre_samples_too_many_raises():
    beams = {"gt2l": arrays(600), "gt2r": arrays(600)}
    with pytest.raises(ValueError):
        centre_samples(beams, 2)


def test_read_beam_arrays_local_file(tmp_path):
    f = tmp_path / "g.h5"
    with h5py.File(f, "w") as h:
        g = h.create_group("gt1l/land_ice_segments")
        g["segment_id"] = np.arange(5, dtype=np.int32)
        g["delta_time"] = np.arange(5, dtype=float)
        g["latitude"] = np.full(5, -70.0)
        g["longitude"] = np.full(5, 10.0)
    registry = ObjectStoreRegistry({tmp_path.as_uri() + "/": LocalStore(tmp_path)})
    reader = functools.partial(EagerStoreReader, file_size=f.stat().st_size)
    out = read_beam_arrays(f.as_uri(), registry, reader)
    assert out["gt1l"].time_ns[0] == ATLAS_EPOCH.astype("int64")
    assert out["gt1l"].time_ns[1] - out["gt1l"].time_ns[0] == 1_000_000_000
    assert all(out[b] is None for b in BEAMS if b != "gt1l")


def test_labels_from_cube_matches_chunk_labels():
    beams = {"gt1l": arrays(25, 100, time=np.arange(25) * 10**9), "gt2l": arrays(12, 500)}
    out = chunk_labels(beams, BEAMS, 3, chunk=10)
    n = 25
    seg = np.full((1, 1, 1, 6, n), np.nan)
    tm = np.full((1, 1, 1, 6, n), np.datetime64("NaT", "ns"))
    for k, b in enumerate(BEAMS):
        if beams.get(b) is not None:
            m = len(beams[b].segment_id)
            seg[0, 0, 0, k, :m] = beams[b].segment_id
            tm[0, 0, 0, k, :m] = beams[b].time_ns.astype("datetime64[ns]")
    dims = ("cycle", "rgt", "region", "beam", "along_track")
    cube = xr.Dataset(
        {"segment_id": (dims, seg), "delta_time": (dims, tm)},
        coords={"cycle": [3], "rgt": [188], "region": [11], "beam": list(BEAMS)},
    )
    got = labels_from_cube(cube, {"cycle": 3, "rgt": 188, "region": 11}, 3, chunk=10)
    assert np.array_equal(got, out)
