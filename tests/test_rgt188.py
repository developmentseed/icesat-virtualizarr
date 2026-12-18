"""Integration checks against the real RGT 188 cube built by notebooks/atl06_virtual_cube.ipynb.

Skipped unless ``ATL06_MIRROR`` (a local copy of the granules) is set and the cube at
``ATL06_CUBE`` (default ``data/atl06_rgt0188.icechunk``) exists. Chunks are read from the mirror.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from matplotlib.path import Path as PolygonPath

import icesat_vz as iv
from icesat_vz.cube import CHUNK
from icesat_vz.geometry import square, to_unit
from icesat_vz.index_store import staged_slots
from icesat_vz.labels import labels_from_cube
from icesat_vz.query import _polygon_frame, select_chunks, track_intervals

MIRROR = os.environ.get("ATL06_MIRROR")
CUBE = Path(os.environ.get("ATL06_CUBE", Path(__file__).parents[1] / "data" / "atl06_rgt0188.icechunk"))

pytestmark = pytest.mark.skipif(not MIRROR or not CUBE.exists(),
                                reason="needs ATL06_MIRROR and the RGT 188 cube at ATL06_CUBE")

EARTH_R = 6_371_000.0


@pytest.fixture(scope="module")
def store():
    repo = iv.open_repo(str(CUBE), access="local", mirror=MIRROR)
    session = repo.readonly_session("main")
    cube = iv.open_cube(session).to_dataset()
    index = iv.open_index(session)
    return session, cube, index


def filled_slots(cube):
    filled = (cube.granule != "").values
    return [tuple(int(i) for i in idx) for idx in zip(*np.nonzero(filled))]


def test_labels_match_cube(store):
    session, cube, index = store
    assert staged_slots(session) == [], "the cube's index should be fully compacted"
    n_chunks = index.sizes["chunk"]
    slots = filled_slots(cube)
    assert slots
    for ci, ri, gi in slots:
        slot = dict(cycle=cube.cycle.values[ci], rgt=cube.rgt.values[ri], region=cube.region.values[gi])
        expected = labels_from_cube(cube, slot, n_chunks)
        np.testing.assert_array_equal(index.bounds.values[ci, ri, gi], expected, err_msg=str(slot))


@pytest.fixture(scope="module")
def positions(store):
    """Valid lon/lat of every filled (slot, beam), keyed by (ci, ri, gi, bi)."""
    _, cube, _ = store
    out = {}
    for ci, ri, gi in filled_slots(cube):
        for bi in range(cube.sizes["beam"]):
            n = int(cube.n_segments.values[ci, ri, gi, bi])
            if n == 0:
                continue
            sel = dict(cycle=ci, rgt=ri, region=gi, beam=bi, along_track=slice(0, n))
            out[ci, ri, gi, bi] = (cube.longitude.isel(sel).values, cube.latitude.isel(sel).values)
    return out


def brute_force_chunks(positions, polygon):
    """Set of (ci, ri, gi, bi, k) chunks holding a point inside ``polygon`` (local-map test, as stage 3)."""
    cap, local, ring = _polygon_frame(polygon)
    centre = to_unit(cap[0], cap[1])
    min_dot = np.cos((cap[2] + 1_000.0) / EARTH_R)           # cheap prefilter: within the cap + 1 km
    inside = PolygonPath(ring)
    hits = set()
    for key, (lon, lat) in positions.items():
        ok = np.isfinite(lon) & np.isfinite(lat)
        near = np.flatnonzero(ok)[to_unit(lon[ok], lat[ok]) @ centre >= min_dot]
        if not near.size:
            continue
        x, y = local.forward(lon[near], lat[near])
        kept = near[inside.contains_points(np.column_stack([x, y]))]
        hits |= {(*key, int(k)) for k in np.unique(kept // CHUNK)}
    return hits


def query_polygons(index, n_random=10, seed=188):
    polys = [square(55.8, -79.0, 50)]
    seg = index.track_segment.values
    lon, lat = index.track_lon.values[np.isfinite(seg)], index.track_lat.values[np.isfinite(seg)]
    rng = np.random.default_rng(seed)
    for j in rng.choice(lon.size, n_random, replace=False):
        polys.append(square(float(lon[j]), float(lat[j]), 30))
    return polys


def test_query_no_miss(store, positions):
    session, _, index = store
    staged = staged_slots(session)
    for polygon in query_polygons(index):
        intervals, unpathed = track_intervals(index, polygon, staged=staged)
        selected = select_chunks(index, intervals, unpathed)
        chosen = {tuple(int(v) for v in idx) for idx in zip(*np.nonzero(selected.values))}
        needed = brute_force_chunks(positions, polygon)
        assert needed, f"no points inside {polygon[0]}: the square should lie on the track"
        missed = needed - chosen
        assert not missed, f"missed {sorted(missed)} for square at {polygon.mean(0)}"
