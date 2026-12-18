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
    tree = iv.open_cube(session)
    if "index" not in tree.groups and "/index" not in tree.groups:
        pytest.skip(f"{CUBE} has no index group: re-run notebooks/atl06_virtual_cube.ipynb")
    cube = tree.to_dataset()
    index = iv.open_index(session)
    if "track_extent" not in index:
        pytest.skip(f"{CUBE} predates track_extent: re-run notebooks/atl06_virtual_cube.ipynb")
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


def assert_no_miss(session, index, positions, polygons):
    staged = staged_slots(session)
    for polygon in polygons:
        intervals, unpathed = track_intervals(index, polygon, staged=staged)
        selected = select_chunks(index, intervals, unpathed)
        chosen = {tuple(int(v) for v in idx) for idx in zip(*np.nonzero(selected.values))}
        needed = brute_force_chunks(positions, polygon)
        assert needed, f"no points inside {polygon[0]}: the square should lie on the track"
        missed = needed - chosen
        assert not missed, f"missed {len(missed)} chunk(s) {sorted(missed)[:5]} for square at {polygon.mean(0)}"


def test_query_no_miss(store, positions):
    session, _, index = store
    assert_no_miss(session, index, positions, query_polygons(index))


def data_point_polygons(positions, n_random=60, size_km=0.5, seed=1880):
    """Small squares on real points of every beam: each (slot, beam)'s first and last valid
    point, where the data reach past the centre-beam path, plus random points of all beams."""
    rng = np.random.default_rng(seed)
    polys = []
    for lon, lat in positions.values():
        ok = np.flatnonzero(np.isfinite(lon) & np.isfinite(lat))
        for j in (ok[0], ok[-1]):
            polys.append(square(float(lon[j]), float(lat[j]), size_km))
    keys = list(positions)
    for i in rng.integers(0, len(keys), n_random):
        lon, lat = positions[keys[i]]
        ok = np.flatnonzero(np.isfinite(lon) & np.isfinite(lat))
        j = rng.choice(ok)
        polys.append(square(float(lon[j]), float(lat[j]), size_km))
    return polys


def test_query_no_miss_on_data_points(store, positions):
    """No miss for squares away from the path markers: beam ends, overhangs and interior gaps."""
    session, _, index = store
    assert_no_miss(session, index, positions, data_point_polygons(positions))
