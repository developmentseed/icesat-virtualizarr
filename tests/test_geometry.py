import numpy as np
import pytest

from icesat_vz.geometry import (
    LocalMap, bounding_cap, caps_overlap, geodesic_m, from_unit, square, to_unit, unit_median,
)


def test_unit_roundtrip():
    for lon in [-179.9, 0, 179.9]:
        for lat in [-89.9, 0, 89.9]:
            lo, la = from_unit(to_unit(lon, lat))
            assert abs(lo - lon) < 1e-9 and abs(la - lat) < 1e-9


def test_unit_median_across_antimeridian():
    lon, lat = unit_median(np.array([179.9, -179.9, 179.95]), np.zeros(3), axis=0)
    assert abs(lon) > 179.8


def test_unit_median_all_nan():
    lon, lat = unit_median(np.full(3, np.nan), np.full(3, np.nan), axis=0)
    assert np.isnan(lon) and np.isnan(lat)


def test_bounding_cap_contains_points():
    rng = np.random.default_rng(0)
    lat = np.linspace(-60, -86, 200) + rng.normal(0, 0.05, 200)
    lon = np.linspace(170, -170, 200)
    clon, clat, r = bounding_cap(lon, lat)
    d = geodesic_m(np.full(200, clon), np.full(200, clat), lon, lat)
    assert np.all(d <= r + 1)


def test_caps_overlap_antimeridian():
    assert caps_overlap((179.5, -70, 50e3), (-179.5, -70, 50e3), 0)
    assert not caps_overlap((0, -70, 1e3), (90, -70, 1e3), 0)


def test_square_near_pole_and_antimeridian():
    for lon, lat in [(180.0, -89.5), (55.8, -79.0)]:
        ring = square(lon, lat, 50)
        assert ring.shape == (5, 2)
        d = geodesic_m(ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1])
        assert d == pytest.approx(50e3, rel=0.005)


def test_localmap_roundtrip():
    m = LocalMap(55.8, -79.0)
    x, y = m.forward(56.3, -78.8)
    lo, la = m.inverse(x, y)
    assert abs(lo - 56.3) < 1e-6 and abs(la + 78.8) < 1e-6
