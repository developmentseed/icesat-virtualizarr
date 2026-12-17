"""Global geometry helpers: unit vectors, bounding caps, and a local azimuthal-equidistant map."""
from __future__ import annotations

import warnings

import numpy as np
import pyproj

_GEOD = pyproj.Geod(ellps="WGS84")


def to_unit(lon, lat) -> np.ndarray:
    """Lon/lat in degrees to unit vectors, shape ``(..., 3)``."""
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def from_unit(v) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors ``(..., 3)`` to (lon, lat) in degrees."""
    v = np.asarray(v, float)
    lon = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    lat = np.degrees(np.arctan2(v[..., 2], np.hypot(v[..., 0], v[..., 1])))
    return lon, lat


def _normalise(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, v / n, np.nan)


def unit_median(lon: np.ndarray, lat: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Component-wise median of unit vectors along ``axis``, renormalised. NaN-aware."""
    v = to_unit(lon, lat)
    ax = axis if axis >= 0 else np.ndim(lon) + axis
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(v, axis=ax)
    return from_unit(_normalise(med))


def geodesic_m(lon1, lat1, lon2, lat2) -> np.ndarray:
    """WGS84 geodesic distance in metres."""
    lon1, lat1, lon2, lat2 = np.broadcast_arrays(*(np.asarray(a, float) for a in (lon1, lat1, lon2, lat2)))
    _, _, d = _GEOD.inv(lon1, lat1, lon2, lat2)
    return np.asarray(d)


def bounding_cap(lon, lat) -> tuple[float, float, float]:
    """``(centre_lon, centre_lat, radius_m)``: mean-vector centre, max geodesic distance. NaNs ignored."""
    lon, lat = np.asarray(lon, float).ravel(), np.asarray(lat, float).ravel()
    ok = np.isfinite(lon) & np.isfinite(lat)
    lon, lat = lon[ok], lat[ok]
    if lon.size == 0:
        return (np.nan, np.nan, np.nan)
    c = _normalise(to_unit(lon, lat).mean(axis=0))
    clon, clat = from_unit(c)
    r = float(geodesic_m(np.full(lon.shape, clon), np.full(lon.shape, clat), lon, lat).max())
    return (float(clon), float(clat), r)


def caps_overlap(cap_a, cap_b, margin_m: float):
    """True where the caps, grown by ``margin_m``, intersect. Broadcasts over arrays of caps."""
    lon_a, lat_a, r_a = cap_a
    lon_b, lat_b, r_b = cap_b
    return geodesic_m(lon_a, lat_a, lon_b, lat_b) <= np.asarray(r_a) + np.asarray(r_b) + margin_m


class LocalMap:
    """Azimuthal-equidistant map (metres) centred on (lon0, lat0) on WGS84."""

    def __init__(self, lon0: float, lat0: float):
        crs = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs")
        self._fwd = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self._inv = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def forward(self, lon, lat):
        return self._fwd.transform(lon, lat)

    def inverse(self, x, y):
        return self._inv.transform(x, y)


def square(lon: float, lat: float, size_km: float) -> np.ndarray:
    """Closed lon/lat ring ``(5, 2)`` of a square of side ``size_km`` centred on (lon, lat)."""
    h = size_km * 500.0
    x = np.array([-h, h, h, -h, -h])
    y = np.array([-h, -h, h, h, -h])
    lo, la = LocalMap(lon, lat).inverse(x, y)
    return np.column_stack([lo, la])


def distance_to_ring(x, y, ring_xy) -> np.ndarray:
    """Distance from points to the polygon boundary (planar, same units as the inputs)."""
    px, py = np.asarray(x, float), np.asarray(y, float)
    ring = np.asarray(ring_xy, float)
    a, b = ring[:-1], ring[1:]
    ab = b - a
    t = ((px[:, None] - a[:, 0]) * ab[:, 0] + (py[:, None] - a[:, 1]) * ab[:, 1]) / (ab ** 2).sum(1)
    t = np.clip(t, 0, 1)
    dx = px[:, None] - (a[:, 0] + t * ab[:, 0])
    dy = py[:, None] - (a[:, 1] + t * ab[:, 1])
    return np.sqrt(dx ** 2 + dy ** 2).min(1)
