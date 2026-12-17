import numpy as np
import pandas as pd
import pyproj
import xarray as xr
from matplotlib.path import Path

from icesat_vz import query
from icesat_vz.cube import CHUNK
from icesat_vz.geometry import LocalMap, bounding_cap, square
from icesat_vz.index_store import CAPS, PFIELDS
from icesat_vz.labels import FIELDS, FILL, TRACK_SPACING

GEOD = pyproj.Geod(ellps="WGS84")
SPACING_M = TRACK_SPACING * 20.0
NS_PER_DAY = 86_400 * 10**9


def make_index(rgts=(188,), regions=(10,), cycles=(1, 2), beams=("gt2l",), n_chunks=4, n_samples=200,
               paths=None):
    """Synthetic in-memory index with the ``index_store`` names; ``paths`` maps (rgt, region) → (seg, lon, lat)."""
    nc, nr, ng, nb = len(cycles), len(rgts), len(regions), len(beams)
    bshape = (nc, nr, ng, nb, n_chunks, len(FIELDS))
    track = {k: np.full((nr, ng, n_samples), np.nan) for k in PFIELDS}
    box = np.full((nr, ng, len(CAPS)), np.nan)
    for (r, g), (seg, lon, lat) in (paths or {}).items():
        i, j = rgts.index(r), regions.index(g)
        n = len(seg)
        track["segment"][i, j, :n], track["lon"][i, j, :n], track["lat"][i, j, :n] = seg, lon, lat
        box[i, j] = bounding_cap(lon, lat)
    bdims = ("cycle", "rgt", "region", "beam", "chunk", "field")
    tdims = ("rgt", "region", "sample")
    return xr.Dataset(
        {
            "bounds": (bdims, np.full(bshape, FILL, dtype=np.int64)),
            "bounds_recent": (bdims, np.full(bshape, FILL, dtype=np.int64)),
            "track_segment": (tdims, track["segment"]),
            "track_lon": (tdims, track["lon"]),
            "track_lat": (tdims, track["lat"]),
            "track_box": (("rgt", "region", "cap"), box),
        },
        coords={"cycle": np.array(cycles, np.int16), "rgt": np.array(rgts, np.int16),
                "region": np.array(regions, np.int16), "beam": list(beams), "field": list(FIELDS),
                "cap": list(CAPS)},
    )


def geodesic_track(lon0, lat0, az, n, seg0=0):
    """Markers every TRACK_SPACING segments along a geodesic from (lon0, lat0)."""
    d = np.arange(n) * SPACING_M
    lon, lat, _ = GEOD.fwd(np.full(n, lon0), np.full(n, lat0), np.full(n, az), d)
    return seg0 + np.arange(n) * TRACK_SPACING, np.asarray(lon), np.asarray(lat)


def seg_at(lon0, lat0, lon, lat):
    """Segment number (20 m steps) of a point along a track starting at (lon0, lat0)."""
    return GEOD.inv(lon0, lat0, lon, lat)[2] / 20.0


def label(seg_first, seg_last, t0_days, t1_days):
    return [seg_first, seg_last, t0_days * NS_PER_DAY, t1_days * NS_PER_DAY]


# ------------------------------------------------------------------ stage 1

def test_interval_on_straight_track():
    seg, lon, lat = geodesic_track(55.8, -78.5, 180.0, 23)      # lat −78.5 … ≈ −79.5
    idx = make_index(paths={(188, 10): (seg, lon, lat)})
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50))
    assert unpathed == []
    assert len(iv) == 1 and iv["rgt"][0] == 188
    centre = seg_at(55.8, -78.5, 55.8, -79.0)
    reach = (25_000 + 7_500 + 2_500) / 20.0                    # half side + buffer + half spacing
    assert iv["first"][0] <= centre - reach and iv["last"][0] >= centre + reach
    assert iv["first"][0] >= centre - reach - 2 * TRACK_SPACING
    assert iv["last"][0] <= centre + reach + 2 * TRACK_SPACING


def test_antimeridian_polygon():
    seg, lon, lat = geodesic_track(179.0, -70.0, 90.0, 16)     # eastward across ±180 to ≈ −179
    assert (lon < 0).any() and (lon > 0).any()
    idx = make_index(paths={(188, 10): (seg, lon, lat)})
    iv, _ = query.track_intervals(idx, square(180.0, -70.0, 20))
    assert len(iv) == 1
    centre = seg_at(179.0, -70.0, 180.0, -70.0)
    assert iv["first"][0] <= centre <= iv["last"][0]


def test_pole_polygon():
    pole = LocalMap(0.0, -90.0)
    y = np.arange(-40, 41) * SPACING_M
    lon, lat = pole.inverse(np.full(y.shape, 11_000.0), y)    # passes ≈ 11 km from the pole (lat −89.9)
    seg = np.arange(y.size) * TRACK_SPACING
    idx = make_index(n_samples=100, paths={(188, 10): (seg, np.asarray(lon), np.asarray(lat))})
    iv, _ = query.track_intervals(idx, square(0.0, -89.95, 20))
    assert len(iv) >= 1 and (iv["last"] > iv["first"]).all()


def test_cap_prefilter_skips_far_tracks(monkeypatch):
    near = geodesic_track(55.8, -78.5, 180.0, 23)
    far = geodesic_track(120.0, -70.0, 180.0, 23)              # ≈ 2,000 km away
    idx = make_index(rgts=(188, 189), paths={(188, 10): near, (189, 10): far})
    loaded = []
    real = query._load_paths

    def spy(index, rgt_idx):
        loaded.extend(int(index.rgt.values[i]) for i in rgt_idx)
        return real(index, rgt_idx)

    monkeypatch.setattr(query, "_load_paths", spy)
    iv, _ = query.track_intervals(idx, square(55.8, -79.0, 50))
    assert set(iv["rgt"]) == {188}
    assert loaded == [188]


# ------------------------------------------------------------------ stage 2

def test_overlay_recent_wins():
    idx = make_index(cycles=(1,))
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 9_999, 1, 2)
    idx["bounds_recent"][0, 0, 0, 0, 0] = label(50_000, 59_999, 1, 2)
    low = pd.DataFrame(dict(rgt=[188], first=[0], last=[100]))
    high = pd.DataFrame(dict(rgt=[188], first=[50_000], last=[50_100]))
    assert not query.select_chunks(idx, low).values.any()
    hit = query.select_chunks(idx, high)
    assert hit.dims == ("cycle", "rgt", "region", "beam", "chunk")
    assert hit.values[0, 0, 0, 0].tolist() == [True, False, False, False]


def test_overlay_unstaged_slot_keeps_bounds():
    idx = make_index(cycles=(1,), regions=(10, 11))
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 9_999, 1, 2)            # region 10: compacted only
    idx["bounds_recent"][0, 0, 1, 0, 0] = label(50_000, 59_999, 1, 2)  # region 11: staged
    hit = query.select_chunks(idx, pd.DataFrame(dict(rgt=[188], first=[0], last=[100])))
    assert hit.values[0, 0, 0, 0, 0] and hit.values.sum() == 1


def test_unpathed_staged_slot_selected():
    seg, lon, lat = geodesic_track(55.8, -78.5, 180.0, 23)
    idx = make_index(rgts=(188, 189), regions=(10, 12), cycles=(1, 2), paths={(188, 10): (seg, lon, lat)})
    idx["bounds_recent"][0, 1, 1, 0, 0] = label(0, 9_999, 10, 11)     # cycle 1, (189, 12)
    idx["bounds_recent"][0, 1, 1, 0, 1] = label(10_000, 19_999, 11, 12)
    idx["bounds"][1, 1, 1, 0, 0] = label(0, 9_999, 100, 101)          # cycle 2, compacted earlier
    iv, unpathed = query.track_intervals(idx, square(-20.0, 10.0, 5))  # far from everything
    assert len(iv) == 0
    assert unpathed == [(189, 12)]
    hit = query.select_chunks(idx, iv, unpathed)
    assert hit.values.sum() == 3
    assert hit.sel(cycle=1, rgt=189, region=12).values[0].tolist() == [True, True, False, False]
    assert hit.sel(cycle=2, rgt=189, region=12).values[0, 0]
    win = query.select_chunks(idx, iv, unpathed, start=np.datetime64(11 * NS_PER_DAY + 1, "ns"),
                              end=np.datetime64(50 * NS_PER_DAY, "ns"))
    assert win.values.sum() == 1 and win.sel(cycle=1, rgt=189, region=12).values[0, 1]


def test_unavailable_track_is_unpathed():
    idx = make_index(cycles=(1,))
    idx["track_box"][0, 0] = [np.nan, np.nan, np.inf]
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 9_999, 1, 2)
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50))
    assert len(iv) == 0 and unpathed == [(188, 10)]
    assert query.select_chunks(idx, iv, unpathed).values[0, 0, 0, 0, 0]


def test_pathless_track_without_labels_is_ignored():
    idx = make_index(cycles=(1,))
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50))
    assert len(iv) == 0 and unpathed == []


def test_no_miss_against_brute_force():
    rng = np.random.default_rng(0)
    n_seg, chunk, beams = 20_000, 1_000, (-3_300.0, 0.0, 3_300.0)
    lon0, lat0, az0 = -100.0, -75.0, 30.0
    d = np.arange(n_seg) * 20.0
    clon, clat, back = GEOD.fwd(np.full(n_seg, lon0), np.full(n_seg, lat0), np.full(n_seg, az0), d)
    az = np.asarray(back) + 180.0                               # forward azimuth at each segment
    cycle_shift = (0.0, 2_000.0)                                # cycle 2 pointed 2 km off the RGT
    pts = {}
    for c, shift in enumerate(cycle_shift):
        for b, off in enumerate(beams):
            lo, la, _ = GEOD.fwd(clon, clat, az + 90.0, np.full(n_seg, off + shift))
            pts[c, b] = (np.asarray(lo), np.asarray(la))
    markers = np.arange(0, n_seg, TRACK_SPACING)
    idx = make_index(cycles=(1, 2), beams=("gt1l", "gt2l", "gt3l"), n_chunks=n_seg // chunk,
                     n_samples=len(markers), paths={(188, 10): (markers, clon[markers], clat[markers])})
    bounds = idx["bounds"].values
    for c in range(2):
        for b in range(3):
            for k in range(n_seg // chunk):
                bounds[c, 0, 0, b, k] = label(k * chunk, (k + 1) * chunk - 1, c, c)

    n_nonempty = 0
    for _ in range(30):
        s = rng.integers(0, n_seg)
        lon, lat, _ = GEOD.fwd(clon[s], clat[s], az[s] + 90.0, rng.uniform(-15_000, 15_000))
        poly = square(float(lon), float(lat), rng.uniform(1, 30))
        iv, unpathed = query.track_intervals(idx, poly)
        hit = query.select_chunks(idx, iv, unpathed).values[:, 0, 0]
        ring = poly[:-1]
        cap = bounding_cap(ring[:, 0], ring[:, 1])
        local = LocalMap(cap[0], cap[1])
        path = Path(np.column_stack(local.forward(poly[:, 0], poly[:, 1])))
        for (c, b), (plo, pla) in pts.items():
            inside = path.contains_points(np.column_stack(local.forward(plo, pla)))
            brute = np.zeros(n_seg // chunk, bool)
            brute[np.unique(np.flatnonzero(inside) // chunk)] = True
            n_nonempty += brute.any()
            assert not (brute & ~hit[c, b]).any(), f"missed chunks for square at {lon}, {lat}"
    assert n_nonempty > 10


# ------------------------------------------------------------------ stage 3

def test_read_selection_local_xy():
    n = CHUNK
    seg = np.arange(n, dtype=float)
    d = seg * 20.0
    lon, lat, _ = GEOD.fwd(np.full(n, 55.8), np.full(n, -78.5), np.full(n, 180.0), d)
    t = np.datetime64("2019-01-01", "ns") + (seg * 1e6).astype("timedelta64[ns]")
    dims = ("cycle", "rgt", "region", "beam", "along_track")
    shape = (1, 1, 1, 1, n)
    cube = xr.Dataset(
        {"latitude": (dims, np.asarray(lat).reshape(shape)), "longitude": (dims, np.asarray(lon).reshape(shape)),
         "delta_time": (dims, t.reshape(shape)), "segment_id": (dims, seg.reshape(shape)),
         "h_li": (dims, np.ones(shape)), "atl06_quality_summary": (dims, np.zeros(shape))},
        coords={"cycle": [1], "rgt": [188], "region": [10], "beam": ["gt2l"]},
    )
    selected = xr.DataArray(np.ones((1, 1, 1, 1, 1), bool), dims=dims[:4] + ("chunk",),
                            coords={k: cube[k].values for k in dims[:4]})
    lo_c, la_c, _ = GEOD.fwd(55.8, -78.5, 180.0, 100_000.0)
    out = query.read_selection(cube, selected, square(lo_c, la_c, 10))
    assert 450 <= len(out) <= 550                               # ≈ 10 km / 20 m
    assert np.abs(out.x).max() < 5_100 and np.abs(out.y).max() < 5_100
    assert {"x", "y", "rgt", "chunk", "h_li"} <= set(out.columns)
