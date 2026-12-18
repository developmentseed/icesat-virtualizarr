import numpy as np
import pandas as pd
import pyproj
import pytest
import xarray as xr
from matplotlib.path import Path

from icesat_vz import query
from icesat_vz.cube import CHUNK
from icesat_vz.geometry import LocalMap, bounding_cap, square
from icesat_vz.index_store import CAPS, PFIELDS, track_cap
from icesat_vz.labels import FIELDS, FILL, TRACK_SPACING

GEOD = pyproj.Geod(ellps="WGS84")
SPACING_M = TRACK_SPACING * 20.0
NS_PER_DAY = 86_400 * 10**9


def make_index(rgts=(188,), regions=(10,), cycles=(1, 2), beams=("gt2l",), n_chunks=4, n_samples=200,
               paths=None, extents=None):
    """Synthetic in-memory index with the ``index_store`` names; ``paths`` maps (rgt, region) → (seg, lon, lat),
    ``extents`` maps (rgt, region) → (first, last) segment (default: unknown, ``FILL``)."""
    nc, nr, ng, nb = len(cycles), len(rgts), len(regions), len(beams)
    bshape = (nc, nr, ng, nb, n_chunks, len(FIELDS))
    track = {k: np.full((nr, ng, n_samples), np.nan) for k in PFIELDS}
    box = np.full((nr, ng, len(CAPS)), np.nan)
    extent = np.full((nr, ng, 2), FILL, dtype=np.int64)
    for (r, g), ext in (extents or {}).items():
        extent[rgts.index(r), regions.index(g)] = ext
    for (r, g), (seg, lon, lat) in (paths or {}).items():
        i, j = rgts.index(r), regions.index(g)
        n = len(seg)
        track["segment"][i, j, :n], track["lon"][i, j, :n], track["lat"][i, j, :n] = seg, lon, lat
        box[i, j] = track_cap(np.column_stack([seg, lon, lat]), extent[i, j])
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
            "track_extent": (("rgt", "region", "end"), extent),
            "track_recent": (("cycle", "rgt", "region", "sample", "pfield"),
                             np.full((nc, nr, ng, n_samples, len(PFIELDS)), np.nan)),
        },
        coords={"cycle": np.array(cycles, np.int16), "rgt": np.array(rgts, np.int16),
                "region": np.array(regions, np.int16), "beam": list(beams), "field": list(FIELDS),
                "cap": list(CAPS), "pfield": list(PFIELDS), "end": ["first", "last"]},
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
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50), staged=())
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
    iv, _ = query.track_intervals(idx, square(180.0, -70.0, 20), staged=())
    assert len(iv) == 1
    centre = seg_at(179.0, -70.0, 180.0, -70.0)
    assert iv["first"][0] <= centre <= iv["last"][0]


def test_pole_polygon():
    pole = LocalMap(0.0, -90.0)
    y = np.arange(-40, 41) * SPACING_M
    lon, lat = pole.inverse(np.full(y.shape, 11_000.0), y)    # passes ≈ 11 km from the pole (lat −89.9)
    seg = np.arange(y.size) * TRACK_SPACING
    idx = make_index(n_samples=100, paths={(188, 10): (seg, np.asarray(lon), np.asarray(lat))})
    iv, _ = query.track_intervals(idx, square(0.0, -89.95, 20), staged=())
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
    iv, _ = query.track_intervals(idx, square(55.8, -79.0, 50), staged=())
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


def staged_extension_index(n_samples=200):
    """(188, 10) compacted over markers 0–22 (lat −78.5 … −79.5); cycle 2 staged with markers 16–45."""
    seg, lon, lat = geodesic_track(55.8, -78.5, 180.0, 46)        # to ≈ lat −80.6
    idx = make_index(cycles=(1, 2), n_chunks=2, n_samples=n_samples,
                     paths={(188, 10): (seg[:23], lon[:23], lat[:23])})
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 5_999, 1, 2)
    idx["bounds_recent"][1, 0, 0, 0, 0] = label(0, 7_999, 100, 101)
    idx["bounds_recent"][1, 0, 0, 0, 1] = label(8_000, 11_249, 101, 102)
    idx["track_recent"][1, 0, 0, :30] = np.column_stack([seg[16:], lon[16:], lat[16:]])
    return idx


def test_staged_extension_beyond_path_selected():
    idx = staged_extension_index()
    poly = square(55.8, -80.3, 10)                                   # beyond the compacted path and its cap
    iv, unpathed = query.track_intervals(idx, poly, staged=())
    assert len(iv) == 0 and unpathed == []                           # nothing staged → nothing
    iv, unpathed = query.track_intervals(idx, poly, staged=[(1, 0, 0)])
    assert len(iv) == 1 and unpathed == []
    centre = seg_at(55.8, -78.5, 55.8, -80.3)
    assert iv["first"][0] <= centre <= iv["last"][0]
    hit = query.select_chunks(idx, iv, unpathed)
    assert hit.values[1, 0, 0, 0].tolist() == [False, True] and hit.values.sum() == 1


def test_staged_only_track_selected_via_samples():
    seg, lon, lat = geodesic_track(55.8, -78.5, 180.0, 23)
    idx = make_index(rgts=(188, 189), cycles=(1,), n_chunks=1)       # no paths, no boxes
    idx["bounds_recent"][0, 1, 0, 0, 0] = label(0, 5_499, 1, 2)
    idx["track_recent"][0, 1, 0, :23] = np.column_stack([seg, lon, lat])
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 20), staged=[(0, 1, 0)])
    assert unpathed == [] and list(iv["rgt"]) == [189]
    assert query.select_chunks(idx, iv, unpathed).values[0, 1, 0, 0, 0]


def test_staged_merge_overflow_is_unpathed():
    idx = staged_extension_index(n_samples=30)                        # 23 ∪ 30 staged = 46 markers > 30
    iv, unpathed = query.track_intervals(idx, square(-20.0, 10.0, 5), staged=[(1, 0, 0)])
    assert len(iv) == 0 and unpathed == [(188, 10)]
    assert query.select_chunks(idx, iv, unpathed).values.sum() == 3   # every non-fill chunk


def test_unavailable_track_is_unpathed():
    idx = make_index(cycles=(1,))
    idx["track_box"][0, 0] = [np.nan, np.nan, np.inf]
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 9_999, 1, 2)
    iv, unpathed = query.track_intervals(idx, square(-20.0, 10.0, 5), staged=())  # far: still a candidate
    assert len(iv) == 0 and unpathed == [(188, 10)]
    hit = query.select_chunks(idx, iv, unpathed)
    assert hit.values[0, 0, 0, 0].tolist() == [True, False, False, False]
    late = query.select_chunks(idx, iv, unpathed, start=np.datetime64(3 * NS_PER_DAY, "ns"))
    assert not late.values.any()


def test_pathless_track_without_staging_is_ignored():
    idx = make_index(cycles=(1,))
    idx["bounds"][0, 0, 0, 0, 0] = label(0, 9_999, 1, 2)
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50), staged=())
    assert len(iv) == 0 and unpathed == []


def test_labels_read_only_for_selected_rgts(monkeypatch):
    near = geodesic_track(55.8, -78.5, 180.0, 23)
    far = geodesic_track(120.0, -70.0, 180.0, 23)
    idx = make_index(rgts=(188, 189, 190, 191), cycles=(1,),
                     paths={(188, 10): near, (189, 10): far})
    idx["track_box"][2, 0] = [np.nan, np.nan, np.inf]                 # 190 unavailable; 191 empty
    for r in range(4):
        idx["bounds"][0, r, 0, 0, 0] = label(0, 9_999, 1, 2)
    read = []
    real = query._load_labels

    def spy(index, rgt_idx):
        read.append(sorted(int(index.rgt.values[i]) for i in rgt_idx))
        return real(index, rgt_idx)

    monkeypatch.setattr(query, "_load_labels", spy)
    iv, unpathed = query.track_intervals(idx, square(55.8, -79.0, 50), staged=())
    assert read == []                                                 # stage 1 reads no labels
    hit = query.select_chunks(idx, iv, unpathed)
    assert read == [[188, 190]]
    assert hit.values[0, :, 0, 0, 0].tolist() == [True, False, True, False]


def _planar_track(kind: str):
    """Centreline points, unit normals and arc-length segments (20 m) in a planar frame (metres)."""
    step = 20.0
    if kind == "straight":
        y = np.arange(-200_000, 200_000, step)
        p = np.column_stack([np.full(y.size, -60_000.0), y])
        n = np.tile([1.0, 0.0], (y.size, 1))
        return p, n
    leg = np.arange(-100_000, 100_000, step)                          # hairpin: up x=40 km, back down x=60 km
    theta = np.arange(np.pi, 0, -step / 10_000)
    up = np.column_stack([np.full(leg.size, 40_000.0), leg])
    turn = np.column_stack([50_000 + 10_000 * np.cos(theta), 100_000 + 10_000 * np.sin(theta)])
    down = np.column_stack([np.full(leg.size, 60_000.0), leg[::-1]])
    p = np.vstack([up, turn, down])
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return p, np.column_stack([t[:, 1], -t[:, 0]])


def test_no_miss_against_brute_force():
    """Selected chunks ⊇ brute force: random squares, tiny squares on a 7.3 km beam, the path end, a hairpin.

    The 7.3 km beam (within the 7.5 km buffer, beyond the 7.04 km design maximum) sits
    where the nearest marker can be sqrt(7.3² + 2.5²) = 7.7 km away, so it needs the
    half-spacing slack. Squares past the last marker of the straight track hit only
    segments after it, in chunk 22 (19,800–19,999), which the extent (to 19,999) covers.
    """
    rng = np.random.default_rng(0)
    chunk = 900
    offsets = ((-3_300.0, 0.0, 3_300.0), (700.0, 4_000.0, 7_300.0))   # cycle 2 pointed 4 km off the RGT
    world = LocalMap(-100.0, -75.0)
    tracks, pts, n_seg = {}, {}, {}
    paths = {}
    for r, kind in ((188, "straight"), (189, "hairpin")):
        p, nrm = _planar_track(kind)
        tracks[r] = (p, nrm)
        n_seg[r] = len(p)
        m = np.arange(0, len(p), TRACK_SPACING)
        mlon, mlat = world.inverse(p[m, 0], p[m, 1])
        paths[(r, 10)] = (m, np.asarray(mlon), np.asarray(mlat))
        for c, offs in enumerate(offsets):
            for b, off in enumerate(offs):
                q = p + off * nrm
                lo, la = world.inverse(q[:, 0], q[:, 1])
                pts[r, c, b] = (np.asarray(lo), np.asarray(la))
    nch = -(-max(n_seg.values()) // chunk)
    idx = make_index(rgts=(188, 189), cycles=(1, 2), beams=("gt1l", "gt2l", "gt3l"), n_chunks=nch,
                     n_samples=max(len(v[0]) for v in paths.values()), paths=paths,
                     extents={(r, 10): (0, n_seg[r] - 1) for r in (188, 189)})
    bounds = idx["bounds"].values
    for ri, r in enumerate((188, 189)):
        for c in range(2):
            for b in range(3):
                for k in range(-(-n_seg[r] // chunk)):
                    bounds[c, ri, 0, b, k] = label(k * chunk, min((k + 1) * chunk, n_seg[r]) - 1, c, c)

    def square_at(r, s, lateral, size_km):
        p, nrm = tracks[r]
        q = p[s] + lateral * nrm[s]
        lo, la = world.inverse(q[0], q[1])
        return square(float(lo), float(la), size_km)

    polys = []
    for _ in range(30):                                               # random, near the straight track
        polys.append(square_at(188, rng.integers(0, n_seg[188]), rng.uniform(-15_000, 15_000), rng.uniform(1, 30)))
    for _ in range(20):                                               # tiny, on the 7.3 km beam
        polys.append(square_at(188, rng.integers(0, n_seg[188]), 7_300 + rng.uniform(-100, 100), rng.uniform(0.2, 0.6)))
    for _ in range(10):                                               # past the last marker (19,750)
        polys.append(square_at(188, rng.integers(19_850, 19_990), rng.choice(np.ravel(offsets)) + rng.uniform(-200, 200),
                                rng.uniform(0.6, 1.5)))
    for _ in range(10):                                               # spanning both hairpin legs
        polys.append(square_at(189, rng.integers(500, 9_500), 10_000 + rng.uniform(-2_000, 2_000), rng.uniform(26, 30)))

    n_nonempty, n_twice, n_far_beam, n_end = 0, 0, 0, 0
    for poly in polys:
        iv, unpathed = query.track_intervals(idx, poly, staged=())
        n_twice += (iv["rgt"] == 189).sum() >= 2
        hit = query.select_chunks(idx, iv, unpathed).values[:, :, 0]
        ring = poly[:-1]
        cap = bounding_cap(ring[:, 0], ring[:, 1])
        local = LocalMap(cap[0], cap[1])
        path = Path(np.column_stack(local.forward(poly[:, 0], poly[:, 1])))
        for (r, c, b), (plo, pla) in pts.items():
            inside = path.contains_points(np.column_stack(local.forward(plo, pla)))
            brute = np.zeros(nch, bool)
            brute[np.unique(np.flatnonzero(inside) // chunk)] = True
            n_nonempty += brute.any()
            n_far_beam += brute.any() and (c, b) == (1, 2)
            n_end += r == 188 and bool(brute[22])
            assert not (brute & ~hit[c, (188, 189).index(r), b]).any(), f"missed chunks: rgt {r} cycle {c} beam {b}"
    assert n_nonempty > 30 and n_twice >= 5 and n_far_beam >= 20 and n_end >= 10


# ------------------------------------------------------------------ beyond the centre-beam path

def beam_point(lon0, lat0, seg0, s, lateral_m, az=180.0):
    """(lon, lat) of segment ``s`` of a geodesic track from (lon0, lat0) at ``seg0``, ``lateral_m`` to its left."""
    lon, lat, back = GEOD.fwd(lon0, lat0, az, (s - seg0) * 20.0)
    lo, la, _ = GEOD.fwd(lon, lat, back + 180.0 - 90.0, lateral_m) if lateral_m else (lon, lat, 0)
    return float(lo), float(la)


def overhang_index(markers, extent, chunk=5_000, seg0=100_000):
    """One track (188, 10) whose centre-beam path has ``markers`` (indices into a regular 250-segment
    grid from ``seg0``) while the outer beams' labels cover ``extent``, chunked every ``chunk`` segments."""
    seg, lon, lat = geodesic_track(55.8, -75.0, 180.0, max(markers) + 1, seg0=seg0)
    m = np.asarray(markers)
    nch = -(-(extent[1] - seg0 + 1) // chunk)
    idx = make_index(cycles=(1,), beams=("gt1l",), n_chunks=nch, paths={(188, 10): (seg[m], lon[m], lat[m])},
                     extents={(188, 10): extent})
    for k in range(nch):
        a = max(seg0 + k * chunk, extent[0])
        b = min(seg0 + (k + 1) * chunk - 1, extent[1])
        idx["bounds"][0, 0, 0, 0, k] = label(a, b, 1, 2)
    return idx


def chunk_of(idx, s):
    first = idx["bounds"].values[0, 0, 0, 0, :, 0]
    last = idx["bounds"].values[0, 0, 0, 0, :, 1]
    return int(np.flatnonzero((first <= s) & (s <= last))[0])


@pytest.mark.parametrize("s", [100_000 + 30 * 250 + 3_000, 100_000 + 30 * 250 + 8_000, 100_000 + 1_000])
def test_outer_beam_beyond_path_end_selected(s):
    """Markers cover segments 101,250–107,500 only; the outer beam's labels run 100,000–115,999.
    Squares on the outer beam (3.3 km off) before the first and well past the last marker are found."""
    idx = overhang_index(list(range(5, 31)), (100_000, 115_999))
    lon, lat = beam_point(55.8, -75.0, 100_000, s, 3_300.0)
    iv, unpathed = query.track_intervals(idx, square(lon, lat, 0.5), staged=())
    assert unpathed == []
    hit = query.select_chunks(idx, iv, unpathed).values[0, 0, 0, 0]
    assert hit[chunk_of(idx, s)], f"segment {s} missed: intervals {iv.values.tolist()}"


@pytest.mark.parametrize("s", [100_000 + 12 * 250, 100_000 + 20 * 250, 100_000 + 26 * 250 + 100])
def test_outer_beam_across_interior_gap_selected(s):
    """No marker between 102,500 and 108,750 (both centre beams empty there, 125 km), but the
    outer beam has data throughout: squares in the middle of the gap are found."""
    idx = overhang_index(list(range(0, 11)) + list(range(35, 45)), (100_000, 111_249))
    lon, lat = beam_point(55.8, -75.0, 100_000, s, -3_300.0)
    iv, unpathed = query.track_intervals(idx, square(lon, lat, 0.5), staged=())
    hit = query.select_chunks(idx, iv, unpathed).values[0, 0, 0, 0]
    assert hit[chunk_of(idx, s)], f"segment {s} missed: intervals {iv.values.tolist()}"


def test_regular_markers_keep_tight_intervals():
    """With markers every 250 segments up to the extent ends, intervals stay one spacing past the hits."""
    idx = overhang_index(list(range(0, 45)), (100_000, 111_000))
    lon, lat = beam_point(55.8, -75.0, 100_000, 105_000, 0.0)
    iv, _ = query.track_intervals(idx, square(lon, lat, 0.5), staged=())
    reach = (250 + 7_500 + 2_500) / 20.0
    assert len(iv) == 1
    assert 105_000 - reach - 2 * TRACK_SPACING <= iv["first"][0] <= 105_000 - reach
    assert 105_000 + reach <= iv["last"][0] <= 105_000 + reach + 2 * TRACK_SPACING


def test_staged_labels_extend_extent():
    """The compacted extent stops at the last marker; a staged slot's labels reach 60 km further.
    The query overlays the staged extent (and grows the recomputed cap) so the overhang is found."""
    idx = overhang_index(list(range(0, 21)), (100_000, 105_000))
    idx = idx.isel(cycle=[0, 0]).assign_coords(cycle=np.array([1, 2], np.int16))
    idx["bounds_recent"][...] = FILL
    idx["bounds"][1] = FILL
    idx["bounds_recent"][1, 0, 0, 0, 0] = label(100_000, 104_999, 3, 4)
    idx["bounds_recent"][1, 0, 0, 0, 1] = label(105_000, 108_000, 3, 4)
    lon, lat = beam_point(55.8, -75.0, 100_000, 108_000, 3_300.0)
    poly = square(lon, lat, 0.5)
    iv, unpathed = query.track_intervals(idx, poly, staged=[(1, 0, 0)])
    assert unpathed == []
    assert query.select_chunks(idx, iv, unpathed).values[1, 0, 0, 0, 1]
    assert query.track_intervals(idx, poly, staged=())[0].empty     # compacted extent alone ends at 105,000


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


# ------------------------------------------------------------------ stored index, staged then compacted

def test_staged_slots_wired_into_track_intervals():
    """The real chain: stage_slot → staged_slots(session) → track_intervals(open_index(session), ...)."""
    import icechunk

    from icesat_vz.cube import CubeSpec
    from icesat_vz.granules import Granule
    from icesat_vz.index_store import compact_index, create_index, open_index, stage_slot, staged_slots

    spec = CubeSpec(cycles=(1, 2), rgts=(188,), regions=(10,))
    repo = icechunk.Repository.create(icechunk.in_memory_storage())
    s = repo.writable_session("main")
    create_index(s, spec)
    s.commit("index")

    seg, lon, lat = geodesic_track(55.8, -78.5, 180.0, 80, seg0=1_000_000)   # markers span both chunks
    samples = np.full((spec.along_track // TRACK_SPACING, 3), np.nan)
    samples[: seg.size] = np.column_stack([seg, lon, lat])
    labels = np.full((len(spec.beams), spec.along_track // CHUNK, len(FIELDS)), FILL, dtype=np.int64)
    for k in range(2):                       # chunk 0 holds the polygon's segments, chunk 1 lies 200 km on
        labels[:, k] = label(1_000_000 + k * 10_000, 1_009_999 + k * 10_000, 400, 401)
    t = np.datetime64("2019-02-05", "ns")
    name = "ATL06_20190205000000_01880210_007_01.h5"
    g = Granule(name=name, url="https://x/" + name, cycle=2, rgt=188, region=10, version=7, revision=1,
                begin=t, end=t)
    s = repo.writable_session("main")
    stage_slot(s, spec, g, labels, samples)
    s.commit("stage cycle 2")

    polygon = square(55.8, -79.0, 50)
    session = repo.readonly_session("main")
    index = open_index(session)
    staged = staged_slots(session)
    assert staged == [(1, 0, 0)]
    with pytest.raises(TypeError):
        query.track_intervals(index, polygon)                   # staged is required: no silent default
    assert query.track_intervals(index, polygon, staged=())[0].empty   # without the slots it is invisible
    iv, unpathed = query.track_intervals(index, polygon, staged=staged)
    assert unpathed == [] and list(iv["rgt"]) == [188]
    hit = query.select_chunks(index, iv, unpathed)
    assert hit.sel(cycle=2).values[..., 0].all() and int(hit.values.sum()) == len(spec.beams)

    compact_index(repo)
    session = repo.readonly_session("main")
    assert staged_slots(session) == []
    iv2, unpathed2 = query.track_intervals(open_index(session), polygon, staged=staged_slots(session))
    pd.testing.assert_frame_equal(iv2, iv)
    assert unpathed2 == []
    assert (query.select_chunks(open_index(session), iv2, unpathed2) == hit).all()
