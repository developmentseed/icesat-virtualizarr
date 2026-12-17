import numpy as np
import xarray as xr

from icesat_vz import track_index as ti


def _index():
    """One RGT running straight along +x (segment_id = x / 20 m); two cycles, one beam, three chunks."""
    seg = np.arange(0, 3_000_000, ti.TRACK_SPACING)
    t = lambda s: np.array(s, dtype="datetime64[s]").astype("datetime64[ns]")
    seg_range = np.array([[[[[[0, 9_999], [10_000, 19_999], [-1, -1]]]]],
                          [[[[[0, 9_999], [10_000, 19_999], [20_000, 29_999]]]]]])
    time_range = np.array([[[[[t(["2019-01-01T00:00", "2019-01-01T00:01"]), t(["2019-01-01T00:01", "2019-01-01T00:02"]),
                               np.array(["NaT", "NaT"], dtype="datetime64[ns]")]]]],
                           [[[[t(["2019-04-01T00:00", "2019-04-01T00:01"]), t(["2019-04-01T00:01", "2019-04-01T00:02"]),
                               t(["2019-04-01T00:02", "2019-04-01T00:03"])]]]]])
    dims = ("cycle", "rgt", "region", "beam", "chunk", "bound")
    return xr.Dataset(
        {"segment_range": (dims, seg_range), "time_range": (dims, time_range),
         "track_segment": (("rgt", "sample"), seg[None]), "track_x": (("rgt", "sample"), seg[None] * 20.0),
         "track_y": (("rgt", "sample"), np.zeros((1, len(seg))))},
        coords={"cycle": [3, 4], "rgt": [188], "region": [10], "beam": ["gt1l"], "bound": ["first", "last"]},
    )


def _box(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def test_interval_covers_box_on_track():
    iv = ti.track_intervals(_index(), _box(250_000, 260_000, -1_000, 1_000), buffer_m=0)
    assert len(iv) == 1
    assert iv["first"][0] <= 250_000 // 20 and iv["last"][0] >= 260_000 // 20


def test_buffer_reaches_box_beside_track():
    box = _box(250_000, 260_000, 5_000, 6_000)            # 5 km off the track
    assert len(ti.track_intervals(_index(), box, buffer_m=1_000)) == 0
    assert len(ti.track_intervals(_index(), box, buffer_m=3_000)) == 1   # 3 km + half the 5 km spacing


def test_two_crossings_give_two_intervals():
    # a U shape: the track (y = 0) enters, leaves through the notch (y < -5 km), and enters again
    poly = np.array([[100_000, -9e3], [500_000, -9e3], [500_000, 1e3], [400_000, 1e3], [400_000, -6e3],
                     [200_000, -6e3], [200_000, 1e3], [100_000, 1e3], [100_000, -9e3]])
    iv = ti.track_intervals(_index(), poly, buffer_m=0)
    assert len(iv) == 2
    assert iv["last"][0] < 300_000 // 20 < iv["first"][1]


def test_select_chunks_space_and_time():
    idx = _index()
    iv = ti.track_intervals(idx, _box(250_000, 260_000, -1_000, 1_000), buffer_m=0)   # segments 12,500–13,000
    hit = ti.select_chunks(idx, iv)
    assert hit.values.squeeze().tolist() == [[False, True, False], [False, True, False]]
    hit = ti.select_chunks(idx, iv, "2019-03-01", "2019-05-01")
    assert hit.values.squeeze().tolist() == [[False, False, False], [False, True, False]]
