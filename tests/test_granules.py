import numpy as np
import pytest

from icesat_vz.cube import CubeSpec
from icesat_vz.granules import Granule, deduplicate, parse_name


def make(name: str, t: str = "2019-01-01") -> Granule:
    return Granule(name=name, url=f"https://x/{name}", begin=np.datetime64(t, "ns"),
                   end=np.datetime64(t, "ns"), **parse_name(name))


def test_parse_name():
    assert parse_name("ATL06_20190109190534_01880212_007_01.h5") == {
        "rgt": 188, "cycle": 2, "region": 12, "version": 7, "revision": 1}


def test_parse_name_rejects_other_products():
    with pytest.raises(ValueError):
        parse_name("ATL03_20190109190534_01880212_007_01.h5")


def test_deduplicate_keeps_highest_version_then_revision():
    a = make("ATL06_20190109190534_01880212_006_02.h5")
    b = make("ATL06_20190109190534_01880212_007_01.h5")
    c = make("ATL06_20190109190534_01880212_007_02.h5")
    other = make("ATL06_20190109190534_01880211_007_01.h5", "2018-12-31")
    assert [g.name for g in deduplicate([c, a, b, other])] == [other.name, c.name]


def test_spec_slot_index_and_validation():
    g = make("ATL06_20190109190534_01880212_007_01.h5")
    spec = CubeSpec.for_granules([g, make("ATL06_20200108014442_02000610_007_01.h5")])
    assert spec.cycles == (2, 6) and spec.rgts == (188, 200) and spec.regions == (10, 12)
    assert spec.slot_index(g) == (0, 0, 1)
    with pytest.raises(ValueError):
        CubeSpec(cycles=(1,), rgts=(1,), regions=(1,), along_track=12_345)


def test_relative_path():
    from icesat_vz.auth import relative_path

    rel = "vcc://atl06/007/2019/01/09/ATL06_20190109190534_01880212_007_01.h5"
    https = "https://data.nsidc.earthdatacloud.nasa.gov/nsidc-cumulus-prod-protected/ATLAS/ATL06/"
    s3 = "s3://nsidc-cumulus-prod-protected/ATLAS/ATL06/"
    assert relative_path(https + rel[len("vcc://atl06/"):]) == rel
    assert relative_path(s3 + rel[len("vcc://atl06/"):]) == rel
    assert relative_path(rel) == rel
    with pytest.raises(ValueError):
        relative_path("https://example.com/ATL06_x.h5")
