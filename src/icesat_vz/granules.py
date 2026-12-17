"""Find ATL06 granules in CMR and turn their filenames into cube labels.

ATL06 filenames encode everything we need to place a granule in the cube:

    ATL06_[yyyymmddhhmmss]_[tttt][cc][rr]_[vvv]_[ee].h5
           acquisition time  RGT  cycle region version revision
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

import earthaccess
import numpy as np

GRANULE_RE = re.compile(
    r"ATL06_(?P<time>\d{14})_(?P<rgt>\d{4})(?P<cycle>\d{2})(?P<region>\d{2})"
    r"_(?P<version>\d{3})_(?P<revision>\d{2})\.h5$"
)


@dataclass(frozen=True)
class Granule:
    """One ATL06 granule and the cube slot it belongs in."""

    name: str
    url: str
    cycle: int
    rgt: int
    region: int
    version: int
    revision: int
    begin: np.datetime64
    end: np.datetime64

    @property
    def slot(self) -> tuple[int, int, int]:
        return (self.cycle, self.rgt, self.region)


def parse_name(name: str) -> dict:
    """Return cycle, rgt, region, version and revision from an ATL06 filename."""
    m = GRANULE_RE.search(name)
    if m is None:
        raise ValueError(f"not an ATL06 granule name: {name}")
    return {k: int(v) for k, v in m.groupdict().items() if k != "time"}


def _to_dt64(s: str) -> np.datetime64:
    return np.datetime64(datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None), "ns")


def from_cmr_result(result) -> Granule:
    """Build a Granule from an earthaccess search result."""
    name = result["umm"]["GranuleUR"]
    url = next(u for u in result.data_links(access="external") if u.endswith(".h5"))
    extent = result["umm"]["TemporalExtent"]["RangeDateTime"]
    return Granule(
        name=name,
        url=url,
        begin=_to_dt64(extent["BeginningDateTime"]),
        end=_to_dt64(extent["EndingDateTime"]),
        **parse_name(name),
    )


def search(version: str = "007", **cmr_kwargs) -> list[Granule]:
    """Search CMR for ATL06 granules.

    ``cmr_kwargs`` go straight to ``earthaccess.search_data`` (``bounding_box``,
    ``temporal``, ``granule_name``, ``count`` ...).
    """
    results = earthaccess.search_data(short_name="ATL06", version=version, **cmr_kwargs)
    return [from_cmr_result(r) for r in results]


def deduplicate(granules: list[Granule]) -> list[Granule]:
    """Keep one granule per (cycle, rgt, region) slot: the highest version, then revision.

    Reprocessed granules share a slot with the file they replace; without this a
    slot could be written twice in an order that depends on the search results.
    """
    best: dict[tuple[int, int, int], Granule] = {}
    for g in granules:
        cur = best.get(g.slot)
        if cur is None or (g.version, g.revision) > (cur.version, cur.revision):
            best[g.slot] = g
    return sorted(best.values(), key=lambda g: g.begin)
