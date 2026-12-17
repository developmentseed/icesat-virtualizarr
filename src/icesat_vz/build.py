"""Build a cube and add granules to it, one commit per call."""

from __future__ import annotations

import time
from dataclasses import dataclass

import icechunk
import xarray as xr

from .auth import create_repo, http_store
from .cube import CubeSpec, create_cube, write_granule
from .granules import Granule, deduplicate, parse_name
from .index_store import n_samples, stage_slot
from .labels import centre_samples, chunk_labels, read_beam_arrays
from .parse import fetch_granule, open_granule, read_sc_orient


@dataclass
class WriteResult:
    granule: str
    action: str  # "written", "replaced", "skipped"
    seconds: float = 0.0


def _parse(granule: Granule, store, subgroups):
    with fetch_granule(granule, store) as (registry, reader):
        parsed = open_granule(granule, registry, subgroups, reader=reader)
        orient = read_sc_orient(granule, registry, reader)
        arrays = read_beam_arrays(granule.url, registry, reader)
        return parsed, orient, arrays


def build_cube(path: str, spec: CubeSpec, reference: Granule, token: str) -> icechunk.Repository:
    """Create the repo and commit an empty template. ``reference`` supplies codecs and attributes."""
    store = http_store(token)
    parsed, _, _ = _parse(reference, store, spec.subgroups)
    ref = {
        sub: next(ds for ds in parsed[sub].values() if ds is not None)
        for sub in spec.subgroups
    }
    repo = create_repo(path)
    session = repo.writable_session("main")
    create_cube(session, spec, ref)
    session.commit(f"Empty template: {len(spec.cycles)} cycles x {len(spec.rgts)} RGTs x "
                   f"{len(spec.regions)} regions x {len(spec.beams)} beams x {spec.along_track}")
    return repo


def _current_names(session: icechunk.Session) -> xr.DataArray:
    return xr.open_zarr(session.store, consolidated=False, zarr_format=3)["granule"].load()


def add_granules(
    repo: icechunk.Repository,
    spec: CubeSpec,
    granules: list[Granule],
    token: str,
    message: str | None = None,
) -> list[WriteResult]:
    """Region-write granules into their slots and commit once.

    A slot that already holds the same granule is skipped, so re-running is a
    no-op. A slot holding an older version or revision is replaced; a newer one
    already in place is kept.
    """
    store = http_store(token)
    session = repo.writable_session("main")
    names = _current_names(session)
    results = []
    for g in deduplicate(granules):
        current = str(names.sel(cycle=g.cycle, rgt=g.rgt, region=g.region).values)
        if current:
            have = parse_name(current)
            if (have["version"], have["revision"]) >= (g.version, g.revision):
                results.append(WriteResult(g.name, "skipped"))
                continue
        t0 = time.perf_counter()
        parsed, orient, arrays = _parse(g, store, spec.subgroups)
        write_granule(session, spec, g, parsed, orient)
        stage_slot(session, spec, g,
                   chunk_labels(arrays, spec.beams, spec.along_track // spec.chunk, spec.chunk),
                   centre_samples(arrays, n_samples(spec)))
        results.append(WriteResult(g.name, "replaced" if current else "written",
                                   time.perf_counter() - t0))
    if any(r.action != "skipped" for r in results):
        written = sum(r.action != "skipped" for r in results)
        session.commit(message or f"Add {written} granule(s)")
    return results
