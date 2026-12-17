"""Layout of the cube's ``index`` group and its creation.

All arrays are created empty: only metadata is stored until data is written.
Array names, dims and chunk shapes are defined here and nowhere else.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import xarray as xr
import zarr
from icechunk import Repository, Session
from zarr.core.sync import sync

from .cube import CubeSpec
from .geometry import bounding_cap, unit_median
from .granules import Granule
from .labels import FIELDS, FILL, TRACK_SPACING

GROUP = "index"
CYCLE_BLOCK = 8
PFIELDS = ("segment", "lon", "lat")
CAPS = ("lon", "lat", "radius_m")

BOUNDS_DIMS = ("cycle", "rgt", "region", "beam", "chunk", "field")
TRACK_RECENT_DIMS = ("cycle", "rgt", "region", "sample", "pfield")
TRACK_DIMS = ("rgt", "region", "sample")
TRACK_BOX_DIMS = ("rgt", "region", "cap")


def n_samples(spec: CubeSpec) -> int:
    return spec.along_track // TRACK_SPACING


def n_chunks(spec: CubeSpec) -> int:
    return spec.along_track // spec.chunk


def create_index(session: Session, spec: CubeSpec) -> None:
    """Write a fresh, empty index group and its coordinates.

    Like ``create_cube`` this makes a new template: existing index contents are replaced.
    """
    root = zarr.open_group(session.store, mode="a", zarr_format=3)
    g = root.require_group(GROUP)
    cfg = {"write_empty_chunks": False}
    nc, ns = n_chunks(spec), n_samples(spec)
    ncy, nr, ng, nb = len(spec.cycles), len(spec.rgts), len(spec.regions), len(spec.beams)

    def make(name, shape, chunks, dims, dtype, fill):
        g.create_array(name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill,
                       dimension_names=dims, config=cfg, overwrite=True)

    bshape = (ncy, nr, ng, nb, nc, len(FIELDS))
    make("bounds", bshape, (CYCLE_BLOCK, 1, ng, nb, nc, len(FIELDS)), BOUNDS_DIMS, "int64", FILL)
    make("bounds_recent", bshape, (1, 1, 1, nb, nc, len(FIELDS)), BOUNDS_DIMS, "int64", FILL)
    make("track_recent", (ncy, nr, ng, ns, len(PFIELDS)), (1, 1, 1, ns, len(PFIELDS)),
         TRACK_RECENT_DIMS, "float64", np.nan)
    for name in ("track_segment", "track_lon", "track_lat"):
        make(name, (nr, ng, ns), (1, ng, ns), TRACK_DIMS, "float64", np.nan)
    make("track_box", (nr, ng, len(CAPS)), (1, ng, len(CAPS)), TRACK_BOX_DIMS, "float64", np.nan)

    coords = {
        "cycle": np.array(spec.cycles, dtype=np.int16),
        "rgt": np.array(spec.rgts, dtype=np.int16),
        "region": np.array(spec.regions, dtype=np.int16),
        "beam": np.array(spec.beams, dtype=str),
        "field": np.array(FIELDS, dtype=str),
        "pfield": np.array(PFIELDS, dtype=str),
        "cap": np.array(CAPS, dtype=str),
    }
    for name, values in coords.items():
        arr = g.create_array(name, shape=values.shape, dtype=values.dtype if values.dtype.kind != "U" else str,
                             dimension_names=(name,), overwrite=True)
        arr[:] = values


def _array(session: Session, name: str, write_empty_chunks: bool = False) -> zarr.Array:
    return zarr.open_array(session.store, path=f"{GROUP}/{name}", mode="r+", zarr_format=3,
                           config={"write_empty_chunks": write_empty_chunks})


def stage_slot(session: Session, spec: CubeSpec, granule: Granule,
               labels: np.ndarray, samples: np.ndarray) -> None:
    """Write one slot's chunk labels and centre samples to the staging arrays.

    The ``bounds_recent`` chunk is written even when it is all fill: its existence
    is what marks the slot as staged for ``compact_index``.
    """
    ci, ri, gi = spec.slot_index(granule)
    nb, nc, ns = len(spec.beams), n_chunks(spec), n_samples(spec)
    labels = np.asarray(labels, dtype=np.int64)
    samples = np.asarray(samples, dtype=np.float64)
    if labels.shape != (nb, nc, len(FIELDS)):
        raise ValueError(f"labels shape {labels.shape} != {(nb, nc, len(FIELDS))}")
    if samples.shape != (ns, len(PFIELDS)):
        raise ValueError(f"samples shape {samples.shape} != {(ns, len(PFIELDS))}")
    _array(session, "bounds_recent", write_empty_chunks=True)[ci, ri, gi] = labels
    _array(session, "track_recent")[ci, ri, gi] = samples


def staged_slots(session: Session) -> list[tuple[int, int, int]]:
    """Slot indices ``(ci, ri, gi)`` that have a staged ``bounds_recent`` chunk, sorted."""
    async def collect():
        return [k async for k in session.store.list_prefix(f"{GROUP}/bounds_recent")]

    marker = f"{GROUP}/bounds_recent/c/"
    slots = set()
    for key in sync(collect()):
        if key.startswith(marker):
            ci, ri, gi = key[len(marker):].split("/")[:3]
            slots.add((int(ci), int(ri), int(gi)))
    return sorted(slots)


def _build_path(samples: list[np.ndarray], ns: int) -> np.ndarray:
    """Median centre path ``(ns, 3)`` from per-cycle samples, over the union of markers."""
    segs = np.unique(np.concatenate([s[np.isfinite(s[:, 0]), 0] for s in samples]))
    if segs.size > ns:
        raise ValueError(f"{segs.size} path markers exceed n_samples={ns}")
    lon = np.full((len(samples), segs.size), np.nan)
    lat = np.full((len(samples), segs.size), np.nan)
    for i, s in enumerate(samples):
        ok = np.isfinite(s[:, 0])
        j = np.searchsorted(segs, s[ok, 0])
        lon[i, j], lat[i, j] = s[ok, 1], s[ok, 2]
    out = np.full((ns, len(PFIELDS)), np.nan)
    if segs.size:
        mlon, mlat = unit_median(lon, lat, axis=0)
        out[: segs.size] = np.column_stack([segs, mlon, mlat])
    return out


def compact_index(repo: Repository, message: str = "Compact index") -> dict | None:
    """Merge staged slots into the cycle-block ``bounds`` and build missing paths.

    Returns ``{"slots", "blocks", "paths_built"}``, or None (no commit) if nothing is staged.
    """
    session = repo.writable_session("main")
    slots = staged_slots(session)
    if not slots:
        return None

    recent = _array(session, "bounds_recent")
    track_recent = _array(session, "track_recent")
    bounds = _array(session, "bounds")
    ns = track_recent.shape[3]

    groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for ci, ri, gi in slots:
        groups[(ci // CYCLE_BLOCK, ri)].append((ci, gi))
    for (blk, ri), members in groups.items():
        c0 = blk * CYCLE_BLOCK
        c1 = min(c0 + CYCLE_BLOCK, bounds.shape[0])
        block = bounds[c0:c1, ri]
        for ci, gi in members:
            block[ci - c0, gi] = recent[ci, ri, gi]
        bounds[c0:c1, ri] = block

    seg_arr = _array(session, "track_segment")
    lon_arr = _array(session, "track_lon")
    lat_arr = _array(session, "track_lat")
    box_arr = _array(session, "track_box")
    by_track: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ci, ri, gi in slots:
        by_track[(ri, gi)].append(ci)
    paths_built = 0
    for (ri, gi), cis in sorted(by_track.items()):
        if not np.isnan(seg_arr[ri, gi]).all():
            continue
        path = _build_path([track_recent[ci, ri, gi] for ci in cis], ns)
        if np.isnan(path[:, 0]).all():
            continue
        seg_arr[ri, gi], lon_arr[ri, gi], lat_arr[ri, gi] = path[:, 0], path[:, 1], path[:, 2]
        box_arr[ri, gi] = bounding_cap(path[:, 1], path[:, 2])
        paths_built += 1

    for ci, ri, gi in slots:
        for name in ("bounds_recent", "track_recent"):
            sync(session.store.delete_dir(f"{GROUP}/{name}/c/{ci}/{ri}/{gi}"))

    session.commit(message)
    return {"slots": len(slots), "blocks": len(groups), "paths_built": paths_built}


def open_index(session: Session) -> xr.Dataset:
    """Open the index group lazily (no Dask)."""
    return xr.open_zarr(session.store, group=GROUP, consolidated=False, chunks=None)
