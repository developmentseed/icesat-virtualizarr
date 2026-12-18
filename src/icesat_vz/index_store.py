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
ENDS = ("first", "last")
SEGMENT_M = 20.0  # along-track length of one segment_id step

BOUNDS_DIMS = ("cycle", "rgt", "region", "beam", "chunk", "field")
TRACK_RECENT_DIMS = ("cycle", "rgt", "region", "sample", "pfield")
TRACK_DIMS = ("rgt", "region", "sample")
TRACK_BOX_DIMS = ("rgt", "region", "cap")
TRACK_EXTENT_DIMS = ("rgt", "region", "end")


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
    make("track_extent", (nr, ng, len(ENDS)), (1, ng, len(ENDS)), TRACK_EXTENT_DIMS, "int64", FILL)

    coords = {
        "cycle": np.array(spec.cycles, dtype=np.int16),
        "rgt": np.array(spec.rgts, dtype=np.int16),
        "region": np.array(spec.regions, dtype=np.int16),
        "beam": np.array(spec.beams, dtype=str),
        "field": np.array(FIELDS, dtype=str),
        "pfield": np.array(PFIELDS, dtype=str),
        "cap": np.array(CAPS, dtype=str),
        "end": np.array(ENDS, dtype=str),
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


def _staged_markers(samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Union of finite markers over per-cycle samples, each at its unit-vector median across cycles."""
    segs = np.unique(np.concatenate([s[np.isfinite(s[:, 0]), 0] for s in samples]))
    lon = np.full((len(samples), segs.size), np.nan)
    lat = np.full((len(samples), segs.size), np.nan)
    for i, s in enumerate(samples):
        ok = np.isfinite(s[:, 0])
        j = np.searchsorted(segs, s[ok, 0])
        lon[i, j], lat[i, j] = s[ok, 1], s[ok, 2]
    if not segs.size:
        return segs, segs.copy(), segs.copy()
    mlon, mlat = unit_median(lon, lat, axis=0)
    return segs, np.asarray(mlon), np.asarray(mlat)


def merge_path(existing: np.ndarray, samples: list[np.ndarray]) -> tuple[np.ndarray | None, str]:
    """New path ``(m, 3)`` from ``existing`` (``(ns, 3)``, NaN rows ignored) plus staged markers.

    Existing markers keep their positions; markers missing from it are added at their
    staged median. Returns ``(path, kind)`` with kind ``"built"``, ``"extended"`` or
    ``"unchanged"`` (path None). Shared by ``compact_index`` and the query's staging
    overlay (``query.track_intervals``), so both see the same path. Callers check
    ``len(path)`` against ``n_samples`` (overflow → path unavailable).
    """
    old = existing[np.isfinite(existing[:, 0])]
    segs, lon, lat = _staged_markers(samples)
    new = ~np.isin(segs, old[:, 0])
    if not new.any():
        return None, "unchanged"
    path = np.concatenate([old, np.column_stack([segs[new], lon[new], lat[new]])])
    path = path[np.argsort(path[:, 0], kind="stable")]
    return path, ("extended" if old.size else "built")


def label_extent(labels: np.ndarray) -> np.ndarray:
    """``[min segment_first, max segment_last]`` over the non-fill chunk labels ``(..., field)``; ``[FILL, FILL]`` if none."""
    labels = np.asarray(labels)
    ok = labels[..., 0] != FILL
    if not ok.any():
        return np.array([FILL, FILL], dtype=np.int64)
    return np.array([labels[..., 0][ok].min(), labels[..., 1][ok].max()], dtype=np.int64)


def grow_extent(extent: np.ndarray, *others: np.ndarray) -> np.ndarray:
    """Union of segment extents ``[first, last]``; ``[FILL, FILL]`` (unknown) entries are ignored."""
    known = [np.asarray(e, dtype=np.int64) for e in (extent, *others) if np.asarray(e)[0] != FILL]
    if not known:
        return np.array([FILL, FILL], dtype=np.int64)
    return np.array([min(e[0] for e in known), max(e[1] for e in known)], dtype=np.int64)


def marker_spans(seg: np.ndarray, extent: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a path's sorted marker segments: ``(lo, hi, span)``, one value per marker.

    Every segment of the track's ``extent`` (``[first, last]`` over all its labels) is
    *answered for* by one marker: an interior segment by the nearer of its two
    neighbouring markers (up to half the gap), a segment before the first or after the
    last marker by that end marker (the whole overhang). ``span`` is the largest number
    of segments a marker answers for on either side, at least ``TRACK_SPACING / 2``;
    ``lo`` / ``hi`` are the neighbouring markers' segments, or the extent ends for the
    end markers, so ``[lo, hi]`` holds every segment the marker answers for. With an
    unknown extent (``FILL``) the ends are taken one ``TRACK_SPACING`` past the end markers.
    """
    seg = np.asarray(seg, dtype=np.int64)
    first, last = (int(v) for v in extent)
    start = min(first, int(seg[0])) if first != FILL else int(seg[0]) - TRACK_SPACING
    stop = max(last, int(seg[-1])) if last != FILL else int(seg[-1]) + TRACK_SPACING
    half_gap = np.diff(seg) / 2
    left = np.r_[seg[0] - start, half_gap]
    right = np.r_[half_gap, stop - seg[-1]]
    span = np.maximum(np.maximum(left, right), TRACK_SPACING / 2)
    return np.r_[start, seg[:-1]], np.r_[seg[1:], stop], span


def track_cap(path: np.ndarray, extent: np.ndarray) -> tuple[float, float, float]:
    """Bounding cap of a path ``(m, 3)``, its radius grown by ``SEGMENT_M`` × the largest overhang
    or half gap (in segments, from ``marker_spans``), so the cap test keeps every marker that
    ``query.track_intervals`` could count as a hit. Shared by compaction and the query."""
    lon, lat, radius = bounding_cap(path[:, 1], path[:, 2])
    _, _, span = marker_spans(path[:, 0], extent)
    return lon, lat, radius + SEGMENT_M * float(span.max())


def compact_index(repo: Repository, message: str = "Compact index") -> dict | None:
    """Merge staged slots into the cycle-block ``bounds`` and build or extend track paths.

    For each staged ``(rgt, region)``, ``track_extent`` grows to cover the staged labels
    (never shrinks; also for unavailable tracks), and markers missing from its path (all
    of them if it has none) are added at the unit-vector median of the staged samples;
    existing markers never move, and ``track_box`` is recomputed over the whole path
    with ``track_cap`` (grown by the largest overhang or half gap) whenever the path or
    the extent changed. If the
    path would exceed ``n_samples`` markers, that ``(rgt, region)``'s path is set to
    NaN (any existing path is cleared), its ``track_box`` to ``(NaN, NaN, +inf)``, and
    it is listed in ``paths_unavailable`` as ``(rgt, region)`` labels; queries treat
    pathless tracks as always candidate. Unavailability is sticky: a track whose
    ``track_box`` radius is +inf never gets a path built or extended again, and is not
    listed again (``paths_unavailable`` holds only tracks newly made unavailable by
    this call). A staged ``(rgt, region)`` that still has no path after merging (no
    centre-beam samples, e.g. both centre beams missing) but whose staged labels hold
    any non-fill value is marked unavailable the same way, so queries select all its
    chunks; an all-fill (empty-granule) slot does not do this. Only tracks touched by
    the staged slots are considered. Labels are compacted and staged chunks deleted
    regardless.

    Returns ``{"slots", "blocks", "paths_built", "paths_extended", "paths_unavailable"}``,
    or None (no commit) if nothing is staged.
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

    arrs = [_array(session, f"track_{f}") for f in PFIELDS]
    box_arr = _array(session, "track_box")
    ext_arr = _array(session, "track_extent")
    rgt_labels = _array(session, "rgt")[:]
    region_labels = _array(session, "region")[:]
    by_track: dict[tuple[int, int], list[int]] = defaultdict(list)
    for ci, ri, gi in slots:
        by_track[(ri, gi)].append(ci)
    built, extended, unavailable = 0, 0, []
    for (ri, gi), cis in sorted(by_track.items()):
        staged_labels = [recent[ci, ri, gi] for ci in cis]
        old_ext = ext_arr[ri, gi]
        ext = grow_extent(old_ext, *map(label_extent, staged_labels))
        ext_grew = not np.array_equal(ext, old_ext)
        if ext_grew:
            ext_arr[ri, gi] = ext  # grown only, also for unavailable tracks (harmless)
        if np.isposinf(box_arr[ri, gi, CAPS.index("radius_m")]):
            continue  # sticky: unavailable tracks stay pathless
        existing = np.column_stack([a[ri, gi] for a in arrs])
        old = existing[np.isfinite(existing[:, 0])]
        path, kind = merge_path(existing, [track_recent[ci, ri, gi] for ci in cis])
        if path is None:
            if len(old):  # path unchanged: its cap still grows with the extent
                if ext_grew:
                    box_arr[ri, gi] = track_cap(old, ext)
                continue
            if not any((lab != FILL).any() for lab in staged_labels):
                continue
        out = np.full((ns, len(PFIELDS)), np.nan)
        box = (np.nan, np.nan, np.inf)
        if path is None or len(path) > ns:  # labels but no samples, or overflow: unavailable
            unavailable.append((int(rgt_labels[ri]), int(region_labels[gi])))
        else:
            out[: len(path)] = path
            box = track_cap(path, ext)
            built += kind == "built"
            extended += kind == "extended"
        for k, a in enumerate(arrs):
            a[ri, gi] = out[:, k]
        box_arr[ri, gi] = box

    for ci, ri, gi in slots:
        for name in ("bounds_recent", "track_recent"):
            # delete_dir matches whole path components ("c/1/0/2" then "/"), so slot
            # c/1/0/2 never takes c/1/0/20…; each staged chunk holds exactly one slot.
            sync(session.store.delete_dir(f"{GROUP}/{name}/c/{ci}/{ri}/{gi}"))

    session.commit(message)
    return {"slots": len(slots), "blocks": len(groups), "paths_built": built,
            "paths_extended": extended, "paths_unavailable": unavailable}


def open_index(session: Session) -> xr.Dataset:
    """Open the index group lazily (no Dask)."""
    return xr.open_zarr(session.store, group=GROUP, consolidated=False, chunks=None)
