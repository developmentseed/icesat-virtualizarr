"""Per-chunk labels and centre-beam path samples, computed from a granule's arrays."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import h5py
import numpy as np
import xarray as xr

from .cube import CHUNK
from .geometry import from_unit, to_unit
from .parse import BEAMS, hdf5_group

FIELDS = ("segment_first", "segment_last", "time_min", "time_max")
FILL = -1
TRACK_SPACING = 250
CENTRE_BEAMS = ("gt2l", "gt2r")
ATLAS_EPOCH = np.datetime64("2018-01-01T00:00:00", "ns")


class BeamArrays(NamedTuple):
    segment_id: np.ndarray  # int64
    time_ns: np.ndarray  # int64 ns since 1970
    lon: np.ndarray
    lat: np.ndarray


def chunk_labels(
    beams: Mapping[str, BeamArrays | None],
    beam_order: Sequence[str],
    n_chunks: int,
    chunk: int = CHUNK,
) -> np.ndarray:
    """``(n_beams, n_chunks, 4)`` int64: first/last segment_id, min/max time_ns per chunk."""
    out = np.full((len(beam_order), n_chunks, len(FIELDS)), FILL, dtype=np.int64)
    for i, beam in enumerate(beam_order):
        b = beams.get(beam)
        if b is None:
            continue
        for k in range(n_chunks):
            seg = b.segment_id[k * chunk:(k + 1) * chunk]
            if seg.size == 0:
                break
            t = b.time_ns[k * chunk:(k + 1) * chunk]
            out[i, k] = (seg[0], seg[-1], t.min(), t.max())
    return out


def _markers(b: BeamArrays, spacing: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.flatnonzero(b.segment_id % spacing == 0)
    return b.segment_id[idx], b.lon[idx], b.lat[idx]


def centre_samples(
    beams: Mapping[str, BeamArrays | None], n_samples: int, spacing: int = TRACK_SPACING
) -> np.ndarray:
    """``(n_samples, 3)`` float64 ``[segment, lon, lat]`` on the track centre, NaN-padded."""
    out = np.full((n_samples, 3), np.nan)
    present = [beams[b] for b in CENTRE_BEAMS if beams.get(b) is not None]
    if not present:
        return out
    if len(present) == 1:
        seg, lon, lat = _markers(present[0], spacing)
    else:
        sa, loa, laa = _markers(present[0], spacing)
        sb, lob, lab = _markers(present[1], spacing)
        seg, ia, ib = np.intersect1d(sa, sb, assume_unique=False, return_indices=True)
        mid = to_unit(loa[ia], laa[ia]) + to_unit(lob[ib], lab[ib])
        lon, lat = from_unit(mid)
    if seg.size > n_samples:
        raise ValueError(f"{seg.size} centre samples exceed n_samples={n_samples}")
    order = np.argsort(seg, kind="stable")
    out[: seg.size] = np.column_stack([seg[order], lon[order], lat[order]])
    return out


def read_beam_arrays(url: str, registry, reader, beam_order=BEAMS) -> dict[str, BeamArrays | None]:
    """Read the arrays needed for labels from one granule; a missing beam gives None."""
    store, path = registry.resolve(url)
    out: dict[str, BeamArrays | None] = {}
    with h5py.File(reader(store, path), "r") as f:
        for beam in beam_order:
            group = hdf5_group(beam)
            if group not in f:
                out[beam] = None
                continue
            g = f[group]
            dt = np.asarray(g["delta_time"][:], dtype="float64")
            ns = np.rint(dt * 1e9).astype("int64") + ATLAS_EPOCH.astype("int64")
            out[beam] = BeamArrays(
                np.asarray(g["segment_id"][:]).astype("int64"),
                ns,
                np.asarray(g["longitude"][:], dtype="float64"),
                np.asarray(g["latitude"][:], dtype="float64"),
            )
    return out


def labels_from_cube(cube: xr.Dataset, slot: dict, n_chunks: int, chunk: int = CHUNK) -> np.ndarray:
    """Recompute ``chunk_labels`` for one slot from the cube itself (verification only)."""
    sub = cube.sel(**slot)
    beams_order = [str(b) for b in sub["beam"].values]
    seg = sub["segment_id"].transpose("beam", "along_track").values
    tm = sub["delta_time"].transpose("beam", "along_track").values
    beams: dict[str, BeamArrays | None] = {}
    for i, beam in enumerate(beams_order):
        ok = np.isfinite(seg[i]) & ~np.isnat(tm[i])
        if not ok.any():
            beams[beam] = None
            continue
        n = int(np.flatnonzero(ok).max()) + 1
        beams[beam] = BeamArrays(
            seg[i, :n].astype("int64"), tm[i, :n].astype("datetime64[ns]").astype("int64"),
            np.empty(0), np.empty(0),
        )
    return chunk_labels(beams, beams_order, n_chunks, chunk)
