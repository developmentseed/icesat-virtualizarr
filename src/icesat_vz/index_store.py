"""Layout of the cube's ``index`` group and its creation.

All arrays are created empty: only metadata is stored until data is written.
Array names, dims and chunk shapes are defined here and nowhere else.
"""
from __future__ import annotations

import numpy as np
import zarr
from icechunk import Session

from .cube import CubeSpec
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
