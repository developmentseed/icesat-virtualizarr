"""A ``(cycle, rgt, region, beam, along_track)`` virtual cube of ATL06 land-ice segments.

How it is built
---------------
1. ``create_cube`` writes a full-size template. Every virtual variable gets an
   empty chunk manifest ("null chunks"): no references, so every slot reads as
   the fill value and costs no I/O. Small per-slot arrays (granule name, times,
   valid-segment counts, spacecraft orientation) are written as real data.
2. ``write_granule`` region-writes one granule into its ``(cycle, rgt, region)``
   slot. Each beam starts at ``along_track = 0``. ATL06 stores every dataset in
   10,000-element HDF5 chunks, and HDF5 stores the last, partial chunk at full
   size, so every reference lands on a regular chunk boundary. No rectilinear
   chunk grid is needed.

Padding
-------
Past a beam's last real segment:

- Inside the beam's last HDF5 chunk, every variable holds its HDF5 creation fill
  value. For 56 of the 64 per-beam variables the source declares that value as
  ``_FillValue`` and it decodes to NaN.
- ``latitude``, ``longitude`` and ``delta_time`` pad with 0.0 but the source
  declares no ``_FillValue``. The cube adds ``_FillValue = 0.0`` to them
  (``ZERO_FILL_VARS``), so their padding and empty slots read as NaN / NaT.
  Exactly 0.0 never occurs in real ATL06 latitude or time (2018-01-01 is before
  launch); a segment at exactly 0.0 deg longitude would be masked too.
- Five flags also have no ``_FillValue`` and pad with 0, which is a legitimate
  value (``atl06_quality_summary`` 0 means "good"), so they can't be masked by
  value: ``atl06_quality_summary``, ``fpb_warning_flag``, ``dem/dem_flag``,
  ``fit_statistics/signal_selection_source`` and ``..._status``.
- Past the last chunk, and in empty slots, everything reads as the fill value.

Selecting on latitude/longitude/time drops padding by itself. Otherwise trim with
``n_segments`` (see ``valid_mask``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr
import zarr
from icechunk import Session
from zarr.core.sync import sync
from virtualizarr.manifests import ChunkManifest, ManifestArray
from zarr.core.metadata.v3 import ArrayV3Metadata

from .granules import Granule
from xarray.backends.zarr import FillValueCoder

from .parse import ALONG_TRACK, BEAMS

CHUNK = 10_000
DIMS = ("cycle", "rgt", "region", "beam", ALONG_TRACK)
SLOT_DIMS = DIMS[:3]
BEAM_SLOT_DIMS = DIMS[:4]

# Variables whose HDF5 fill value is 0.0 but that carry no _FillValue attribute.
ZERO_FILL_VARS = frozenset({"latitude", "longitude", "delta_time"})

TIME_ENCODING = {"units": "seconds since 2018-01-01", "dtype": "float64", "_FillValue": np.nan}


@dataclass(frozen=True)
class CubeSpec:
    """Labels of the cube's slot dimensions and its fixed along-track length."""

    cycles: tuple[int, ...]
    rgts: tuple[int, ...]
    regions: tuple[int, ...]
    beams: tuple[str, ...] = BEAMS
    along_track: int = 250_000
    chunk: int = CHUNK
    subgroups: tuple[str, ...] = ("",)  # "" is land_ice_segments itself

    def __post_init__(self):
        if self.along_track % self.chunk:
            raise ValueError("along_track must be a multiple of the chunk size")

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self.cycles), len(self.rgts), len(self.regions), len(self.beams), self.along_track)

    @property
    def chunk_shape(self) -> tuple[int, ...]:
        return (1, 1, 1, 1, self.chunk)

    def slot_index(self, granule: Granule) -> tuple[int, int, int]:
        try:
            return (
                self.cycles.index(granule.cycle),
                self.rgts.index(granule.rgt),
                self.regions.index(granule.region),
            )
        except ValueError as e:
            raise ValueError(f"{granule.name} has no slot in this cube: {e}") from None

    @classmethod
    def for_granules(cls, granules: list[Granule], cycles: tuple[int, ...] | None = None, **kwargs) -> CubeSpec:
        """A spec just big enough for the given granules; ``cycles`` overrides the derived cycles."""
        return cls(
            cycles=tuple(cycles) if cycles is not None else tuple(sorted({g.cycle for g in granules})),
            rgts=tuple(sorted({g.rgt for g in granules})),
            regions=tuple(sorted({g.region for g in granules})),
            **kwargs,
        )


def _zarr_group_path(subgroup: str) -> str | None:
    return subgroup or None


def _manifest_array(meta: dict, shape: tuple[int, ...], chunk_shape: tuple[int, ...],
                    paths: np.ndarray, offsets: np.ndarray, lengths: np.ndarray) -> ManifestArray:
    meta = dict(meta)
    meta["shape"] = shape
    meta["chunk_grid"] = {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}
    meta["dimension_names"] = DIMS
    return ManifestArray(metadata=ArrayV3Metadata.from_dict(meta), chunkmanifest=ChunkManifest.from_arrays(
        paths=paths, offsets=offsets, lengths=lengths, validate_paths=False))


def _empty_refs(grid_shape: tuple[int, ...]):
    return (
        np.full(grid_shape, "", dtype=np.dtypes.StringDType()),
        np.zeros(grid_shape, dtype=np.uint64),
        np.zeros(grid_shape, dtype=np.uint64),
    )


def _slot_variables(spec: CubeSpec) -> xr.Dataset:
    """Real (non-virtual) per-slot arrays, initialised to 'empty'."""
    s3, s4 = spec.shape[:3], spec.shape[:4]
    nat = np.full(s3, np.datetime64("NaT"), dtype="datetime64[ns]")
    return xr.Dataset(
        {
            "granule": (SLOT_DIMS, np.full(s3, "", dtype=object)),
            "t_start": (SLOT_DIMS, nat),
            "t_end": (SLOT_DIMS, nat.copy()),
            "sc_orient": (SLOT_DIMS, np.full(s3, -1, dtype=np.int8)),
            "n_segments": (BEAM_SLOT_DIMS, np.zeros(s4, dtype=np.int32)),
        },
        coords={
            "cycle": ("cycle", np.array(spec.cycles, dtype=np.int16)),
            "rgt": ("rgt", np.array(spec.rgts, dtype=np.int16)),
            "region": ("region", np.array(spec.regions, dtype=np.int16)),
            "beam": ("beam", np.array(spec.beams, dtype=object)),
        },
        attrs={"along_track_chunk": spec.chunk, "product": "ATL06"},
    )


def create_cube(session: Session, spec: CubeSpec, reference: dict[str, xr.Dataset]) -> None:
    """Write a fresh, empty template (including the index group); existing contents are replaced.

    ``reference`` maps each subgroup to one parsed beam (any granule). It supplies
    each variable's dtype, codecs, fill value and attributes.
    """
    slots = _slot_variables(spec)
    encoding = {"t_start": TIME_ENCODING, "t_end": TIME_ENCODING}
    slots.to_zarr(session.store, mode="w", consolidated=False, zarr_format=3, encoding=encoding)

    grid = tuple(s // c for s, c in zip(spec.shape, spec.chunk_shape))
    for sub in spec.subgroups:
        ref = reference[sub]
        variables = {}
        for name, var in ref.data_vars.items():
            meta = var.data.metadata.to_dict()
            attrs = dict(var.attrs)
            if name in ZERO_FILL_VARS and "_FillValue" not in attrs:
                # Declare the HDF5 fill value so xarray masks padding and empty slots.
                attrs["_FillValue"] = FillValueCoder.encode(meta["fill_value"], var.dtype)
            marr = _manifest_array(meta, spec.shape, spec.chunk_shape, *_empty_refs(grid))
            variables[name] = xr.Variable(DIMS, marr, attrs=attrs)
        ds = xr.Dataset(variables, attrs=ref.attrs if sub else {})
        # validate_containers=False: VirtualiZarr's check doesn't understand vcc:// paths;
        # Icechunk itself resolves them by container name.
        ds.vz.to_icechunk(session.store, group=_zarr_group_path(sub), mode="a" if not sub else "w",
                          validate_containers=False)

    from .index_store import create_index  # deferred: index_store imports this module

    create_index(session, spec)


def _target_metadata(session: Session, sub: str) -> dict[str, dict]:
    """Metadata of the cube's virtual arrays in one group."""
    group = zarr.open_group(session.store, path=sub or "", mode="r", zarr_format=3)
    return {
        name: arr.metadata.to_dict()
        for name, arr in group.arrays()
        if arr.metadata.dimension_names == DIMS
    }


def _clear_slot(session: Session, sub: str, names, ci: int, ri: int, gi: int, nb: int) -> None:
    """Delete every chunk reference in one slot.

    Writing an empty manifest entry leaves an existing reference in place, so
    without this a shorter replacement granule would keep the tail of the old one.
    """
    base = f"{sub}/" if sub else ""
    for name in names:
        for b in range(nb):
            sync(session.store.delete_dir(f"{base}{name}/c/{ci}/{ri}/{gi}/{b}"))


def _same_encoding(a: dict, b: dict) -> bool:
    return a["data_type"] == b["data_type"] and a["codecs"] == b["codecs"]


def write_granule(
    session: Session,
    spec: CubeSpec,
    granule: Granule,
    beams: dict[str, dict[str, xr.Dataset | None]],
    sc_orient: int = -1,
) -> dict[str, int]:
    """Region-write one parsed granule into its slot. Returns segments per beam.

    The slot's existing references are deleted first, so writing a slot again (for
    example with a reprocessed granule) replaces everything in it.
    """
    ci, ri, gi = spec.slot_index(granule)
    nb, nchunks = len(spec.beams), spec.along_track // spec.chunk
    region = {
        "cycle": slice(ci, ci + 1),
        "rgt": slice(ri, ri + 1),
        "region": slice(gi, gi + 1),
        "beam": slice(0, nb),
        ALONG_TRACK: slice(0, spec.along_track),
    }
    shape = (1, 1, 1, nb, spec.along_track)
    grid = (1, 1, 1, nb, nchunks)

    n_segments = {}
    for sub in spec.subgroups:
        targets = _target_metadata(session, sub)
        _clear_slot(session, sub, targets, ci, ri, gi, nb)
        per_beam = beams[sub]
        for b, beam in enumerate(spec.beams):
            ds = per_beam.get(beam)
            n = 0 if ds is None else ds.sizes[ALONG_TRACK]
            if n > spec.along_track:
                raise ValueError(f"{granule.name} {beam}: {n} segments > along_track={spec.along_track}")
            n_segments.setdefault(beam, n)

        variables = {}
        for name, target in targets.items():
            paths, offsets, lengths = _empty_refs(grid)
            for b, beam in enumerate(spec.beams):
                ds = per_beam.get(beam)
                if ds is None or name not in ds:
                    continue
                src = ds[name].data.metadata.to_dict()
                if not _same_encoding(src, target):
                    raise ValueError(
                        f"{granule.name} {beam}/{name}: dtype or codecs differ from the cube "
                        f"({src['data_type']}, {src['codecs']} vs {target['data_type']}, {target['codecs']})"
                    )
                if src["chunk_grid"]["configuration"]["chunk_shape"] != (spec.chunk,):
                    raise ValueError(f"{granule.name} {beam}/{name}: chunk shape is not ({spec.chunk},)")
                for key, entry in ds[name].data.manifest.dict().items():
                    k = int(key)
                    paths[0, 0, 0, b, k] = entry["path"]
                    offsets[0, 0, 0, b, k] = entry["offset"]
                    lengths[0, 0, 0, b, k] = entry["length"]
            marr = _manifest_array(target, shape, spec.chunk_shape, paths, offsets, lengths)
            variables[name] = xr.Variable(DIMS, marr)
        xr.Dataset(variables).vz.to_icechunk(
            session.store, group=_zarr_group_path(sub), region=region, validate_containers=False
        )

    slot = xr.Dataset(
        {
            "granule": (SLOT_DIMS, np.array([[[granule.name]]], dtype=object)),
            "t_start": (SLOT_DIMS, np.array([[[granule.begin]]], dtype="datetime64[ns]")),
            "t_end": (SLOT_DIMS, np.array([[[granule.end]]], dtype="datetime64[ns]")),
            "sc_orient": (SLOT_DIMS, np.array([[[sc_orient]]], dtype=np.int8)),
            "n_segments": (BEAM_SLOT_DIMS, np.array(
                [[[[n_segments[b] for b in spec.beams]]]], dtype=np.int32)),
        }
    )
    slot.to_zarr(
        session.store, region={k: v for k, v in region.items() if k != ALONG_TRACK},
        consolidated=False, zarr_format=3,
    )
    return n_segments


def open_cube(session: Session, chunks=None) -> xr.DataTree:
    """Open the cube lazily. ``chunks=None`` avoids building a Dask graph over every slot."""
    return xr.open_datatree(session.store, engine="zarr", consolidated=False, zarr_format=3, chunks=chunks)


def valid_mask(ds: xr.Dataset | xr.DataTree) -> xr.DataArray:
    """True where ``along_track`` is a real segment of that slot's beam."""
    n = ds["n_segments"]
    along = xr.DataArray(np.arange(ds.sizes[ALONG_TRACK]), dims=ALONG_TRACK)
    return along < n


def slots_in_time(ds: xr.Dataset | xr.DataTree, start, end) -> xr.DataArray:
    """True for filled slots whose granule overlaps ``[start, end]``."""
    start, end = np.datetime64(start, "ns"), np.datetime64(end, "ns")
    return (ds["t_end"] >= start) & (ds["t_start"] <= end)
