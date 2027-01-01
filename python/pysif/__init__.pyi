# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# The types of pysif, for editors and type checkers, which cannot read the
# compiled module. The types are written here by hand; the parameters and
# docstrings are the compiled module's, and packaging/stubs.py checks them
# against it (tests/python/test_stubs.py) and rewrites the docstrings
# (packaging/stubs.py fix). Edit the docstrings in the C, not here.

"""sif: cosmic void finding and analysis.

Data structures live in the package root; operations are in the
submodules io, finders, measure and model, and power spectra from
Boltzmann codes in pysif.power.

pysif.real is the NumPy scalar type matching the library's precision.
pysif.HAS_HDF5 and pysif.HAS_FITS say which file formats it was built with.
"""

from collections.abc import Iterator, Sequence
from typing import Any, Literal, TypedDict, TypeVar, final, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import finders as finders
from . import io as io
from . import measure as measure
from . import model as model
from . import power as power

# The precision pysif is built with: float32, unless built from source with
# SIF_USE_DOUBLE, which makes it float64.
_Real = np.float32
_RealArray = NDArray[_Real]
_Vec3 = Sequence[float] | NDArray[np.floating[Any]]
_Units = Literal["cartesian", "sky"]
_T = TypeVar("_T")

__version__: str
real: type[_Real]
HAS_HDF5: bool
HAS_FITS: bool

def system_finalise() -> None:
    """Releases sif's FFT state and the settings, saving changed settings;
    each starts again on next use. FFTW itself, which other code may share,
    stays up.
    """

def field_from_numpy(x: ArrayLike | None = None, y: ArrayLike | None = None,
                     z: ArrayLike | None = None, *,
                     ra: ArrayLike | None = None, dec: ArrayLike | None = None,
                     vx: ArrayLike | None = None, vy: ArrayLike | None = None,
                     vz: ArrayLike | None = None,
                     weights: ArrayLike | None = None) -> Field:
    """New Field from NumPy arrays.

    Args:
        x: x positions.
        y: y positions.
        z: z positions, or redshifts with ra and dec.
        ra: Right ascensions in degrees, in place of x.
        dec: Declinations in degrees, in place of y.
        vx: x velocities; all three or none.
        vy: y velocities.
        vz: z velocities.
        weights: Weights; None for none.

    Returns:
        Field: The field.
    """

def catalogue_from_numpy(cx: ArrayLike | None = None,
                         cy: ArrayLike | None = None,
                         cz: ArrayLike | None = None,
                         r: ArrayLike | None = None, *,
                         ra: ArrayLike | None = None,
                         dec: ArrayLike | None = None,
                         z: ArrayLike | None = None,
                         footprint: ArrayLike | None = None,
                         footprint_shell: ArrayLike | None = None,
                         r_error: ArrayLike | None = None
                         ) -> Catalogue:
    """New Catalogue from NumPy arrays.

    Args:
        cx: x centres.
        cy: y centres.
        cz: z centres.
        r: Radii.
        ra: Right ascensions in degrees, in place of cx.
        dec: Declinations in degrees, in place of cy.
        z: Redshifts, in place of cz.
        footprint: Footprint fractions; both footprint columns or neither.
        footprint_shell: Footprint fractions of the shells.
        r_error: Errors of the radii.

    Returns:
        Catalogue: The catalogue.
    """

def grid_from_numpy(values: ArrayLike, box_length: float, *,
                    content: Literal["density", "density-contrast"],
                    assignment: Literal["ngp", "cic", "tsc", "pcs"] | None
                    = None,
                    interlaced: bool = False,
                    shot_noise: float | None = None) -> Grid:
    """New Grid from a NumPy array.

    Args:
        values: Cell values, (n, n, n), indexed [ix, iy, iz].
        box_length: Side length of the box.
        content: What the cells hold: 'density' or 'density-contrast'.
        assignment: Scheme the cells were assigned with: 'ngp', 'cic',
            'tsc' or 'pcs'; None is treated as 'cic'.
        interlaced: Whether the assignment was interlaced.
        shot_noise: Poisson shot noise of the particles assigned, box volume
            * sum(w**2) / sum(w)**2; None if unknown.

    Returns:
        Grid: The grid.
    """

@overload
def power_spectrum_from_numpy(k: ArrayLike, pk: ArrayLike, *, z: float,
                              units: Literal["h", "physical"],
                              kind: str | None = None,
                              species: str | None = None,
                              backend: str | None = None,
                              backend_version: str | None = None,
                              cosmology: dict[str, Any] | None = None
                              ) -> PowerSpectrum:
    """New PowerSpectrum from NumPy arrays.

    Args:
        k: Wavenumbers, positive, ascending.
        pk: P(k): (n_k,) for one z, (n_z, n_k) for an array of them.
        z: Redshift, or an array of them.
        units: 'h' (k in h/Mpc, P in (Mpc/h)^3) or 'physical' (1/Mpc,
            Mpc^3).
        kind: What the spectrum is, e.g. 'matter_linear'.
        species: Which matter it is of: 'cb' or 'm'.
        backend: The code that computed it.
        backend_version: Its version.
        cosmology: Dict of the parameters it was computed with, any of
            those a cosmology can have.

    Returns:
        PowerSpectrum: The power spectrum.
    """
@overload
def power_spectrum_from_numpy(k: ArrayLike, pk: ArrayLike, *, z: ArrayLike,
                              units: Literal["h", "physical"],
                              kind: str | None = None,
                              species: str | None = None,
                              backend: str | None = None,
                              backend_version: str | None = None,
                              cosmology: dict[str, Any] | None = None
                              ) -> PowerSpectrum: ...

def set_setting(key: str, value: str | int | float | bool | np.generic | None,
                persist: bool = False) -> None:
    """Sets a runtime setting.

    Args:
        key: Setting: fft_wisdom_dir, fft_tuning_max_gib,
            cic_tile_particles, scratch_directory, pk_cache_directory,
            pk_cache_enabled, cache_max_age_days or threads (this process
            only). log_level is set through Python's logging.
        value: Value; None, without persist, unsets it.
        persist: Also save it to the settings file, written now.
    """

class _Cleaned(TypedDict):
    files: int
    bytes: int

def clean(targets: str | Sequence[Literal["pk_cache", "scratch"]]
          = ("pk_cache", "scratch"),
          max_age_days: float | None = None) -> _Cleaned:
    """Removes sif's files not modified for max_age_days.

    Args:
        targets: 'pk_cache' (pysif.power's power spectra) and/or
            'scratch' (save_memory leftovers).
        max_age_days: Age in days; None for the cache_max_age_days
            setting, 0 for every file.

    Returns:
        dict: 'files' removed and 'bytes' freed.
    """

def reload_settings() -> None:
    """Reads the settings file and the SIF_* environment variables again,
    keeping what set_setting() set for this process."""

@overload
def get_setting(key: str, fallback: None = None) -> str | None:
    """Value of a runtime setting.

    Args:
        key: Setting name; log_level gives the level in force, which is
            Python's logging's.
        fallback: Returned for an unknown key, or if the settings cannot
            be loaded.

    Returns:
        str: The value, or fallback.
    """
@overload
def get_setting(key: str, fallback: _T) -> str | _T: ...

@final
class Bitmask:
    """A dense array of bits, packed 64 to a word.

    Args:
        n_bits: Number of bits, non-zero.
    """

    def __init__(self, n_bits: int) -> None: ...
    @property
    def n_bits(self) -> int:
        """Number of bits."""
    @property
    def words(self) -> NDArray[np.uint64]:
        """1D array of the underlying 64-bit words."""
    def clear_all(self) -> None:
        """Clear all bits."""
    def count_set(self) -> int:
        """Number of set bits."""
    def set(self, index: int, /) -> None:
        """Set a bit.

        Args:
            index: Bit index.
        """
    def unset(self, index: int, /) -> None:
        """Clear a bit.

        Args:
            index: Bit index.
        """
    def get(self, index: int, /) -> bool:
        """Value of a bit.

        Args:
            index: Bit index.

        Returns:
            bool: Whether the bit is set.
        """

@final
class Catalogue:
    """A void catalogue: centres and radii.

    Args:
        capacity: Voids to make room for up front.
    """

    def __init__(self, capacity: int = 0) -> None: ...
    @property
    def metadata(self) -> dict[str, int | float | str]:
        """dict: Named values describing the catalogue, a copy."""
    @property
    def units(self) -> _Units:
        """str: 'cartesian', or 'sky' (right ascension and declination in
        degrees, and redshift).
        """
    @property
    def centres(self) -> _RealArray:
        """ndarray: (N, 3) void centres, a copy; cx, cy and cz are views."""
    @property
    def cx(self) -> _RealArray:
        """ndarray: x of the centres (right ascension on the sky), a read-only
        view.
        """
    @property
    def cy(self) -> _RealArray:
        """ndarray: y of the centres (declination on the sky), a read-only view."""
    @property
    def cz(self) -> _RealArray:
        """ndarray: z of the centres (redshift on the sky), a read-only view."""
    @property
    def radii(self) -> _RealArray:
        """ndarray: Void radii, a read-only view."""
    @property
    def n_voids(self) -> int:
        """The number of voids in the catalogue"""
    @property
    def footprint(self) -> _RealArray | None:
        """ndarray or None: Fraction of each void's sphere inside the survey
        footprint (-1 if not measured), a read-only view.
        """
    @property
    def radii_errors(self) -> _RealArray | None:
        """ndarray or None: Errors of the radii from the shot noise of the
        tracers (-1 if not measured), a read-only view.
        """
    @property
    def footprint_shell(self) -> _RealArray | None:
        """ndarray or None: The same fraction for the shell between one and
        two radii.
        """
    def select(self, which: ArrayLike) -> Catalogue:
        """Copy chosen voids into a new catalogue.

        Args:
            which: A boolean mask with one entry per void, or an array of void
                indices (negative ones count from the end, order and repeats
                are kept).

        Returns:
            Catalogue: The chosen voids, with the same units, footprint columns
            and metadata, in its own memory.
        """
    def set_metadata(self, key: str,
                     value: int | float | str | np.generic | None) -> None:
        """Set a named value of the catalogue.

        Args:
            key: Name, matched without regard to case.
            value: An int, float, bool (kept as 1 or 0) or str, or the NumPy
                scalar of one; None removes the key.
        """
    def to_numpy(self) -> NDArray[np.void]:
        """The catalogue as one structured array, a copy.

        Returns:
            ndarray: One record per void, with fields cx, cy, cz, r (ra, dec,
            z, r on the sky), and footprint, footprint_shell and
            r_error when present.
        """
    def translate(self, offset: _Vec3) -> None:
        """Shift every void centre by offset, in place.

        Args:
            offset: Three numbers, added to x, y and z.
        """
    def to_sky(self, cosmology: dict[str, Any]) -> None:
        """Convert the void centres to sky coordinates, in place.

        Args:
            cosmology: Dict of parameters: Omega_m (or Omega_b and Omega_cdm),
                and optionally Omega_k, Omega_r, w0 and wa; or omega_*, with h.
        """
    def to_cartesian(self, cosmology: dict[str, Any]) -> None:
        """Convert void centres on the sky to comoving Cartesian ones, in
        place.

        Args:
            cosmology: Dict of parameters: Omega_m (or Omega_b and Omega_cdm),
                and optionally Omega_k, Omega_r, w0 and wa; or omega_*, with h.
        """

@final
class CellLinkedList:
    """Items binned into cells by linked lists, inserted one at a time.

    Args:
        n_cells: Cells per side.
        box_length: Side length of the box.
        initial_capacity: Items to make room for up front.
        options: SIF_PBC_PERIODIC (default) or SIF_PBC_OPEN.
    """

    def __init__(self, n_cells: int, box_length: float,
                 initial_capacity: int = 1, options: int = 0) -> None: ...
    @property
    def n_cells(self) -> int:
        """Cells per side."""
    @property
    def total_cells(self) -> int:
        """Total number of cells"""
    @property
    def inv_cell_length(self) -> float:
        """Inverse of the cell length"""
    @property
    def capacity(self) -> int:
        """Capacity of the item array"""
    @property
    def periodic(self) -> bool:
        """True if out-of-box coordinates wrap, False if they clamp"""
    @property
    def head(self) -> NDArray[np.int32]:
        """1D NumPy array of head indices"""
    @property
    def next(self) -> NDArray[np.int32]:
        """1D NumPy array of next indices"""
    def ensure_capacity(self, required_capacity: int) -> None:
        """Grow the item array if needed.

        Args:
            required_capacity: Items the array must hold.
        """
    def insert(self, item_idx: int, cx: float, cy: float, cz: float) -> None:
        """Insert an item.

        Args:
            item_idx: Item index.
            cx, cy, cz: Item position.
        """

@final
class ChainMesh:
    """A particle field binned into cells of a periodic box.

    Args:
        n_cells: Cells per side.
        box_length: Side length of the box.
        field: Particle field; coordinates in [0, box_length).
        drop_indices: Release the index map after construction.
        consume_field: Build the mesh from the field's storage, leaving the
            field empty.
        canonical: Sort each cell by source index (deterministic order).
    """

    def __init__(self, n_cells: int, box_length: float, field: Field,
                 drop_indices: bool = False, consume_field: bool = False,
                 canonical: bool = True) -> None: ...
    @property
    def n_cells(self) -> int:
        """Number of cells"""
    @property
    def total_cells(self) -> int:
        """Total cells"""
    @property
    def box_length(self) -> float:
        """Box length"""
    @property
    def cell_length(self) -> float:
        """Cell length"""
    @property
    def n_particles(self) -> int:
        """Number of particles"""
    @property
    def x(self) -> _RealArray:
        """X coordinates"""
    @property
    def y(self) -> _RealArray:
        """Y coordinates"""
    @property
    def z(self) -> _RealArray:
        """Z coordinates"""
    @property
    def vx(self) -> _RealArray | None:
        """X velocities"""
    @property
    def vy(self) -> _RealArray | None:
        """Y velocities"""
    @property
    def vz(self) -> _RealArray | None:
        """Z velocities"""
    @property
    def weights(self) -> _RealArray | None:
        """Per-particle weights"""
    @property
    def original_indices(self) -> NDArray[np.uint64] | None:
        """Map from mesh order to field order, or None if dropped."""
    @property
    def cell_offsets(self) -> NDArray[np.uint64]:
        """Cell offsets"""

@final
class Field:
    """A particle field: positions, and optionally velocities and weights.

    Args:
        capacity: Particles to make room for up front.
    """

    def __init__(self, capacity: int = 0) -> None: ...
    @property
    def n_particles(self) -> int:
        """int: Number of particles."""
    @property
    def has_weights(self) -> bool:
        """bool: Whether the field carries per-particle weights."""
    @property
    def has_velocities(self) -> bool:
        """bool: Whether the field carries velocities."""
    @property
    def units(self) -> _Units:
        """str: 'cartesian', or 'sky' (right ascension and declination in
        degrees, and redshift, held in x, y, z).
        """
    @units.setter
    def units(self, value: _Units) -> None: ...
    @property
    def x(self) -> _RealArray:
        """ndarray: x positions, a read-only view."""
    @property
    def y(self) -> _RealArray:
        """ndarray: y positions, a read-only view."""
    @property
    def z(self) -> _RealArray:
        """ndarray: z positions, a read-only view."""
    @property
    def vx(self) -> _RealArray | None:
        """ndarray or None: x velocities, a read-only view."""
    @property
    def vy(self) -> _RealArray | None:
        """ndarray or None: y velocities, a read-only view."""
    @property
    def vz(self) -> _RealArray | None:
        """ndarray or None: z velocities, a read-only view."""
    @property
    def weights(self) -> _RealArray | None:
        """ndarray or None: Per-particle weights, a read-only view."""
    def to_numpy(self) -> _RealArray:
        """The field as one array, a copy.

        Returns:
            ndarray: (N, k) array with columns x, y, z, then vx, vy, vz and the
            weight when present.
        """
    def convert_sky_coordinates(self, cosmology: dict[str, Any]) -> None:
        """Convert sky coordinates to comoving Cartesian positions, in place.

        Args:
            cosmology: Dict of parameters: Omega_m (or Omega_b and Omega_cdm),
                and optionally Omega_k, Omega_r, w0 and wa; or omega_*, with h.
        """
    def translate(self, offset: _Vec3) -> None:
        """Shift every position by offset, in place.

        Args:
            offset: Three numbers, added to x, y and z.
        """
    def sort_morton(self) -> None:
        """Reorder the particles along a 3D Morton curve, in place."""
    def refresh_bounds(self) -> None:
        """Recompute the cached bounding box and centre."""

@final
class Grid:
    """A cubic grid of n_cells**3 cells over a periodic box.

    Args:
        n_cells: Cells per side.
        box_length: Side length of the box.
    """

    def __init__(self, n_cells: int, box_length: float) -> None: ...
    @property
    def n_cells(self) -> int:
        """Cells per side."""
    @property
    def total_cells(self) -> int:
        """Total number of cells."""
    @property
    def box_length(self) -> float:
        """Side length of the box."""
    @property
    def cell_length(self) -> float:
        """Side length of a cell."""
    @property
    def values(self) -> _RealArray:
        """Cell values, indexed [ix, iy, iz], a read-only view."""
    @property
    def content(self) -> Literal["density", "density-contrast"] | None:
        """What the cells hold: 'density', 'density-contrast', or None if
        nothing was assigned.
        """
    @property
    def assignment(self) -> Literal["ngp", "cic", "tsc", "pcs"] | None:
        """The assignment scheme ('ngp', 'cic', 'tsc' or 'pcs'), or None
        if unknown.
        """
    @property
    def interlaced(self) -> bool:
        """Whether the grid was assigned with interlace=True."""
    @property
    def shot_noise(self) -> float | None:
        """Poisson shot noise of the particles assigned, box volume * sum(w**2) /
        sum(w)**2, or None if unknown.
        """
    def assign_cic(self, field: Field) -> None:
        """Deposit a particle field onto the grid with cloud-in-cell assignment.

        Args:
            field: Particle field; coordinates in [0, box_length).
        """
    def assign(self, field: Field,
               scheme: Literal["ngp", "cic", "tsc", "pcs"] = "cic", *,
               interlace: bool = False) -> None:
        """Deposit a particle field onto the grid with a mass-assignment scheme.

        Args:
            field: Particle field; coordinates in [0, box_length).
            scheme: 'ngp', 'cic', 'tsc' or 'pcs'.
            interlace: Average with a deposit shifted by half a cell.
        """
    def assign_cic_tessellation(self, tessellation: Tessellation) -> None:
        """Deposit a Tessellation's samples onto the grid with cloud-in-cell
        assignment.

        Args:
            tessellation: Tessellation whose samples have not been consumed.
        """
    def to_density_contrast(self) -> None:
        """Convert the cells from density to density contrast, in place."""
    def to_numpy(self) -> _RealArray:
        """The cells as an array, a copy.

        Returns:
            ndarray: (n_cells, n_cells, n_cells) array, indexed [ix, iy, iz].
        """

@final
class PowerSpectrum(tuple[_RealArray, _RealArray]):
    """A tabulated power spectrum with its metadata.

    Behaves as the pair (k, pk): k, pk = ps, ps[0], len(ps) == 2.
    Quirk: type checkers take it for a tuple, but isinstance(ps, tuple)
    is False and tuple methods are missing.
    """

    @property
    def k(self) -> _RealArray:
        """ndarray: Wavenumbers, in h/Mpc or 1/Mpc (see units); read-only view."""
    @property
    def pk(self) -> _RealArray:
        """ndarray: P(k), (n_k,) at one redshift, (n_z, n_k) at several; read-only view."""
    @property
    def z(self) -> float | _RealArray:
        """float or ndarray: The redshift, or the redshifts of the rows of pk."""
    @property
    def n_modes(self) -> NDArray[np.uint64] | None:
        """ndarray or None: Modes averaged in each bin of k, with k and -k both
        counted; None if not measured. Read-only view.
        """
    @property
    def shot_noise(self) -> _RealArray | None:
        """ndarray or None: Poisson shot noise in each bin of k, not subtracted
        from pk; None if not measured or unknown. Read-only view.
        """
    @property
    def n_k(self) -> int:
        """int: Number of wavenumbers."""
    @property
    def n_z(self) -> int:
        """int: Number of redshifts."""
    @property
    def units(self) -> Literal["h", "physical"]:
        """str: 'h' (k in h/Mpc, P in (Mpc/h)^3) or 'physical' (1/Mpc, Mpc^3)."""
    @property
    def kind(self) -> str | None:
        """str or None: What the spectrum is, e.g. 'matter_linear'."""
    @property
    def species(self) -> str | None:
        """str or None: Which matter it is of: 'cb' or 'm'."""
    @property
    def backend(self) -> str | None:
        """str or None: The code that computed it."""
    @property
    def backend_version(self) -> str | None:
        """str or None: Its version."""
    @property
    def params(self) -> dict[str, int | float | str]:
        """dict: The cosmology it was computed with, a copy; what a cosmology
        argument takes.
        """

@final
class SizeFunction:
    """A void size function: number density of voids per radius bin,
    measured or modelled.
    """

    def __init__(self) -> None: ...
    @property
    def n_bins(self) -> int:
        """Number of radius bins."""
    @property
    def units(self) -> Literal["ln_r", "r"]:
        """'ln_r' for dn/dlnR, 'r' for dn/dR."""
    @property
    def source(self) -> Literal["box", "survey", "model"] | None:
        """'box', 'survey' or 'model'; None if the file it was read from does not
        say.
        """
    @property
    def join(self) -> Literal["independent", "inverted_phases"] | None:
        """Relation of the boxes or footprints measured as one volume:
        'independent' or 'inverted_phases'; None if not joined.
        """
    @property
    def n_boxes(self) -> int | None:
        """Number of boxes or survey footprints measured; None for a model or if
        unknown.
        """
    @property
    def volume(self) -> float | None:
        """Total volume of the boxes; None if not from boxes or unknown."""
    @property
    def r_edges(self) -> _RealArray:
        """Bin edges, n_bins + 1."""
    @property
    def r_centres(self) -> _RealArray:
        """Bin centres."""
    @property
    def values(self) -> _RealArray:
        """Number density of voids per bin, per unit of units."""
    @property
    def counts(self) -> NDArray[np.uint64] | None:
        """Number of voids per bin; None for a model."""
    @property
    def poisson_error(self) -> _RealArray | None:
        """Poisson error of values; None for a model."""
    @property
    def effective_volume(self) -> _RealArray | None:
        """Survey volume a void of each bin could be centred in, averaged over the
        bin; None if not from a survey.
        """
    @property
    def method(self) -> Literal["jackknife"] | None:
        """How the covariance was estimated: 'jackknife'; None without one."""
    @property
    def regions_per_side(self) -> int | None:
        """Regions along each side of a box; None for a survey or without a
        covariance.
        """
    @property
    def n_regions(self) -> int | None:
        """Regions the covariance was estimated from; None without one."""
    @property
    def region_counts(self) -> NDArray[np.uint64] | None:
        """Number of voids per region and bin, (n_regions, n_bins); None without a
        covariance.
        """
    @property
    def covariance(self) -> NDArray[np.float64] | None:
        """Covariance of values, (n_bins, n_bins); None if not computed."""
    @property
    def covariance_error(self) -> _RealArray | None:
        """Square root of the diagonal of covariance; None if not computed."""
    @property
    def domain(self) -> dict[str, bool | int | float | None] | None:
        """The emulator's domain report, or None if the emulator was not used."""
    @property
    def metadata(self) -> dict[str, int | float | str]:
        """dict: Named values describing the size function, a copy."""
    def set_metadata(self, key: str,
                     value: int | float | str | np.generic | None) -> None:
        """Set a named value of the size function.

        Args:
            key: Name, matched without regard to case.
            value: An int, float, bool (kept as 1 or 0) or str, or the NumPy
                scalar of one; None removes the key.
        """
    def inverse_covariance(self, bins: ArrayLike | slice | None,
                           hartlap: bool) -> NDArray[np.float64]:
        """Inverse of the covariance between the chosen bins.

        Args:
            bins: Bins to keep: indices, a slice or a boolean mask, each bin at
                most once; None for all.
            hartlap: Whether to multiply the inverse by the correction of
                Hartlap et al. (2007), (n_regions - n - 2) / (n_regions - 1) for
                n bins.

        Returns:
            ndarray: One row and one column per chosen bin, in their order.
        """

@final
class SizeFunctionSet:
    """Size functions measured on the same boxes, with the covariance
    between them. len(), indexing and iteration give each
    SizeFunction.
    """

    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: int, /) -> SizeFunction: ...
    def __iter__(self) -> Iterator[SizeFunction]: ...
    @property
    def covariance(self) -> NDArray[np.float64]:
        """Covariance of the bins of all the size functions, one after the other."""
    def cross_covariance(self, row: int, column: int) -> NDArray[np.float64]:
        """Covariance between the bins of two size functions of the set.

        Args:
            row: Index of the size function along the rows.
            column: Index of the size function along the columns.

        Returns:
            ndarray: One row per bin of the first, one column per bin of the
                second.
        """
    def inverse_covariance(self, bins: ArrayLike | slice | None,
                           hartlap: bool) -> NDArray[np.float64]:
        """Inverse of the covariance between the chosen bins.

        Args:
            bins: Rows of covariance to keep: indices, a slice or a boolean
                mask, each at most once; None for all.
            hartlap: Whether to multiply the inverse by the correction of
                Hartlap et al. (2007), (n_regions - n - 2) / (n_regions - 1) for
                n bins.

        Returns:
            ndarray: One row and one column per chosen bin, in their order.
        """

@final
class Tessellation:
    """Voronoi cell volumes of a tracer set, estimated by random sampling.

    Args:
        mesh: ChainMesh of the tracers.
        samples_per_tracer: Random samples per tracer.
        seed: Random seed.
        use_pbc: Whether the box is periodic.
    """

    def __init__(self, mesh: ChainMesh, samples_per_tracer: int = 32,
                 seed: int = 0, use_pbc: bool = True) -> None: ...
    @property
    def n_tracers(self) -> int:
        """Number of tracers."""
    @property
    def n_samples(self) -> int:
        """Number of samples."""
    @property
    def n_empty(self) -> int:
        """Number of tracers that received no sample."""
    @property
    def box_length(self) -> float:
        """Box length."""
    @property
    def sample_volume(self) -> float:
        """Volume of one sample."""
    @property
    def volumes(self) -> _RealArray:
        """Cell volume per tracer, in mesh order."""
    @property
    def consumed(self) -> bool:
        """True once mesh(consume=True) has taken the samples."""
    def mesh(self, n_cells: int, drop_indices: bool = True,
             consume: bool = False) -> ChainMesh:
        """Bin the samples into a ChainMesh.

        Args:
            n_cells: Cells per side.
            drop_indices: Release the index map.
            consume: Move the samples into the mesh instead of copying them.

        Returns:
            ChainMesh: The binned samples.
        """
