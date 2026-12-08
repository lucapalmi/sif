# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# The types of pysif.measure; see __init__.pyi.

"""Measurements from catalogues and density fields."""

from collections.abc import Sequence
from typing import Literal, final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import (Catalogue, ChainMesh, Field, Grid, SizeFunction, _RealArray,
               _Vec3)

_Shuffle = Literal["none", "phases", "gaussian"]
_Window = Literal["top_hat", "gaussian"]
_Deconvolution = Literal["full", "aliasing", "none"]

def size_function_catalogue(catalogue: Catalogue, box_length: float,
                            n_bins: int, bins: Literal["ln", "linear"] = "ln",
                            r_min: float = 0.0,
                            r_max: float = 0.0) -> SizeFunction:
    """Void size function of a catalogue.

    Args:
        catalogue: Catalogue.
        box_length: Side length of the box.
        n_bins: Number of radius bins.
        bins: 'ln' (default) for bins uniform in ln R, 'linear' for
            uniform in R.
        r_min: Smallest radius; 0 or less for the catalogue's smallest.
        r_max: Largest radius; 0 or less for the catalogue's largest.

    Returns:
        SizeFunction: The size function.
    """

def size_function_survey(catalogue: Catalogue, random_mesh: ChainMesh,
                         grid: Grid, n_bins: int, min_footprint: float,
                         subcell: int = 2,
                         bins: Literal["ln", "linear"] = "ln",
                         r_min: float = 0.0,
                         r_max: float = 0.0) -> SizeFunction:
    """Void size function of a survey catalogue: voids with at least
    min_footprint inside the footprint, each weighted by the effective
    volume at its radius.

    Args:
        catalogue: Catalogue from the survey finder, with footprints.
        random_mesh: ChainMesh of the randoms, as given to the survey finder.
        grid: The Grid the survey finder ran on; only its geometry is read.
        n_bins: Number of radius bins.
        min_footprint: Smallest footprint a void is kept with, 0 to 1.
        subcell: Void centres tried per cell along each axis for the
            effective volume, 1 to 8; the cost grows as its cube.
        bins: 'ln' (default) for bins uniform in ln R, 'linear' for
            uniform in R.
        r_min: Smallest radius; 0 or less for the kept voids' smallest.
        r_max: Largest radius; 0 or less for the kept voids' largest.

    Returns:
        SizeFunction: The size function.
    """

def size_function_combine(
        vsfs: Sequence[SizeFunction], master_bins: int,
        domains: Sequence[tuple[float, float]] | None = None,
        method: Literal["mean", "median", "stitch"] = "mean",
        bin: Literal["ln", "linear"] = "ln") -> SizeFunction:
    """Merges several size functions onto one radius grid.

    Args:
        vsfs: SizeFunctions, all with the same binning convention.
        master_bins: Number of radius bins of the result.
        domains: Radius range (r_min, r_max) of each input; None for their full
            ranges.
        method: 'mean' (default), 'median' or 'stitch'.
        bin: Binning convention of the inputs, 'ln' (default) or 'linear'.

    Returns:
        SizeFunction: The merged size function.
    """

def survey_volume(randoms: Field, observer: _Vec3 | None = None) -> float:
    """Comoving volume of a survey footprint from its randoms.

    Args:
        randoms: Field of the randoms, in Cartesian coordinates.
        observer: Observer position; None for the origin.

    Returns:
        float: Volume, in the cube of the position units.
    """

def survey_effective_volume(random_mesh: ChainMesh, grid: Grid,
                            radii: ArrayLike,
                            min_footprint: float,
                            subcell: int = 2) -> _RealArray:
    """Effective volume of a survey for voids of each radius: the observed
    cells whose sphere has at least min_footprint of its volume inside the
    footprint.

    Args:
        random_mesh: ChainMesh of the randoms, as given to the survey finder.
        grid: The Grid the survey finder ran on; only its geometry is read.
        radii: Void radii, positive, below the survey box's padding.
        min_footprint: Smallest footprint a void is kept with, 0 to 1.
        subcell: Void centres tried per cell along each axis, 1 to 8; the
            cost grows as its cube.

    Returns:
        ndarray: One volume per radius, in the cube of the position units.
    """

def profiles(catalogue: Catalogue, mesh: ChainMesh, n_bins: int,
             ext: float = 5.0, compute_velocity: bool = False,
             use_pbc: bool = True, differential: bool = False,
             weighted_velocity: bool = False) -> Profiles:
    """Stacked radial profiles of the voids of a catalogue.

    Args:
        catalogue: Voids.
        mesh: ChainMesh of all the tracers; with velocities if
            compute_velocity.
        n_bins: Radial bins per profile.
        ext: Outer edge, in units of the void radius; 0 or less for 5.
        compute_velocity: Also compute radial velocity profiles.
        use_pbc: Periodic box.
        differential: Shell contrasts instead of enclosed contrasts.
        weighted_velocity: Weight velocities by the tracer weights.

    Returns:
        Profiles: The profiles.
    """

def profiles_suggest_mesh_cells(n_particles: int) -> int:
    """ChainMesh resolution for profiles().

    Args:
        n_particles: Number of tracers.

    Returns:
        int: Cells per side.
    """

def delta_distribution_grid(grid: Grid, radii: ArrayLike, n_bins: int,
                            delta_min: float, delta_max: float,
                            shuffle: _Shuffle = "none",
                            window: _Window = "top_hat", seed: int = 0,
                            keep_cic_window: bool = False, *,
                            deconvolution: _Deconvolution = "full"
                            ) -> DeltaDistribution:
    """PDF of the smoothed density contrast of a grid.

    Requires pysif.system_init().

    Args:
        grid: Density contrast grid.
        radii: Smoothing radii, from 2 cell lengths to half the box.
        n_bins: Histogram bins per radius.
        delta_min: Lower edge of the histogram.
        delta_max: Upper edge of the histogram.
        shuffle: Phase shuffle: 'none' (default), 'phases' or 'gaussian'.
        window: 'top_hat' (default) or 'gaussian'.
        seed: Seed of the phase shuffle.
        keep_cic_window: Skip the assignment-window deconvolution; same as
            deconvolution='none'.
        deconvolution: Assignment-window deconvolution: 'full' (default),
            'aliasing' or 'none'.

    Returns:
        DeltaDistribution: One PDF per radius.
    """

def delta_moments_grid(grid: Grid, radii: ArrayLike, order: int,
                       shuffle: _Shuffle = "none",
                       window: _Window = "top_hat", n_tracers: int = 0,
                       seed: int = 0, keep_cic_window: bool = False, *,
                       deconvolution: _Deconvolution = "full"
                       ) -> DeltaMoments:
    """Spectral moments of a density contrast grid.

    Requires pysif.system_init().

    Args:
        grid: Density contrast grid.
        radii: Smoothing radii, from 2 cell lengths to half the box.
        order: Highest moment order.
        shuffle: Phase shuffle: 'none' (default), 'phases' or 'gaussian'.
        window: 'top_hat' (default) or 'gaussian'.
        n_tracers: Tracer count, for the shot-noise subtraction; 0 for none.
        seed: Seed of the phase shuffle.
        keep_cic_window: Skip the assignment-window deconvolution; same as
            deconvolution='none'.
        deconvolution: Assignment-window deconvolution: 'full' (default),
            'aliasing' or 'none'.

    Returns:
        DeltaMoments: The moments at every radius.
    """

@final
class Profiles:
    """Stacked radial profiles of voids, one row per void. Returned by
    pysif.measure.profiles(); not constructed directly.
    """

    def __init__(self) -> None: ...
    @property
    def has_density(self) -> bool:
        """True if density profiles were computed"""
    @property
    def has_velocity(self) -> bool:
        """True if velocity profiles were computed"""
    @property
    def n_voids(self) -> int:
        """Number of voids"""
    @property
    def n_bins(self) -> int:
        """Number of radial bins"""
    @property
    def ext(self) -> float:
        """Outer edge, in units of the void radius"""
    @property
    def differential(self) -> bool | None:
        """True for shell contrasts, False for enclosed contrasts; None
        without densities
        """
    @property
    def r_edges(self) -> _RealArray:
        """Bin edges, in units of the void radius"""
    @property
    def r_bins(self) -> _RealArray | None:
        """Radius of each density bin, in units of the void radius: outer
        edge if cumulative, centre if differential; None without densities
        """
    @property
    def density(self) -> _RealArray | None:
        """Density profiles, (n_voids, n_bins)"""
    @property
    def velocity(self) -> _RealArray | None:
        """Radial velocity profiles, (n_voids, n_bins)"""


@final
class DeltaDistribution:
    """One-point PDF of the smoothed density contrast, one row per smoothing
    radius.
    """

    def __init__(self) -> None: ...
    @property
    def n_radii(self) -> int:
        """Number of smoothing radii"""
    @property
    def n_bins(self) -> int:
        """Number of delta bins"""
    @property
    def n_samples(self) -> int:
        """Grid cells sampled per radius"""
    @property
    def radii(self) -> _RealArray:
        """1D array of smoothing radii"""
    @property
    def delta_edges(self) -> _RealArray:
        """1D array of delta bin edges"""
    @property
    def delta_centres(self) -> _RealArray:
        """1D array of delta bin centres"""
    @property
    def distributions(self) -> _RealArray:
        """2D array of delta PDFs, one row per radius"""


@final
class DeltaMoments:
    """Spectral moments sigma_0..sigma_order at several smoothing radii."""

    def __init__(self) -> None: ...
    @property
    def n_radii(self) -> int:
        """Number of smoothing radii"""
    @property
    def order(self) -> int:
        """Highest moment order computed"""
    @property
    def n_moments(self) -> int:
        """order + 1"""
    @property
    def radii(self) -> _RealArray:
        """1D array of smoothing radii"""
    @property
    def sigma(self) -> _RealArray:
        """(n_moments, n_radii) array; sigma[j] is sigma_j across radii."""
    @property
    def high_k_fraction(self) -> _RealArray:
        """(n_moments, n_radii) fraction of each moment from the top half
        of the k range.
        """
    @property
    def offsets(self) -> NDArray[np.uint32]:
        """n_moments + 1 offsets into the flat C arrays."""
    @property
    def gamma(self) -> _RealArray:
        """Spectral parameter sigma_1^2 / (sigma_0 sigma_2); order >= 2."""
    @property
    def r_star(self) -> _RealArray:
        """Coherence scale sqrt(3) sigma_1 / sigma_2; order >= 2."""
    def moment(self, order: int, /) -> _RealArray:
        """sigma_order across radii, a read-only view.

        Args:
            order: Moment order, at most the highest computed.

        Returns:
            ndarray: sigma_order at each radius.
        """
