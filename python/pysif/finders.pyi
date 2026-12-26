# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# The types of pysif.finders; see __init__.pyi.

"""Void finders."""

from os import PathLike
from typing import Any, Literal

from numpy.typing import ArrayLike

from . import Catalogue, ChainMesh, Field, Grid, _RealArray, _Vec3

_Path = str | bytes | PathLike[str] | PathLike[bytes]
_Variant = Literal["excursion-set", "lagrangian-excursion-set"]
_OverlapRadius = Literal["eulerian", "lagrangian"]
_Ordering = Literal["legacy", "fast", "radius"]
_OverlapRule = Literal["refuse", "displace", "max-volume"]
_Deconvolution = Literal["full", "aliasing", "none"]
_Seeds = Literal["cells", "minima"]
_RefineCentres = Literal["none", "newton", "hill"]

def exodus(grid: Grid, mesh: ChainMesh, radii: ArrayLike, threshold: float,
           variant: _Variant = "excursion-set", *,
           checkpoint: _Path | None = None, prior: Catalogue | None = None,
           keep_checkpoint: bool = False,
           save_memory: bool = False,
               radii_errors: bool = True) -> Catalogue:
    """Exodus void finder on a periodic box.

    Args:
        grid: Density contrast Grid; smoothed in place and restored.
        mesh: ChainMesh of the tracers, over the same box.
        radii: Radius ladder, positive.
        threshold: Density contrast threshold, in (-1, 0).
        variant: 'excursion-set' (default) or 'lagrangian-excursion-set'.
        checkpoint: Checkpoint file, resumed if it exists; None for an
            automatic name.
        prior: Catalogue of voids to start from, in the caller's frame; None for
            none.
        keep_checkpoint: Keep the checkpoint after a successful run.
        save_memory: Keep the grid in a scratch file, halving the memory.
        radii_errors: Measure the errors of the radii.

    Returns:
        Catalogue: The voids, prior voids first.
    """

def exodus_raw(grid: Grid, mesh: ChainMesh, radii: ArrayLike,
               threshold: float, overlap_fraction: float = 0.0, *,
               overlap_radius: _OverlapRadius = "eulerian",
               ordering: _Ordering = "legacy",
               seeds: _Seeds = "cells",
               refine_centres: _RefineCentres | None = "none",
               overlap_rule: _OverlapRule = "refuse",
               deconvolution: _Deconvolution = "full",
               consume_grid: bool = False,
               checkpoint: _Path | Literal[False] | None = None,
               prior: Catalogue | None = None, keep_checkpoint: bool = False,
               save_memory: bool = False,
               radii_errors: bool = True) -> Catalogue:
    """Exodus void finder on a periodic box, with every setting explicit.

    Args:
        grid: Density contrast Grid; smoothed in place and restored.
        mesh: ChainMesh of the tracers, over the same box.
        radii: Radius ladder, positive.
        threshold: Density contrast threshold, in (-1, 0).
        overlap_fraction: Allowed overlap, as a fraction of the smaller radius,
            in [0, 1].
        overlap_radius: Radii the overlap is tested on: 'eulerian' (default) or
            'lagrangian'.
        ordering: Acceptance order: 'legacy' (default) or 'fast' by depth,
            or 'radius'.
        seeds: Candidates: 'cells' (default) or 'minima'.
        refine_centres: Centre placement: 'none' (default),
            'newton' or 'hill'.
        overlap_rule: Collision rule: 'refuse' (default), 'displace' or
            'max-volume'.
        deconvolution: Assignment-window deconvolution: 'full' (default),
            'aliasing' or 'none'.
        consume_grid: Do not restore the grid.
        checkpoint: Checkpoint file, resumed if it exists; None for an
            automatic name; False for no checkpoint.
        prior: Catalogue of voids to start from, in the caller's frame; None for
            none.
        keep_checkpoint: Keep the checkpoint after a successful run.
        save_memory: Keep the grid in a scratch file, halving the memory.
        radii_errors: Measure the errors of the radii.

    Returns:
        Catalogue: The voids, prior voids first.
    """

def exodus_survey(data_grid: Grid, random_grid: Grid, data_mesh: ChainMesh,
                  random_mesh: ChainMesh, offset: _Vec3, radii: ArrayLike,
                  threshold: float,
                  variant: _Variant = "excursion-set", *,
                  checkpoint: _Path | None = None,
                  prior: Catalogue | None = None,
                  keep_checkpoint: bool = False,
                  save_memory: bool = False,
                  radii_errors: bool = True) -> Catalogue:
    """Exodus void finder on a survey.

    Args:
        data_grid: Density Grid of the data (not a contrast); smoothed in place
            and restored.
        random_grid: Density Grid of the randoms, on the same cells.
        data_mesh: ChainMesh of the data, over the same box.
        random_mesh: ChainMesh of the randoms, over the same box.
        offset: Offset from survey_box(), 3 values; None for none.
        radii: Radius ladder, positive.
        threshold: Density contrast threshold, in (-1, 0).
        variant: 'excursion-set' (default) or 'lagrangian-excursion-set'.
        checkpoint: Checkpoint file, resumed if it exists; None for an
            automatic name.
        prior: Catalogue of voids to start from, in the caller's frame; None for
            none.
        keep_checkpoint: Keep the checkpoint after a successful run.
        save_memory: Keep the grid in a scratch file, halving the memory.
        radii_errors: Measure the errors of the radii.

    Returns:
        Catalogue: The voids, with footprint columns, in the caller's frame,
        prior voids first.
    """

def exodus_survey_raw(data_grid: Grid, random_grid: Grid,
                      data_mesh: ChainMesh, random_mesh: ChainMesh,
                      offset: _Vec3, radii: ArrayLike, threshold: float,
                      overlap_fraction: float = 0.0, *,
                      overlap_radius: _OverlapRadius = "eulerian",
                      ordering: _Ordering = "legacy",
                      seeds: _Seeds = "cells",
                      refine_centres: _RefineCentres | None = "none",
                      overlap_rule: _OverlapRule = "refuse",
                      deconvolution: _Deconvolution = "full",
                      consume_grid: bool = False,
                      checkpoint: _Path | Literal[False] | None = None,
                      prior: Catalogue | None = None,
                      keep_checkpoint: bool = False,
                      save_memory: bool = False,
                      radii_errors: bool = True) -> Catalogue:
    """Exodus void finder on a survey, with every setting explicit.

    Args:
        data_grid: Density Grid of the data (not a contrast); smoothed in place
            and restored.
        random_grid: Density Grid of the randoms, on the same cells.
        data_mesh: ChainMesh of the data, over the same box.
        random_mesh: ChainMesh of the randoms, over the same box.
        offset: Offset from survey_box(), 3 values; None for none.
        radii: Radius ladder, positive.
        threshold: Density contrast threshold, in (-1, 0).
        overlap_fraction: Allowed overlap, as a fraction of the smaller radius,
            in [0, 1].
        overlap_radius: Radii the overlap is tested on: 'eulerian' (default) or
            'lagrangian'.
        ordering: Acceptance order: 'legacy' (default) or 'fast' by depth,
            or 'radius'.
        seeds: Candidates: 'cells' (default) or 'minima'.
        refine_centres: Centre placement: 'none' (default),
            'newton' or 'hill'.
        overlap_rule: Collision rule: 'refuse' (default), 'displace' or
            'max-volume'.
        deconvolution: Assignment-window deconvolution: 'full' (default),
            'aliasing' or 'none'.
        consume_grid: Do not restore the grids.
        checkpoint: Checkpoint file, resumed if it exists; None for an
            automatic name; False for no checkpoint.
        prior: Catalogue of voids to start from, in the caller's frame; None for
            none.
        keep_checkpoint: Keep the checkpoint after a successful run.
        save_memory: Keep the grid in a scratch file, halving the memory.
        radii_errors: Measure the errors of the radii.

    Returns:
        Catalogue: The voids, with footprint columns, in the caller's frame,
        prior voids first.
    """

def read_checkpoint(path: _Path) -> tuple[Catalogue, dict[str, Any]]:
    """Reads an exodus checkpoint.

    Args:
        path: Checkpoint file, str or os.PathLike.

    Returns:
        tuple: (Catalogue, dict). The voids found so far, in the caller's frame,
        and the run's settings and progress.
    """

def survey_box(data: Field, randoms: Field,
               radii: ArrayLike) -> tuple[_RealArray, float]:
    """Box and offset for exodus_survey().

    Args:
        data: Field of the data, in Cartesian coordinates.
        randoms: Field of the randoms, in the same frame.
        radii: Radius ladder of the run, positive.

    Returns:
        tuple: (offset, box_length). offset, 3 values, is to be added to every
        position.
    """

def spherical(grid: Grid, radii: ArrayLike, threshold: float,
              overlap_fraction: float = 0.0, consume_grid: bool = False, *,
              deconvolution: _Deconvolution = "full") -> Catalogue:
    """Spherical void finder on a periodic box.

    Args:
        grid: Density contrast Grid; smoothed in place and restored.
        radii: Radius ladder, positive.
        threshold: Density contrast threshold, in (-1, 0).
        overlap_fraction: Allowed overlap, as a fraction of the smaller radius,
            in [0, 1].
        consume_grid: Do not restore the grid.
        deconvolution: Assignment-window deconvolution: 'full' (default),
            'aliasing' or 'none'.

    Returns:
        Catalogue: The voids.
    """

def fft_cells(n: int) -> int:
    """Smallest grid size at least n that FFTW transforms fast: even, with no
    prime factor above 7 but for at most one 11 or 13.

    Args:
        n: Cells per side wanted, positive.

    Returns:
        int: Cells per side.
    """

def grid_cells_from_size(n_particles: int, box_length: float,
                         cell_size: float,
                         units: Literal["mps", "physical"] = "mps",
                         volume: float | None = None) -> int:
    """Grid resolution for a given cell size: the smallest fft_cells() size
    whose cells are no larger than cell_size.

    Args:
        n_particles: Number of tracers; read only for units="mps".
        box_length: Side length of the box.
        cell_size: Cell size, in units, positive.
        units: "mps" (default) for mean tracer separations, "physical" for box
            units.
        volume: Volume the tracers occupy; None for the whole box. Read only for
            units="mps".

    Returns:
        int: Cells per side.
    """

def suggest_mesh_cells(n_particles: int, box_length: float,
                       max_radius: float = 0.0,
                       volume: float | None = None) -> int:
    """ChainMesh resolution for the exodus finder.

    Args:
        n_particles: Number of tracers.
        box_length: Side length of the box.
        max_radius: Largest radius of the ladder; 0 to ignore.
        volume: Volume the tracers occupy; None for the whole box.

    Returns:
        int: Cells per side.
    """
