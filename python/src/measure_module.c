/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#define Py_MODULE_HEAD_UNIFIED
#include "measure/py_delta.h"
#include "measure/py_power_spectrum.h"
#include "measure/py_profiles.h"
#include "measure/py_radii_errors.h"
#include "measure/py_size_function.h"
#include "measure/py_survey_volume.h"
#include "structures/py_delta_distribution.h"
#include "structures/py_delta_moments.h"

static PyMethodDef measure_methods[] = {
  {"size_function_bins", (PyCFunction)py_sif_size_function_bins,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_bins(start, stop, n_bins=None, *, bin_size=None, "
    "scale='ln')\n"
    "--\n\n"
    "Edges of radius bins covering [start, stop], from either the number of\n"
    "bins or their size.\n\n"
    "Args:\n"
    "    start: Smallest radius, the first edge.\n"
    "    stop: Largest radius. The last edge with n_bins; with bin_size, the\n"
    "        last edge is the first at or past it.\n"
    "    n_bins: Number of bins.\n"
    "    bin_size: Size of each bin, in ln R or in R after scale.\n"
    "    scale: 'ln' (default) for bins uniform in ln R, 'linear' for\n"
    "        uniform in R.\n\n"
    "Returns:\n"
    "    numpy.ndarray: The edges, one more than the bins."},

  {"size_function_poisson", (PyCFunction)py_sif_size_function_poisson,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_poisson(catalogues, box_length, r_edges, *, units, "
    "join=None)\n"
    "--\n\n"
    "Void size function of a periodic box, or of several measured as one\n"
    "volume, with Poisson errors.\n\n"
    "Args:\n"
    "    catalogues: Catalogue, or with join a list of them, one per box.\n"
    "    box_length: Side length of each box.\n"
    "    r_edges: Bin edges, increasing. A void at the last one is inside.\n"
    "    units: 'ln_r' for dn/dlnR, 'r' for dn/dR.\n"
    "    join: How the boxes are related: 'independent', or\n"
    "        'inverted_phases' for a pair with inverted phases.\n\n"
    "Returns:\n"
    "    SizeFunction: The size function."},

  {"size_function_covariance", (PyCFunction)py_sif_size_function_covariance,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_covariance(catalogues, box_length, r_edges, "
    "regions_per_side, *, units, join=None)\n"
    "--\n\n"
    "size_function_poisson() with the covariance of the bins, and between\n"
    "size functions of the same boxes, from a delete-one jackknife over\n"
    "equal cubic regions.\n\n"
    "Args:\n"
    "    catalogues: Catalogue for one size function, or a list for several,\n"
    "        such as different thresholds. With join, a list of boxes stands\n"
    "        in place of each Catalogue.\n"
    "    box_length: Side length of each box.\n"
    "    r_edges: Bin edges, increasing: one array for every size function,\n"
    "        or a list with one for each.\n"
    "    regions_per_side: Regions along each side of a box.\n"
    "    units: 'ln_r' for dn/dlnR, 'r' for dn/dR.\n"
    "    join: How the boxes are related: 'independent', or\n"
    "        'inverted_phases' for a pair with inverted phases, whose same\n"
    "        region counts as one.\n\n"
    "Returns:\n"
    "    SizeFunction or SizeFunctionSet: A set for several size functions."},

  {"size_function_survey_poisson",
    (PyCFunction)py_sif_size_function_survey_poisson,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_survey_poisson(catalogues, random_mesh, grid, offset, "
    "r_edges, min_footprint, *, units, join=None, n_centres=100000)\n"
    "--\n\n"
    "Void size function of a survey, or of several footprints measured as\n"
    "one, with Poisson errors: voids with at least min_footprint of their\n"
    "sphere observed, each weighted by the inverse of the effective volume\n"
    "at its radius.\n\n"
    "Args:\n"
    "    catalogues: Catalogue from the survey finder, or with join a list of\n"
    "        them, one per footprint. random_mesh, grid and offset are then\n"
    "        lists too.\n"
    "    random_mesh: ChainMesh of the randoms, as given to the survey "
    "finder.\n"
    "    grid: Either of the finder's Grids; only its geometry is read.\n"
    "    offset: Offset from survey_box(), 3 values; None for none.\n"
    "    r_edges: Bin edges, increasing. A void at the last one is inside.\n"
    "    min_footprint: Smallest footprint a void is kept with, 0 to 1.\n"
    "    units: 'ln_r' for dn/dlnR, 'r' for dn/dR.\n"
    "    join: 'independent' to measure several footprints as one.\n"
    "    n_centres: Void centres tried in each footprint for the effective\n"
    "        volume.\n\n"
    "Returns:\n"
    "    SizeFunction: The size function."},

  {"size_function_survey_covariance",
    (PyCFunction)py_sif_size_function_survey_covariance,
    METH_VARARGS | METH_KEYWORDS,
    "size_function_survey_covariance(catalogues, random_mesh, grid, offset, "
    "r_edges, min_footprint, n_regions, *, units, join=None, observer=None, "
    "n_centres=300000)\n"
    "--\n\n"
    "size_function_survey_poisson() with the covariance of the bins, and\n"
    "between size functions of the same footprints, from a delete-one\n"
    "jackknife over patches of sky of equal observed volume.\n\n"
    "Args:\n"
    "    catalogues: Catalogue for one size function, or a list for several,\n"
    "        such as different thresholds. With join, a list with one per\n"
    "        footprint stands in place of each Catalogue, and random_mesh,\n"
    "        grid and offset are lists too.\n"
    "    random_mesh: ChainMesh of the randoms, as given to the survey "
    "finder.\n"
    "    grid: Either of the finder's Grids; only its geometry is read.\n"
    "    offset: Offset from survey_box(), 3 values; None for none.\n"
    "    r_edges: Bin edges, increasing: one array for every size function,\n"
    "        or a list with one for each.\n"
    "    min_footprint: Smallest footprint a void is kept with, 0 to 1.\n"
    "    n_regions: Number of patches in all, shared among the footprints by\n"
    "        volume.\n"
    "    units: 'ln_r' for dn/dlnR, 'r' for dn/dR.\n"
    "    join: 'independent' to measure several footprints as one.\n"
    "    observer: Observer position, in the catalogues' frame; None for the\n"
    "        origin.\n"
    "    n_centres: Void centres tried in each footprint for the effective\n"
    "        volume, at least 100 per patch. Their noise is in the "
    "covariance:\n"
    "        use several times the number of voids.\n\n"
    "Returns:\n"
    "    SizeFunction or SizeFunctionSet: A set for several size functions."},

  {"radii_errors", (PyCFunction)py_sif_radii_errors,
    METH_VARARGS | METH_KEYWORDS,
    "radii_errors(catalogue, mesh, threshold)\n"
    "--\n\n"
    "Fills Catalogue.radii_errors for voids found in a periodic box: half\n"
    "the range of radii around each void's at which the tracers inside are\n"
    "within their Poisson noise of the threshold.\n\n"
    "Args:\n"
    "    catalogue: Catalogue with the radii that enclose the threshold, as\n"
    "        from exodus().\n"
    "    mesh: ChainMesh of the tracers.\n"
    "    threshold: Density contrast threshold of the voids, in (-1, 0)."},

  {"radii_errors_survey", (PyCFunction)py_sif_radii_errors_survey,
    METH_VARARGS | METH_KEYWORDS,
    "radii_errors_survey(catalogue, data_mesh, random_mesh, offset, "
    "threshold)\n"
    "--\n\n"
    "Fills Catalogue.radii_errors for voids found in a survey, as\n"
    "radii_errors() against the randoms.\n\n"
    "Args:\n"
    "    catalogue: Catalogue in the frame exodus_survey() returned it in.\n"
    "    data_mesh: ChainMesh of the data, as given to exodus_survey().\n"
    "    random_mesh: ChainMesh of the randoms, over the same box.\n"
    "    offset: Offset from survey_box(), 3 values.\n"
    "    threshold: Density contrast threshold of the voids, in (-1, 0)."},

  {"survey_volume", (PyCFunction)py_sif_survey_volume,
    METH_VARARGS | METH_KEYWORDS,
    "survey_volume(randoms, observer=None)\n"
    "--\n\n"
    "Comoving volume of a survey footprint from its randoms.\n\n"
    "Args:\n"
    "    randoms: Field of the randoms, in Cartesian coordinates.\n"
    "    observer: Observer position; None for the origin.\n\n"
    "Returns:\n"
    "    float: Volume, in the cube of the position units."},

  {"survey_effective_volume", (PyCFunction)py_sif_survey_effective_volume,
    METH_VARARGS | METH_KEYWORDS,
    "survey_effective_volume(random_mesh, grid, radii, min_footprint, "
    "n_centres=100000, *, on_nodes=False)\n"
    "--\n\n"
    "Effective volume of a survey for voids of each radius: the observed\n"
    "cells whose sphere has at least min_footprint of its volume inside the\n"
    "footprint.\n\n"
    "Args:\n"
    "    random_mesh: ChainMesh of the randoms, as given to the survey "
    "finder.\n"
    "    grid: The Grid the survey finder ran on; only its geometry is read.\n"
    "    radii: Void radii, positive.\n"
    "    min_footprint: Smallest footprint a void is kept with, 0 to 1.\n"
    "    n_centres: Void centres tried: the relative error is\n"
    "        sqrt((1 - p) / (p n_centres)) for a share p of them kept.\n"
    "    on_nodes: Whether voids sit on the grid nodes, as those the finder\n"
    "        did not refine, or anywhere.\n\n"
    "Returns:\n"
    "    ndarray: One volume per radius, in the cube of the position units."},

  {"profiles", (PyCFunction)py_sif_profiles, METH_VARARGS | METH_KEYWORDS,
    "profiles(catalogue, mesh, n_bins, ext=5.0, compute_velocity=False, "
    "use_pbc=True, differential=False, weighted_velocity=False)\n"
    "--\n\n"
    "Stacked radial profiles of the voids of a catalogue.\n\n"
    "Args:\n"
    "    catalogue: Voids.\n"
    "    mesh: ChainMesh of all the tracers; with velocities if\n"
    "        compute_velocity.\n"
    "    n_bins: Radial bins per profile.\n"
    "    ext: Outer edge, in units of the void radius; 0 or less for 5.\n"
    "    compute_velocity: Also compute radial velocity profiles.\n"
    "    use_pbc: Periodic box.\n"
    "    differential: Shell contrasts instead of enclosed contrasts.\n"
    "    weighted_velocity: Weight velocities by the tracer weights.\n\n"
    "Returns:\n"
    "    Profiles: The profiles."},

  {"profiles_suggest_mesh_cells",
    (PyCFunction)py_sif_profiles_suggest_mesh_cells,
    METH_VARARGS | METH_KEYWORDS,
    "profiles_suggest_mesh_cells(n_particles)\n"
    "--\n\n"
    "ChainMesh resolution for profiles().\n\n"
    "Args:\n"
    "    n_particles: Number of tracers.\n\n"
    "Returns:\n"
    "    int: Cells per side."},

  {"power_spectrum", (PyCFunction)py_sif_power_spectrum_grid,
    METH_VARARGS | METH_KEYWORDS,
    "power_spectrum(grid, k_edges=None, *, z, units, deconvolution='full')\n"
    "--\n\n"
    "Power spectrum of a density grid over a periodic box: the mean P of the\n"
    "modes of each bin, at their mean k. The shot noise is not subtracted.\n\n"
    "Args:\n"
    "    grid: Density or density contrast grid.\n"
    "    k_edges: Bin edges, increasing, up to the Nyquist wavenumber\n"
    "        pi / cell_length, each bin with a mode in it. None for bins one\n"
    "        fundamental mode wide, 2 pi / box_length, up to Nyquist.\n"
    "    z: Redshift of the grid, kept with the result.\n"
    "    units: Units of the box: 'h' for Mpc/h, 'physical' for Mpc.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default) or\n"
    "        'none'.\n\n"
    "Returns:\n"
    "    PowerSpectrum: The power spectrum, of kind 'measured', with n_modes\n"
    "    and shot_noise."},

  {"delta_distribution_grid", (PyCFunction)py_sif_delta_distribution_grid,
    METH_VARARGS | METH_KEYWORDS,
    "delta_distribution_grid(grid, radii, n_bins, delta_min, delta_max, "
    "shuffle='none', window='top_hat', seed=0, keep_cic_window=False, *, "
    "deconvolution='full')\n"
    "--\n\n"
    "PDF of the smoothed density contrast of a grid.\n\n"
    "Args:\n"
    "    grid: Density contrast grid.\n"
    "    radii: Smoothing radii, from 2 cell lengths to half the box.\n"
    "    n_bins: Histogram bins per radius.\n"
    "    delta_min: Lower edge of the histogram.\n"
    "    delta_max: Upper edge of the histogram.\n"
    "    shuffle: Phase shuffle: 'none' (default), 'phases' or 'gaussian'.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n"
    "    seed: Seed of the phase shuffle.\n"
    "    keep_cic_window: Skip the assignment-window deconvolution; same as\n"
    "        deconvolution='none'.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default),\n"
    "        'aliasing' or 'none'.\n\n"
    "Returns:\n"
    "    DeltaDistribution: One PDF per radius."},

  {"delta_moments_grid", (PyCFunction)py_sif_delta_moments_grid,
    METH_VARARGS | METH_KEYWORDS,
    "delta_moments_grid(grid, radii, order, shuffle='none', "
    "window='top_hat', n_tracers=0, seed=0, keep_cic_window=False, *, "
    "deconvolution='full')\n"
    "--\n\n"
    "Spectral moments of a density contrast grid.\n\n"
    "Args:\n"
    "    grid: Density contrast grid.\n"
    "    radii: Smoothing radii, from 2 cell lengths to half the box.\n"
    "    order: Highest moment order.\n"
    "    shuffle: Phase shuffle: 'none' (default), 'phases' or 'gaussian'.\n"
    "    window: 'top_hat' (default) or 'gaussian'.\n"
    "    n_tracers: Tracer count, for the shot-noise subtraction; 0 for none.\n"
    "    seed: Seed of the phase shuffle.\n"
    "    keep_cic_window: Skip the assignment-window deconvolution; same as\n"
    "        deconvolution='none'.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default),\n"
    "        'aliasing' or 'none'.\n\n"
    "Returns:\n"
    "    DeltaMoments: The moments at every radius."},

  {NULL, NULL, 0, NULL}};

static struct PyModuleDef measure_module = {PyModuleDef_HEAD_INIT,
  .m_name = "pysif.measure",
  .m_doc =
    "Measurements from catalogues and density fields.",
  .m_size = -1, .m_methods = measure_methods};

/* The containers measure's functions return; pysif.model's
 * delta_moments_pk() returns a DeltaMoments too. */
static const struct {
  const char* name;
  PyTypeObject* type;
} MEASURE_TYPES[] = {
  {"DeltaDistribution", &sifDeltaDistributionType},
  {"DeltaMoments", &sifDeltaMomentsType},
  {"Profiles", &sifProfilesType},
};

/* Submodule exporter called from the parent module initialisation routing */
PyObject* py_sif_init_measure(void) {
  const size_t n = sizeof(MEASURE_TYPES) / sizeof(MEASURE_TYPES[0]);
  for (size_t i = 0; i < n; i++)
    if (PyType_Ready(MEASURE_TYPES[i].type) < 0)
      return NULL;

  PyObject* m = PyModule_Create(&measure_module);
  if (!m)
    return NULL;

  for (size_t i = 0; i < n; i++) {
    if (PyModule_AddObjectRef(
          m, MEASURE_TYPES[i].name, (PyObject*)MEASURE_TYPES[i].type) < 0) {
      Py_DECREF(m);
      return NULL;
    }
  }
  return m;
}
