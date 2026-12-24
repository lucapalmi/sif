/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_MODEL_PY_MODEL_H
#define SIF_PY_MODEL_PY_MODEL_H

#include "py_common.h"
#include "sif/model/cosmology.h"

/*
 * The cosmology of a cosmology= argument, a dict of parameters. A TypeError or
 * ValueError names the parameter at fault. Without need_matter the matter
 * density can be missing, and is then 0.
 *
 * @return 0 with *out set, -1 with the exception set.
 */
int py_sif_cosmology_from(
  PyObject* dict, bool need_matter, sif_cosmology_t* out);

/* Checks a cosmology given with a spectrum that has its own, which is the one
 * used: a warning if they differ. 0, or -1 with the exception set. */
int py_sif_cosmology_compare(PyObject* given, PyObject* own);

/* pysif._cosmology_resolve(dict): what pysif.power needs of one, every density
 * given or derived in both forms (the physical ones with h only), w0 and wa. */
PyObject* py_sif_cosmology_resolve(PyObject* self, PyObject* dict);

/* The ValueError for a cosmology with no expansion history out to z; always
 * returns NULL. */
PyObject* py_sif_cosmology_range_error(double z);

PyObject* py_sif_comoving_distance(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_expansion_rate(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_hubble_rate(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_Omega_m(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_growth_factor(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_growth_rate(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_delta_moments_pk(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_sigma_pk(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_radius_from_peak_height(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_bbks_g(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_bbks_number_density_differential(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_bbks_number_density_cumulative(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_size_function_bbks(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_delta_sigma_slope_pk(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_spherical_map_nonlinear(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_spherical_map_linear(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_svdw_multiplicity_function(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_size_function_svdw(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_size_function_vdn(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_size_function_evm(
  PyObject* self, PyObject* args, PyObject* kwds);



PyObject* py_sif_delta_covariance_pk(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_ep_barrier_smt(PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_ep_first_crossing_counts(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_ep_first_crossing_joint_counts(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_ep_multiplicity_function(
  PyObject* self, PyObject* args, PyObject* kwds);

PyObject* py_sif_ep_multiplicity_function_emu(
  PyObject* self, PyObject* args, PyObject* kwds);

#endif /* SIF_PY_MODEL_PY_MODEL_H */
