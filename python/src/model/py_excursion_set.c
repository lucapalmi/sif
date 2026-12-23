/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_convert.h"
#include "py_model.h"

#include "py_delta_common.h"
#include "py_variance_kernel.h"
#include "sif/model/delta_moments.h"
#include "sif/model/excursion_set.h"
#include <math.h>
#include <numpy/arrayobject.h>
#include <stdio.h>
#include <string.h>

/* The covariance and the walk run in double whatever sif_real is, so these
 * mirror the sif_real helpers in py_delta_common.h at fixed precision. */

static PyArrayObject* py_sif_as_double_array(PyObject* obj, const char* name) {
  PyArrayObject* arr = py_sif_as_array(obj, NPY_FLOAT64, name);
  if (!arr)
    return NULL;
  if (PyArray_NDIM(arr) != 1 || PyArray_SIZE(arr) == 0) {
    Py_DECREF(arr);
    PyErr_Format(PyExc_ValueError, "%s must be a non-empty 1D array", name);
    return NULL;
  }
  return arr;
}

static PyObject* py_sif_owned_double_array(double* values, npy_intp n) {
  if (!values)
    return NULL;

  PyObject* array = PyArray_SimpleNew(1, &n, NPY_FLOAT64);
  if (!array) {
    sif_free_aligned(values);
    return NULL;
  }

  memcpy(
    PyArray_DATA((PyArrayObject*)array), values, (size_t)n * sizeof(double));
  sif_free_aligned(values);

  return array;
}

static PyObject* py_sif_owned_u64_array(uint64_t* values, npy_intp n) {
  if (!values)
    return NULL;

  PyObject* array = PyArray_SimpleNew(1, &n, NPY_UINT64);
  if (!array) {
    sif_free_aligned(values);
    return NULL;
  }

  memcpy(
    PyArray_DATA((PyArrayObject*)array), values, (size_t)n * sizeof(uint64_t));
  sif_free_aligned(values);

  return array;
}

PyObject* py_sif_delta_covariance_pk(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* k_obj;
  PyObject* pk_obj;
  PyObject* radii_obj;
  const char* window = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "window", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "OOO|z", kwlist, &k_obj, &pk_obj, &radii_obj, &window)) {
    return NULL;
  }

  sif_option options = SIF_DEFAULT;
  if (py_sif_delta_parse_options(NULL, window, 0, NULL, &options) < 0)
    return NULL;

  PyArrayObject* k_arr = py_sif_as_real_array(k_obj, "k");
  if (!k_arr)
    return NULL;

  PyArrayObject* pk_arr = py_sif_as_real_array(pk_obj, "pk");
  if (!pk_arr) {
    Py_DECREF(k_arr);
    return NULL;
  }

  PyArrayObject* radii_arr = py_sif_as_real_array(radii_obj, "radii");
  if (!radii_arr) {
    Py_DECREF(k_arr);
    Py_DECREF(pk_arr);
    return NULL;
  }

  if (PyArray_SIZE(k_arr) != PyArray_SIZE(pk_arr)) {
    Py_DECREF(k_arr);
    Py_DECREF(pk_arr);
    Py_DECREF(radii_arr);
    PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
    return NULL;
  }

  const npy_intp n_points = PyArray_SIZE(k_arr);
  const npy_intp n_radii = PyArray_SIZE(radii_arr);

  PyObject* sigma_arr = PyArray_SimpleNew(1, (npy_intp*)&n_radii, NPY_REAL_T);
  PyObject* high_arr = PyArray_SimpleNew(1, (npy_intp*)&n_radii, NPY_REAL_T);

  /* Double, not sif_real: the derivative variance follows the covariance, which
   * is double for the same reason. */
  PyObject* dvar_arr = PyArray_SimpleNew(1, (npy_intp*)&n_radii, NPY_FLOAT64);

  if (!sigma_arr || !high_arr || !dvar_arr) {
    Py_XDECREF(sigma_arr);
    Py_XDECREF(high_arr);
    Py_XDECREF(dvar_arr);
    Py_DECREF(k_arr);
    Py_DECREF(pk_arr);
    Py_DECREF(radii_arr);
    return NULL;
  }

  double* cov = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS cov = sif_delta_covariance_pk(
    (const sif_real*)PyArray_DATA(k_arr), (const sif_real*)PyArray_DATA(pk_arr),
    (uint32_t)n_points, (const sif_real*)PyArray_DATA(radii_arr),
    (uint32_t)n_radii, (sif_real*)PyArray_DATA((PyArrayObject*)sigma_arr),
    (sif_real*)PyArray_DATA((PyArrayObject*)high_arr),
    (double*)PyArray_DATA((PyArrayObject*)dvar_arr), options);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(k_arr);
  Py_DECREF(pk_arr);
  Py_DECREF(radii_arr);

  if (!cov) {
    Py_DECREF(sigma_arr);
    Py_DECREF(high_arr);
    Py_DECREF(dvar_arr);
    py_sif_raise_failed(PyExc_RuntimeError, "delta_covariance_pk");
    return NULL;
  }

  PyObject* cov_arr =
    py_sif_owned_double_array(cov, (npy_intp)SIF_COV_SIZE((uint32_t)n_radii));
  if (!cov_arr) {
    Py_DECREF(sigma_arr);
    Py_DECREF(high_arr);
    Py_DECREF(dvar_arr);
    return NULL;
  }

  return Py_BuildValue("(NNNN)", cov_arr, sigma_arr, high_arr, dvar_arr);
}

PyObject* py_sif_ep_barrier_smt(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* sigma_obj;
  double alpha, beta, gamma;

  static char* kwlist[] = {"sigma", "alpha", "beta", "gamma", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "Oddd", kwlist, &sigma_obj, &alpha, &beta, &gamma)) {
    return NULL;
  }

  if (!(alpha > 0.0)) {
    PyErr_SetString(PyExc_ValueError, "alpha must be strictly positive");
    return NULL;
  }
  if (!(beta > 0.0)) {
    PyErr_SetString(PyExc_ValueError, "beta must be strictly positive");
    return NULL;
  }

  PyArrayObject* sigma_arr = py_sif_as_real_array(sigma_obj, "sigma");
  if (!sigma_arr)
    return NULL;

  const npy_intp n = PyArray_SIZE(sigma_arr);
  sif_error_clear();
  sif_real* values =
    sif_ep_barrier_smt((const sif_real*)PyArray_DATA(sigma_arr), (uint32_t)n,
      (sif_real)alpha, (sif_real)beta, (sif_real)gamma);

  Py_DECREF(sigma_arr);

  if (!values) {
    py_sif_raise_failed(PyExc_RuntimeError, "ep_barrier_smt");
    return NULL;
  }

  return py_sif_owned_array(values, n);
}

/* The collapse barrier: None for none, a number for a constant delta_c, or
 * one entry per radius for a moving one. Sets *out to NULL for None. */
static int as_collapse(PyObject* obj, npy_intp n, PyArrayObject** out) {
  *out = NULL;
  if (obj == NULL || obj == Py_None)
    return 0;

  PyArrayObject* in = py_sif_as_array(obj, NPY_REAL_T, "collapse");
  if (!in)
    return -1;
  if (PyArray_NDIM(in) == 0) {
    const sif_real v = *(const sif_real*)PyArray_DATA(in);
    Py_DECREF(in);
    *out = (PyArrayObject*)PyArray_SimpleNew(1, &n, NPY_REAL_T);
    if (!*out)
      return -1;
    sif_real* d = (sif_real*)PyArray_DATA(*out);
    for (npy_intp i = 0; i < n; i++)
      d[i] = v;
    return 0;
  }

  *out = py_sif_as_real_array((PyObject*)in, "collapse");
  Py_DECREF(in);
  if (!*out)
    return -1;
  if (PyArray_SIZE(*out) != n) {
    PyErr_Format(PyExc_ValueError,
      "collapse: %zd entries (expected a number or one per radius, %zd)",
      PyArray_SIZE(*out), n);
    Py_CLEAR(*out);
    return -1;
  }
  return 0;
}

/* delta_c is a magnitude; said here with the index rather than left to the C
 * log behind a RuntimeError. */
static int collapse_positive(PyArrayObject* c) {
  const sif_real* d = (const sif_real*)PyArray_DATA(c);
  for (npy_intp i = 0; i < PyArray_SIZE(c); i++) {
    if (!(d[i] > 0.0f && isfinite((double)d[i]))) {
      char msg[160];
      snprintf(msg, sizeof msg,
        "collapse[%zd]: %g (expected positive and finite: delta_c is a "
        "magnitude, like the void barrier)",
        (Py_ssize_t)i, (double)d[i]);
      PyErr_SetString(PyExc_ValueError, msg);
      return -1;
    }
  }
  return 0;
}

/* Shared argument handling for the first-crossing entry points. Each has
 * its own keywords: the counts entry point (counts_entry 1) returns the counts
 * either way and can add the collapse counts; the multiplicity (0) can add the
 * counts; the joint counts (2) take neither flag. */
typedef struct {
  PyArrayObject* radii;
  PyArrayObject* cov;
  PyArrayObject* barrier;
  PyArrayObject* collapse; /* NULL for the single void barrier */
  unsigned long long n_paths;
  unsigned long long seed;
  int return_extra;
} walk_args_t;

static void walk_args_release(walk_args_t* w) {
  Py_XDECREF(w->radii);
  Py_XDECREF(w->cov);
  Py_XDECREF(w->barrier);
  Py_XDECREF(w->collapse);
}

static int parse_walk_args(
  PyObject* args, PyObject* kwds, int counts_entry, walk_args_t* w) {

  PyObject* radii_obj;
  PyObject* cov_obj;
  PyObject* barrier_obj;
  PyObject* collapse_obj = Py_None;
  w->radii = w->cov = w->barrier = w->collapse = NULL;
  w->n_paths = 1000000;
  w->seed = 0;
  w->return_extra = 0;

  static char* kw_counts[] = {"radii", "cov", "barrier", "n_paths", "seed",
    "collapse", "return_collapse_counts", NULL};
  static char* kw_mult[] = {"radii", "cov", "barrier", "n_paths", "seed",
    "return_counts", "collapse", NULL};
  static char* kw_joint[] = {
    "radii", "cov", "barrier", "n_paths", "seed", "collapse", NULL};

  int ok;
  if (counts_entry == 2)
    ok = PyArg_ParseTupleAndKeywords(args, kwds, "OOO|O&O&O", kw_joint,
      &radii_obj, &cov_obj, &barrier_obj, py_sif_u64_arg, &w->n_paths,
      py_sif_u64_arg, &w->seed, &collapse_obj);
  else if (counts_entry)
    ok = PyArg_ParseTupleAndKeywords(args, kwds, "OOO|O&O&Op", kw_counts,
      &radii_obj, &cov_obj, &barrier_obj, py_sif_u64_arg, &w->n_paths,
      py_sif_u64_arg, &w->seed, &collapse_obj, &w->return_extra);
  else
    ok = PyArg_ParseTupleAndKeywords(args, kwds, "OOO|O&O&pO", kw_mult,
      &radii_obj, &cov_obj, &barrier_obj, py_sif_u64_arg, &w->n_paths,
      py_sif_u64_arg, &w->seed, &w->return_extra, &collapse_obj);
  if (!ok)
    return -1;

  if (w->n_paths == 0) {
    PyErr_SetString(PyExc_ValueError, "n_paths must be strictly positive");
    return -1;
  }

  w->radii = py_sif_as_real_array(radii_obj, "radii");
  if (!w->radii)
    goto fail;
  w->cov = py_sif_as_double_array(cov_obj, "cov");
  if (!w->cov)
    goto fail;
  w->barrier = py_sif_as_real_array(barrier_obj, "barrier");
  if (!w->barrier)
    goto fail;

  const npy_intp n = PyArray_SIZE(w->radii);

  if (PyArray_SIZE(w->barrier) != n) {
    PyErr_SetString(PyExc_ValueError, "barrier must have one entry per radius");
    goto fail;
  }

  if (PyArray_SIZE(w->cov) != (npy_intp)SIF_COV_SIZE((uint32_t)n)) {
    PyErr_Format(PyExc_ValueError,
      "cov must be the packed lower triangle of %zd radii, i.e. %zd entries, "
      "not %zd",
      n, (npy_intp)SIF_COV_SIZE((uint32_t)n), PyArray_SIZE(w->cov));
    goto fail;
  }

  if (as_collapse(collapse_obj, n, &w->collapse) < 0)
    goto fail;
  if (w->collapse && collapse_positive(w->collapse) < 0)
    goto fail;

  return 0;

fail:
  walk_args_release(w);
  return -1;
}

static const sif_real* collapse_data(const walk_args_t* w) {
  return w->collapse ? (const sif_real*)PyArray_DATA(w->collapse) : NULL;
}

PyObject* py_sif_ep_first_crossing_counts(
  PyObject* self, PyObject* args, PyObject* kwds) {
  walk_args_t w;
  if (parse_walk_args(args, kwds, 1, &w) < 0)
    return NULL;

  npy_intp n = PyArray_SIZE(w.radii);

  PyObject* collapse_arr = NULL;
  uint64_t* collapse_counts = NULL;
  if (w.return_extra) {
    collapse_arr = PyArray_ZEROS(1, &n, NPY_UINT64, 0);
    if (!collapse_arr) {
      walk_args_release(&w);
      return NULL;
    }
    collapse_counts = (uint64_t*)PyArray_DATA((PyArrayObject*)collapse_arr);
  }

  uint64_t* counts = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS counts =
    sif_ep_first_crossing_counts((const sif_real*)PyArray_DATA(w.radii),
      (uint32_t)n, (const double*)PyArray_DATA(w.cov),
      (const sif_real*)PyArray_DATA(w.barrier), collapse_data(&w),
      (uint64_t)w.n_paths, (uint64_t)w.seed, collapse_counts, SIF_DEFAULT);
  PY_SIF_END_ALLOW_THREADS

    walk_args_release(&w);

  if (!counts) {
    Py_XDECREF(collapse_arr);
    py_sif_raise_failed(PyExc_RuntimeError, "ep_first_crossing_counts");
    return NULL;
  }

  PyObject* counts_arr = py_sif_owned_u64_array(counts, n);
  if (!counts_arr) {
    Py_XDECREF(collapse_arr);
    return NULL;
  }

  if (!w.return_extra)
    return counts_arr;

  return Py_BuildValue("(NN)", counts_arr, collapse_arr);
}

PyObject* py_sif_ep_first_crossing_joint_counts(
  PyObject* self, PyObject* args, PyObject* kwds) {
  walk_args_t w;
  if (parse_walk_args(args, kwds, 2, &w) < 0)
    return NULL;

  npy_intp dims[2] = {SIF_EP_JOINT_ROWS, PyArray_SIZE(w.radii)};
  PyObject* table = PyArray_ZEROS(2, dims, NPY_UINT64, 0);
  if (!table) {
    walk_args_release(&w);
    return NULL;
  }

  int rc;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS rc =
    sif_ep_first_crossing_joint_counts((const sif_real*)PyArray_DATA(w.radii),
      (uint32_t)dims[1], (const double*)PyArray_DATA(w.cov),
      (const sif_real*)PyArray_DATA(w.barrier), collapse_data(&w),
      (uint64_t)w.n_paths, (uint64_t)w.seed,
      (uint64_t*)PyArray_DATA((PyArrayObject*)table), SIF_DEFAULT);
  PY_SIF_END_ALLOW_THREADS

    walk_args_release(&w);

  if (rc != SIF_OK) {
    Py_DECREF(table);
    py_sif_raise_failed(PyExc_RuntimeError, "ep_first_crossing_joint_counts");
    return NULL;
  }

  /* Rows as named views of the one table, in sif_ep_joint_row order. */
  static const char* names[SIF_EP_JOINT_ROWS] = {
    "single", "single_2h", "vic", "vic_2h", "cloud", "cloud_2h"};
  PyObject* dict = PyDict_New();
  if (!dict) {
    Py_DECREF(table);
    return NULL;
  }
  for (int r = 0; r < SIF_EP_JOINT_ROWS; r++) {
    PyObject* row = PySequence_GetItem(table, r);
    if (!row || PyDict_SetItemString(dict, names[r], row) < 0) {
      Py_XDECREF(row);
      Py_DECREF(dict);
      Py_DECREF(table);
      return NULL;
    }
    Py_DECREF(row);
  }
  Py_DECREF(table);
  return dict;
}

PyObject* py_sif_ep_multiplicity_function(
  PyObject* self, PyObject* args, PyObject* kwds) {
  walk_args_t w;
  if (parse_walk_args(args, kwds, 0, &w) < 0)
    return NULL;

  npy_intp n = PyArray_SIZE(w.radii);

  /* Allocated up front so the walk can write straight into it: the whole
   * point of the out-parameter is that the counts cost nothing extra. */
  PyObject* counts_arr = NULL;
  uint64_t* counts_data = NULL;

  if (w.return_extra) {
    counts_arr = PyArray_SimpleNew(1, &n, NPY_UINT64);
    if (!counts_arr) {
      walk_args_release(&w);
      return NULL;
    }
    counts_data = (uint64_t*)PyArray_DATA((PyArrayObject*)counts_arr);
  }

  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values =
    sif_ep_multiplicity_function((const sif_real*)PyArray_DATA(w.radii),
      (uint32_t)n, (const double*)PyArray_DATA(w.cov),
      (const sif_real*)PyArray_DATA(w.barrier), collapse_data(&w),
      (uint64_t)w.n_paths, (uint64_t)w.seed, counts_data, SIF_DEFAULT);
  PY_SIF_END_ALLOW_THREADS

    walk_args_release(&w);

  if (!values) {
    Py_XDECREF(counts_arr);
    py_sif_raise_failed(PyExc_RuntimeError, "ep_multiplicity_function");
    return NULL;
  }

  PyObject* mult_arr = py_sif_owned_array(values, n - 1);
  if (!mult_arr) {
    Py_XDECREF(counts_arr);
    return NULL;
  }

  if (!w.return_extra)
    return mult_arr;

  return Py_BuildValue("(NN)", mult_arr, counts_arr);
}

/*
 * The emulator. Takes a Walk rather than arrays: the grid is the emulator's
 * own choice, a slice of the walk's lattice, and the answer comes back at the
 * radii asked for.
 */
PyObject* py_sif_ep_multiplicity_function_emu(
  PyObject* self, PyObject* args, PyObject* kwds) {

  (void)self;

  PyObject *walk_obj, *barrier_obj, *radii_obj;
  PyObject* collapse_obj = Py_None;
  int return_domain = 0;
  int binned = 0;

  static char* kwlist[] = {
    "walk", "barrier", "radii", "collapse", "binned", "return_domain", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|Opp", kwlist, &walk_obj,
        &barrier_obj, &radii_obj, &collapse_obj, &binned, &return_domain)) {
    return NULL;
  }

  if (!PyObject_TypeCheck(walk_obj, &sifWalkType) ||
      !((sifWalkObject*)walk_obj)->walk) {
    PyErr_Format(PyExc_TypeError,
      "walk: %s (expected a Walk, from calling a VarianceKernel on a P(k))",
      Py_TYPE(walk_obj)->tp_name);
    return NULL;
  }
  const sif_walk_t* walk = ((sifWalkObject*)walk_obj)->walk;
  const npy_intp n_lattice = walk->n_radii;

  /* One at a time, and bail on the first failure: calling into the C API
   * again with an exception already set can mask the original error and
   * trips the assertions in a debug build of Python. */
  PyArrayObject* barrier_arr = NULL;
  PyArrayObject* radii_arr = NULL;
  PyArrayObject* collapse_arr = NULL;

  barrier_arr = py_sif_as_real_array(barrier_obj, "barrier");
  if (!barrier_arr)
    goto fail;
  if (PyArray_SIZE(barrier_arr) != n_lattice) {
    PyErr_Format(PyExc_ValueError,
      "barrier: %zd values (expected one per lattice radius, %zd: build it "
      "from walk.sigma)",
      PyArray_SIZE(barrier_arr), n_lattice);
    goto fail;
  }

  radii_arr = py_sif_as_real_array(radii_obj, "radii");
  if (!radii_arr)
    goto fail;

  if (as_collapse(collapse_obj, n_lattice, &collapse_arr) < 0)
    goto fail;
  if (collapse_arr && collapse_positive(collapse_arr) < 0)
    goto fail;

  const npy_intp n = PyArray_SIZE(radii_arr);
  sif_emu_domain_t domain;
  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values = sif_ep_multiplicity_function_emu(walk,
    (const sif_real*)PyArray_DATA(barrier_arr),
    collapse_arr ? (const sif_real*)PyArray_DATA(collapse_arr) : NULL,
    (const sif_real*)PyArray_DATA(radii_arr), (uint32_t)n, &domain,
    binned ? SIF_EP_EMU_BIN_CENTRES : SIF_EP_EMU_AT_RADII);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(barrier_arr);
  Py_DECREF(radii_arr);
  Py_XDECREF(collapse_arr);

  if (!values)
    return py_sif_raise(sif_error_status(), "ep_multiplicity_function_emu");

  PyObject* mult_arr = py_sif_owned_array(values, binned ? n - 1 : n);
  if (!mult_arr)
    return NULL;

  if (!return_domain)
    return mult_arr;

  /* A dict rather than a tuple: these are five unrelated numbers, and a
   * caller reading domain["in_domain"] cannot get the order wrong. */
  PyObject* d = Py_BuildValue("{s:O,s:I,s:d,s:d,s:d}", "in_domain",
    domain.in_domain ? Py_True : Py_False, "n_bins_outside",
    (unsigned int)domain.n_bins_outside, "nu_origin", (double)domain.nu_origin,
    "first_step_mass", (double)domain.first_step_mass, "expected_error",
    (double)domain.expected_error);

  if (!d) {
    Py_DECREF(mult_arr);
    return NULL;
  }

  return Py_BuildValue("(NN)", mult_arr, d);

fail:
  Py_XDECREF(barrier_arr);
  Py_XDECREF(radii_arr);
  Py_XDECREF(collapse_arr);
  return NULL;
}
