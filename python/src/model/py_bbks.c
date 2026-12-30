/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_convert.h"
#include "py_model.h"

#include "py_delta_common.h"
#include "sif/model/bbks.h"
#include "structures/py_size_function.h"
#include <numpy/arrayobject.h>
#include <string.h>

/* Which G(gamma, w) to evaluate. Shared by every entry point here. */
static int py_sif_bbks_g_option(const char* g, sif_option* opt) {
  if (!g || strcmp(g, "fitted") == 0) {
    *opt = SIF_BBKS_G_FITTED;
    return 0;
  }
  if (strcmp(g, "exact") == 0) {
    *opt = SIF_BBKS_G_EXACT;
    return 0;
  }
  PyErr_Format(PyExc_ValueError, "g must be 'fitted' or 'exact', got '%s'", g);
  return -1;
}

/* The P(k) table and one array more, as every function here takes them. */
typedef struct {
  PyArrayObject* k;
  PyArrayObject* pk;
  PyArrayObject* other;
} bbks_arrays_t;

static void bbks_arrays_release(bbks_arrays_t* a) {
  Py_CLEAR(a->k);
  Py_CLEAR(a->pk);
  Py_CLEAR(a->other);
}

/* 0, or -1 with the exception set and nothing held. */
static int bbks_arrays_get(bbks_arrays_t* a, PyObject* k_obj, PyObject* pk_obj,
  PyObject* other_obj, const char* other_name) {
  a->k = py_sif_as_real_array(k_obj, "k");
  a->pk = a->k ? py_sif_as_real_array(pk_obj, "pk") : NULL;
  a->other = a->pk ? py_sif_as_real_array(other_obj, other_name) : NULL;
  if (a->other && PyArray_SIZE(a->k) != PyArray_SIZE(a->pk)) {
    PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
    Py_CLEAR(a->other);
  }
  if (!a->other) {
    bbks_arrays_release(a);
    return -1;
  }
  return 0;
}

PyObject* py_sif_bbks_number_density_differential(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject *k_obj, *pk_obj, *nu_obj;
  double radius;
  const char* g_mode = NULL;

  static char* kwlist[] = {"k", "pk", "radius", "nu", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOdO|z", kwlist, &k_obj,
        &pk_obj, &radius, &nu_obj, &g_mode))
    return NULL;

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;

  bbks_arrays_t a = {0};
  if (bbks_arrays_get(&a, k_obj, pk_obj, nu_obj, "nu") != 0)
    return NULL;

  const npy_intp size = PyArray_SIZE(a.other);
  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values = sif_bbks_number_density_differential(
    (const sif_real*)PyArray_DATA(a.k), (const sif_real*)PyArray_DATA(a.pk),
    (uint32_t)PyArray_SIZE(a.k), (sif_real)radius,
    (const sif_real*)PyArray_DATA(a.other), (uint32_t)size, options);
  PY_SIF_END_ALLOW_THREADS

  bbks_arrays_release(&a);

  if (!values) {
    py_sif_raise_failed(PyExc_ValueError, "bbks_number_density_differential");
    return NULL;
  }

  return py_sif_owned_array(values, size);
}

PyObject* py_sif_bbks_number_density_cumulative(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject *k_obj, *pk_obj, *radii_obj;
  double delta;
  const char* g_mode = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "delta", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOd|z", kwlist, &k_obj,
        &pk_obj, &radii_obj, &delta, &g_mode))
    return NULL;

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;

  bbks_arrays_t a = {0};
  if (bbks_arrays_get(&a, k_obj, pk_obj, radii_obj, "radii") != 0)
    return NULL;

  const npy_intp size = PyArray_SIZE(a.other);
  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values = sif_bbks_number_density_cumulative(
    (const sif_real*)PyArray_DATA(a.k), (const sif_real*)PyArray_DATA(a.pk),
    (uint32_t)PyArray_SIZE(a.k), (const sif_real*)PyArray_DATA(a.other),
    (uint32_t)size, (sif_real)delta, options);
  PY_SIF_END_ALLOW_THREADS

  bbks_arrays_release(&a);

  if (!values) {
    py_sif_raise_failed(PyExc_ValueError, "bbks_number_density_cumulative");
    return NULL;
  }

  return py_sif_owned_array(values, size);
}

PyObject* py_sif_size_function_bbks(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject *k_obj, *pk_obj, *radii_obj;
  double delta;
  const char* units = NULL;
  const char* g_mode = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "delta", "units", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOd|zz", kwlist, &k_obj,
        &pk_obj, &radii_obj, &delta, &units, &g_mode))
    return NULL;

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;

  if (units == NULL || strcmp(units, "ln_r") == 0) {
    options |= SIF_VSF_BIN_LN;
  } else if (strcmp(units, "r") == 0) {
    options |= SIF_VSF_BIN_LINEAR;
  } else {
    PyErr_Format(PyExc_ValueError,
      "units must be None, 'ln_r' (dC/dlnR) or 'r' (dC/dR), not '%s'", units);
    return NULL;
  }

  bbks_arrays_t a = {0};
  if (bbks_arrays_get(&a, k_obj, pk_obj, radii_obj, "radii") != 0)
    return NULL;

  sif_size_function_t* vsf = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS vsf = sif_size_function_bbks(
    (const sif_real*)PyArray_DATA(a.k), (const sif_real*)PyArray_DATA(a.pk),
    (uint32_t)PyArray_SIZE(a.k), (const sif_real*)PyArray_DATA(a.other),
    (uint32_t)PyArray_SIZE(a.other), (sif_real)delta, options);
  PY_SIF_END_ALLOW_THREADS

  bbks_arrays_release(&a);

  if (!vsf) {
    py_sif_raise_failed(PyExc_ValueError, "size_function_bbks");
    return NULL;
  }

  return py_sif_wrap_size_function(vsf);
}
