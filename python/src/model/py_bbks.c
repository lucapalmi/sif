/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_model.h"

#include "py_delta_common.h"
#include "sif/model/bbks.h"
#include "structures/py_delta_moments.h"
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

PyObject* py_sif_bbks_g(PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject *gamma_obj, *w_obj;
  const char* g_mode = NULL;
  static char* kwlist[] = {"gamma", "w", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "OO|z", kwlist, &gamma_obj, &w_obj, &g_mode))
    return NULL;

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;

  PyArrayObject* gamma = (PyArrayObject*)PyArray_FROM_OTF(
    gamma_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  if (!gamma)
    return NULL;
  PyArrayObject* w = (PyArrayObject*)PyArray_FROM_OTF(
    w_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  if (!w) {
    Py_DECREF(gamma);
    return NULL;
  }

  /* gamma and w broadcast against each other, as in any NumPy expression. */
  PyArrayMultiIterObject* it =
    (PyArrayMultiIterObject*)PyArray_MultiIterNew(2, gamma, w);
  Py_DECREF(gamma);
  Py_DECREF(w);
  if (!it)
    return NULL;

  PyArrayObject* out =
    (PyArrayObject*)PyArray_SimpleNew(it->nd, it->dimensions, NPY_DOUBLE);
  if (!out) {
    Py_DECREF(it);
    return NULL;
  }
  double* y = (double*)PyArray_DATA(out);

  for (npy_intp i = 0; PyArray_MultiIter_NOTDONE(it); i++) {
    const double g = *(const double*)PyArray_MultiIter_DATA(it, 0);
    const double wi = *(const double*)PyArray_MultiIter_DATA(it, 1);
    if (!(g > 0.0 && g < 1.0)) {
      char index[96], message[160];
      py_sif_format_index(PyArray_NDIM(out), PyArray_SHAPE(out), i, index,
        sizeof index);
      snprintf(message, sizeof message,
        "gamma%s: %g (expected 0 < gamma < 1)", index, g);
      PyErr_SetString(PyExc_ValueError, message);
      Py_DECREF(it);
      Py_DECREF(out);
      return NULL;
    }
    /* The range check above makes this unreachable today. Checked anyway, so
     * that a change to the C domain surfaces as an exception rather than as
     * a value that was never written. */
    sif_real value;
    if (sif_bbks_g((sif_real)g, (sif_real)wi, options, &value) != SIF_OK) {
      PyErr_SetString(PyExc_ValueError, "bbks_g rejected its arguments");
      Py_DECREF(it);
      Py_DECREF(out);
      return NULL;
    }
    y[i] = (double)value;
    PyArray_MultiIter_NEXT(it);
  }
  Py_DECREF(it);

  if (PyArray_NDIM(out) == 0) {
    const double v = y[0];
    Py_DECREF(out);
    return PyFloat_FromDouble(v);
  }
  return (PyObject*)out;
}

PyObject* py_sif_bbks_number_density_differential(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* nu_obj;
  PyObject* gamma_obj;
  PyObject* r_star_obj;
  const char* g_mode = NULL;

  static char* kwlist[] = {"nu", "gamma", "r_star", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|z", kwlist, &nu_obj,
        &gamma_obj, &r_star_obj, &g_mode)) {
    return NULL;
  }

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;

  PyArrayObject* nu_arr = py_sif_as_real_array(nu_obj, "nu");
  if (!nu_arr)
    return NULL;

  PyArrayObject* gamma_arr = py_sif_as_real_array(gamma_obj, "gamma");
  if (!gamma_arr) {
    Py_DECREF(nu_arr);
    return NULL;
  }

  PyArrayObject* r_star_arr = py_sif_as_real_array(r_star_obj, "r_star");
  if (!r_star_arr) {
    Py_DECREF(nu_arr);
    Py_DECREF(gamma_arr);
    return NULL;
  }

  const npy_intp size = PyArray_SIZE(nu_arr);

  if (PyArray_SIZE(gamma_arr) != size || PyArray_SIZE(r_star_arr) != size) {
    Py_DECREF(nu_arr);
    Py_DECREF(gamma_arr);
    Py_DECREF(r_star_arr);
    PyErr_SetString(
      PyExc_ValueError, "nu, gamma and r_star must have the same length");
    return NULL;
  }

  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values =
    sif_bbks_number_density_differential((const sif_real*)PyArray_DATA(nu_arr),
      (const sif_real*)PyArray_DATA(gamma_arr),
      (const sif_real*)PyArray_DATA(r_star_arr), (uint32_t)size, options);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(nu_arr);
  Py_DECREF(gamma_arr);
  Py_DECREF(r_star_arr);

  if (!values) {
    py_sif_raise_failed(PyExc_ValueError, "bbks_number_density_differential");
    return NULL;
  }

  return py_sif_owned_array(values, size);
}

PyObject* py_sif_bbks_number_density_cumulative(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* moments_obj;
  double delta;
  const char* g_mode = NULL;

  static char* kwlist[] = {"moments", "delta", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!d|z", kwlist,
        &sifDeltaMomentsType, &moments_obj, &delta, &g_mode)) {
    return NULL;
  }

  const sif_delta_moments_t* moments =
    ((sifDeltaMomentsObject*)moments_obj)->moments;

  if (!moments) {
    PyErr_SetString(PyExc_ValueError, "these moments are empty");
    return NULL;
  }

  if (moments->order < 2) {
    PyErr_Format(PyExc_ValueError,
      "the cumulative density needs sigma_0 through sigma_2, but these "
      "moments only reach order %u",
      moments->order);
    return NULL;
  }

  sif_option options;
  if (py_sif_bbks_g_option(g_mode, &options) != 0)
    return NULL;
  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values =
    sif_bbks_number_density_cumulative((sif_real)delta, moments, options);
  PY_SIF_END_ALLOW_THREADS

    if (!values) {
    py_sif_raise_failed(PyExc_RuntimeError, "bbks_number_density_cumulative");
    return NULL;
  }

  return py_sif_owned_array(values, moments->n_radii);
}

PyObject* py_sif_size_function_bbks(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* moments_obj;
  double delta;
  const char* units = NULL;
  const char* g_mode = NULL;

  static char* kwlist[] = {"moments", "delta", "units", "g", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!d|zz", kwlist,
        &sifDeltaMomentsType, &moments_obj, &delta, &units, &g_mode)) {
    return NULL;
  }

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

  const sif_delta_moments_t* moments =
    ((sifDeltaMomentsObject*)moments_obj)->moments;

  if (!moments) {
    PyErr_SetString(PyExc_ValueError, "these moments are empty");
    return NULL;
  }

  if (moments->order < 2) {
    PyErr_Format(PyExc_ValueError,
      "the size function needs sigma_0 through sigma_2, but these moments "
      "only reach order %u",
      moments->order);
    return NULL;
  }

  if (moments->n_radii < 2) {
    PyErr_SetString(PyExc_ValueError,
      "the size function is a derivative in R and needs at least two radii");
    return NULL;
  }

  sif_size_function_t* vsf = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS vsf =
    sif_size_function_bbks((sif_real)delta, moments, options);
  PY_SIF_END_ALLOW_THREADS

    if (!vsf) {
    py_sif_raise_failed(PyExc_RuntimeError, "size_function_bbks");
    return NULL;
  }

  return py_sif_wrap_size_function(vsf);
}
