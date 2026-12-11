/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_model.h"

#include "py_delta_common.h"
#include "sif/model/delta_moments.h"
#include "structures/py_delta_moments.h"
#include <numpy/arrayobject.h>

PyObject* py_sif_delta_moments_pk(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* k_obj;
  PyObject* pk_obj;
  PyObject* radii_obj;
  unsigned char order = 2;

  const char* window = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "order", "window", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|bz", kwlist, &k_obj,
        &pk_obj, &radii_obj, &order, &window)) {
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
  const npy_intp n_radii = PyArray_SHAPE(radii_arr)[0];

  sif_delta_moments_t* tmp = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS tmp = sif_delta_moments_pk(
    (const sif_real*)PyArray_DATA(k_arr), (const sif_real*)PyArray_DATA(pk_arr),
    (uint32_t)n_points, (const sif_real*)PyArray_DATA(radii_arr),
    (uint32_t)n_radii, (uint8_t)order, options);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(k_arr);
  Py_DECREF(pk_arr);
  Py_DECREF(radii_arr);

  if (!tmp) {
    py_sif_raise_failed(PyExc_RuntimeError, "delta_moments_pk");
    return NULL;
  }

  return py_sif_wrap_moments(tmp);
}

PyObject* py_sif_radius_from_peak_height(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* k_obj;
  PyObject* pk_obj;
  double delta_linear;
  PyObject* nu_obj;
  const char* window = NULL;
  PyObject* radii_obj = Py_None;

  static char* kwlist[] = {
    "k", "pk", "delta_linear", "nu", "window", "radii", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOdO|zO", kwlist, &k_obj,
        &pk_obj, &delta_linear, &nu_obj, &window, &radii_obj))
    return NULL;

  sif_option options = SIF_DEFAULT;
  if (py_sif_delta_parse_options(NULL, window, 0, NULL, &options) < 0)
    return NULL;

  PyArrayObject* k_arr = py_sif_as_real_array(k_obj, "k");
  PyArrayObject* pk_arr = k_arr ? py_sif_as_real_array(pk_obj, "pk") : NULL;
  PyArrayObject* nu_arr =
    pk_arr ? (PyArrayObject*)PyArray_FROM_OTF(
               nu_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST)
           : NULL;
  PyArrayObject* radii_arr = NULL;
  PyArrayObject* out = NULL;

  if (!nu_arr)
    goto done;

  if (radii_obj != Py_None) {
    radii_arr = py_sif_as_real_array(radii_obj, "radii");
    if (!radii_arr)
      goto done;
  }

  if (PyArray_SIZE(k_arr) != PyArray_SIZE(pk_arr)) {
    PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
    goto done;
  }
  if (PyArray_SIZE(nu_arr) == 0) {
    PyErr_SetString(PyExc_ValueError, "nu must not be empty");
    goto done;
  }

  out = (PyArrayObject*)PyArray_SimpleNew(
    PyArray_NDIM(nu_arr), PyArray_SHAPE(nu_arr), NPY_REAL_T);
  if (!out)
    goto done;

  int status = SIF_OK;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_radius_from_peak_height(
    (const sif_real*)PyArray_DATA(k_arr), (const sif_real*)PyArray_DATA(pk_arr),
    (uint32_t)PyArray_SIZE(k_arr), (sif_real)delta_linear,
    (const sif_real*)PyArray_DATA(nu_arr), (uint32_t)PyArray_SIZE(nu_arr),
    radii_arr ? (const sif_real*)PyArray_DATA(radii_arr) : NULL,
    radii_arr ? (uint32_t)PyArray_SIZE(radii_arr) : 0,
    (sif_real*)PyArray_DATA(out), options);
  PY_SIF_END_ALLOW_THREADS

  if (status != SIF_OK) {
    Py_CLEAR(out);
    py_sif_raise_failed(PyExc_ValueError, "radius_from_peak_height");
  }

done:
  Py_XDECREF(k_arr);
  Py_XDECREF(pk_arr);
  Py_XDECREF(nu_arr);
  Py_XDECREF(radii_arr);
  /* A number in, a number out. */
  return out ? PyArray_Return(out) : NULL;
}

PyObject* py_sif_sigma_pk(PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* k_obj;
  PyObject* pk_obj;
  PyObject* radii_obj;
  const char* window = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "window", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOO|z", kwlist, &k_obj,
        &pk_obj, &radii_obj, &window))
    return NULL;

  sif_option options = SIF_DEFAULT;
  if (py_sif_delta_parse_options(NULL, window, 0, NULL, &options) < 0)
    return NULL;

  PyArrayObject* k_arr = py_sif_as_real_array(k_obj, "k");
  PyArrayObject* pk_arr = k_arr ? py_sif_as_real_array(pk_obj, "pk") : NULL;
  PyArrayObject* radii_arr =
    pk_arr ? (PyArrayObject*)PyArray_FROM_OTF(
               radii_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST)
           : NULL;
  PyArrayObject* out = NULL;

  if (!radii_arr)
    goto done;

  if (PyArray_SIZE(k_arr) != PyArray_SIZE(pk_arr)) {
    PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
    goto done;
  }
  if (PyArray_SIZE(radii_arr) == 0) {
    PyErr_SetString(PyExc_ValueError, "radii must not be empty");
    goto done;
  }

  out = (PyArrayObject*)PyArray_SimpleNew(
    PyArray_NDIM(radii_arr), PyArray_SHAPE(radii_arr), NPY_REAL_T);
  if (!out)
    goto done;

  int status = SIF_OK;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_sigma_pk(
    (const sif_real*)PyArray_DATA(k_arr), (const sif_real*)PyArray_DATA(pk_arr),
    (uint32_t)PyArray_SIZE(k_arr), (const sif_real*)PyArray_DATA(radii_arr),
    (uint32_t)PyArray_SIZE(radii_arr), (sif_real*)PyArray_DATA(out), options);
  PY_SIF_END_ALLOW_THREADS

  if (status != SIF_OK) {
    Py_CLEAR(out);
    py_sif_raise_failed(PyExc_ValueError, "sigma");
  }

done:
  Py_XDECREF(k_arr);
  Py_XDECREF(pk_arr);
  Py_XDECREF(radii_arr);
  /* A number in, a number out. */
  return out ? PyArray_Return(out) : NULL;
}
