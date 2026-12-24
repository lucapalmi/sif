/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The cosmology from Python: a plain dict, passed whole to every function
 * that needs one, which takes from it the parameters it uses. What the names
 * mean, and which are refused, is sif__cosmology_resolve()'s business, so that
 * a dict and a sif-exodus table cannot disagree.
 */

#include "model/py_model.h"
#include "py_convert.h"

#include "sif/model/cosmology.h"

#include <math.h>
#include <numpy/arrayobject.h>
#include <stdio.h>

/* More parameters than there are names for, so every name gets its say. */
#define MAX_PARAMS 64

static int resolve(PyObject* dict, sif__cosmology_resolved_t* out) {
  if (!dict || !PyDict_Check(dict)) {
    PyErr_Format(PyExc_TypeError,
      "cosmology: %.100s (expected a dict of parameters, such as "
      "dict(Omega_m=0.31))",
      dict ? Py_TYPE(dict)->tp_name : "missing");
    return -1;
  }

  sif__cosmology_param_t params[MAX_PARAMS];
  uint32_t n = 0;
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  while (PyDict_Next(dict, &pos, &key, &value)) {
    if (!PyUnicode_Check(key)) {
      PyErr_Format(
        PyExc_TypeError, "cosmology: key %R (expected a parameter name)", key);
      return -1;
    }
    const char* name = py_sif_text(key, "cosmology: key");
    if (!name)
      return -1;
    char what[128];
    snprintf(what, sizeof what, "cosmology: %.64s", name);
    py_sif_value_t v;
    if (py_sif_value_from(value, what, &v) < 0)
      return -1;
    const py_sif_value_kind kind = v.kind;
    const double number = kind == PY_SIF_VALUE_INT ? (double)v.i : v.d;
    py_sif_value_clear(&v);

    if (kind == PY_SIF_VALUE_NONE) /* as not given */
      continue;
    if (kind == PY_SIF_VALUE_BOOL) {
      PyErr_Format(PyExc_TypeError, "%s: %R (expected a number)", what, value);
      return -1;
    }
    if (n == MAX_PARAMS) {
      PyErr_Format(
        PyExc_ValueError, "cosmology: more than %d parameters", MAX_PARAMS);
      return -1;
    }
    /* The dict keeps the name alive. */
    params[n++] = (sif__cosmology_param_t){.name = name,
      .value = kind == PY_SIF_VALUE_TEXT ? 0.0 : number,
      .is_text = kind == PY_SIF_VALUE_TEXT};
  }

  char why[512];
  if (sif__cosmology_resolve(params, n, out, why, sizeof why) != SIF_OK) {
    PyErr_Format(PyExc_ValueError, "cosmology: %s", why);
    return -1;
  }
  return 0;
}

int py_sif_cosmology_from(PyObject* dict, sif_cosmology_t* out) {
  sif__cosmology_resolved_t all;
  if (resolve(dict, &all) < 0)
    return -1;
  *out = all.background;
  return 0;
}

PyObject* py_sif_cosmology_resolve(PyObject* self, PyObject* dict) {
  (void)self;
  static const char* const names[SIF__N_DENSITIES] = {
    "m", "b", "cdm", "k", "r"};
  sif__cosmology_resolved_t all;
  if (resolve(dict, &all) < 0)
    return NULL;

  const sif_cosmology_t* c = &all.background;
  PyObject* out = Py_BuildValue("{s:d,s:d}", "w0", c->w0, "wa", c->wa);
  if (!out)
    return NULL;
  for (int form = 0; form < 2; form++) {
    if (form == 1 && !(c->h > 0.0))
      break;
    for (int d = 0; d < SIF__N_DENSITIES; d++) {
      if (!all.known[d])
        continue;
      char name[16];
      snprintf(name, sizeof name, "%s_%s", form ? "omega" : "Omega", names[d]);
      PyObject* v =
        PyFloat_FromDouble(form ? all.physical[d] : all.fraction[d]);
      if (!v || PyDict_SetItemString(out, name, v) < 0) {
        Py_XDECREF(v);
        Py_DECREF(out);
        return NULL;
      }
      Py_DECREF(v);
    }
  }
  return out;
}

PyObject* py_sif_cosmology_range_error(double z) {
  char detail[160];
  snprintf(detail, sizeof(detail),
    "this cosmology has no expansion history out to z = %g: E(z)^2 is not "
    "positive before it",
    z);
  PyErr_SetString(PyExc_ValueError, detail);
  return NULL;
}

PyObject* py_sif_comoving_distance(
  PyObject* self, PyObject* args, PyObject* kwds) {

  PyObject* z_obj;
  PyObject* cosmology;
  static char* kwlist[] = {"z", "cosmology", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "OO", kwlist, &z_obj, &cosmology))
    return NULL;

  sif_cosmology_t cosmo;
  if (py_sif_cosmology_from(cosmology, &cosmo) < 0)
    return NULL;

  PyArrayObject* z = py_sif_as_array(z_obj, NPY_DOUBLE, "z");
  if (!z)
    return NULL;

  PyArrayObject* d = (PyArrayObject*)PyArray_SimpleNew(
    PyArray_NDIM(z), PyArray_SHAPE(z), NPY_DOUBLE);
  if (!d) {
    Py_DECREF(z);
    return NULL;
  }

  const npy_intp n = PyArray_SIZE(z);
  const double* zv = (const double*)PyArray_DATA(z);
  double* dv = (double*)PyArray_DATA(d);

  for (npy_intp i = 0; i < n; i++) {
    if (!(zv[i] >= 0.0) || !isfinite(zv[i])) {
      char detail[128];
      snprintf(detail, sizeof(detail),
        "redshifts must be finite and at least 0, not %g", zv[i]);
      PyErr_SetString(PyExc_ValueError, detail);
      Py_DECREF(z);
      Py_DECREF(d);
      return NULL;
    }
    const int status = sif_cosmology_comoving_distance(&cosmo, zv[i], &dv[i]);
    if (status != SIF_OK) {
      Py_DECREF(z);
      Py_DECREF(d);
      return py_sif_cosmology_range_error(zv[i]);
    }
  }

  Py_DECREF(z);

  /* A number in, a number out. */
  if (PyArray_NDIM(d) == 0) {
    const double v = dv[0];
    Py_DECREF(d);
    return PyFloat_FromDouble(v);
  }
  return (PyObject*)d;
}
