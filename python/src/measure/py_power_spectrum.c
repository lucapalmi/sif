/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_power_spectrum.h"

#include "py_convert.h"
#include "py_delta_common.h"
#include "sif/measure/power_spectrum.h"
#include "structures/py_grid.h"
#include "structures/py_power_spectrum.h"

#include <numpy/arrayobject.h>
#include <string.h>

PyObject* py_sif_power_spectrum_grid(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject *grid_obj, *edges_obj = Py_None, *units_obj = NULL;
  PyObject* z_obj = NULL;
  const char* deconvolution = "full";
  static char* kwlist[] = {
    "grid", "k_edges", "z", "units", "deconvolution", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|O$OOs", kwlist, &sifGridType,
        &grid_obj, &edges_obj, &z_obj, &units_obj, &deconvolution))
    return NULL;

  if (!z_obj || !units_obj) {
    PyErr_SetString(
      PyExc_TypeError, "power_spectrum: z and units are required");
    return NULL;
  }
  const double z = PyFloat_AsDouble(z_obj);
  if (PyErr_Occurred())
    return NULL;
  sif_pk_units_t units;
  if (py_sif_parse_pk_units(units_obj, &units) < 0)
    return NULL;
  if (units == SIF_PK_UNITS_UNKNOWN) {
    PyErr_SetString(PyExc_ValueError, "units must be 'h' or 'physical'");
    return NULL;
  }
  sif_option opt = 0;
  if (strcmp(deconvolution, "none") == 0) {
    opt = SIF_POWER_SPECTRUM_KEEP_WINDOW;
  } else if (strcmp(deconvolution, "full") != 0) {
    PyErr_Format(PyExc_ValueError,
      "deconvolution must be 'full' or 'none', not '%s'", deconvolution);
    return NULL;
  }

  PyArrayObject* edges = NULL;
  uint32_t n_bins = 0;
  if (edges_obj != Py_None) {
    edges = py_sif_as_real_array(edges_obj, "k_edges");
    if (!edges)
      return NULL;
    const npy_intp n_edges = PyArray_SIZE(edges);
    if (n_edges < 3 || n_edges > UINT32_MAX) {
      PyErr_Format(PyExc_ValueError,
        "k_edges: %zd values (expected at least 3, for 2 bins)", n_edges);
      Py_DECREF(edges);
      return NULL;
    }
    n_bins = (uint32_t)(n_edges - 1);
  }

  const sif_grid_t* grid = ((sifGridObject*)grid_obj)->grid;
  const sif_real* k_edges = edges ? (const sif_real*)PyArray_DATA(edges) : NULL;
  sif_power_spectrum_t* ps = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS ps =
    sif_power_spectrum_grid(grid, k_edges, n_bins, (sif_real)z, units, opt);
  PY_SIF_END_ALLOW_THREADS

  Py_XDECREF(edges);

  if (!ps)
    return py_sif_raise_failed(PyExc_RuntimeError, "power_spectrum");
  return py_sif_wrap_power_spectrum(ps);
}
