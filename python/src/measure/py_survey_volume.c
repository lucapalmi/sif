/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_survey_volume.h"
#include "py_convert.h"

#include "py_delta_common.h"
#include "sif/measure/survey_volume.h"
#include "structures/py_chain_mesh.h"
#include "structures/py_field.h"
#include "structures/py_grid.h"
#include <numpy/arrayobject.h>

PyObject* py_sif_survey_volume(PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* field_obj;
  PyObject* observer_obj = Py_None;

  static char* kwlist[] = {"randoms", "observer", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O!|O", kwlist, &sifFieldType, &field_obj, &observer_obj))
    return NULL;

  sif_real observer[3];
  const sif_real* obs = NULL;
  if (observer_obj != Py_None) {
    PyObject* seq =
      PySequence_Fast(observer_obj, "observer: expected 3 coordinates");
    if (!seq)
      return NULL;
    if (PySequence_Fast_GET_SIZE(seq) != 3) {
      PyErr_Format(PyExc_ValueError, "observer: %zd coordinates, expected 3",
        PySequence_Fast_GET_SIZE(seq));
      Py_DECREF(seq);
      return NULL;
    }
    for (int a = 0; a < 3; a++) {
      const double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, a));
      if (v == -1.0 && PyErr_Occurred()) {
        Py_DECREF(seq);
        return NULL;
      }
      observer[a] = (sif_real)v;
    }
    Py_DECREF(seq);
    obs = observer;
  }

  const sif_field_t* randoms = ((sifFieldObject*)field_obj)->field;
  sif_real volume = 0.0f;
  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_survey_volume(randoms, obs, &volume);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) return py_sif_raise(status, "survey_volume");

  return PyFloat_FromDouble((double)volume);
}

PyObject* py_sif_survey_effective_volume(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* mesh_obj;
  PyObject* grid_obj;
  PyObject* radii_obj;
  double min_footprint;
  uint32_t n_centres = 100000;
  int on_nodes = 0;

  static char* kwlist[] = {"random_mesh", "grid", "radii", "min_footprint",
    "n_centres", "on_nodes", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O!Od|O&$p", kwlist,
        &sifChainMeshType, &mesh_obj, &sifGridType, &grid_obj, &radii_obj,
        &min_footprint, py_sif_u32_arg, &n_centres, &on_nodes))
    return NULL;

  const sif_chain_mesh_t* mesh = ((sifChainMeshObject*)mesh_obj)->mesh;
  const sif_grid_t* grid = ((sifGridObject*)grid_obj)->grid;
  if (!mesh || !grid) {
    PyErr_SetString(PyExc_RuntimeError,
      !mesh ? "random_mesh: not initialised" : "grid: not initialised");
    return NULL;
  }

  PyArrayObject* radii_arr = py_sif_as_real_array(radii_obj, "radii");
  if (!radii_arr)
    return NULL;
  const npy_intp n = PyArray_SIZE(radii_arr);

  PyObject* out = PyArray_SimpleNew(1, (npy_intp[]){n}, NPY_REAL_T);
  if (!out) {
    Py_DECREF(radii_arr);
    return NULL;
  }

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_survey_effective_volume(mesh, grid,
    (const sif_real*)PyArray_DATA(radii_arr), (uint32_t)n,
    (sif_real)min_footprint, on_nodes != 0, n_centres,
    (sif_real*)PyArray_DATA((PyArrayObject*)out));
  PY_SIF_END_ALLOW_THREADS

  Py_DECREF(radii_arr);
  if (status != SIF_OK) {
    Py_DECREF(out);
    return py_sif_raise(status, "survey_effective_volume");
  }
  return out;
}
