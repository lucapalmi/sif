/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_grid.h"
#include "py_convert.h"
#include "py_field.h"
#include "py_tessellation.h"
#include <math.h>
#include <numpy/arrayobject.h>
#include <stdio.h>
#include <string.h>

/* --- Lifecycle Methods --- */

static void sifGrid_dealloc(PyObject* self_obj) {
  sifGridObject* self = (sifGridObject*)self_obj;
  if (self->grid != NULL) {
    sif_grid_free(self->grid);
    self->grid = NULL;
  }
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifGrid_init(PyObject* self_obj, PyObject* args, PyObject* kwds) {
  unsigned int n_cells;
  double box_length_in;

  static char* kwlist[] = {"n_cells", "box_length", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&d", kwlist, py_sif_u32_arg, &n_cells, &box_length_in)) {
    return -1;
  }

  sif_error_clear();
  sif_grid_t* tmp = sif_grid_alloc(n_cells, (sif_real)box_length_in);
  if (!tmp) {
    py_sif_raise(sif_error_status(), "Grid");
    return -1;
  }

  sifGridObject* self = (sifGridObject*)self_obj;
  self->grid = tmp;
  return 0;
}

/* --- Pythonic Methods --- */

static PyObject* sifGrid_assign_cic(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  sifGridObject* self = (sifGridObject*)self_obj;
  PyObject* field_obj = NULL;

  static char* kwlist[] = {"field", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O!", kwlist, &sifFieldType, &field_obj)) {
    return NULL;
  }

  sifFieldObject* py_field = (sifFieldObject*)field_obj;
  if (py_sif_field_check_cartesian(py_field, "deposit it") < 0)
    return NULL;

  /* A full pass over the field and a scatter over the grid: worth the GIL at
   * the particle counts this is for, as for the tessellation deposit. */
  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_grid_assign_cic(self->grid, py_field->field);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) return py_sif_field_raise_binning(status, "assign_cic");

  Py_RETURN_NONE;
}

static const char* const scheme_names[] = {NULL, "ngp", "cic", "tsc", "pcs"};

/* The scheme of that name, or UNKNOWN with a ValueError set. */
static sif_assignment_t scheme_from_name(const char* arg, const char* name) {
  for (int s = SIF_ASSIGNMENT_NGP; s <= SIF_ASSIGNMENT_PCS; s++)
    if (strcmp(name, scheme_names[s]) == 0)
      return (sif_assignment_t)s;
  PyErr_Format(PyExc_ValueError,
    "%s must be 'ngp', 'cic', 'tsc' or 'pcs', not '%s'", arg, name);
  return SIF_ASSIGNMENT_UNKNOWN;
}

/* Indexed by sif_grid_content_t; NULL for a content sif does not know. */
static const char* const content_names[] = {
  NULL, "density", "density-contrast"};

static PyObject* sifGrid_assign(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  sifGridObject* self = (sifGridObject*)self_obj;
  PyObject* field_obj = NULL;
  const char* scheme_name = "cic";
  int interlace = 0;

  static char* kwlist[] = {"field", "scheme", "interlace", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|s$p", kwlist, &sifFieldType,
        &field_obj, &scheme_name, &interlace)) {
    return NULL;
  }

  const sif_assignment_t scheme = scheme_from_name("scheme", scheme_name);
  if (scheme == SIF_ASSIGNMENT_UNKNOWN)
    return NULL;
  /* A plain deposit writes the cells in place; an interlaced one replaces
   * them. */
  if (interlace &&
      py_sif_grid_check_exports(self, "assign with interlace=True") < 0)
    return NULL;

  sifFieldObject* py_field = (sifFieldObject*)field_obj;
  if (py_sif_field_check_cartesian(py_field, "deposit it") < 0)
    return NULL;

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_grid_assign(self->grid, py_field->field,
    scheme, interlace ? SIF_GRID_INTERLACE : 0);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) return py_sif_field_raise_binning(status, "assign");

  Py_RETURN_NONE;
}

static PyObject* sifGrid_get_assignment(PyObject* self_obj, void* closure) {
  (void)closure;
  const sif_assignment_t a = ((sifGridObject*)self_obj)->grid->assignment;
  if (a >= SIF_ASSIGNMENT_NGP && a <= SIF_ASSIGNMENT_PCS)
    return PyUnicode_FromString(scheme_names[a]);
  Py_RETURN_NONE;
}

static PyObject* sifGrid_get_interlaced(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyBool_FromLong(((sifGridObject*)self_obj)->grid->interlaced != 0);
}

static PyObject* sifGrid_get_shot_noise(PyObject* self_obj, void* closure) {
  (void)closure;
  const sif_real noise = ((sifGridObject*)self_obj)->grid->shot_noise;
  if (noise > 0.0f)
    return PyFloat_FromDouble((double)noise);
  Py_RETURN_NONE;
}

static PyObject* sifGrid_get_content(PyObject* self_obj, void* closure) {
  (void)closure;
  const sif_grid_content_t c = ((sifGridObject*)self_obj)->grid->content;
  if (c == SIF_GRID_DENSITY || c == SIF_GRID_DENSITY_CONTRAST)
    return PyUnicode_FromString(content_names[c]);
  Py_RETURN_NONE;
}

static PyObject* sifGrid_get_n_cells(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyLong_FromUnsignedLong(((sifGridObject*)self_obj)->grid->n_cells);
}

static PyObject* sifGrid_get_total_cells(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyLong_FromUnsignedLongLong(
    ((sifGridObject*)self_obj)->grid->total_cells);
}

static PyObject* sifGrid_get_box_length(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyFloat_FromDouble(
    (double)((sifGridObject*)self_obj)->grid->box_length);
}

static PyObject* sifGrid_get_cell_length(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyFloat_FromDouble(
    (double)((sifGridObject*)self_obj)->grid->cell_length);
}

/* --- The cells --- */

#define EXPORT_CAPSULE "pysif.Grid.view"

int py_sif_grid_check_exports(sifGridObject* self, const char* action) {
  if (self->n_exports == 0)
    return 0;
  PyErr_Format(PyExc_BufferError,
    "cannot %s: the grid has %zd live array view%s (grid.values), and this "
    "replaces the cells they point into. Delete the views, or keep copies "
    "instead (grid.to_numpy()), first",
    action, self->n_exports, self->n_exports == 1 ? "" : "s");
  return -1;
}

/* The view's base: holds the grid alive, and counts as an export for as long
 * as the array does. */
static void export_release(PyObject* capsule) {
  sifGridObject* owner = (sifGridObject*)PyCapsule_GetContext(capsule);
  owner->n_exports--;
  Py_DECREF(owner);
}

/* A finder that failed part way may have left the grid without cells. */
static int check_values(const sifGridObject* self) {
  if (self->grid->values)
    return 0;
  PyErr_SetString(PyExc_ValueError, "the grid has no cell values");
  return -1;
}

/*
 * A read-only, zero-copy view of the cells. Read-only because a write from
 * Python would bypass what the grid records about its content.
 */
static PyObject* sifGrid_get_values(PyObject* self_obj, void* closure) {
  (void)closure;
  sifGridObject* self = (sifGridObject*)self_obj;
  if (check_values(self) < 0)
    return NULL;

  PyObject* guard =
    PyCapsule_New(self->grid->values, EXPORT_CAPSULE, export_release);
  if (!guard)
    return NULL;
  if (PyCapsule_SetContext(guard, self) < 0) {
    /* No context yet, so the destructor must not run as a release. */
    PyCapsule_SetDestructor(guard, NULL);
    Py_DECREF(guard);
    return NULL;
  }
  Py_INCREF(self);
  self->n_exports++;

  const npy_intp n = (npy_intp)self->grid->n_cells;
  npy_intp dims[3] = {n, n, n};
  PyObject* array = py_sif_wrap_borrowed(guard, 3, dims, self->grid->values);
  Py_DECREF(guard); /* the array holds it now, or it is released here */
  return array;
}

static PyObject* sifGrid_to_numpy(PyObject* self_obj, PyObject* unused) {
  (void)unused;
  const sifGridObject* self = (sifGridObject*)self_obj;
  if (check_values(self) < 0)
    return NULL;

  const npy_intp n = (npy_intp)self->grid->n_cells;
  npy_intp dims[3] = {n, n, n};
  PyObject* arr = PyArray_SimpleNew(3, dims, NPY_REAL_T);
  if (!arr)
    return NULL;
  memcpy(PyArray_DATA((PyArrayObject*)arr), self->grid->values,
    (size_t)self->grid->total_cells * sizeof(sif_real));
  return arr;
}

PyObject* pysif_grid_from_numpy(
  PyObject* module, PyObject* args, PyObject* kwds) {
  (void)module;
  PyObject* values_obj = NULL;
  double box_length;
  const char* content_name = NULL;
  const char* scheme_name = NULL;
  int interlaced = 0;
  PyObject* noise_obj = Py_None;
  static char* kwlist[] = {"values", "box_length", "content", "assignment",
    "interlaced", "shot_noise", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "Od|$szpO", kwlist, &values_obj,
        &box_length, &content_name, &scheme_name, &interlaced, &noise_obj))
    return NULL;

  double shot_noise = 0.0;
  if (noise_obj != Py_None) {
    shot_noise = PyFloat_AsDouble(noise_obj);
    if (PyErr_Occurred())
      return NULL;
    if (!(shot_noise > 0.0) || !isfinite(shot_noise)) {
      PyErr_SetString(
        PyExc_ValueError, "shot_noise must be a positive number or None");
      return NULL;
    }
  }

  /* What the cells hold cannot be told from their values, and the finders
   * check it, so it has no default. */
  sif_grid_content_t content = SIF_GRID_EMPTY;
  if (content_name && strcmp(content_name, "density") == 0)
    content = SIF_GRID_DENSITY;
  else if (content_name && strcmp(content_name, "density-contrast") == 0)
    content = SIF_GRID_DENSITY_CONTRAST;
  if (content == SIF_GRID_EMPTY) {
    if (content_name)
      PyErr_Format(PyExc_ValueError,
        "content must be 'density' or 'density-contrast', not '%s'",
        content_name);
    else
      PyErr_SetString(PyExc_TypeError,
        "content is required: 'density' or 'density-contrast'");
    return NULL;
  }

  sif_assignment_t scheme = SIF_ASSIGNMENT_UNKNOWN;
  if (scheme_name) {
    scheme = scheme_from_name("assignment", scheme_name);
    if (scheme == SIF_ASSIGNMENT_UNKNOWN)
      return NULL;
  }

  PyArrayObject* arr = py_sif_as_array(values_obj, NPY_REAL_T, "values");
  if (!arr)
    return NULL;

  const npy_intp* shape = PyArray_SHAPE(arr);
  if (PyArray_NDIM(arr) != 3 || shape[0] != shape[1] || shape[0] != shape[2] ||
      (unsigned long long)shape[0] > UINT32_MAX) {
    PyErr_SetString(
      PyExc_ValueError, "values must be a cubic 3D array, (n, n, n)");
    Py_DECREF(arr);
    return NULL;
  }

  sif_error_clear();
  sif_grid_t* grid =
    sif_grid_alloc((uint32_t)shape[0], (sif_real)box_length);
  if (!grid) {
    Py_DECREF(arr);
    return py_sif_raise(sif_error_status(), "grid_from_numpy");
  }
  memcpy(grid->values, PyArray_DATA(arr),
    (size_t)grid->total_cells * sizeof(sif_real));
  Py_DECREF(arr);
  grid->content = content;
  grid->assignment = scheme;
  grid->interlaced = interlaced ? 1u : 0u;
  grid->shot_noise = (sif_real)shot_noise;

  sifGridObject* obj = (sifGridObject*)sifGridType.tp_alloc(&sifGridType, 0);
  if (!obj) {
    sif_grid_free(grid);
    return PyErr_NoMemory();
  }
  obj->grid = grid;
  return (PyObject*)obj;
}

static PyGetSetDef sifGrid_getset[] = {
  {"n_cells", sifGrid_get_n_cells, NULL, "Cells per side.", NULL},
  {"total_cells", sifGrid_get_total_cells, NULL, "Total number of cells.",
    NULL},
  {"box_length", sifGrid_get_box_length, NULL, "Side length of the box.",
    NULL},
  {"cell_length", sifGrid_get_cell_length, NULL, "Side length of a cell.",
    NULL},
  {"values", sifGrid_get_values, NULL,
    "Cell values, indexed [ix, iy, iz], a read-only view.", NULL},
  {"content", sifGrid_get_content, NULL,
    "What the cells hold: 'density', 'density-contrast', or None if\n"
    "nothing was assigned.",
    NULL},
  {"assignment", sifGrid_get_assignment, NULL,
    "The assignment scheme ('ngp', 'cic', 'tsc' or 'pcs'), or None\n"
    "if unknown.",
    NULL},
  {"interlaced", sifGrid_get_interlaced, NULL,
    "Whether the grid was assigned with interlace=True.", NULL},
  {"shot_noise", sifGrid_get_shot_noise, NULL,
    "Poisson shot noise of the particles assigned, box volume * sum(w**2) /\n"
    "sum(w)**2, or None if unknown.",
    NULL},
  {NULL, NULL, NULL, NULL, NULL}};

static PyObject* sifGrid_assign_cic_tessellation(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  sifGridObject* self = (sifGridObject*)self_obj;
  PyObject* tess_obj = NULL;

  static char* kwlist[] = {"tessellation", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O!", kwlist, &sifTessellationType, &tess_obj)) {
    return NULL;
  }

  sifTessellationObject* py_tess = (sifTessellationObject*)tess_obj;

  /* The C entry point reports its refusals by logging, which a Python caller
     cannot see, so the two that a caller can actually cause are checked here
     and raised. */
  if (!py_tess->tess->samples || py_tess->tess->samples->n_particles == 0) {
    PyErr_SetString(PyExc_ValueError,
      "these samples have already been consumed by mesh(consume=True); there "
      "is nothing left to deposit");
    return NULL;
  }

  if (self->grid->box_length != py_tess->tess->box_length) {
    /* PyErr_Format has no float conversion, so anything carrying a double has
       to be rendered before it gets there. */
    char detail[256];
    snprintf(detail, sizeof(detail),
      "the grid spans a box of %g but the tessellation was built in one of %g",
      (double)self->grid->box_length, (double)py_tess->tess->box_length);
    PyErr_SetString(PyExc_ValueError, detail);
    return NULL;
  }

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_grid_assign_cic_tessellation(self->grid, py_tess->tess);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) return py_sif_field_raise_binning(
      status, "assign_cic_tessellation");

  Py_RETURN_NONE;
}

static PyObject* sifGrid_to_density_contrast(
  PyObject* self_obj, PyObject* args) {
  sifGridObject* self = (sifGridObject*)self_obj;

  sif_error_clear();
  const int status = sif_grid_to_density_contrast(self->grid);
  if (status != SIF_OK)
    return py_sif_raise(status, "to_density_contrast");

  Py_RETURN_NONE;
}

static PyMethodDef sifGrid_methods[] = {
  {"assign_cic", (PyCFunction)sifGrid_assign_cic, METH_VARARGS | METH_KEYWORDS,
    "assign_cic($self, field)\n"
    "--\n\n"
    "Deposit a particle field onto the grid with cloud-in-cell assignment.\n\n"
    "Args:\n"
    "    field: Particle field; coordinates in [0, box_length)."},
  {"assign", (PyCFunction)sifGrid_assign, METH_VARARGS | METH_KEYWORDS,
    "assign($self, field, scheme='cic', *, interlace=False)\n"
    "--\n\n"
    "Deposit a particle field onto the grid with a mass-assignment scheme.\n\n"
    "Args:\n"
    "    field: Particle field; coordinates in [0, box_length).\n"
    "    scheme: 'ngp', 'cic', 'tsc' or 'pcs'.\n"
    "    interlace: Average with a deposit shifted by half a cell."},
  {"assign_cic_tessellation", (PyCFunction)sifGrid_assign_cic_tessellation,
    METH_VARARGS | METH_KEYWORDS,
    "assign_cic_tessellation($self, tessellation)\n"
    "--\n\n"
    "Deposit a Tessellation's samples onto the grid with cloud-in-cell\n"
    "assignment.\n\n"
    "Args:\n"
    "    tessellation: Tessellation whose samples have not been consumed."},
  {"to_density_contrast", (PyCFunction)sifGrid_to_density_contrast, METH_NOARGS,
    "to_density_contrast($self)\n"
    "--\n\n"
    "Convert the cells from density to density contrast, in place."},
  {"to_numpy", (PyCFunction)sifGrid_to_numpy, METH_NOARGS,
    "to_numpy($self)\n"
    "--\n\n"
    "The cells as an array, a copy.\n\n"
    "Returns:\n"
    "    ndarray: (n_cells, n_cells, n_cells) array, indexed [ix, iy, iz]."},
  {NULL, NULL, 0, NULL}};

/* --- Type Object --- */
PyTypeObject sifGridType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name =
    "pysif.Grid", /* Updated Namespace and Capitalised */
  .tp_basicsize = sizeof(sifGridObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifGrid_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc =
    "Grid(n_cells, box_length)\n"
    "--\n\n"
    "A cubic grid of n_cells**3 cells over a periodic box.\n\n"
    "Args:\n"
    "    n_cells: Cells per side.\n"
    "    box_length: Side length of the box.",
  .tp_methods = sifGrid_methods,
  .tp_getset = sifGrid_getset,
  .tp_init = sifGrid_init,
  .tp_new = PyType_GenericNew,
};