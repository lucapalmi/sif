/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_size_function.h"
#include "py_convert.h"

#include "sif/measure/size_function.h"
#include "sif/utils/align.h"
#include "structures/py_catalogue.h"
#include "structures/py_chain_mesh.h"
#include "structures/py_grid.h"
#include "structures/py_size_function.h"
#include <numpy/arrayobject.h>
#include <stdbool.h>

/* --- Functional API Implementation --- */

PyObject* py_sif_size_function_bins(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  double start, stop;
  PyObject* n_obj = Py_None;
  PyObject* size_obj = Py_None;
  const char* scale_str = "ln";

  static char* kwlist[] = {
    "start", "stop", "n_bins", "bin_size", "scale", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "dd|O$Os", kwlist, &start, &stop,
        &n_obj, &size_obj, &scale_str)) {
    return NULL;
  }

  if ((n_obj == Py_None) == (size_obj == Py_None)) {
    PyErr_Format(PyExc_TypeError, "n_bins, bin_size: %s given (expected one)",
      n_obj == Py_None ? "neither" : "both");
    return NULL;
  }
  uint32_t n_bins = 0;
  double bin_size = 0.0;
  if (n_obj != Py_None && !py_sif_u32_arg(n_obj, &n_bins))
    return NULL;
  if (size_obj != Py_None) {
    bin_size = PyFloat_AsDouble(size_obj);
    if (bin_size == -1.0 && PyErr_Occurred())
      return NULL;
  }

  sif_option scale = SIF_VSF_BIN_LN;
  if (strcmp(scale_str, "linear") == 0) {
    scale = SIF_VSF_BIN_LINEAR;
  } else if (strcmp(scale_str, "ln") != 0) {
    PyErr_Format(
      PyExc_ValueError, "scale: '%s' (expected 'ln' or 'linear')", scale_str);
    return NULL;
  }

  sif_error_clear();
  sif_real* edges =
    sif_size_function_bins(start, stop, n_bins, bin_size, scale, &n_bins);
  if (!edges)
    return py_sif_raise(sif_error_status(), "size_function_bins");

  npy_intp dims[1] = {(npy_intp)n_bins + 1};
  PyObject* out = PyArray_SimpleNew(1, dims, NPY_REAL_T);
  if (out)
    memcpy(PyArray_DATA((PyArrayObject*)out), edges,
      (size_t)dims[0] * sizeof(sif_real));
  sif_free_aligned(edges);
  return out;
}

/* --- boxes --- */

/* The catalogues= of a call: n_vsfs x n_boxes, and whether they came as one
 * per size function. */
typedef struct {
  PyObject* held; /* list of every Catalogue, which keeps them alive */
  const sif_catalogue_t** cats;
  uint32_t n_vsfs;
  uint32_t n_boxes;
  bool is_set;
} box_catalogues;

static void box_catalogues_clear(box_catalogues* in) {
  Py_CLEAR(in->held);
  PyMem_Free(in->cats);
  in->cats = NULL;
}

/* A tuple of what obj holds: a copy, as a list may change under the call. */
static PyObject* tuple_of(PyObject* obj, const char* name, const char* what) {
  if (!PyList_Check(obj) && !PyTuple_Check(obj)) {
    PyErr_Format(PyExc_TypeError, "%s: %s (expected %s)", name,
      Py_TYPE(obj)->tp_name, what);
    return NULL;
  }
  PyObject* items = PySequence_Tuple(obj);
  if (items && PyTuple_GET_SIZE(items) == 0) {
    PyErr_Format(PyExc_ValueError, "%s: empty (expected %s)", name, what);
    Py_CLEAR(items);
  }
  return items;
}

static int hold_catalogue(PyObject* held, PyObject* obj, const char* name) {
  if (!PyObject_TypeCheck(obj, &sifCatalogueType)) {
    PyErr_Format(PyExc_TypeError, "%s: %s (expected a Catalogue)", name,
      Py_TYPE(obj)->tp_name);
    return -1;
  }
  if (!((sifCatalogueObject*)obj)->catalogue) {
    PyErr_Format(PyExc_RuntimeError, "%s: not initialised", name);
    return -1;
  }
  return PyList_Append(held, obj);
}

/*
 * One Catalogue is one box. In a list, each is a size function of its own, or
 * with join a box of the same one; with join a list of lists is both.
 */
static int box_catalogues_from(PyObject* obj, bool joined, box_catalogues* in) {
  memset(in, 0, sizeof *in);
  in->n_vsfs = in->n_boxes = 1;
  PyObject* items = NULL;
  in->held = PyList_New(0);
  if (!in->held)
    return -1;

  if (PyObject_TypeCheck(obj, &sifCatalogueType)) {
    if (joined) {
      PyErr_SetString(PyExc_ValueError,
        "join: given for one Catalogue (expected a list of boxes)");
      goto fail;
    }
    if (hold_catalogue(in->held, obj, "catalogues") != 0)
      goto fail;
  } else {
    items = tuple_of(obj, "catalogues", "a Catalogue or a list of them");
    if (!items)
      goto fail;
    const Py_ssize_t n = PyTuple_GET_SIZE(items);
    PyObject* head = PyTuple_GET_ITEM(items, 0);
    const bool nested = PyList_Check(head) || PyTuple_Check(head);
    if (nested && !joined) {
      PyErr_SetString(PyExc_ValueError,
        "join: not given for lists of boxes (expected 'independent' or "
        "'inverted_phases')");
      goto fail;
    }
    if (n > (Py_ssize_t)UINT32_MAX) {
      PyErr_SetString(PyExc_ValueError, "catalogues: too many");
      goto fail;
    }

    char name[64];
    in->is_set = nested || !joined;
    if (in->is_set)
      in->n_vsfs = (uint32_t)n;
    else
      in->n_boxes = (uint32_t)n;
    for (Py_ssize_t i = 0; i < n; i++) {
      snprintf(name, sizeof name, "catalogues[%zd]", i);
      PyObject* item = PyTuple_GET_ITEM(items, i);
      if (!nested) {
        if (hold_catalogue(in->held, item, name) != 0)
          goto fail;
        continue;
      }
      PyObject* boxes = tuple_of(item, name, "a list of boxes");
      if (!boxes)
        goto fail;
      const Py_ssize_t m = PyTuple_GET_SIZE(boxes);
      int status = 0;
      if (i == 0) {
        in->n_boxes = (uint32_t)m;
      } else if (m != (Py_ssize_t)in->n_boxes) {
        PyErr_Format(PyExc_ValueError,
          "%s: %zd boxes (expected %u, as in the first)", name, m, in->n_boxes);
        status = -1;
      }
      for (Py_ssize_t j = 0; status == 0 && j < m; j++) {
        snprintf(name, sizeof name, "catalogues[%zd][%zd]", i, j);
        status = hold_catalogue(in->held, PyTuple_GET_ITEM(boxes, j), name);
      }
      Py_DECREF(boxes);
      if (status != 0)
        goto fail;
    }
  }

  const Py_ssize_t total = PyList_GET_SIZE(in->held);
  in->cats = PyMem_Malloc((size_t)total * sizeof *in->cats);
  if (!in->cats) {
    PyErr_NoMemory();
    goto fail;
  }
  for (Py_ssize_t c = 0; c < total; c++)
    in->cats[c] =
      ((sifCatalogueObject*)PyList_GET_ITEM(in->held, c))->catalogue;
  Py_XDECREF(items);
  return 0;

fail:
  Py_XDECREF(items);
  box_catalogues_clear(in);
  return -1;
}

/* The r_edges= of a call: one array for every size function, or one each. */
typedef struct {
  PyObject* held; /* list of the arrays */
  const sif_real** edges;
  uint32_t* n_bins;
} box_edges;

static void box_edges_clear(box_edges* in) {
  Py_CLEAR(in->held);
  PyMem_Free(in->edges);
  PyMem_Free(in->n_bins);
  in->edges = NULL;
  in->n_bins = NULL;
}

static bool is_array_like(PyObject* obj) {
  return PyList_Check(obj) || PyTuple_Check(obj) ||
         (PyArray_Check(obj) && PyArray_NDIM((PyArrayObject*)obj) > 0);
}

static int box_edges_from(PyObject* obj, uint32_t n_vsfs, box_edges* in) {
  memset(in, 0, sizeof *in);
  PyObject* items = NULL;
  in->held = PyList_New(0);
  in->edges = PyMem_Calloc(n_vsfs, sizeof *in->edges);
  in->n_bins = PyMem_Calloc(n_vsfs, sizeof *in->n_bins);
  if (!in->held || !in->edges || !in->n_bins) {
    if (!PyErr_Occurred())
      PyErr_NoMemory();
    goto fail;
  }

  if (PyList_Check(obj) || PyTuple_Check(obj) ||
      (PyArray_Check(obj) && PyArray_NDIM((PyArrayObject*)obj) == 2)) {
    items = PySequence_Tuple(obj);
    if (!items)
      goto fail;
    if (PyTuple_GET_SIZE(items) == 0 ||
        !is_array_like(PyTuple_GET_ITEM(items, 0)))
      Py_CLEAR(items); /* a plain list of radii */
  }
  if (items && PyTuple_GET_SIZE(items) != (Py_ssize_t)n_vsfs) {
    PyErr_Format(PyExc_ValueError,
      "r_edges: %zd arrays for %u size function%s (expected one array, or one "
      "each)",
      PyTuple_GET_SIZE(items), n_vsfs, n_vsfs == 1 ? "" : "s");
    goto fail;
  }

  for (uint32_t v = 0; v < n_vsfs; v++) {
    if (v > 0 && !items) {
      in->edges[v] = in->edges[0];
      in->n_bins[v] = in->n_bins[0];
      continue;
    }
    char name[32] = "r_edges";
    if (items)
      snprintf(name, sizeof name, "r_edges[%u]", v);
    PyArrayObject* arr = NULL;
    if (py_sif_column(items ? PyTuple_GET_ITEM(items, v) : obj, name, -1,
          "edge", &arr) != 0)
      goto fail;
    if (!arr) {
      PyErr_Format(PyExc_TypeError, "%s: None (expected an array)", name);
      goto fail;
    }
    const npy_intp n = PyArray_SHAPE(arr)[0];
    const int status = PyList_Append(in->held, (PyObject*)arr);
    Py_DECREF(arr);
    if (status != 0)
      goto fail;
    if (n < 2 || n > (npy_intp)UINT32_MAX) {
      PyErr_Format(PyExc_ValueError, "%s: %zd edges (expected at least 2)",
        name, (Py_ssize_t)n);
      goto fail;
    }
    in->edges[v] = PyArray_DATA(arr);
    in->n_bins[v] = (uint32_t)(n - 1);
  }
  Py_XDECREF(items);
  return 0;

fail:
  Py_XDECREF(items);
  box_edges_clear(in);
  return -1;
}

static int parse_units(const char* name, sif_vsf_units_t* out) {
  if (strcmp(name, "ln_r") == 0) {
    *out = SIF_VSF_UNITS_LN_R;
  } else if (strcmp(name, "r") == 0) {
    *out = SIF_VSF_UNITS_R;
  } else {
    PyErr_Format(
      PyExc_ValueError, "units: '%s' (expected 'ln_r' or 'r')", name);
    return -1;
  }
  return 0;
}

static int parse_join(const char* name, sif_vsf_join_t* out) {
  if (!name) {
    *out = SIF_VSF_JOIN_NONE;
  } else if (strcmp(name, "independent") == 0) {
    *out = SIF_VSF_JOIN_INDEPENDENT;
  } else if (strcmp(name, "inverted_phases") == 0) {
    *out = SIF_VSF_JOIN_INVERTED_PHASES;
  } else {
    PyErr_Format(PyExc_ValueError,
      "join: '%s' (expected None, 'independent' or 'inverted_phases')", name);
    return -1;
  }
  return 0;
}

/* PyArg_ParseTupleAndKeywords() has no required keyword-only arguments. */
static int require_units(const char* units, const char* function) {
  if (units)
    return 0;
  PyErr_Format(PyExc_TypeError,
    "%s() missing required keyword argument 'units' ('ln_r' or 'r')", function);
  return -1;
}

PyObject* py_sif_size_function_poisson(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* cats_obj;
  PyObject* edges_obj;
  double box_length;
  const char* units_str = NULL;
  const char* join_str = NULL;
  static char* kwlist[] = {
    "catalogues", "box_length", "r_edges", "units", "join", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OdO|$sz", kwlist, &cats_obj,
        &box_length, &edges_obj, &units_str, &join_str))
    return NULL;

  sif_vsf_units_t units;
  sif_vsf_join_t join;
  if (require_units(units_str, "size_function_poisson") != 0 ||
      parse_units(units_str, &units) != 0 || parse_join(join_str, &join) != 0)
    return NULL;

  box_catalogues boxes;
  if (box_catalogues_from(cats_obj, join != SIF_VSF_JOIN_NONE, &boxes) != 0)
    return NULL;
  if (boxes.is_set) {
    PyErr_SetString(PyExc_ValueError,
      "catalogues: several size functions (expected one Catalogue, or the "
      "boxes of one with join)");
    box_catalogues_clear(&boxes);
    return NULL;
  }
  box_edges edges;
  if (box_edges_from(edges_obj, 1, &edges) != 0) {
    box_catalogues_clear(&boxes);
    return NULL;
  }

  sif_size_function_t* vsf = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS vsf =
    sif_size_function_poisson(boxes.cats, boxes.n_boxes, (sif_real)box_length,
      edges.edges[0], edges.n_bins[0], units, join);
  PY_SIF_END_ALLOW_THREADS

  box_edges_clear(&edges);
  box_catalogues_clear(&boxes);
  if (!vsf)
    return py_sif_raise(sif_error_status(), "size_function_poisson");
  return py_sif_wrap_size_function(vsf);
}

PyObject* py_sif_size_function_covariance(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* cats_obj;
  PyObject* edges_obj;
  double box_length;
  uint32_t regions_per_side;
  const char* units_str = NULL;
  const char* join_str = NULL;
  static char* kwlist[] = {"catalogues", "box_length", "r_edges",
    "regions_per_side", "units", "join", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OdOO&|$sz", kwlist, &cats_obj,
        &box_length, &edges_obj, py_sif_u32_arg, &regions_per_side, &units_str,
        &join_str))
    return NULL;

  sif_vsf_units_t units;
  sif_vsf_join_t join;
  if (require_units(units_str, "size_function_covariance") != 0 ||
      parse_units(units_str, &units) != 0 || parse_join(join_str, &join) != 0)
    return NULL;

  box_catalogues boxes;
  if (box_catalogues_from(cats_obj, join != SIF_VSF_JOIN_NONE, &boxes) != 0)
    return NULL;
  box_edges edges;
  if (box_edges_from(edges_obj, boxes.n_vsfs, &edges) != 0) {
    box_catalogues_clear(&boxes);
    return NULL;
  }

  const bool is_set = boxes.is_set;
  sif_size_function_t* vsf = NULL;
  sif_size_function_set_t* set = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS if (is_set) set = sif_size_function_set_covariance(
    boxes.cats, boxes.n_vsfs, boxes.n_boxes, (sif_real)box_length, edges.edges,
    edges.n_bins, regions_per_side, units, join);
  else vsf = sif_size_function_covariance(boxes.cats, boxes.n_boxes,
    (sif_real)box_length, edges.edges[0], edges.n_bins[0], regions_per_side,
    units, join);
  PY_SIF_END_ALLOW_THREADS

  box_edges_clear(&edges);
  box_catalogues_clear(&boxes);
  if (!vsf && !set)
    return py_sif_raise(sif_error_status(), "size_function_covariance");
  return is_set ? py_sif_wrap_size_function_set(set)
                : py_sif_wrap_size_function(vsf);
}

/* --- surveys --- */

PyObject* py_sif_size_function_survey(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* cat_obj;
  PyObject* mesh_obj;
  PyObject* grid_obj;
  uint32_t n_bins;
  double min_footprint;
  unsigned int subcell = 2;
  const char* bin_str = "ln";
  double r_min = 0.0;
  double r_max = 0.0;

  static char* kwlist[] = {"catalogue", "random_mesh", "grid", "n_bins",
    "min_footprint", "subcell", "bins", "r_min", "r_max", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O!O!O&d|O&sdd", kwlist,
        &sifCatalogueType, &cat_obj, &sifChainMeshType, &mesh_obj, &sifGridType,
        &grid_obj, py_sif_u32_arg, &n_bins, &min_footprint, py_sif_u32_arg,
        &subcell, &bin_str, &r_min, &r_max)) {
    return NULL;
  }

  sif_option options = SIF_VSF_BIN_LN;
  if (strcmp(bin_str, "linear") == 0) {
    options = SIF_VSF_BIN_LINEAR;
  } else if (strcmp(bin_str, "ln") != 0) {
    PyErr_Format(
      PyExc_ValueError, "bins: '%s' (expected 'ln' or 'linear')", bin_str);
    return NULL;
  }

  const sif_catalogue_t* cat = ((sifCatalogueObject*)cat_obj)->catalogue;
  const sif_chain_mesh_t* mesh = ((sifChainMeshObject*)mesh_obj)->mesh;
  const sif_grid_t* grid = ((sifGridObject*)grid_obj)->grid;
  if (!cat || !mesh || !grid) {
    PyErr_SetString(PyExc_RuntimeError,
      "catalogue, random_mesh or grid: not initialised");
    return NULL;
  }

  sif_size_function_t* vsf = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS vsf = sif_size_function_survey(cat, mesh, grid,
    n_bins, (sif_real)min_footprint, (uint32_t)subcell, options, (sif_real)r_min,
    (sif_real)r_max);
  PY_SIF_END_ALLOW_THREADS

  if (!vsf)
    return py_sif_raise(sif_error_status(), "size_function_survey");
  return py_sif_wrap_size_function(vsf);
}
