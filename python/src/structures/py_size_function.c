/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_size_function.h"
#include "py_convert.h"
#include <numpy/arrayobject.h>

/* --- helpers --- */

/* A read-only view of an array of the object's, or None if it has none. */
static PyObject* view(
  PyObject* owner, int ndim, npy_intp* dims, int type, void* data) {
  if (!data)
    Py_RETURN_NONE;
  PyObject* array = PyArray_SimpleNewFromData(ndim, dims, type, data);
  if (!array)
    return NULL;
  Py_INCREF(owner);
  if (PyArray_SetBaseObject((PyArrayObject*)array, owner) < 0) {
    Py_DECREF(array);
    return NULL;
  }
  PyArray_CLEARFLAGS((PyArrayObject*)array, NPY_ARRAY_WRITEABLE);
  return array;
}

static PyObject* name_or_none(const char* name) {
  if (!name)
    Py_RETURN_NONE;
  return PyUnicode_FromString(name);
}

/* The enums as Python sees them, NULL for None. */
static const char* const UNITS[] = {
  [SIF_VSF_UNITS_LN_R] = "ln_r", [SIF_VSF_UNITS_R] = "r"};
static const char* const SOURCES[] = {[SIF_VSF_SOURCE_UNKNOWN] = NULL,
  [SIF_VSF_SOURCE_BOX] = "box",
  [SIF_VSF_SOURCE_SURVEY] = "survey",
  [SIF_VSF_SOURCE_MODEL] = "model"};
static const char* const JOINS[] = {[SIF_VSF_JOIN_NONE] = NULL,
  [SIF_VSF_JOIN_INDEPENDENT] = "independent",
  [SIF_VSF_JOIN_INVERTED_PHASES] = "inverted_phases"};
static const char* const METHODS[] = {
  [SIF_VSF_METHOD_NONE] = NULL, [SIF_VSF_METHOD_JACKKNIFE] = "jackknife"};

static PyObject* count_or_none(uint32_t n) {
  if (n == 0)
    Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(n);
}

/* --- SizeFunction --- */

#define VSF(obj) (((sifSizeFunctionObject*)(obj))->vsf)

/* SizeFunction() makes an empty one, whose properties are all None. */
#define VSF_OR_NONE(vsf, obj)                                                  \
  const sif_size_function_t* vsf = VSF(obj);                                   \
  (void)closure;                                                               \
  if (!vsf)                                                                    \
  Py_RETURN_NONE

static void sifSizeFunction_dealloc(PyObject* self_obj) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->owner)
    sif_size_function_free(self->vsf);
  self->vsf = NULL;
  Py_CLEAR(self->owner);
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifSizeFunction_init(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  (void)self_obj;
  (void)args;
  (void)kwds;
  return 0;
}

static PyObject* sifSizeFunction_get_n_bins(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return PyLong_FromUnsignedLong(vsf->n_bins);
}

static PyObject* sifSizeFunction_get_units(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return name_or_none(UNITS[vsf->units]);
}

static PyObject* sifSizeFunction_get_source(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return name_or_none(SOURCES[vsf->source]);
}

static PyObject* sifSizeFunction_get_join(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return name_or_none(JOINS[vsf->join]);
}

static PyObject* sifSizeFunction_get_n_boxes(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return count_or_none(vsf->n_boxes);
}

static PyObject* sifSizeFunction_get_volume(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  if (!(vsf->volume > 0.0))
    Py_RETURN_NONE;
  return PyFloat_FromDouble(vsf->volume);
}

static PyObject* sifSizeFunction_get_r_edges(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {(npy_intp)vsf->n_bins + 1};
  return view(self, 1, dims, NPY_REAL_T, vsf->r_edges);
}

static PyObject* sifSizeFunction_get_r_centres(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {vsf->n_bins};
  return view(self, 1, dims, NPY_REAL_T, vsf->r_centres);
}

static PyObject* sifSizeFunction_get_values(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {vsf->n_bins};
  return view(self, 1, dims, NPY_REAL_T, vsf->values);
}

static PyObject* sifSizeFunction_get_counts(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {vsf->n_bins};
  return view(self, 1, dims, NPY_UINT64, vsf->counts);
}

static PyObject* sifSizeFunction_get_poisson_error(
  PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {vsf->n_bins};
  return view(self, 1, dims, NPY_REAL_T, vsf->poisson_error);
}

static PyObject* sifSizeFunction_get_effective_volume(
  PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[1] = {vsf->n_bins};
  return view(self, 1, dims, NPY_REAL_T, vsf->effective_volume);
}

static PyObject* sifSizeFunction_get_method(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return name_or_none(METHODS[vsf->method]);
}

static PyObject* sifSizeFunction_get_regions_per_side(
  PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return count_or_none(vsf->regions_per_side);
}

static PyObject* sifSizeFunction_get_n_regions(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  return count_or_none(vsf->n_regions);
}

static PyObject* sifSizeFunction_get_region_counts(
  PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[2] = {vsf->n_regions, vsf->n_bins};
  return view(self, 2, dims, NPY_UINT64, vsf->region_counts);
}

static PyObject* sifSizeFunction_get_covariance(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  npy_intp dims[2] = {vsf->n_bins, vsf->n_bins};
  return view(self, 2, dims, NPY_FLOAT64, vsf->covariance);
}

static PyObject* sifSizeFunction_get_covariance_error(
  PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  if (!vsf->covariance)
    Py_RETURN_NONE;
  npy_intp dims[1] = {vsf->n_bins};
  PyObject* array = PyArray_SimpleNew(1, dims, NPY_REAL_T);
  if (!array)
    return NULL;
  sif_error_clear();
  const int status = sif_size_function_covariance_error(
    vsf, (sif_real*)PyArray_DATA((PyArrayObject*)array));
  if (status != SIF_OK) {
    Py_DECREF(array);
    return py_sif_raise(status, "covariance_error");
  }
  return array;
}

static PyObject* sifSizeFunction_get_domain(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  const sif_emu_domain_t* d = vsf->domain;
  if (!d)
    Py_RETURN_NONE;
  return Py_BuildValue("{s:O,s:I,s:d,s:d,s:d}", "in_domain",
    d->in_domain ? Py_True : Py_False, "n_bins_outside",
    (unsigned int)d->n_bins_outside, "nu_origin", (double)d->nu_origin,
    "first_step_mass", (double)d->first_step_mass, "expected_error",
    (double)d->expected_error);
}

/* The metadata, as a new dict in the order keys were set. */
static PyObject* sifSizeFunction_get_metadata(PyObject* self, void* closure) {
  VSF_OR_NONE(vsf, self);
  PyObject* dict = PyDict_New();
  for (uint32_t m = 0; dict && m < sif_size_function_meta_count(vsf); m++) {
    const char* key = sif_size_function_meta_name(vsf, m);
    PyObject* value = NULL;
    switch (sif_size_function_meta_kind(vsf, key)) {
    case SIF_META_INT:
      value = PyLong_FromLongLong(
        (long long)sif_size_function_meta_int_get(vsf, key));
      break;
    case SIF_META_REAL:
      value = PyFloat_FromDouble(sif_size_function_meta_real_get(vsf, key));
      break;
    case SIF_META_STRING:
      value = PyUnicode_FromString(sif_size_function_meta_string_get(vsf, key));
      break;
    default:
      value = Py_NewRef(Py_None);
    }
    if (!value || PyDict_SetItemString(dict, key, value) < 0) {
      Py_XDECREF(value);
      Py_CLEAR(dict);
      break;
    }
    Py_DECREF(value);
  }
  return dict;
}

static PyObject* sifSizeFunction_set_metadata(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* key;
  PyObject* value;
  static char* kwlist[] = {"key", "value", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "sO", kwlist, &key, &value))
    return NULL;
  sif_size_function_t* vsf = VSF(self);

  char what[128];
  snprintf(what, sizeof what, "set_metadata: '%.64s'", key);
  py_sif_value_t v;
  if (py_sif_value_from(value, what, &v) < 0)
    return NULL;

  int status = SIF_OK;
  sif_error_clear();
  switch (v.kind) {
  case PY_SIF_VALUE_NONE:
    status = sif_size_function_meta_remove(vsf, key);
    break;
  case PY_SIF_VALUE_BOOL:
  case PY_SIF_VALUE_INT:
    status = sif_size_function_meta_int_set(vsf, key, v.i);
    break;
  case PY_SIF_VALUE_REAL:
    status = sif_size_function_meta_real_set(vsf, key, v.d);
    break;
  case PY_SIF_VALUE_TEXT:
    status = sif_size_function_meta_string_set(vsf, key, v.s);
    break;
  }
  py_sif_value_clear(&v);
  if (status != SIF_OK)
    return py_sif_raise(status, "set_metadata");
  Py_RETURN_NONE;
}

static PyMethodDef sifSizeFunction_methods[] = {
  {"set_metadata", (PyCFunction)sifSizeFunction_set_metadata,
    METH_VARARGS | METH_KEYWORDS,
    "set_metadata($self, key, value)\n"
    "--\n\n"
    "Set a named value of the size function.\n\n"
    "Args:\n"
    "    key: Name, matched without regard to case.\n"
    "    value: An int, float, bool (kept as 1 or 0) or str, or the NumPy\n"
    "        scalar of one; None removes the key."},
  {NULL}};

static PyGetSetDef sifSizeFunction_getset[] = {
  {"n_bins", sifSizeFunction_get_n_bins, NULL, "Number of radius bins.", NULL},
  {"units", sifSizeFunction_get_units, NULL,
    "'ln_r' for dn/dlnR, 'r' for dn/dR.", NULL},
  {"source", sifSizeFunction_get_source, NULL,
    "'box', 'survey' or 'model'; None if the file it was read from does not\n"
    "say.",
    NULL},
  {"join", sifSizeFunction_get_join, NULL,
    "Relation of the boxes or footprints measured as one volume:\n"
    "'independent' or 'inverted_phases'; None if not joined.",
    NULL},
  {"n_boxes", sifSizeFunction_get_n_boxes, NULL,
    "Number of boxes or survey footprints measured; None for a model or if\n"
    "unknown.",
    NULL},
  {"volume", sifSizeFunction_get_volume, NULL,
    "Total volume of the boxes; None if not from boxes or unknown.", NULL},
  {"r_edges", sifSizeFunction_get_r_edges, NULL, "Bin edges, n_bins + 1.",
    NULL},
  {"r_centres", sifSizeFunction_get_r_centres, NULL, "Bin centres.", NULL},
  {"values", sifSizeFunction_get_values, NULL,
    "Number density of voids per bin, per unit of units.", NULL},
  {"counts", sifSizeFunction_get_counts, NULL,
    "Number of voids per bin; None for a model.", NULL},
  {"poisson_error", sifSizeFunction_get_poisson_error, NULL,
    "Poisson error of values; None for a model.", NULL},
  {"effective_volume", sifSizeFunction_get_effective_volume, NULL,
    "Survey volume a void of each bin could be centred in, averaged over the\n"
    "bin; None if not from a survey.",
    NULL},
  {"method", sifSizeFunction_get_method, NULL,
    "How the covariance was estimated: 'jackknife'; None without one.", NULL},
  {"regions_per_side", sifSizeFunction_get_regions_per_side, NULL,
    "Regions along each side of a box; None for a survey or without a\n"
    "covariance.",
    NULL},
  {"n_regions", sifSizeFunction_get_n_regions, NULL,
    "Regions the covariance was estimated from; None without one.", NULL},
  {"region_counts", sifSizeFunction_get_region_counts, NULL,
    "Number of voids per region and bin, (n_regions, n_bins); None without a\n"
    "covariance.",
    NULL},
  {"covariance", sifSizeFunction_get_covariance, NULL,
    "Covariance of values, (n_bins, n_bins); None if not computed.", NULL},
  {"covariance_error", sifSizeFunction_get_covariance_error, NULL,
    "Square root of the diagonal of covariance; None if not computed.", NULL},
  {"domain", sifSizeFunction_get_domain, NULL,
    "The emulator's domain report, or None if the emulator was not used.",
    NULL},
  {"metadata", sifSizeFunction_get_metadata, NULL,
    "dict: Named values describing the size function, a copy.", NULL},
  {NULL}};

PyTypeObject sifSizeFunctionType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name = "pysif.SizeFunction",
  .tp_basicsize = sizeof(sifSizeFunctionObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifSizeFunction_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "SizeFunction()\n"
            "--\n\n"
            "A void size function: number density of voids per radius bin,\n"
            "measured or modelled.",
  .tp_methods = sifSizeFunction_methods,
  .tp_getset = sifSizeFunction_getset,
  .tp_init = sifSizeFunction_init,
  .tp_new = PyType_GenericNew,
};

PyObject* py_sif_wrap_size_function(sif_size_function_t* vsf) {
  sifSizeFunctionObject* obj =
    (sifSizeFunctionObject*)sifSizeFunctionType.tp_alloc(
      &sifSizeFunctionType, 0);
  if (!obj) {
    sif_size_function_free(vsf);
    return PyErr_NoMemory();
  }
  obj->vsf = vsf;
  return (PyObject*)obj;
}

/* --- SizeFunctionSet --- */

#define SET(obj) (((sifSizeFunctionSetObject*)(obj))->set)

static void sifSizeFunctionSet_dealloc(PyObject* self) {
  sif_size_function_set_free(SET(self));
  Py_TYPE(self)->tp_free(self);
}

static Py_ssize_t sifSizeFunctionSet_length(PyObject* self) {
  return SET(self) ? (Py_ssize_t)SET(self)->n_vsfs : 0;
}

/* Python has already added the length to a negative index. */
static PyObject* sifSizeFunctionSet_item(PyObject* self, Py_ssize_t i) {
  if (i < 0 || i >= sifSizeFunctionSet_length(self)) {
    PyErr_SetString(PyExc_IndexError, "size function index out of range");
    return NULL;
  }
  sifSizeFunctionObject* item =
    (sifSizeFunctionObject*)sifSizeFunctionType.tp_alloc(
      &sifSizeFunctionType, 0);
  if (!item)
    return NULL;
  Py_INCREF(self);
  item->owner = self;
  item->vsf = SET(self)->size_functions[i];
  return (PyObject*)item;
}

static PyObject* sifSizeFunctionSet_get_covariance(
  PyObject* self, void* closure) {
  (void)closure;
  const sif_size_function_set_t* set = SET(self);
  if (!set)
    Py_RETURN_NONE;
  npy_intp dims[2] = {set->offsets[set->n_vsfs], set->offsets[set->n_vsfs]};
  return view(self, 2, dims, NPY_FLOAT64, set->covariance);
}

static PyObject* sifSizeFunctionSet_cross_covariance(
  PyObject* self, PyObject* args, PyObject* kwds) {
  static char* kwlist[] = {"row", "column", NULL};
  Py_ssize_t index[2];
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "nn", kwlist, &index[0], &index[1]))
    return NULL;

  const Py_ssize_t n = sifSizeFunctionSet_length(self);
  for (int k = 0; k < 2; k++) {
    if (index[k] < 0)
      index[k] += n;
    if (index[k] < 0 || index[k] >= n) {
      PyErr_Format(PyExc_IndexError,
        "%s: out of range (the set has %zd size functions)", kwlist[k], n);
      return NULL;
    }
  }

  const sif_size_function_set_t* set = SET(self);
  npy_intp dims[2] = {set->size_functions[index[0]]->n_bins,
    set->size_functions[index[1]]->n_bins};
  PyObject* array = PyArray_SimpleNew(2, dims, NPY_FLOAT64);
  if (!array)
    return NULL;
  sif_error_clear();
  const int status =
    sif_size_function_set_cross_covariance(set, (uint32_t)index[0],
      (uint32_t)index[1], (double*)PyArray_DATA((PyArrayObject*)array));
  if (status != SIF_OK) {
    Py_DECREF(array);
    return py_sif_raise(status, "cross_covariance");
  }
  return array;
}

static PySequenceMethods sifSizeFunctionSet_sequence = {
  .sq_length = sifSizeFunctionSet_length,
  .sq_item = sifSizeFunctionSet_item,
};

static PyMethodDef sifSizeFunctionSet_methods[] = {
  {"cross_covariance", (PyCFunction)sifSizeFunctionSet_cross_covariance,
    METH_VARARGS | METH_KEYWORDS,
    "cross_covariance($self, row, column)\n"
    "--\n\n"
    "Covariance between the bins of two size functions of the set.\n\n"
    "Args:\n"
    "    row: Index of the size function along the rows.\n"
    "    column: Index of the size function along the columns.\n\n"
    "Returns:\n"
    "    ndarray: One row per bin of the first, one column per bin of the\n"
    "        second."},
  {NULL}};

static PyGetSetDef sifSizeFunctionSet_getset[] = {
  {"covariance", sifSizeFunctionSet_get_covariance, NULL,
    "Covariance of the bins of all the size functions, one after the other.",
    NULL},
  {NULL}};

PyTypeObject sifSizeFunctionSetType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name = "pysif.SizeFunctionSet",
  .tp_basicsize = sizeof(sifSizeFunctionSetObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifSizeFunctionSet_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "SizeFunctionSet()\n"
            "--\n\n"
            "Size functions measured on the same boxes, with the covariance\n"
            "between them. len(), indexing and iteration give each\n"
            "SizeFunction.",
  .tp_as_sequence = &sifSizeFunctionSet_sequence,
  .tp_methods = sifSizeFunctionSet_methods,
  .tp_getset = sifSizeFunctionSet_getset,
  .tp_new = PyType_GenericNew,
};

PyObject* py_sif_wrap_size_function_set(sif_size_function_set_t* set) {
  sifSizeFunctionSetObject* obj =
    (sifSizeFunctionSetObject*)sifSizeFunctionSetType.tp_alloc(
      &sifSizeFunctionSetType, 0);
  if (!obj) {
    sif_size_function_set_free(set);
    return PyErr_NoMemory();
  }
  obj->set = set;
  return (PyObject*)obj;
}
