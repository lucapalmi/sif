/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_size_function.h"
#include "structures/py_catalogue.h"
#include <numpy/arrayobject.h>

static void sifSizeFunction_dealloc(PyObject* self_obj) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (self->vsf != NULL) {
    sif_size_function_free(self->vsf);
    self->vsf = NULL;
  }
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifSizeFunction_init(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  self->vsf = NULL;
  return 0;
}

/* --- Properties (Getters) --- */

static PyObject* sifSizeFunction_get_n_bins(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf)
    Py_RETURN_NONE;
  return PyLong_FromUnsignedLong(self->vsf->n_bins);
}

static PyObject* sifSizeFunction_get_options(
  PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf)
    Py_RETURN_NONE;
  return PyLong_FromUnsignedLong((unsigned long)self->vsf->options);
}

static PyObject* sifSizeFunction_get_r_min(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf)
    Py_RETURN_NONE;
  return PyFloat_FromDouble((double)self->vsf->r_min);
}

static PyObject* sifSizeFunction_get_r_max(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf)
    Py_RETURN_NONE;
  return PyFloat_FromDouble((double)self->vsf->r_max);
}

static PyObject* sifSizeFunction_get_r_edges(
  PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->r_edges)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->vsf->n_bins + 1};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->vsf->r_edges);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifSizeFunction_get_r_centres(
  PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->r_centres)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->vsf->n_bins};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->vsf->r_centres);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifSizeFunction_get_counts(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->counts)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->vsf->n_bins};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_UINT64, self->vsf->counts);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifSizeFunction_get_vsf(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->vsf)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->vsf->n_bins};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->vsf->vsf);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

/* ADDED: Getter function mapping the raw error values to a continuous Python
 * memory view */
static PyObject* sifSizeFunction_get_err(PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->err)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->vsf->n_bins};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->vsf->err);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifSizeFunction_get_domain(
  PyObject* self_obj, void* closure) {
  sifSizeFunctionObject* self = (sifSizeFunctionObject*)self_obj;
  if (!self->vsf || !self->vsf->has_domain)
    Py_RETURN_NONE;

  const sif_emu_domain_t* d = &self->vsf->domain;
  return Py_BuildValue("{s:O,s:I,s:d,s:d,s:d}", "in_domain",
    d->in_domain ? Py_True : Py_False, "n_bins_outside",
    (unsigned int)d->n_bins_outside, "nu_origin", (double)d->nu_origin,
    "first_step_mass", (double)d->first_step_mass, "expected_error",
    (double)d->expected_error);
}

static PyGetSetDef sifSizeFunction_getset[] = {
  {"n_bins", sifSizeFunction_get_n_bins, NULL, "Number of radial bins", NULL},
  {"options", sifSizeFunction_get_options, NULL,
    "Options the size function was computed with.",
    NULL},
  {"r_min", sifSizeFunction_get_r_min, NULL,
    "Minimum radius.", NULL},
  {"r_max", sifSizeFunction_get_r_max, NULL,
    "Maximum radius.", NULL},
  {"r_edges", sifSizeFunction_get_r_edges, NULL, "1D array of bin edges", NULL},
  {"r_centres", sifSizeFunction_get_r_centres, NULL, "1D array of bin centres",
    NULL},
  {"counts", sifSizeFunction_get_counts, NULL, "1D array of counts", NULL},
  {"vsf", sifSizeFunction_get_vsf, NULL, "1D array of VSF values", NULL},
  {"err", sifSizeFunction_get_err, NULL,
    "1D array of Poisson errors.", NULL}, /* ADDED */
  {"domain", sifSizeFunction_get_domain, NULL,
    "The emulator's domain report, or None if the emulator was not used.",
    NULL},
  {NULL}};

PyTypeObject sifSizeFunctionType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name = "pysif.SizeFunction",
  .tp_basicsize = sizeof(sifSizeFunctionObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifSizeFunction_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc =
    "SizeFunction()\n"
    "--\n\n"
    "A void size function: number density of voids per radius bin.",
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
