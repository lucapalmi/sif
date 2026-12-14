/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The power spectrum from Python. A spectrum at one redshift reads as one:
 * pk is 1-D and z a number, so `k, pk = ps` goes straight into the model
 * functions. At several, pk is (n_z, n_k) and z an array.
 */

#include "py_power_spectrum.h"

#include <numpy/arrayobject.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static void sifPowerSpectrum_dealloc(PyObject* self_obj) {
  sifPowerSpectrumObject* self = (sifPowerSpectrumObject*)self_obj;
  sif_power_spectrum_free(self->ps);
  self->ps = NULL;
  Py_TYPE(self)->tp_free(self_obj);
}

/* Only ever made by pysif's functions: a bare PowerSpectrum() would hold
 * nothing every getter could rely on. */
static PyObject* sifPowerSpectrum_new(
  PyTypeObject* type, PyObject* args, PyObject* kwds) {
  (void)type;
  (void)args;
  (void)kwds;
  PyErr_SetString(PyExc_TypeError,
    "PowerSpectrum cannot be created directly: use "
    "pysif.power_spectrum_from_numpy() or a reader in pysif.io");
  return NULL;
}

#define PS(o) (((sifPowerSpectrumObject*)(o))->ps)

static PyObject* get_k(PyObject* self, void* closure) {
  (void)closure;
  npy_intp dims[1] = {PS(self)->n_k};
  return py_sif_wrap_borrowed(self, 1, dims, PS(self)->k);
}

static PyObject* get_pk(PyObject* self, void* closure) {
  (void)closure;
  const sif_power_spectrum_t* ps = PS(self);
  if (ps->n_z == 1) {
    npy_intp dims[1] = {ps->n_k};
    return py_sif_wrap_borrowed(self, 1, dims, ps->pk);
  }
  npy_intp dims[2] = {ps->n_z, ps->n_k};
  return py_sif_wrap_borrowed(self, 2, dims, ps->pk);
}

static PyObject* get_z(PyObject* self, void* closure) {
  (void)closure;
  const sif_power_spectrum_t* ps = PS(self);
  if (ps->n_z == 1)
    return PyFloat_FromDouble((double)ps->z[0]);
  npy_intp dims[1] = {ps->n_z};
  return py_sif_wrap_borrowed(self, 1, dims, ps->z);
}

static PyObject* get_n_k(PyObject* self, void* closure) {
  (void)closure;
  return PyLong_FromUnsignedLong(PS(self)->n_k);
}

static PyObject* get_n_z(PyObject* self, void* closure) {
  (void)closure;
  return PyLong_FromUnsignedLong(PS(self)->n_z);
}

static PyObject* get_units(PyObject* self, void* closure) {
  (void)closure;
  return PyUnicode_FromString(
    PS(self)->units == SIF_PK_UNITS_PHYSICAL ? "physical" : "h");
}

static PyObject* string_or_none(const char* s) {
  if (!s)
    Py_RETURN_NONE;
  return PyUnicode_FromString(s);
}

static PyObject* get_kind(PyObject* self, void* closure) {
  (void)closure;
  return string_or_none(PS(self)->kind);
}

static PyObject* get_species(PyObject* self, void* closure) {
  (void)closure;
  return string_or_none(PS(self)->species);
}

static PyObject* get_backend(PyObject* self, void* closure) {
  (void)closure;
  return string_or_none(PS(self)->backend);
}

static PyObject* get_backend_version(PyObject* self, void* closure) {
  (void)closure;
  return string_or_none(PS(self)->backend_version);
}

/* The parameters, as a new dict in the order they were set. */
static PyObject* get_params(PyObject* self, void* closure) {
  (void)closure;
  const sif_power_spectrum_t* ps = PS(self);
  PyObject* dict = PyDict_New();
  for (uint32_t m = 0; dict && m < sif_power_spectrum_param_count(ps); m++) {
    const char* name = sif_power_spectrum_param_name(ps, m);
    PyObject* value = NULL;
    switch (sif_power_spectrum_param_kind(ps, name)) {
    case SIF_META_INT:
      value = PyLong_FromLongLong(
        (long long)sif_power_spectrum_param_int_get(ps, name));
      break;
    case SIF_META_REAL:
      value = PyFloat_FromDouble(sif_power_spectrum_param_real_get(ps, name));
      break;
    case SIF_META_STRING:
      value =
        PyUnicode_FromString(sif_power_spectrum_param_string_get(ps, name));
      break;
    default:
      value = Py_NewRef(Py_None);
    }
    if (!value || PyDict_SetItemString(dict, name, value) < 0) {
      Py_XDECREF(value);
      Py_CLEAR(dict);
      break;
    }
    Py_DECREF(value);
  }
  return dict;
}

/*
 * The pair (k, pk) the spectrum behaves as: what unpacking, len() and indexing
 * see. The stub types it as a tuple, so that `f(*ps, x)` type-checks.
 */
static PyObject* as_pair(PyObject* self) {
  PyObject* k = get_k(self, NULL);
  PyObject* pk = k ? get_pk(self, NULL) : NULL;
  PyObject* pair = pk ? PyTuple_Pack(2, k, pk) : NULL;
  Py_XDECREF(k);
  Py_XDECREF(pk);
  return pair;
}

static PyObject* sifPowerSpectrum_iter(PyObject* self) {
  PyObject* pair = as_pair(self);
  if (!pair)
    return NULL;
  PyObject* it = PyObject_GetIter(pair);
  Py_DECREF(pair);
  return it;
}

static Py_ssize_t sifPowerSpectrum_length(PyObject* self) {
  (void)self;
  return 2;
}

/* Indices and slices, as the tuple takes them. A mapping and not a sequence,
 * so that numpy does not take a spectrum for a nested array. */
static PyObject* sifPowerSpectrum_subscript(PyObject* self, PyObject* key) {
  PyObject* pair = as_pair(self);
  if (!pair)
    return NULL;
  PyObject* item = PyObject_GetItem(pair, key);
  Py_DECREF(pair);
  return item;
}

static PyMappingMethods sifPowerSpectrum_mapping = {
  .mp_length = sifPowerSpectrum_length,
  .mp_subscript = sifPowerSpectrum_subscript,
};

static PyObject* sifPowerSpectrum_repr(PyObject* self) {
  const sif_power_spectrum_t* ps = PS(self);
  char z[64];
  if (ps->n_z == 1)
    snprintf(z, sizeof z, "z=%g", (double)ps->z[0]);
  else
    snprintf(z, sizeof z, "n_z=%u", ps->n_z);
  return PyUnicode_FromFormat(
    "PowerSpectrum(kind=%s%s%s, units='%s', n_k=%u, %s%s%s%s)",
    ps->kind ? "'" : "", ps->kind ? ps->kind : "None", ps->kind ? "'" : "",
    ps->units == SIF_PK_UNITS_PHYSICAL ? "physical" : "h", ps->n_k, z,
    ps->backend ? ", backend='" : "", ps->backend ? ps->backend : "",
    ps->backend ? "'" : "");
}

static PyGetSetDef sifPowerSpectrum_getset[] = {
  {"k", get_k, NULL,
    "ndarray: Wavenumbers, in h/Mpc or 1/Mpc (see units); read-only view.",
    NULL},
  {"pk", get_pk, NULL,
    "ndarray: P(k), (n_k,) at one redshift, (n_z, n_k) at several; read-only "
    "view.",
    NULL},
  {"z", get_z, NULL,
    "float or ndarray: The redshift, or the redshifts of the rows of pk.",
    NULL},
  {"n_k", get_n_k, NULL, "int: Number of wavenumbers.", NULL},
  {"n_z", get_n_z, NULL, "int: Number of redshifts.", NULL},
  {"units", get_units, NULL,
    "str: 'h' (k in h/Mpc, P in (Mpc/h)^3) or 'physical' (1/Mpc, Mpc^3).",
    NULL},
  {"kind", get_kind, NULL,
    "str or None: What the spectrum is, e.g. 'matter_linear'.", NULL},
  {"species", get_species, NULL,
    "str or None: Which matter it is of: 'cb' or 'm'.", NULL},
  {"backend", get_backend, NULL,
    "str or None: The code that computed it.", NULL},
  {"backend_version", get_backend_version, NULL,
    "str or None: Its version.", NULL},
  {"params", get_params, NULL,
    "dict: The parameters it was computed with, a copy.", NULL},
  {NULL}};

PyTypeObject sifPowerSpectrumType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name = "pysif.PowerSpectrum",
  .tp_basicsize = sizeof(sifPowerSpectrumObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifPowerSpectrum_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc = "A tabulated power spectrum with its metadata.\n"
            "\n"
            "Behaves as the pair (k, pk): k, pk = ps, ps[0], len(ps) == 2.\n"
            "Quirk: type checkers take it for a tuple, but isinstance(ps, "
            "tuple)\n"
            "is False and tuple methods are missing.",
  .tp_getset = sifPowerSpectrum_getset,
  .tp_iter = sifPowerSpectrum_iter,
  .tp_as_mapping = &sifPowerSpectrum_mapping,
  .tp_repr = sifPowerSpectrum_repr,
  .tp_new = sifPowerSpectrum_new,
};

PyObject* py_sif_wrap_power_spectrum(sif_power_spectrum_t* ps) {
  sifPowerSpectrumObject* obj =
    (sifPowerSpectrumObject*)sifPowerSpectrumType.tp_alloc(
      &sifPowerSpectrumType, 0);
  if (!obj) {
    sif_power_spectrum_free(ps);
    return PyErr_NoMemory();
  }
  obj->ps = ps;
  return (PyObject*)obj;
}

int py_sif_parse_pk_units(PyObject* obj, sif_pk_units_t* out) {
  if (!obj || obj == Py_None) {
    *out = SIF_PK_UNITS_UNKNOWN;
    return 0;
  }
  const char* s = PyUnicode_Check(obj) ? PyUnicode_AsUTF8(obj) : NULL;
  if (s && strcmp(s, "h") == 0) {
    *out = SIF_PK_UNITS_H;
    return 0;
  }
  if (s && strcmp(s, "physical") == 0) {
    *out = SIF_PK_UNITS_PHYSICAL;
    return 0;
  }
  PyErr_SetString(PyExc_ValueError, "units must be 'h' or 'physical'");
  return -1;
}

/* An optional string argument, as a C string or NULL. */
static int optional_string(PyObject* obj, const char* name, const char** out) {
  *out = NULL;
  if (obj == Py_None)
    return 0;
  if (!PyUnicode_Check(obj)) {
    PyErr_Format(PyExc_TypeError, "%s must be a str or None", name);
    return -1;
  }
  *out = PyUnicode_AsUTF8(obj);
  return *out ? 0 : -1;
}

/* The parameters of a dict into the spectrum: int, float or str values. */
static int set_params(sif_power_spectrum_t* ps, PyObject* params) {
  if (params == Py_None)
    return 0;
  if (!PyDict_Check(params)) {
    PyErr_SetString(PyExc_TypeError, "params must be a dict or None");
    return -1;
  }
  PyObject *key, *value;
  Py_ssize_t pos = 0;
  while (PyDict_Next(params, &pos, &key, &value)) {
    const char* name = PyUnicode_Check(key) ? PyUnicode_AsUTF8(key) : NULL;
    if (!name) {
      PyErr_SetString(PyExc_TypeError, "params: names must be str");
      return -1;
    }
    int status;
    sif_error_clear();
    if (PyBool_Check(value)) {
      PyErr_Format(PyExc_TypeError,
        "params[%R]: bool (expected int, float or str)", key);
      return -1;
    } else if (PyLong_Check(value)) {
      const long long v = PyLong_AsLongLong(value);
      if (v == -1 && PyErr_Occurred())
        return -1;
      status = sif_power_spectrum_param_int_set(ps, name, (int64_t)v);
    } else if (PyFloat_Check(value)) {
      status =
        sif_power_spectrum_param_real_set(ps, name, PyFloat_AsDouble(value));
    } else if (PyUnicode_Check(value)) {
      const char* s = PyUnicode_AsUTF8(value);
      if (!s)
        return -1;
      status = sif_power_spectrum_param_string_set(ps, name, s);
    } else {
      PyErr_Format(PyExc_TypeError,
        "params[%R]: %s (expected int, float or str)", key,
        Py_TYPE(value)->tp_name);
      return -1;
    }
    if (status != SIF_OK) {
      py_sif_raise(status, "params");
      return -1;
    }
  }
  return 0;
}

PyObject* pysif_power_spectrum_from_numpy(
  PyObject* module, PyObject* args, PyObject* kwds) {
  (void)module;
  PyObject *k_obj, *pk_obj, *z_obj = NULL, *units_obj = NULL;
  PyObject *kind = Py_None, *species = Py_None, *backend = Py_None,
           *version = Py_None, *params = Py_None;
  static char* kwlist[] = {"k", "pk", "z", "units", "kind", "species",
    "backend", "backend_version", "params", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "OO|$OOOOOOO", kwlist, &k_obj,
        &pk_obj, &z_obj, &units_obj, &kind, &species, &backend, &version,
        &params))
    return NULL;

  if (!z_obj || !units_obj) {
    PyErr_SetString(PyExc_TypeError,
      "power_spectrum_from_numpy: z and units are required");
    return NULL;
  }
  sif_pk_units_t units;
  if (py_sif_parse_pk_units(units_obj, &units) < 0)
    return NULL;
  if (units == SIF_PK_UNITS_UNKNOWN) {
    PyErr_SetString(PyExc_ValueError, "units must be 'h' or 'physical'");
    return NULL;
  }
  const char *s_kind, *s_species, *s_backend, *s_version;
  if (optional_string(kind, "kind", &s_kind) < 0 ||
      optional_string(species, "species", &s_species) < 0 ||
      optional_string(backend, "backend", &s_backend) < 0 ||
      optional_string(version, "backend_version", &s_version) < 0)
    return NULL;

  PyArrayObject *k = NULL, *pk = NULL, *z = NULL;
  sif_power_spectrum_t* ps = NULL;
  PyObject* result = NULL;

  const int flags = NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST;
  k = (PyArrayObject*)PyArray_FROM_OTF(k_obj, NPY_REAL_T, flags);
  pk = k ? (PyArrayObject*)PyArray_FROM_OTF(pk_obj, NPY_REAL_T, flags) : NULL;
  z = pk ? (PyArrayObject*)PyArray_FROM_OTF(z_obj, NPY_REAL_T, flags) : NULL;
  if (!z)
    goto done;

  if (PyArray_NDIM(k) != 1 || PyArray_SIZE(k) < 2) {
    PyErr_SetString(PyExc_ValueError, "k: expected a 1-D array of at least 2");
    goto done;
  }
  if (PyArray_NDIM(z) > 1) {
    PyErr_SetString(PyExc_ValueError, "z: expected a number or a 1-D array");
    goto done;
  }
  const npy_intp n_k = PyArray_SIZE(k);
  const npy_intp n_z = PyArray_SIZE(z);
  const bool one_z = PyArray_NDIM(z) == 0;
  const bool shape_ok =
    (one_z && PyArray_NDIM(pk) == 1 && PyArray_DIM(pk, 0) == n_k) ||
    (!one_z && PyArray_NDIM(pk) == 2 && PyArray_DIM(pk, 0) == n_z &&
      PyArray_DIM(pk, 1) == n_k);
  if (n_z < 1 || !shape_ok) {
    if (one_z)
      PyErr_Format(PyExc_ValueError,
        "pk: expected shape (%zd,), one value per k (z is a number)", n_k);
    else
      PyErr_Format(PyExc_ValueError,
        "pk: expected shape (%zd, %zd), one row per z", n_z, n_k);
    goto done;
  }
  if (n_k > UINT32_MAX || n_z > UINT32_MAX) {
    PyErr_SetString(PyExc_ValueError, "k or z: too many values");
    goto done;
  }

  sif_error_clear();
  ps = sif_power_spectrum_alloc((uint32_t)n_k, (uint32_t)n_z, units);
  if (!ps) {
    py_sif_raise(SIF_ERR_ALLOC, "power_spectrum_from_numpy");
    goto done;
  }
  memcpy(ps->k, PyArray_DATA(k), (size_t)n_k * sizeof(sif_real));
  memcpy(ps->z, PyArray_DATA(z), (size_t)n_z * sizeof(sif_real));
  memcpy(ps->pk, PyArray_DATA(pk), (size_t)(n_k * n_z) * sizeof(sif_real));

  int status = sif_power_spectrum_set_origin(
    ps, s_kind, s_species, s_backend, s_version);
  if (status == SIF_OK)
    status = sif_power_spectrum_check(ps);
  if (status != SIF_OK) {
    py_sif_raise(status, "power_spectrum_from_numpy");
    goto done;
  }
  if (set_params(ps, params) < 0)
    goto done;

  result = py_sif_wrap_power_spectrum(ps);
  ps = NULL;

done:
  sif_power_spectrum_free(ps);
  Py_XDECREF(k);
  Py_XDECREF(pk);
  Py_XDECREF(z);
  return result;
}

PyObject* pysif_power_spectrum_convert(PyObject* module, PyObject* args) {
  (void)module;
  PyObject *ps_obj, *units_obj;
  if (!PyArg_ParseTuple(
        args, "O!O", &sifPowerSpectrumType, &ps_obj, &units_obj))
    return NULL;

  sif_pk_units_t units;
  if (py_sif_parse_pk_units(units_obj, &units) < 0)
    return NULL;
  if (units == SIF_PK_UNITS_UNKNOWN) {
    PyErr_SetString(PyExc_ValueError, "units must be 'h' or 'physical'");
    return NULL;
  }

  const sif_power_spectrum_t* src = ((sifPowerSpectrumObject*)ps_obj)->ps;
  if (src->units == units)
    return Py_NewRef(ps_obj); /* immutable from Python: the same object */

  sif_error_clear();
  sif_power_spectrum_t* ps = sif_power_spectrum_copy(src);
  if (!ps)
    return py_sif_raise(sif_error_status(), "power spectrum");
  const int status = sif_power_spectrum_convert_units(ps, units);
  if (status != SIF_OK) {
    sif_power_spectrum_free(ps);
    return py_sif_raise(status, "power spectrum");
  }
  return py_sif_wrap_power_spectrum(ps);
}
