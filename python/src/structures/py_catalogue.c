/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_catalogue.h"

#include "model/py_model.h"

#include <numpy/arrayobject.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/* --- Lifecycle Methods --- */

static void sifCatalogue_dealloc(PyObject* self_obj) {
  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;
  if (self->catalogue != NULL) {
    sif_catalogue_free(self->catalogue);
    self->catalogue = NULL;
  }
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifCatalogue_init(PyObject* self_obj, PyObject* args, PyObject* kwds) {
  uint64_t initial_capacity = 1024; // Sensible default

  static char* kwlist[] = {"capacity", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "|K", kwlist, &initial_capacity)) {
    return -1;
  }

  sif_error_clear();
  sif_catalogue_t* tmp = sif_catalogue_alloc(initial_capacity);
  if (!tmp) {
    py_sif_raise(SIF_ERR_ALLOC, "Catalogue");
    return -1;
  }

  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;
  self->catalogue = tmp;
  return 0;
}

/* --- Properties (Getters) --- */

static PyObject* sifCatalogue_get_centres(PyObject* self_obj, void* closure) {
  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;

  npy_intp dims[2] = {self->catalogue->n_voids, 3};
  PyObject* array = PyArray_SimpleNew(2, dims, NPY_REAL_T);
  if (!array)
    return NULL;

  sif_real* data = (sif_real*)PyArray_DATA((PyArrayObject*)array);

  /* Interleave the C Struct-of-Arrays into a Python Nx3 array */
  for (uint64_t i = 0; i < self->catalogue->n_voids; i++) {
    data[i * 3 + 0] = self->catalogue->cx[i];
    data[i * 3 + 1] = self->catalogue->cy[i];
    data[i * 3 + 2] = self->catalogue->cz[i];
  }

  return array;
}

static PyObject* sifCatalogue_get_radii(PyObject* self_obj, void* closure) {
  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;

  npy_intp dims[1] = {self->catalogue->n_voids};

  /* Zero-copy and read-only, as the field's views are: the catalogue is
   * changed through its methods, not through the arrays. */
  return py_sif_wrap_borrowed(self_obj, 1, dims, self->catalogue->radii);
}

/* One centre column, cx, cy or cz by closure (0, 1, 2), a read-only view
 * like radii. On the sky they hold right ascension, declination and
 * redshift. */
static PyObject* sifCatalogue_get_centre(PyObject* self_obj, void* closure) {
  const sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;
  sif_real* const cols[3] = {cat->cx, cat->cy, cat->cz};
  npy_intp dims[1] = {cat->n_voids};
  return py_sif_wrap_borrowed(self_obj, 1, dims, cols[(intptr_t)closure]);
}

/*
 * A footprint column, a read-only view like radii, or None for a catalogue
 * that has none. Safe as a view: nothing reachable from Python grows a
 * catalogue, so the buffer cannot move under it.
 */
static PyObject* catalogue_optional_column(PyObject* self_obj, sif_real* col) {
  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;
  if (!col)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->catalogue->n_voids};
  return py_sif_wrap_borrowed(self_obj, 1, dims, col);
}

static PyObject* sifCatalogue_get_footprint(PyObject* self_obj, void* closure) {
  return catalogue_optional_column(
    self_obj, ((sifCatalogueObject*)self_obj)->catalogue->footprint);
}

static PyObject* sifCatalogue_get_footprint_shell(
  PyObject* self_obj, void* closure) {
  return catalogue_optional_column(
    self_obj, ((sifCatalogueObject*)self_obj)->catalogue->footprint_shell);
}

static PyObject* sifCatalogue_get_n_voids(PyObject* self_obj, void* closure) {
  sifCatalogueObject* self = (sifCatalogueObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->catalogue->n_voids);
}

static PyObject* sifCatalogue_get_units(PyObject* self_obj, void* closure) {
  (void)closure;
  return PyUnicode_FromString(
    ((sifCatalogueObject*)self_obj)->catalogue->units == SIF_COORDINATES_SKY
      ? "sky"
      : "cartesian");
}

/* The catalogue's metadata, as a new dict in the order keys were set. */
static PyObject* sifCatalogue_get_metadata(PyObject* self_obj, void* closure) {
  (void)closure;
  const sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;
  PyObject* dict = PyDict_New();
  for (uint32_t m = 0; dict && m < sif_catalogue_meta_count(cat); m++) {
    const char* key = sif_catalogue_meta_name(cat, m);
    PyObject* value = NULL;
    switch (sif_catalogue_meta_kind(cat, key)) {
    case SIF_CATALOGUE_META_INT:
      value =
        PyLong_FromLongLong((long long)sif_catalogue_meta_int_get(cat, key));
      break;
    case SIF_CATALOGUE_META_REAL:
      value = PyFloat_FromDouble(sif_catalogue_meta_real_get(cat, key));
      break;
    case SIF_CATALOGUE_META_STRING:
      value = PyUnicode_FromString(sif_catalogue_meta_string_get(cat, key));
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

static PyGetSetDef sifCatalogue_getset[] = {
  {"metadata", sifCatalogue_get_metadata, NULL,
    "dict: Named values describing the catalogue, a copy.",
    NULL},
  {"units", sifCatalogue_get_units, NULL,
    "str: 'cartesian', or 'sky' (right ascension and declination in\n"
    "degrees, and redshift).",
    NULL},
  {"centres", sifCatalogue_get_centres, NULL,
    "ndarray: (N, 3) void centres, a copy; cx, cy and cz are views.",
    NULL},
  {"cx", sifCatalogue_get_centre, NULL,
    "ndarray: x of the centres (right ascension on the sky), a read-only\n"
    "view.",
    (void*)0},
  {"cy", sifCatalogue_get_centre, NULL,
    "ndarray: y of the centres (declination on the sky), a read-only view.",
    (void*)1},
  {"cz", sifCatalogue_get_centre, NULL,
    "ndarray: z of the centres (redshift on the sky), a read-only view.",
    (void*)2},
  {"radii", sifCatalogue_get_radii, NULL,
    "ndarray: Void radii, a read-only view.",
    NULL},
  {"n_voids", sifCatalogue_get_n_voids, NULL,
    "The number of voids in the catalogue", NULL},
  {"footprint", sifCatalogue_get_footprint, NULL,
    "ndarray or None: Fraction of each void's sphere inside the survey\n"
    "footprint (-1 if not measured), a read-only view.",
    NULL},
  {"footprint_shell", sifCatalogue_get_footprint_shell, NULL,
    "ndarray or None: The same fraction for the shell between one and\n"
    "two radii.",
    NULL},
  {NULL}};

/* --- From and to NumPy --- */

/* One column: a contiguous 1D sif_real array of length n (n < 0 takes it from
 * this one), or NULL for None. 0, or -1 with an exception. */
static int column(
  PyObject* obj, const char* name, npy_intp n, PyArrayObject** out) {
  *out = NULL;
  if (obj == Py_None)
    return 0;
  PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(
    obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  if (!arr) {
    PyErr_Format(PyExc_TypeError, "%s must be convertible to a %s array", name,
      sizeof(sif_real) == 8 ? "float64" : "float32");
    return -1;
  }
  if (PyArray_NDIM(arr) != 1 || (n >= 0 && PyArray_SHAPE(arr)[0] != n)) {
    PyErr_Format(
      PyExc_ValueError, "%s must be a 1D array with one entry per void", name);
    Py_DECREF(arr);
    return -1;
  }
  *out = arr;
  return 0;
}

PyObject* pysif_catalogue_from_numpy(
  PyObject* module, PyObject* args, PyObject* kwds) {
  (void)module;
  PyObject *cx = Py_None, *cy = Py_None, *cz = Py_None, *r = Py_None;
  PyObject *ra = Py_None, *dec = Py_None, *z = Py_None;
  PyObject *fp = Py_None, *fps = Py_None;
  static char* kwlist[] = {"cx", "cy", "cz", "r", "ra", "dec", "z", "footprint",
    "footprint_shell", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "|OOOO$OOOOO", kwlist, &cx, &cy,
        &cz, &r, &ra, &dec, &z, &fp, &fps))
    return NULL;

  /* The names say what the centres are, as everywhere else. */
  const bool cart = cx != Py_None || cy != Py_None || cz != Py_None;
  const bool sky = ra != Py_None || dec != Py_None || z != Py_None;
  if (cart && sky) {
    PyErr_SetString(PyExc_ValueError,
      "give cx, cy and cz for Cartesian centres, or ra, dec and z for sky "
      "ones, not some of each");
    return NULL;
  }
  PyObject* c[3] = {sky ? ra : cx, sky ? dec : cy, sky ? z : cz};
  if (c[0] == Py_None || c[1] == Py_None || c[2] == Py_None || r == Py_None) {
    PyErr_SetString(PyExc_ValueError,
      sky ? "ra, dec, z and r are all required"
          : "cx, cy, cz and r are required (or ra, dec, z and r)");
    return NULL;
  }
  if ((fp == Py_None) != (fps == Py_None)) {
    PyErr_SetString(PyExc_ValueError,
      "footprint and footprint_shell are given together or not at all");
    return NULL;
  }

  enum { X, Y, Z, R, FP, FPS, N_COLS };
  static const char* const cart_names[] = {"cx", "cy", "cz"};
  static const char* const sky_names[] = {"ra", "dec", "z"};
  PyArrayObject* cols[N_COLS] = {NULL};
  sif_catalogue_t* cat = NULL;
  PyObject* result = NULL;

  if (column(c[0], sky ? sky_names[0] : cart_names[0], -1, &cols[X]) < 0)
    goto done;
  const npy_intp n = PyArray_SHAPE(cols[X])[0];
  if (column(c[1], sky ? sky_names[1] : cart_names[1], n, &cols[Y]) < 0 ||
      column(c[2], sky ? sky_names[2] : cart_names[2], n, &cols[Z]) < 0 ||
      column(r, "r", n, &cols[R]) < 0 ||
      column(fp, "footprint", n, &cols[FP]) < 0 ||
      column(fps, "footprint_shell", n, &cols[FPS]) < 0)
    goto done;

  sif_error_clear();
  cat = sif_catalogue_alloc((uint64_t)n);
  if (!cat || (cols[FP] && sif_catalogue_reserve_footprint(cat) != SIF_OK)) {
    py_sif_raise(SIF_ERR_ALLOC, "catalogue_from_numpy");
    goto done;
  }
  const size_t bytes = (size_t)n * sizeof(sif_real);
  if (n > 0) {
    memcpy(cat->cx, PyArray_DATA(cols[X]), bytes);
    memcpy(cat->cy, PyArray_DATA(cols[Y]), bytes);
    memcpy(cat->cz, PyArray_DATA(cols[Z]), bytes);
    memcpy(cat->radii, PyArray_DATA(cols[R]), bytes);
    if (cols[FP]) {
      memcpy(cat->footprint, PyArray_DATA(cols[FP]), bytes);
      memcpy(cat->footprint_shell, PyArray_DATA(cols[FPS]), bytes);
    }
  }
  cat->n_voids = (uint64_t)n;
  if (sky)
    cat->units = SIF_COORDINATES_SKY;

  sifCatalogueObject* obj =
    (sifCatalogueObject*)sifCatalogueType.tp_alloc(&sifCatalogueType, 0);
  if (!obj) {
    PyErr_NoMemory();
    goto done;
  }
  obj->catalogue = cat;
  cat = NULL;
  result = (PyObject*)obj;

done:
  for (int k = 0; k < N_COLS; k++)
    Py_XDECREF(cols[k]);
  sif_catalogue_free(cat);
  return result;
}

static PyObject* sifCatalogue_to_numpy(PyObject* self_obj, PyObject* unused) {
  (void)unused;
  const sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;
  const bool sky = cat->units == SIF_COORDINATES_SKY;
  const char* names[6] = {sky ? "ra" : "cx", sky ? "dec" : "cy",
    sky ? "z" : "cz", "r", "footprint", "footprint_shell"};
  const sif_real* cols[6] = {cat->cx, cat->cy, cat->cz, cat->radii,
    cat->footprint, cat->footprint_shell};
  const int n_fields = cat->footprint ? 6 : 4;

  /* The same names the file headers use, one field each, packed. */
  PyObject* spec = PyList_New(n_fields);
  if (!spec)
    return NULL;
  for (int k = 0; k < n_fields; k++) {
    PyObject* item =
      Py_BuildValue("(ss)", names[k], sizeof(sif_real) == 8 ? "f8" : "f4");
    if (!item) {
      Py_DECREF(spec);
      return NULL;
    }
    PyList_SET_ITEM(spec, k, item);
  }
  PyArray_Descr* descr = NULL;
  const int ok = PyArray_DescrConverter(spec, &descr);
  Py_DECREF(spec);
  if (!ok)
    return NULL;

  npy_intp dims[1] = {(npy_intp)cat->n_voids};
  PyObject* arr = PyArray_Zeros(1, dims, descr, 0); /* steals descr */
  if (!arr)
    return NULL;
  char* data = PyArray_DATA((PyArrayObject*)arr);
  const size_t stride = (size_t)n_fields * sizeof(sif_real);
  for (uint64_t i = 0; i < cat->n_voids; i++)
    for (int k = 0; k < n_fields; k++)
      memcpy(data + i * stride + (size_t)k * sizeof(sif_real), &cols[k][i],
        sizeof(sif_real));
  return arr;
}

/* --- Methods --- */

static PyObject* sifCatalogue_translate(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  double ox, oy, oz;
  static char* kwlist[] = {"offset", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "(ddd)", kwlist, &ox, &oy, &oz))
    return NULL;

  const sif_real offset[3] = {(sif_real)ox, (sif_real)oy, (sif_real)oz};
  sif_error_clear();
  const int status = sif_catalogue_translate(
    ((sifCatalogueObject*)self_obj)->catalogue, offset);
  if (status != SIF_OK)
    return py_sif_raise(status, "translate");
  Py_RETURN_NONE;
}

static PyObject* sifCatalogue_select(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  PyObject* which;
  static char* kwlist[] = {"which", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O", kwlist, &which))
    return NULL;

  const sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;
  const npy_intp n = (npy_intp)cat->n_voids;

  PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_O(which);
  if (!arr)
    return NULL;
  const int type = PyArray_TYPE(arr);
  if (PyArray_NDIM(arr) != 1 || (type != NPY_BOOL && !PyTypeNum_ISINTEGER(type))) {
    Py_DECREF(arr);
    PyErr_SetString(PyExc_TypeError,
      "select: which must be a 1D boolean mask or a 1D array of integer "
      "indices");
    return NULL;
  }

  PyObject* result = NULL;
  uint64_t* indices = NULL;
  PyArrayObject* flat = NULL;
  const npy_intp len = PyArray_DIM(arr, 0);

  if (type == NPY_BOOL) {
    if (len != n) {
      PyErr_Format(PyExc_ValueError,
        "select: mask has %zd entries (expected %zd, one per void)",
        (Py_ssize_t)len, (Py_ssize_t)n);
      goto done;
    }
    flat = (PyArrayObject*)PyArray_FROM_OTF(
      (PyObject*)arr, NPY_BOOL, NPY_ARRAY_IN_ARRAY);
  } else {
    flat = (PyArrayObject*)PyArray_FROM_OTF(
      (PyObject*)arr, NPY_INT64, NPY_ARRAY_IN_ARRAY);
  }
  if (!flat)
    goto done;

  indices = malloc((size_t)(len > 0 ? len : 1) * sizeof(uint64_t));
  if (!indices) {
    PyErr_NoMemory();
    goto done;
  }
  uint64_t count = 0;
  if (type == NPY_BOOL) {
    const npy_bool* m = (const npy_bool*)PyArray_DATA(flat);
    for (npy_intp i = 0; i < n; i++)
      if (m[i])
        indices[count++] = (uint64_t)i;
  } else {
    const int64_t* v = (const int64_t*)PyArray_DATA(flat);
    for (npy_intp i = 0; i < len; i++) {
      const int64_t k = v[i] < 0 ? v[i] + (int64_t)n : v[i];
      if (k < 0 || k >= (int64_t)n) {
        PyErr_Format(PyExc_IndexError,
          "select: index %lld is out of range for %zd voids",
          (long long)v[i], (Py_ssize_t)n);
        goto done;
      }
      indices[count++] = (uint64_t)k;
    }
  }

  sif_error_clear();
  sif_catalogue_t* out = sif_catalogue_select(cat, indices, count);
  if (!out) {
    py_sif_raise(SIF_ERR_ALLOC, "select");
    goto done;
  }
  sifCatalogueObject* obj =
    (sifCatalogueObject*)sifCatalogueType.tp_alloc(&sifCatalogueType, 0);
  if (!obj) {
    sif_catalogue_free(out);
    goto done;
  }
  obj->catalogue = out;
  result = (PyObject*)obj;

done:
  free(indices);
  Py_XDECREF(flat);
  Py_DECREF(arr);
  return result;
}

static PyObject* sifCatalogue_to_sky(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  double omega_m;
  PyObject* omega_de = Py_None;
  double omega_r = 0.0, w0 = -1.0, wa = 0.0;
  static char* kwlist[] = {"omega_m", "omega_de", "omega_r", "w0", "wa", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "d|Oddd", kwlist, &omega_m, &omega_de, &omega_r, &w0, &wa))
    return NULL;

  sif_cosmology_t cosmo;
  if (py_sif_cosmology_from(omega_m, omega_de, omega_r, w0, wa, &cosmo) < 0)
    return NULL;

  sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_catalogue_to_sky(cat, &cosmo);
  PY_SIF_END_ALLOW_THREADS

    switch (status) {
  case SIF_OK:
    Py_RETURN_NONE;
  case SIF_ERR_RANGE:
    PyErr_SetString(PyExc_ValueError,
      "a void centre is farther from the origin than this cosmology reaches "
      "by z = 10^4: is the observer at the origin, and are the centres in "
      "Mpc/h?");
    return NULL;
  default:
    return py_sif_raise(status, "to_sky");
  }
}

static PyObject* sifCatalogue_to_cartesian(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  double omega_m;
  PyObject* omega_de = Py_None;
  double omega_r = 0.0, w0 = -1.0, wa = 0.0;
  static char* kwlist[] = {"omega_m", "omega_de", "omega_r", "w0", "wa", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "d|Oddd", kwlist, &omega_m, &omega_de, &omega_r, &w0, &wa))
    return NULL;

  sif_cosmology_t cosmo;
  if (py_sif_cosmology_from(omega_m, omega_de, omega_r, w0, wa, &cosmo) < 0)
    return NULL;

  sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_catalogue_to_cartesian(cat, &cosmo);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) return py_sif_raise(status, "to_cartesian");
  Py_RETURN_NONE;
}

static PyObject* sifCatalogue_set_metadata(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  const char* key;
  PyObject* value;
  static char* kwlist[] = {"key", "value", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "sO", kwlist, &key, &value))
    return NULL;
  sif_catalogue_t* cat = ((sifCatalogueObject*)self_obj)->catalogue;

  int status;
  sif_error_clear();
  if (value == Py_None) {
    status = sif_catalogue_meta_remove(cat, key);
  } else if (PyLong_Check(value)) { /* bool included, as 1 or 0 */
    const long long v = PyLong_AsLongLong(value);
    if (v == -1 && PyErr_Occurred())
      return NULL;
    status = sif_catalogue_meta_int_set(cat, key, (int64_t)v);
  } else if (PyFloat_Check(value)) {
    status = sif_catalogue_meta_real_set(cat, key, PyFloat_AS_DOUBLE(value));
  } else if (PyUnicode_Check(value)) {
    const char* v = PyUnicode_AsUTF8(value);
    if (!v)
      return NULL;
    status = sif_catalogue_meta_string_set(cat, key, v);
  } else {
    PyErr_SetString(
      PyExc_TypeError, "value must be an int, a float, a str or None");
    return NULL;
  }
  if (status != SIF_OK)
    return py_sif_raise(status, "set_metadata");
  Py_RETURN_NONE;
}

static PyMethodDef sifCatalogue_methods[] = {
  {"set_metadata", (PyCFunction)sifCatalogue_set_metadata,
    METH_VARARGS | METH_KEYWORDS,
    "set_metadata($self, key, value)\n"
    "--\n\n"
    "Set a named value of the catalogue.\n\n"
    "Args:\n"
    "    key: Name, matched without regard to case.\n"
    "    value: An int, a float or a str; None removes the key."},
  {"to_numpy", (PyCFunction)sifCatalogue_to_numpy, METH_NOARGS,
    "to_numpy($self)\n"
    "--\n\n"
    "The catalogue as one structured array, a copy.\n\n"
    "Returns:\n"
    "    ndarray: One record per void, with fields cx, cy, cz, r (ra, dec,\n"
    "    z, r on the sky), and footprint, footprint_shell when present."},
  {"translate", (PyCFunction)sifCatalogue_translate,
    METH_VARARGS | METH_KEYWORDS,
    "translate($self, offset)\n"
    "--\n\n"
    "Shift every void centre by offset, in place.\n\n"
    "Args:\n"
    "    offset: Three numbers, added to x, y and z."},
  {"select", (PyCFunction)sifCatalogue_select, METH_VARARGS | METH_KEYWORDS,
    "select($self, which)\n"
    "--\n\n"
    "Copy chosen voids into a new catalogue.\n\n"
    "Args:\n"
    "    which: A boolean mask with one entry per void, or an array of void\n"
    "        indices (negative ones count from the end, order and repeats\n"
    "        are kept).\n\n"
    "Returns:\n"
    "    Catalogue: The chosen voids, with the same units, footprint columns\n"
    "    and metadata, in its own memory."},
  {"to_sky", (PyCFunction)sifCatalogue_to_sky, METH_VARARGS | METH_KEYWORDS,
    "to_sky($self, omega_m, omega_de=None, omega_r=0.0, w0=-1.0, wa=0.0)\n"
    "--\n\n"
    "Convert the void centres to sky coordinates, in place.\n\n"
    "Args:\n"
    "    omega_m: Matter density today.\n"
    "    omega_de: Dark-energy density today; None for a flat model.\n"
    "    omega_r: Radiation density today.\n"
    "    w0: Dark-energy equation of state today.\n"
    "    wa: Evolution of the equation of state, w(a) = w0 + wa (1 - a)."},
  {"to_cartesian", (PyCFunction)sifCatalogue_to_cartesian,
    METH_VARARGS | METH_KEYWORDS,
    "to_cartesian($self, omega_m, omega_de=None, omega_r=0.0, w0=-1.0, "
    "wa=0.0)\n"
    "--\n\n"
    "Convert void centres on the sky to comoving Cartesian ones, in\n"
    "place.\n\n"
    "Args:\n"
    "    omega_m: Matter density today.\n"
    "    omega_de: Dark-energy density today; None for a flat model.\n"
    "    omega_r: Radiation density today.\n"
    "    w0: Dark-energy equation of state today.\n"
    "    wa: Evolution of the equation of state, w(a) = w0 + wa (1 - a)."},
  {NULL, NULL, 0, NULL}};

/* --- Type Object --- */

PyTypeObject sifCatalogueType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name =
    "pysif.Catalogue", /* Updated Namespace and Capitalised */
  .tp_basicsize = sizeof(sifCatalogueObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifCatalogue_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc =
    "Catalogue(capacity=0)\n"
    "--\n\n"
    "A void catalogue: centres and radii.\n\n"
    "Args:\n"
    "    capacity: Voids to make room for up front.",
  .tp_methods = sifCatalogue_methods,
  .tp_getset = sifCatalogue_getset,
  .tp_init = sifCatalogue_init,
  .tp_new = PyType_GenericNew,
};