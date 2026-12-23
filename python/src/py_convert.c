/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_convert.h"

#include <numpy/arrayobject.h>
#include <numpy/arrayscalars.h>
#include <string.h>

/* --- one value --- */

static int not_a_value(PyObject* obj, const char* what) {
  PyErr_Clear();
  if (PyArray_Check(obj) && PyArray_NDIM((PyArrayObject*)obj) > 0) {
    PyObject* shape = PyObject_GetAttrString(obj, "shape");
    if (shape)
      PyErr_Format(PyExc_TypeError,
        "%s: array of shape %S (expected a single int, float, bool or str)",
        what, shape);
    Py_XDECREF(shape);
    return -1;
  }
  PyErr_Format(PyExc_TypeError, "%s: %s (expected an int, float, bool or str)",
    what, Py_TYPE(obj)->tp_name);
  return -1;
}

const char* py_sif_text(PyObject* obj, const char* what) {
  if (!PyUnicode_Check(obj)) {
    PyErr_Format(
      PyExc_TypeError, "%s: %s (expected a str)", what, Py_TYPE(obj)->tp_name);
    return NULL;
  }
  Py_ssize_t len;
  const char* s = PyUnicode_AsUTF8AndSize(obj, &len);
  if (!s) {
    PyErr_Clear();
    PyErr_Format(
      PyExc_ValueError, "%s: %R cannot be encoded as UTF-8", what, obj);
    return NULL;
  }
  if (strlen(s) != (size_t)len) {
    PyErr_Format(PyExc_ValueError, "%s: %R holds a NUL character", what, obj);
    return NULL;
  }
  return s;
}

int py_sif_bool(PyObject* obj) {
  if (PyBool_Check(obj))
    return obj == Py_True;
  if (PyArray_IsScalar(obj, Bool))
    return PyArrayScalar_VAL(obj, Bool) != 0;
  return -1;
}

static int integer_from(PyObject* obj, const char* what, py_sif_value_t* out) {
  PyObject* index = PyNumber_Index(obj);
  if (!index)
    return -1;
  int overflow;
  const long long v = PyLong_AsLongLongAndOverflow(index, &overflow);
  if (overflow) {
    PyErr_Format(PyExc_OverflowError,
      "%s: %S does not fit in a 64-bit signed integer (pass it as a str to "
      "keep every digit)",
      what, index);
    Py_DECREF(index);
    return -1;
  }
  Py_DECREF(index);
  if (v == -1 && PyErr_Occurred())
    return -1;
  out->kind = PY_SIF_VALUE_INT;
  out->i = (int64_t)v;
  return 0;
}

static int real_from(PyObject* obj, const char* what, py_sif_value_t* out) {
  const double v = PyFloat_AsDouble(obj);
  if (v == -1.0 && PyErr_Occurred())
    return not_a_value(obj, what);
  /* Longer reals than a double -- longdouble, Decimal -- only where the double
   * is the same number. */
  if (v == v && !PyFloat_Check(obj) && !PyArray_IsScalar(obj, Half) &&
      !PyArray_IsScalar(obj, Float)) {
    PyObject* back = PyFloat_FromDouble(v);
    const int same = back ? PyObject_RichCompareBool(obj, back, Py_EQ) : -1;
    Py_XDECREF(back);
    if (same < 0)
      return not_a_value(obj, what);
    if (!same) {
      PyErr_Format(PyExc_ValueError,
        "%s: %R is not exactly a float64 (pass float(value) to round it)", what,
        obj);
      return -1;
    }
  }
  out->kind = PY_SIF_VALUE_REAL;
  out->d = v;
  return 0;
}

int py_sif_value_from(PyObject* obj, const char* what, py_sif_value_t* out) {
  *out = (py_sif_value_t){.kind = PY_SIF_VALUE_NONE};
  if (obj == Py_None)
    return 0;

  /* A 0-d array is the scalar in it. Not one of a subclass, which can mean
   * more than its number: a unit, a mask. */
  if (PyArray_CheckExact(obj)) {
    PyArrayObject* arr = (PyArrayObject*)obj;
    if (PyArray_NDIM(arr) > 0)
      return not_a_value(obj, what);
    PyObject* scalar = PyArray_ToScalar(PyArray_DATA(arr), arr);
    if (!scalar)
      return -1;
    const int status = PyArray_CheckExact(scalar)
                         ? not_a_value(scalar, what)
                         : py_sif_value_from(scalar, what, out);
    Py_DECREF(scalar);
    return status;
  }

  const int b = py_sif_bool(obj);
  if (b >= 0) {
    out->kind = PY_SIF_VALUE_BOOL;
    out->i = b;
    return 0;
  }

  if (PyUnicode_Check(obj) || PyBytes_Check(obj)) {
    PyObject* text = PyUnicode_Check(obj)
                       ? Py_NewRef(obj)
                       : PyUnicode_DecodeUTF8(
                           PyBytes_AS_STRING(obj), PyBytes_GET_SIZE(obj), NULL);
    if (!text) {
      PyErr_Clear();
      PyErr_Format(PyExc_ValueError, "%s: %R is not UTF-8 text", what, obj);
      return -1;
    }
    out->s = py_sif_text(text, what);
    if (!out->s) {
      Py_DECREF(text);
      return -1;
    }
    out->kind = PY_SIF_VALUE_TEXT;
    out->_owner = text;
    return 0;
  }

  /* These would convert, dropping the imaginary part or the unit. */
  if (PyComplex_Check(obj) || PyArray_IsScalar(obj, ComplexFloating) ||
      PyArray_IsScalar(obj, Timedelta) || PyArray_IsScalar(obj, Datetime))
    return not_a_value(obj, what);

  if (PyIndex_Check(obj)) {
    if (integer_from(obj, what, out) == 0)
      return 0;
    /* An array says it is an index and then is not. */
    if (!PyErr_ExceptionMatches(PyExc_TypeError))
      return -1;
    PyErr_Clear();
  }
  if (PyNumber_Check(obj))
    return real_from(obj, what, out);
  return not_a_value(obj, what);
}

void py_sif_value_clear(py_sif_value_t* v) {
  Py_CLEAR(v->_owner);
  v->s = NULL;
  v->kind = PY_SIF_VALUE_NONE;
}

/* --- arguments --- */

static int unsigned_arg(PyObject* obj, uint64_t max, uint64_t* out) {
  PyObject* index = PyNumber_Index(obj);
  if (!index)
    return 0;
  const unsigned long long v = PyLong_AsUnsignedLongLong(index);
  const int failed = v == (unsigned long long)-1 && PyErr_Occurred();
  if (failed || v > max) {
    PyErr_Clear();
    PyErr_Format(PyExc_OverflowError, "%S: expected an integer from 0 to %llu",
      index, (unsigned long long)max);
    Py_DECREF(index);
    return 0;
  }
  Py_DECREF(index);
  *out = (uint64_t)v;
  return 1;
}

int py_sif_u64_arg(PyObject* obj, void* out) {
  uint64_t v;
  if (!unsigned_arg(obj, UINT64_MAX, &v))
    return 0;
  memcpy(out, &v, sizeof v); /* uint64_t or unsigned long long */
  return 1;
}

int py_sif_u32_arg(PyObject* obj, void* out) {
  uint64_t v;
  if (!unsigned_arg(obj, UINT32_MAX, &v))
    return 0;
  *(uint32_t*)out = (uint32_t)v;
  return 1;
}

/* --- arrays --- */

PyArrayObject* py_sif_as_array(PyObject* obj, int type, const char* name) {
  PyArrayObject* in = (PyArrayObject*)PyArray_FROM_O(obj);
  if (!in) {
    PyErr_Format(PyExc_TypeError, "%s must be an array of numbers", name);
    return NULL;
  }
  const int t = PyArray_TYPE(in);
  if (PyTypeNum_ISCOMPLEX(t) || PyTypeNum_ISDATETIME(t) || t == NPY_VOID) {
    PyErr_Format(PyExc_TypeError, "%s: array of %S (expected real numbers)",
      name, PyArray_DESCR(in));
    Py_DECREF(in);
    return NULL;
  }
  PyArrayObject* arr = (PyArrayObject*)PyArray_FROM_OTF(
    (PyObject*)in, type, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  Py_DECREF(in);
  if (!arr)
    PyErr_Format(PyExc_TypeError, "%s must be convertible to a %s array", name,
      type == NPY_FLOAT64 ? "float64" : "float32");
  return arr;
}

int py_sif_column(PyObject* obj, const char* name, npy_intp n, const char* per,
  PyArrayObject** out) {
  *out = NULL;
  if (!obj || obj == Py_None)
    return 0;
  PyArrayObject* arr = py_sif_as_array(obj, NPY_REAL_T, name);
  if (!arr)
    return -1;
  if (PyArray_NDIM(arr) != 1 || (n >= 0 && PyArray_SHAPE(arr)[0] != n)) {
    PyErr_Format(PyExc_ValueError,
      "%s must be a 1D array with one entry per %s", name, per);
    Py_DECREF(arr);
    return -1;
  }
  *out = arr;
  return 0;
}
