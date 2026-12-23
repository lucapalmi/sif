/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_PY_CONVERT_H
#define SIF_PY_PY_CONVERT_H

/*
 * How a value given in Python becomes one in C, for every binding: Python's
 * own types and NumPy's alike, and never by changing the value without saying
 * so.
 */

#include "py_common.h"

#include <stdint.h>

/* --- one value of any kind: metadata, settings --- */

typedef enum {
  PY_SIF_VALUE_NONE,
  PY_SIF_VALUE_BOOL,
  PY_SIF_VALUE_INT,
  PY_SIF_VALUE_REAL,
  PY_SIF_VALUE_TEXT
} py_sif_value_kind;

typedef struct {
  py_sif_value_kind kind;
  int64_t i;     /* an integer; a bool as 1 or 0 */
  double d;      /* a real */
  const char* s; /* text, UTF-8, alive until py_sif_value_clear() */
  PyObject* _owner;
} py_sif_value_t;

/*
 * @brief Reads None, a bool, an int, a float, a str or UTF-8 bytes, or the
 * NumPy scalar or 0-d array of any of them.
 *
 * @p what names the value in messages ("set_metadata: 'key'").
 *
 * @return 0, or -1 with an exception set: TypeError for any other type,
 * OverflowError for an integer an int64_t cannot hold, ValueError for a real
 * that is no double exactly or text C cannot hold.
 */
int py_sif_value_from(PyObject* obj, const char* what, py_sif_value_t* out);

/* Releases what a value holds; also after a failure. */
void py_sif_value_clear(py_sif_value_t* v);

/* Text, or NULL with an exception set: PyUnicode_AsUTF8() for a str, refusing
 * a NUL character, where C would end it. Borrowed from @p obj. */
const char* py_sif_text(PyObject* obj, const char* what);

/* 1 or 0 for a bool, Python's or NumPy's; -1, with no exception, for any other
 * object. */
int py_sif_bool(PyObject* obj);

/* --- arguments: "O&" converters --- */

/* An unsigned integer, for the "K" and "I" formats, which take one out of
 * range modulo 2^64 or 2^32. *out is a uint64_t or a uint32_t. */
int py_sif_u64_arg(PyObject* obj, void* out);
int py_sif_u32_arg(PyObject* obj, void* out);

/* --- arrays --- */

/*
 * @brief A C-contiguous, native-endian array of @p type from any array or
 * sequence of real numbers.
 *
 * Refuses with a TypeError, naming @p name, what has no real value to take:
 * complex numbers, dates, records.
 *
 * @return A new reference, or NULL with an exception set.
 */
PyArrayObject* py_sif_as_array(PyObject* obj, int type, const char* name);

/*
 * @brief One column: a 1D sif_real array of length @p n (@p n < 0 takes any),
 * or NULL for None or an argument not given.
 *
 * @p per says what an entry stands for ("void", "particle").
 *
 * @return 0, or -1 with an exception set.
 */
int py_sif_column(PyObject* obj, const char* name, npy_intp n, const char* per,
  PyArrayObject** out);

#endif /* SIF_PY_PY_CONVERT_H */
