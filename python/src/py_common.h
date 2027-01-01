/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_PY_COMMON_H
#define SIF_PY_PY_COMMON_H

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "sif/core/macros.h"
#include "sif/structures/size_function.h"
#include "sif/utils/logger.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

/*
 * @defgroup py_log The log bridge (py_log.c)
 *
 * Every call into sif that releases the GIL goes through these two in place
 * of Py_BEGIN_ALLOW_THREADS / Py_END_ALLOW_THREADS: the first brings sif's
 * runtime level down to what the pysif loggers would accept, the second
 * emits what OpenMP workers logged during the call, which they could not
 * emit themselves. Both run with the GIL held.
 */
void py_sif_log_sync(void);
void py_sif_log_drain(void);
PyObject* py_sif_log_install(PyObject* module, PyObject* args);
PyObject* py_sif_log_sync_py(PyObject* module, PyObject* args);
PyObject* py_sif_log_level_py(PyObject* module, PyObject* args);
PyObject* py_sif_log_from_threads(PyObject* module, PyObject* args);

#define PY_SIF_BEGIN_ALLOW_THREADS                                             \
  py_sif_log_sync();                                                           \
  Py_BEGIN_ALLOW_THREADS
#define PY_SIF_END_ALLOW_THREADS Py_END_ALLOW_THREADS py_sif_log_drain();

#define NPY_NO_DEPRECATED_API  NPY_1_7_API_VERSION
#define PY_ARRAY_UNIQUE_SYMBOL pysif_ARRAY_API
#ifndef PYSIF_MAIN_MODULE
#  define NO_IMPORT_ARRAY
#endif
#include <numpy/arrayobject.h>

#ifdef SIF_USE_DOUBLE
#  define NPY_REAL_T NPY_FLOAT64
#else
#  define NPY_REAL_T NPY_FLOAT32
#endif

/* The emulator's domain report as a new dict; its emulator_version is None if
 * not known. NULL with an exception set on failure. */
static inline PyObject* py_sif_emu_domain_dict(const sif_emu_domain_t* d) {
  PyObject* version = d->emulator_version
                        ? PyLong_FromUnsignedLong(d->emulator_version)
                        : Py_NewRef(Py_None);
  return Py_BuildValue("{s:O,s:I,s:d,s:d,s:d,s:N}", "in_domain",
    d->in_domain ? Py_True : Py_False, "n_bins_outside",
    (unsigned int)d->n_bins_outside, "nu_origin", (double)d->nu_origin,
    "first_step_mass", (double)d->first_step_mass, "expected_error",
    (double)d->expected_error, "emulator_version", version);
}

/*
 * @brief Wraps a buffer owned by a C struct as a NumPy array, without copying.
 *
 * The array keeps `owner` alive through its base, and is read-only: the buffer
 * belongs to the owner, and a stray in-place write from Python would corrupt
 * it. Returns NULL with an exception set on failure.
 */
static inline PyObject* py_sif_wrap_borrowed(
  PyObject* owner, int ndim, npy_intp* dims, void* data) {

  PyObject* array = PyArray_SimpleNewFromData(ndim, dims, NPY_REAL_T, data);
  if (!array)
    return NULL;

  Py_INCREF(owner);
  if (PyArray_SetBaseObject((PyArrayObject*)array, owner) < 0) {
    /* SetBaseObject steals the reference even when it fails. */
    Py_DECREF(array);
    return NULL;
  }

  PyArray_CLEARFLAGS((PyArrayObject*)array, NPY_ARRAY_WRITEABLE);
  return array;
}

/*
 * @brief Writes element @p flat of an array of shape @p shape as an index,
 * "[i]" or "[i, j]", into @p out; nothing for a 0-d array (a plain number).
 */
static inline void py_sif_format_index(int ndim, const npy_intp* shape,
  npy_intp flat, char* out, size_t size) {
  out[0] = '\0';
  if (ndim == 0)
    return;
  npy_intp idx[NPY_MAXDIMS];
  for (int d = ndim - 1; d >= 0; d--) {
    idx[d] = shape[d] ? flat % shape[d] : 0;
    flat = shape[d] ? flat / shape[d] : 0;
  }
  size_t n = (size_t)snprintf(out, size, "[");
  for (int d = 0; d < ndim && n < size; d++)
    n += (size_t)snprintf(out + n, size - n, d ? ", %lld" : "%lld",
      (long long)idx[d]);
  if (n < size)
    snprintf(out + n, size - n, "]");
}

/*
 * @brief Raises the exception for a failed sif call, with the library's own
 * account of why as its message -- the first error it logged since
 * sif_error_clear(), which the binding calls before the call.
 *
 * The class says what kind of failure it was: an OSError subclass for an
 * operating-system error, chosen by its errno as open() would
 * (FileNotFoundError, PermissionError, IsADirectoryError); MemoryError for
 * SIF_ERR_ALLOC, ValueError for SIF_ERR_INVALID and SIF_ERR_RANGE,
 * RuntimeError for SIF_ERR_UNSUPPORTED and SIF_ERR_UNINITIALISED -- the state
 * of the process, not the arguments, is what is wrong -- and OSError for the
 * rest, a file that is
 * not what it should be. For a reader that returns a pointer, @p status is
 * sif_error_status(), whose SIF_OK (it did not say) reads as SIF_ERR_IO.
 *
 * @p what names the operation for the rare failure that recorded nothing.
 * Always returns NULL.
 */
static inline PyObject* py_sif_raise(int status, const char* what) {
  const char* msg = sif_error_message();
  const int err = sif_error_errno();
  if (!msg[0]) {
    PyErr_Format(
      PyExc_OSError, "%s: failed (no reason recorded)", what ? what : "sif");
    return NULL;
  }

  if (err) {
    /* OSError(errno, text) picks the subclass for the errno itself. It is
     * built here and raised as what it is: set with OSError as its type, the
     * error keeps OSError as its type once normalised, and on Python 3.10,
     * whose except clauses match on that type, `except FileNotFoundError`
     * would not catch it. */
    PyObject* exc = PyObject_CallFunction(PyExc_OSError, "is", err, msg);
    if (exc) {
      PyErr_SetObject((PyObject*)Py_TYPE(exc), exc);
      Py_DECREF(exc);
    }
    return NULL;
  }

  PyObject* type = PyExc_OSError;
  if (status == SIF_ERR_ALLOC)
    type = PyExc_MemoryError;
  else if (status == SIF_ERR_INVALID || status == SIF_ERR_RANGE)
    type = PyExc_ValueError;
  else if (status == SIF_ERR_UNSUPPORTED || status == SIF_ERR_UNINITIALISED)
    type = PyExc_RuntimeError;
  PyErr_SetString(type, msg);
  return NULL;
}

/*
 * @brief py_sif_raise() for a call that returned NULL or failed without a
 * status of its own -- most of the computations, which do not set
 * sif_error_status() as the readers do.
 *
 * The message is the library's, as with py_sif_raise(): what sif logged as
 * the error goes to the exception, not to the log, so nothing else carries
 * it. A status recorded by the call picks the class as py_sif_raise() does;
 * without one, @p fallback is the class -- the one the binding has always
 * raised, so that callers' except clauses keep working. Always returns NULL.
 */
static inline PyObject* py_sif_raise_failed(
  PyObject* fallback, const char* what) {
  const int status = sif_error_status();
  if (status != SIF_OK || sif_error_errno())
    return py_sif_raise(status, what);
  const char* msg = sif_error_message();
  if (msg[0])
    PyErr_SetString(fallback, msg);
  else
    PyErr_Format(fallback, "%s: failed (no reason recorded)", what);
  return NULL;
}

/*
 * @brief Maps a deconvolution= keyword onto the options bitmask: "full"
 * (or None) leaves it alone, "aliasing" sets `aliasing`, "none" sets `keep`.
 *
 * The finders and pysif.measure share the names; the flags are theirs.
 *
 * @return 0, or -1 with a ValueError set on an unrecognised name.
 */
static inline int py_sif_parse_deconvolution(
  const char* name, sif_option keep, sif_option aliasing, sif_option* options) {
  if (name == NULL || strcmp(name, "full") == 0)
    return 0;
  if (strcmp(name, "aliasing") == 0) {
    *options |= aliasing;
    return 0;
  }
  if (strcmp(name, "none") == 0) {
    *options |= keep;
    return 0;
  }
  PyErr_Format(PyExc_ValueError,
    "deconvolution must be 'full', 'aliasing' or 'none', not '%s'", name);
  return -1;
}

#endif /* SIF_PY_PY_COMMON_H */