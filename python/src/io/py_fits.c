/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * FITS catalogues from Python. The C reader takes its columns as a struct and
 * its files as an array; here they are keyword arguments and a path or a
 * list of paths, translated before anything is read.
 *
 * The C reader says only whether it worked, with the reason in the log. The
 * exception is chosen here: a path that does not exist is the OSError the
 * operating system gives for it, found before reading; after a failed read, a
 * file whose structure cannot be read is an OSError, and anything else -- a
 * column, an HDU or an expression the file does not have -- is the request's,
 * a ValueError.
 *
 * The GIL is held throughout: cfitsio is not thread-safe unless it was built
 * to be, and nothing here can tell.
 */

#include "io/py_io.h"
#include "py_convert.h"

#include "measure/py_profiles.h"
#include "structures/py_catalogue.h"
#include "structures/py_field.h"
#include "structures/py_size_function.h"

#include "sif/io/fits_io.h"

#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#ifdef SIF_HAVE_FITS

/* An HDU as C takes it: NULL for None, an EXTNAME, or an extension number in
 * decimal, written into `buf`. -1 with an exception set. */
static int hdu_string(PyObject* obj, char* buf, size_t len, const char** out) {
  *out = NULL;
  if (obj == Py_None)
    return 0;
  if (PyIndex_Check(obj)) {
    const long ext = PyLong_AsLong(obj);
    if (ext < 0) {
      if (!PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "hdu must not be negative");
      return -1;
    }
    snprintf(buf, len, "%ld", ext);
    *out = buf;
    return 0;
  }
  if (PyUnicode_Check(obj)) {
    *out = py_sif_text(obj, "hdu");
    return *out ? 0 : -1;
  }
  PyErr_SetString(PyExc_TypeError, "hdu must be None, an EXTNAME or a number");
  return -1;
}

/* --- reader --- */

PyObject* pysif_read_fits(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* paths_obj;
  const char *x = NULL, *y = NULL, *z = NULL, *ra = NULL, *dec = NULL;
  const char *vx = NULL, *vy = NULL, *vz = NULL, *w = NULL;
  const char* where = NULL;
  PyObject* hdu_obj = Py_None;
  double fraction = 1.0;
  unsigned long long seed = 0;

  static char* kwlist[] = {"paths", "x", "y", "z", "ra", "dec", "vx", "vy",
    "vz", "w", "where", "hdu", "fraction", "seed", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|$zzzzzzzzzzOdO&", kwlist,
        &paths_obj, &x, &y, &z, &ra, &dec, &vx, &vy, &vz, &w, &where, &hdu_obj,
        &fraction, py_sif_u64_arg, &seed))
    return NULL;

  /* The C side refuses all of these too, but only says why in the log. */
  if ((x || y) && (ra || dec))
    return PyErr_Format(PyExc_ValueError,
      "give x, y and z for positions, or ra, dec and z for sky coordinates, "
      "not some of each");
  if ((ra || dec) ? !(ra && dec && z) : !(x && y && z))
    return PyErr_Format(PyExc_TypeError,
      "read_fits() needs the columns x, y and z -- or ra, dec and z, for sky "
      "coordinates");
  if ((!!vx + !!vy + !!vz) % 3 != 0)
    return PyErr_Format(
      PyExc_ValueError, "vx, vy and vz are given all three or not at all");
  if (!(fraction > 0 && fraction <= 1)) {
    char detail[96];
    snprintf(
      detail, sizeof(detail), "fraction must be in (0, 1], not %g", fraction);
    PyErr_SetString(PyExc_ValueError, detail);
    return NULL;
  }

  char hdu_buf[32];
  const char* hdu;
  if (hdu_string(hdu_obj, hdu_buf, sizeof hdu_buf, &hdu) < 0)
    return NULL;

  PyObject* list = py_sif_paths_list(paths_obj);
  if (!list)
    return NULL;
  const Py_ssize_t n = PyList_GET_SIZE(list);
  if (n > (Py_ssize_t)UINT32_MAX) {
    Py_DECREF(list);
    return PyErr_Format(PyExc_ValueError, "too many paths");
  }

  const char** paths = PyMem_Malloc((size_t)n * sizeof(char*));
  if (!paths) {
    Py_DECREF(list);
    return PyErr_NoMemory();
  }
  for (Py_ssize_t i = 0; i < n; i++)
    paths[i] = PyBytes_AS_STRING(PyList_GET_ITEM(list, i));

  PyObject* result = NULL;
  const sif_field_columns_t columns = {.x = x,
    .y = y,
    .ra = ra,
    .dec = dec,
    .z = z,
    .vx = vx,
    .vy = vy,
    .vz = vz,
    .w = w};
  sif_error_clear();
  sif_field_t* field = sif_field_read_fits(
    paths, (uint32_t)n, hdu, &columns, where, fraction, (uint64_t)seed);

  if (!field) {
    py_sif_raise(sif_error_status(), paths[0]);
    goto done;
  }

  sifFieldObject* obj =
    (sifFieldObject*)sifFieldType.tp_alloc(&sifFieldType, 0);
  if (!obj) {
    sif_field_free(field);
    PyErr_NoMemory();
    goto done;
  }
  obj->field = field;
  result = (PyObject*)obj;

done:
  PyMem_Free(paths);
  Py_DECREF(list);
  return result;
}

/* --- inspection --- */

/*
 * Printed through sys.stdout rather than the C stdout, which a notebook does
 * not show: the C printer writes into a temporary file, and its text is
 * handed to Python.
 */
PyObject* pysif_inspect_fits(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  static char* kwlist[] = {"path", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, PyUnicode_FSConverter, &path_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);

  FILE* tmp = tmpfile();
  if (!tmp) {
    Py_DECREF(path_obj);
    return PyErr_SetFromErrno(PyExc_OSError);
  }
  sif_error_clear();
  const int status = sif_fits_print_summary(path, tmp);
  if (status != SIF_OK) {
    fclose(tmp);
    py_sif_raise(status, path);
    Py_DECREF(path_obj);
    return NULL;
  }
  Py_DECREF(path_obj);

  const long len = ftell(tmp);
  rewind(tmp);
  PyObject* text = NULL;
  char* buf = len > 0 ? PyMem_Malloc((size_t)len + 1) : NULL;
  if (buf && fread(buf, 1, (size_t)len, tmp) == (size_t)len) {
    buf[len] = '\0';
    text = PyUnicode_FromString(buf);
  }
  PyMem_Free(buf);
  fclose(tmp);
  if (!text)
    return PyErr_Occurred() ? NULL : PyErr_NoMemory();

  PyObject* out = PySys_GetObject("stdout"); /* borrowed */
  int rc = -1;
  if (out && out != Py_None)
    rc = PyFile_WriteObject(text, out, Py_PRINT_RAW);
  Py_DECREF(text);
  if (rc < 0) {
    if (!PyErr_Occurred())
      PyErr_SetString(PyExc_RuntimeError, "sys.stdout is not available");
    return NULL;
  }
  Py_RETURN_NONE;
}

/* --- catalogues --- */

PyObject* pysif_read_catalogue_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  static char* kwlist[] = {"filepath", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, PyUnicode_FSConverter, &path_obj))
    return NULL;

  const char* path = PyBytes_AS_STRING(path_obj);
  PyObject* result = NULL;
  {
    sif_error_clear();
    sif_catalogue_t* cat = sif_catalogue_read_fits(path);
    if (!cat) {
      py_sif_raise(sif_error_status(), path);
    } else {
      sifCatalogueObject* obj =
        (sifCatalogueObject*)sifCatalogueType.tp_alloc(&sifCatalogueType, 0);
      if (!obj) {
        sif_catalogue_free(cat);
        PyErr_NoMemory();
      } else {
        obj->catalogue = cat;
        result = (PyObject*)obj;
      }
    }
  }
  Py_DECREF(path_obj);
  return result;
}

/* --- profiles and size functions --- */

PyObject* pysif_read_profiles_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  static char* kwlist[] = {"filepath", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, PyUnicode_FSConverter, &path_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  PyObject* result = NULL;

  /* Whatever sets the file holds, which the C reader will not guess. */
  int has_dens = 0, has_vel = 0;
  sif_density_profiles_t* dens = NULL;
  sif_velocity_profiles_t* vel = NULL;
  sif_error_clear();
  int status = sif_profiles_read_header_fits(path, &has_dens, &has_vel);
  if (status != SIF_OK) {
    py_sif_raise(status, path);
    goto done;
  }
  if (!has_dens && !has_vel) {
    PyErr_Format(PyExc_ValueError,
      "%s: no DENSITY_PROFILES or VELOCITY_PROFILES HDU", path);
    goto done;
  }
  status = sif_profiles_read_fits(
    path, has_dens ? &dens : NULL, has_vel ? &vel : NULL);
  if (status != SIF_OK) {
    py_sif_raise(status, path);
    goto done;
  }
  sifProfilesObject* prof =
    (sifProfilesObject*)sifProfilesType.tp_alloc(&sifProfilesType, 0);
  if (!prof) {
    sif_density_profiles_free(dens);
    sif_velocity_profiles_free(vel);
    PyErr_NoMemory();
    goto done;
  }
  prof->dens = dens;
  prof->vel = vel;
  result = (PyObject*)prof;

done:
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_read_size_function_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  static char* kwlist[] = {"filepath", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, PyUnicode_FSConverter, &path_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  sif_error_clear();
  sif_size_function_t* read = sif_size_function_read_fits(path);
  PyObject* result = read ? py_sif_wrap_size_function(read)
                          : py_sif_raise(sif_error_status(), path);
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_read_size_function_set_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  static char* kwlist[] = {"filepath", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, PyUnicode_FSConverter, &path_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  sif_error_clear();
  sif_size_function_set_t* read = sif_size_function_set_read_fits(path);
  PyObject* result = read ? py_sif_wrap_size_function_set(read)
                          : py_sif_raise(sif_error_status(), path);
  Py_DECREF(path_obj);
  return result;
}

/* --- keywords --- */

PyObject* pysif_fits_key(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  const char* key;
  PyObject* hdu_obj = Py_None;
  static char* kwlist[] = {"path", "key", "hdu", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&s|O", kwlist,
        PyUnicode_FSConverter, &path_obj, &key, &hdu_obj))
    return NULL;

  const char* path = PyBytes_AS_STRING(path_obj);
  char hdu_buf[32];
  const char* hdu;
  PyObject* result = NULL;
  if (hdu_string(hdu_obj, hdu_buf, sizeof hdu_buf, &hdu) < 0 ||
      py_sif_require_file(path) < 0)
    goto done;

  /* Typed as the header has it; the C getters give a number or text, and
   * the text of an integer keeps every digit a double would not. */
  char text[4096];
  switch (sif_fits_key_kind(path, hdu, key)) {
  case SIF_FITS_KEY_MISSING:
    result = Py_NewRef(Py_None);
    break;
  case SIF_FITS_KEY_LOGICAL:
    result = PyBool_FromLong(sif_fits_get_key_real(path, hdu, key) != 0.0);
    break;
  case SIF_FITS_KEY_INT:
    sif_fits_get_key_string(path, hdu, key, text, sizeof text);
    result = PyLong_FromString(text, NULL, 10);
    break;
  case SIF_FITS_KEY_REAL:
    result = PyFloat_FromDouble(sif_fits_get_key_real(path, hdu, key));
    break;
  case SIF_FITS_KEY_STRING:
    /* Grown until the text does not fill it: there is no limit to one. */
    for (size_t len = 4096;; len *= 4) {
      char* buf = PyMem_Malloc(len);
      if (!buf) {
        PyErr_NoMemory();
        break;
      }
      sif_fits_get_key_string(path, hdu, key, buf, len);
      const size_t got = strlen(buf);
      if (got + 1 < len)
        result = PyUnicode_DecodeLatin1(buf, (Py_ssize_t)got, NULL);
      PyMem_Free(buf);
      if (got + 1 < len)
        break;
    }
    break;
  }

done:
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_set_fits_key(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  const char* key;
  PyObject* value;
  PyObject* hdu_obj = Py_None;
  static char* kwlist[] = {"path", "key", "value", "hdu", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&sO|O", kwlist,
        PyUnicode_FSConverter, &path_obj, &key, &value, &hdu_obj))
    return NULL;

  const char* path = PyBytes_AS_STRING(path_obj);
  char hdu_buf[32];
  const char* hdu;
  PyObject* result = NULL;
  if (hdu_string(hdu_obj, hdu_buf, sizeof hdu_buf, &hdu) < 0 ||
      py_sif_require_file(path) < 0)
    goto done;

  char what[160];
  snprintf(what, sizeof what, "set_fits_key: '%.96s'", key);
  py_sif_value_t v;
  if (py_sif_value_from(value, what, &v) < 0)
    goto done;

  int status = SIF_OK;
  sif_error_clear();
  switch (v.kind) {
  case PY_SIF_VALUE_NONE:
    PyErr_Format(
      PyExc_TypeError, "%s: None (expected an int, float, bool or str)", what);
    goto done;
  case PY_SIF_VALUE_BOOL:
  case PY_SIF_VALUE_INT:
    status = sif_fits_set_key_int(path, hdu, key, v.i);
    break;
  case PY_SIF_VALUE_REAL:
    status = sif_fits_set_key_real(path, hdu, key, v.d);
    break;
  case PY_SIF_VALUE_TEXT:
    status = sif_fits_set_key_string(path, hdu, key, v.s);
    break;
  }
  py_sif_value_clear(&v);

  if (status != SIF_OK)
    py_sif_raise(status, path);
  else
    result = Py_NewRef(Py_None);

done:
  Py_DECREF(path_obj);
  return result;
}

#else /* !SIF_HAVE_FITS */

static PyObject* no_fits(void) {
  return PyErr_Format(PyExc_RuntimeError,
    "pysif was built without FITS support (rebuild with "
    "-C cmake.define.SIF_FITS_SUPPORT=ON)");
}

PyObject* pysif_read_fits(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_inspect_fits(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_read_catalogue_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_fits_key(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_set_fits_key(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_read_profiles_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_read_size_function_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

PyObject* pysif_read_size_function_set_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  (void)args;
  (void)kwds;
  return no_fits();
}

#endif /* SIF_HAVE_FITS */

/* --- writers, in either build: without FITS the library saves text --- */

/* After a write: its error, or None -- with a warning if the library saved text
 * instead, as the HDF5 writers give. */
static PyObject* write_status(int status, const char* path) {
  if (status != SIF_OK)
    return py_sif_raise(status, path);
#ifdef SIF_HAVE_FITS
  const char* reason = sif_error_message(); /* empty unless it did */
  if (reason[0] &&
      PyErr_WarnFormat(PyExc_RuntimeWarning, 1,
        "%s; the data was saved as plain text in %s.<product>.txt instead",
        reason, path) < 0)
    return NULL;
#else
  if (PyErr_WarnFormat(PyExc_RuntimeWarning, 1,
        "pysif was built without FITS support, so %s was not written; the data "
        "was saved as plain text in %s.<product>.txt instead",
        path, path) < 0)
    return NULL;
#endif
  Py_RETURN_NONE;
}

PyObject* pysif_write_catalogue_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  PyObject* cat_obj;
  static char* kwlist[] = {"filepath", "catalogue", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist,
        PyUnicode_FSConverter, &path_obj, &sifCatalogueType, &cat_obj))
    return NULL;

  const char* path = PyBytes_AS_STRING(path_obj);
  sif_error_clear();
  const int status =
    sif_catalogue_write_fits(path, ((sifCatalogueObject*)cat_obj)->catalogue);
  PyObject* result = write_status(status, path);
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_write_profiles_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  PyObject* prof_obj;
  static char* kwlist[] = {"filepath", "profiles", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist,
        PyUnicode_FSConverter, &path_obj, &sifProfilesType, &prof_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  const sifProfilesObject* prof = (const sifProfilesObject*)prof_obj;
  sif_error_clear();
  const int status = sif_profiles_write_fits(path, prof->dens, prof->vel);
  PyObject* result = write_status(status, path);
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_write_size_function_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  PyObject* vsf_obj;
  static char* kwlist[] = {"filepath", "size_function", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist,
        PyUnicode_FSConverter, &path_obj, &sifSizeFunctionType, &vsf_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  sif_error_clear();
  const int status =
    sif_size_function_write_fits(path, ((sifSizeFunctionObject*)vsf_obj)->vsf);
  PyObject* result = write_status(status, path);
  Py_DECREF(path_obj);
  return result;
}

PyObject* pysif_write_size_function_set_fits(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject* path_obj = NULL;
  PyObject* set_obj;
  static char* kwlist[] = {"filepath", "size_function_set", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist,
        PyUnicode_FSConverter, &path_obj, &sifSizeFunctionSetType, &set_obj))
    return NULL;
  const char* path = PyBytes_AS_STRING(path_obj);
  sif_error_clear();
  const int status = sif_size_function_set_write_fits(
    path, ((sifSizeFunctionSetObject*)set_obj)->set);
  PyObject* result = write_status(status, path);
  Py_DECREF(path_obj);
  return result;
}
