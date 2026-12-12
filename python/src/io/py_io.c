/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_common.h"

#include "io/py_io.h"

#include "measure/py_profiles.h"
#include "sif/io/profiles_io.h"
#include "structures/py_catalogue.h"
#include "structures/py_field.h"
#include "structures/py_grid.h"
#include "structures/py_power_spectrum.h"
#include "sif/io/power_spectrum_io.h"

#include "sif/io/catalogue_io.h"
#include "sif/io/field_io.h"
#include "sif/io/grid_io.h"

#include <numpy/arrayobject.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

/* --- Field I/O --- */

static PyObject* write_field_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  double box_length;
  PyObject *x_obj, *y_obj, *z_obj;
  PyObject *vx_obj = NULL, *vy_obj = NULL, *vz_obj = NULL;
  PyObject* weights_obj = NULL;

  static char* kwlist[] = {
    "filepath", "box_length", "x", "y", "z", "vx", "vy", "vz", "weights", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&dOOO|OOOO", kwlist,
        py_sif_path_arg, &filepath, &box_length, &x_obj, &y_obj, &z_obj,
        &vx_obj, &vy_obj, &vz_obj, &weights_obj)) {
    return NULL;
  }

  /* 1. Safely cast Python objects to contiguous NumPy arrays without copying */
  PyArrayObject* x_arr = (PyArrayObject*)PyArray_FROM_OTF(
    x_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  PyArrayObject* y_arr = (PyArrayObject*)PyArray_FROM_OTF(
    y_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  PyArrayObject* z_arr = (PyArrayObject*)PyArray_FROM_OTF(
    z_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);

  if (!x_arr || !y_arr || !z_arr) {
    Py_XDECREF(x_arr);
    Py_XDECREF(y_arr);
    Py_XDECREF(z_arr);
    return PyErr_Format(
      PyExc_TypeError, "Positions must be 1D numpy arrays of type float32/64");
  }

  uint64_t n_particles = PyArray_SIZE(x_arr);

  /* 2. Temporarily wrap the NumPy pointers into our C struct (Zero-Copy) */
  sif_field_t temp_field;
  memset(&temp_field, 0, sizeof(sif_field_t));
  temp_field.n_particles = n_particles;
  temp_field.x = (sif_real*)PyArray_DATA(x_arr);
  temp_field.y = (sif_real*)PyArray_DATA(y_arr);
  temp_field.z = (sif_real*)PyArray_DATA(z_arr);

  PyArrayObject *vx_arr = NULL, *vy_arr = NULL, *vz_arr = NULL, *m_arr = NULL;

  if (vx_obj && vx_obj != Py_None && vy_obj && vy_obj != Py_None && vz_obj &&
      vz_obj != Py_None) {
    vx_arr = (PyArrayObject*)PyArray_FROM_OTF(
      vx_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    vy_arr = (PyArrayObject*)PyArray_FROM_OTF(
      vy_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    vz_arr = (PyArrayObject*)PyArray_FROM_OTF(
      vz_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    if (vx_arr && vy_arr && vz_arr) {
      temp_field.vx = (sif_real*)PyArray_DATA(vx_arr);
      temp_field.vy = (sif_real*)PyArray_DATA(vy_arr);
      temp_field.vz = (sif_real*)PyArray_DATA(vz_arr);
    }
  }

  if (weights_obj && weights_obj != Py_None) {
    m_arr = (PyArrayObject*)PyArray_FROM_OTF(
      weights_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    if (m_arr)
      temp_field.weights = (sif_real*)PyArray_DATA(m_arr);
  }

  /* 3. Release the GIL so Python can do other things while NVMe writes */
  int status = 0;
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_field_write(filepath, &temp_field, box_length);
  PY_SIF_END_ALLOW_THREADS

    /* 4. Cleanup NumPy references */
    Py_DECREF(x_arr);
  Py_DECREF(y_arr);
  Py_DECREF(z_arr);
  Py_XDECREF(vx_arr);
  Py_XDECREF(vy_arr);
  Py_XDECREF(vz_arr);
  Py_XDECREF(m_arr);

  if (status != 0) {
    return PyErr_Format(
      PyExc_IOError, "Failed to write .xfield to %s", filepath);
  }

  Py_RETURN_NONE;
}

PyObject* pysif_write_field(PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(write_field_impl, self, args, kwds, "filepath");
}

static PyObject* read_field_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  int wrap = 0;
  static char* kwlist[] = {"filepath", "wrap", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&|p", kwlist, py_sif_path_arg, &filepath, &wrap)) {
    return NULL;
  }

  double box_length = 0.0;
  sif_field_t* field = NULL;

  /* Drop GIL while 144 threads hit the disk via parallel pread() */
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS field = sif_field_read(filepath, &box_length);
  PY_SIF_END_ALLOW_THREADS

    if (!field) {
    return py_sif_raise_failed(PyExc_IOError, "read_field");
  }

  /* Off by default: folding coordinates is only ever right for a field that is
   * periodic in this box, and doing it unasked would turn a wrong box length --
   * which the binning validators currently catch loudly -- into a silently
   * meaningless density field. The box used is the file's own, so this cannot
   * paper over a box the caller got wrong; that one is still checked where the
   * caller supplies it. */
  if (wrap) {
    int status = SIF_OK;
    uint64_t nonfinite = 0;
    PY_SIF_BEGIN_ALLOW_THREADS status = sif_field_wrap_periodic(
      field, (sif_real)box_length, NULL, NULL, &nonfinite);
    PY_SIF_END_ALLOW_THREADS

      if (status != SIF_OK) {
      sif_field_free(field);
      /* PyErr_Format has no float conversion, so the box has to be rendered
       * before it gets there. */
      char detail[512];
      snprintf(detail, sizeof(detail),
        "wrap=True, but %s declares a box length of %g, which cannot be "
        "wrapped into",
        filepath, box_length);
      PyErr_SetString(PyExc_ValueError, detail);
      return NULL;
    }
    if (py_sif_field_warn_nonfinite(nonfinite) < 0) {
      sif_field_free(field);
      return NULL;
    }
  }

  sifFieldObject* obj =
    (sifFieldObject*)sifFieldType.tp_alloc(&sifFieldType, 0);
  if (!obj) {
    sif_field_free(field);
    return PyErr_NoMemory();
  }

  obj->field = field;
  return (PyObject*)obj;
}

PyObject* pysif_read_field(PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(read_field_impl, self, args, kwds, "filepath");
}

static PyObject* read_field_header_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  static char* kwlist[] = {"filepath", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, py_sif_path_arg, &filepath)) {
    return NULL;
  }

  FILE* file = fopen(filepath, "rb");
  if (!file) {
    return PyErr_Format(PyExc_IOError, "Failed to open %s", filepath);
  }

  sif_xfield_header_t header;
  const size_t got = fread(&header, sizeof(header), 1, file);
  fclose(file);

  if (got != 1) {
    return PyErr_Format(
      PyExc_IOError, "%s is too short to hold an .xfield header", filepath);
  }

  if (strncmp(header.magic, SIF_XFIELD_MAGIC, 4) != 0) {
    return PyErr_Format(
      PyExc_ValueError, "%s is not an .xfield file", filepath);
  }

  /* box_length is the reason this exists: it lives in the file, not in
   * sif_field_t, so reading the field is not a way to recover it. */
  return Py_BuildValue("{s:K,s:d,s:O,s:O,s:I}", "n_particles",
    (unsigned long long)header.n_particles, "box_length", header.box_length,
    "has_weights", header.has_weights ? Py_True : Py_False, "has_velocities",
    header.has_velocities ? Py_True : Py_False, "version",
    (unsigned int)header.version);
}

PyObject* pysif_read_field_header(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_field_header_impl, self, args, kwds, "filepath");
}

/* --- Grid I/O --- */

static PyObject* write_grid_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  PyObject* grid_obj;

  static char* kwlist[] = {"filepath", "grid", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist, py_sif_path_arg,
        &filepath, &sifGridType, &grid_obj)) {
    return NULL;
  }

  sifGridObject* grid_wrap = (sifGridObject*)grid_obj;

  int status = 0;
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_grid_write(filepath, grid_wrap->grid);
  PY_SIF_END_ALLOW_THREADS

    if (status != 0) {
    return PyErr_Format(
      PyExc_IOError, "Failed to write .xgrid to %s", filepath);
  }

  Py_RETURN_NONE;
}

PyObject* pysif_write_grid(PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(write_grid_impl, self, args, kwds, "filepath");
}

static PyObject* read_grid_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  static char* kwlist[] = {"filepath", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, py_sif_path_arg, &filepath)) {
    return NULL;
  }

  sif_grid_t* grid = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS grid = sif_grid_read(filepath);
  PY_SIF_END_ALLOW_THREADS

    if (!grid) {
    return py_sif_raise_failed(PyExc_IOError, "read_grid");
  }

  sifGridObject* obj = (sifGridObject*)sifGridType.tp_alloc(&sifGridType, 0);
  if (!obj) {
    sif_grid_free(grid);
    return PyErr_NoMemory();
  }

  obj->grid = grid;
  return (PyObject*)obj;
}

PyObject* pysif_read_grid(PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(read_grid_impl, self, args, kwds, "filepath");
}

/* --- ASCII I/O --- */

static PyObject* read_field_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  const char* format = "x y z";
  char delimiter = ' ';
  int skip_lines = 0;
  const char* delim_str = " ";

  static char* kwlist[] = {
    "filepath", "format", "delimiter", "skip_lines", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&|ssi", kwlist,
        py_sif_path_arg, &filepath, &format, &delim_str, &skip_lines)) {
    return NULL;
  }

  delimiter = delim_str[0];

  /* Allocate an empty field struct. The C ASCII reader will auto-detect
   * the particle count and allocate the NUMA blocks internally. */
  sif_field_t* field = sif_field_alloc(0);
  if (!field)
    return PyErr_NoMemory();

  int status = 0;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_field_read_ascii_into(field, filepath, format, delimiter, skip_lines);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) {
    sif_field_free(field);
    return py_sif_raise(status, filepath);
  }

  sifFieldObject* obj =
    (sifFieldObject*)sifFieldType.tp_alloc(&sifFieldType, 0);
  if (!obj) {
    sif_field_free(field);
    return PyErr_NoMemory();
  }

  obj->field = field;
  return (PyObject*)obj;
}

PyObject* pysif_read_field_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_field_ascii_impl, self, args, kwds, "filepath");
}

/* --- raw binary input --- */

/* One of a fixed set of strings, to its enumerator; a ValueError naming the
 * argument otherwise. */
static int binary_choice(const char* arg, const char* s,
  const char* const* names, const int* values, int n, int* out) {
  for (int i = 0; i < n; i++) {
    if (strcmp(s, names[i]) == 0) {
      *out = values[i];
      return 0;
    }
  }
  char accepted[128] = "";
  for (int i = 0; i < n; i++) {
    strncat(accepted, i ? ", '" : "'", sizeof(accepted) - strlen(accepted) - 1);
    strncat(accepted, names[i], sizeof(accepted) - strlen(accepted) - 1);
    strncat(accepted, "'", sizeof(accepted) - strlen(accepted) - 1);
  }
  PyErr_Format(
    PyExc_ValueError, "%s must be one of %s, not '%s'", arg, accepted, s);
  return -1;
}

static PyObject* read_field_binary_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  const char* format = "x y z";
  const char* layout_s = "rows";
  const char* precision_s = "float32";
  const char* byteorder_s = "native";
  unsigned long long header_bytes = 0;
  unsigned long long n_particles = 0;
  PyObject* into = Py_None;

  static char* kwlist[] = {"filepath", "format", "layout", "precision",
    "byteorder", "header_bytes", "n_particles", "field", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&|s$sssKKO", kwlist,
        py_sif_path_arg, &filepath, &format, &layout_s, &precision_s,
        &byteorder_s, &header_bytes, &n_particles, &into))
    return NULL;

  static const char* const layouts[] = {"rows", "blocks"};
  static const int layout_values[] = {SIF_BINARY_ROWS, SIF_BINARY_BLOCKS};
  static const char* const precisions[] = {"float32", "float64"};
  static const int precision_values[] = {
    SIF_BINARY_FLOAT32, SIF_BINARY_FLOAT64};
  static const char* const orders[] = {"native", "little", "big"};
  static const int order_values[] = {
    SIF_BINARY_NATIVE, SIF_BINARY_LITTLE, SIF_BINARY_BIG};

  int layout, precision, byteorder;
  if (binary_choice("layout", layout_s, layouts, layout_values, 2, &layout) <
        0 ||
      binary_choice("precision", precision_s, precisions, precision_values, 2,
        &precision) < 0 ||
      binary_choice(
        "byteorder", byteorder_s, orders, order_values, 3, &byteorder) < 0)
    return NULL;

  /* Into a field the caller already has -- a second file adding columns to a
   * first -- or into a new one. */
  sifFieldObject* target = NULL;
  sif_field_t* field = NULL;
  if (into != Py_None) {
    if (!PyObject_TypeCheck(into, &sifFieldType)) {
      PyErr_SetString(PyExc_TypeError, "field must be a pysif.Field or None");
      return NULL;
    }
    if (n_particles) {
      PyErr_SetString(PyExc_ValueError,
        "n_particles cannot be given with field: the field's own count is "
        "used");
      return NULL;
    }
    target = (sifFieldObject*)into;
    field = target->field;
  } else {
    field = sif_field_alloc(n_particles);
    if (!field)
      return PyErr_NoMemory();
  }

  sif_error_clear();
  const int status = sif_field_read_binary_into(field, filepath, format,
    (sif_binary_layout_t)layout, (sif_binary_precision_t)precision,
    (sif_binary_endian_t)byteorder, header_bytes);

  if (status != SIF_OK) {
    if (!target)
      sif_field_free(field);
    return py_sif_raise(status, filepath);
  }

  if (target) {
    Py_INCREF(into);
    return into;
  }

  sifFieldObject* obj =
    (sifFieldObject*)sifFieldType.tp_alloc(&sifFieldType, 0);
  if (!obj) {
    sif_field_free(field);
    return PyErr_NoMemory();
  }
  obj->field = field;
  return (PyObject*)obj;
}

PyObject* pysif_read_field_binary(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_field_binary_impl, self, args, kwds, "filepath");
}

static PyObject* write_catalogue_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  PyObject* cat_obj;

  static char* kwlist[] = {"filepath", "catalogue", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist, py_sif_path_arg,
        &filepath, &sifCatalogueType, &cat_obj)) {
    return NULL;
  }

  sifCatalogueObject* cat = (sifCatalogueObject*)cat_obj;

  int status = 0;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_catalogue_write_ascii(filepath, cat->catalogue);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) {
    return py_sif_raise(status, filepath);
  }

  Py_RETURN_NONE;
}

PyObject* pysif_write_catalogue_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    write_catalogue_ascii_impl, self, args, kwds, "filepath");
}

static PyObject* read_catalogue_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  const char* format = NULL;
  static char* kwlist[] = {"filepath", "format", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&|z", kwlist, py_sif_path_arg, &filepath, &format)) {
    return NULL;
  }

  sif_catalogue_t* cat = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS cat = sif_catalogue_read_ascii(filepath, format);
  PY_SIF_END_ALLOW_THREADS

    if (!cat) {
    return py_sif_raise(sif_error_status(), filepath);
  }

  sifCatalogueObject* obj =
    (sifCatalogueObject*)sifCatalogueType.tp_alloc(&sifCatalogueType, 0);
  if (!obj) {
    sif_catalogue_free(cat);
    return PyErr_NoMemory();
  }

  obj->catalogue = cat;
  return (PyObject*)obj;
}

PyObject* pysif_read_catalogue_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_catalogue_ascii_impl, self, args, kwds, "filepath");
}
static PyObject* write_profiles_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  PyObject* prof_obj;
  PyObject* cat_obj;

  static char* kwlist[] = {"filepath", "profiles", "catalogue", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!O!", kwlist,
        py_sif_path_arg, &filepath, &sifProfilesType, &prof_obj,
        &sifCatalogueType, &cat_obj)) {
    return NULL;
  }

  sifProfilesObject* prof = (sifProfilesObject*)prof_obj;
  sifCatalogueObject* cat = (sifCatalogueObject*)cat_obj;

  if (!prof->dens && !prof->vel) {
    PyErr_SetString(
      PyExc_ValueError, "these Profiles hold neither densities nor velocities");
    return NULL;
  }

  int status = 0;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_profiles_write_ascii(filepath, prof->dens, prof->vel, cat->catalogue);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) {
    return py_sif_raise(status, filepath);
  }

  Py_RETURN_NONE;
}

PyObject* pysif_write_profiles_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    write_profiles_ascii_impl, self, args, kwds, "filepath");
}

static PyObject* read_profiles_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  static char* kwlist[] = {"filepath", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O&", kwlist, py_sif_path_arg, &filepath))
    return NULL;

  /* Asking for a block the file does not carry is an error, so the header
     says which to ask for. */
  int has_dens = 0, has_vel = 0;
  sif_error_clear();
  const int header_status = sif_profiles_read_header_ascii(
    filepath, NULL, NULL, NULL, &has_dens, &has_vel, NULL);
  if (header_status != SIF_OK)
    return py_sif_raise(header_status, filepath);

  sif_catalogue_t* cat = NULL;
  sif_density_profiles_t* dens = NULL;
  sif_velocity_profiles_t* vel = NULL;
  int status = SIF_OK;

  PY_SIF_BEGIN_ALLOW_THREADS status = sif_profiles_read_ascii(
    filepath, &cat, has_dens ? &dens : NULL, has_vel ? &vel : NULL);
  PY_SIF_END_ALLOW_THREADS

    if (status != SIF_OK) {
    return py_sif_raise(status, filepath);
  }

  sifProfilesObject* prof =
    (sifProfilesObject*)sifProfilesType.tp_alloc(&sifProfilesType, 0);
  sifCatalogueObject* cat_obj =
    (sifCatalogueObject*)sifCatalogueType.tp_alloc(&sifCatalogueType, 0);

  if (!prof || !cat_obj) {
    Py_XDECREF(prof);
    Py_XDECREF(cat_obj);
    sif_catalogue_free(cat);
    sif_density_profiles_free(dens);
    sif_velocity_profiles_free(vel);
    return PyErr_NoMemory();
  }

  prof->dens = dens;
  prof->vel = vel;
  cat_obj->catalogue = cat;

  return Py_BuildValue("NN", (PyObject*)prof, (PyObject*)cat_obj);
}

PyObject* pysif_read_profiles_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_profiles_ascii_impl, self, args, kwds, "filepath");
}

/* --- paths, shared by the readers of several files --- */

/* A str or os.PathLike, or a sequence of them, as file-system bytes objects
 * in a new list. */
PyObject* py_sif_paths_list(PyObject* obj) {
  PyObject* list = PyList_New(0);
  if (!list)
    return NULL;

  const int single = PyUnicode_Check(obj) || PyBytes_Check(obj) ||
                     PyObject_HasAttrString(obj, "__fspath__");
  PyObject* seq = single ? NULL : PySequence_Fast(obj, "");
  if (!single && !seq) {
    PyErr_Clear();
    PyErr_SetString(PyExc_TypeError,
      "paths must be a path (str or os.PathLike) or a sequence of paths");
    Py_DECREF(list);
    return NULL;
  }

  const Py_ssize_t n = single ? 1 : PySequence_Fast_GET_SIZE(seq);
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject* item = single ? obj : PySequence_Fast_GET_ITEM(seq, i);
    PyObject* bytes = NULL;
    if (!PyUnicode_FSConverter(item, &bytes) ||
        PyList_Append(list, bytes) < 0) {
      Py_XDECREF(bytes);
      Py_XDECREF(seq);
      Py_DECREF(list);
      return NULL;
    }
    Py_DECREF(bytes);
  }
  Py_XDECREF(seq);

  if (PyList_GET_SIZE(list) == 0) {
    PyErr_SetString(PyExc_ValueError, "paths is empty");
    Py_DECREF(list);
    return NULL;
  }
  return list;
}

/* A missing file as the operating system's error, with its errno: a
 * FileNotFoundError, as open() would raise. */
int py_sif_require_file(const char* path) {
  struct stat sb;
  if (stat(path, &sb) == 0)
    return 0;
  PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
  return -1;
}

PyObject* py_sif_call_with_path(PyCFunctionWithKeywords impl, PyObject* self,
  PyObject* args, PyObject* kwds, const char* name) {
  /* Where the path is: the first positional argument, or the keyword. With
   * neither, impl runs as called and reports the missing argument itself. */
  PyObject* path = PyTuple_GET_SIZE(args) > 0 ? PyTuple_GET_ITEM(args, 0)
                   : kwds                     ? PyDict_GetItemString(kwds, name)
                                              : NULL;
  if (!path)
    return impl(self, args, kwds);

  PyObject* bytes = NULL;
  if (!PyUnicode_FSConverter(path, &bytes))
    return NULL;

  PyObject* new_args = NULL;
  PyObject* new_kwds = NULL;
  PyObject* result = NULL;
  if (PyTuple_GET_SIZE(args) > 0) {
    /* A new tuple, not PyTuple_GetSlice, which hands back args itself for
     * the whole range. */
    const Py_ssize_t n = PyTuple_GET_SIZE(args);
    new_args = PyTuple_New(n);
    if (!new_args)
      goto done;
    PyTuple_SET_ITEM(new_args, 0, Py_NewRef(bytes));
    for (Py_ssize_t i = 1; i < n; i++)
      PyTuple_SET_ITEM(new_args, i, Py_NewRef(PyTuple_GET_ITEM(args, i)));
  } else {
    new_kwds = PyDict_Copy(kwds);
    if (!new_kwds || PyDict_SetItemString(new_kwds, name, bytes) < 0)
      goto done;
  }
  result = impl(self, new_args ? new_args : args, new_kwds ? new_kwds : kwds);

done:
  Py_XDECREF(new_kwds);
  Py_XDECREF(new_args);
  Py_DECREF(bytes);
  return result;
}

int py_sif_path_arg(PyObject* obj, void* out) {
  if (!PyBytes_Check(obj)) {
    PyErr_SetString(PyExc_SystemError,
      "py_sif_path_arg: path not converted (call through "
      "py_sif_call_with_path)");
    return 0;
  }
  *(const char**)out = PyBytes_AS_STRING(obj);
  return 1;
}

/* --- power spectrum --- */

static PyObject* write_power_spectrum_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  PyObject* ps_obj;
  static char* kwlist[] = {"filepath", "power_spectrum", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&O!", kwlist, py_sif_path_arg,
        &filepath, &sifPowerSpectrumType, &ps_obj))
    return NULL;

  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_power_spectrum_write_ascii(
    filepath, ((sifPowerSpectrumObject*)ps_obj)->ps);
  PY_SIF_END_ALLOW_THREADS

  if (status != SIF_OK)
    return py_sif_raise(status, filepath);
  Py_RETURN_NONE;
}

PyObject* pysif_write_power_spectrum_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    write_power_spectrum_ascii_impl, self, args, kwds, "filepath");
}

static PyObject* read_power_spectrum_ascii_impl(
  PyObject* self, PyObject* args, PyObject* kwds) {
  const char* filepath;
  const char* format = NULL;
  PyObject* units_obj = Py_None;
  PyObject* z_obj = Py_None;
  static char* kwlist[] = {"filepath", "format", "units", "z", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&|z$OO", kwlist,
        py_sif_path_arg, &filepath, &format, &units_obj, &z_obj))
    return NULL;

  sif_pk_units_t units;
  if (py_sif_parse_pk_units(units_obj, &units) < 0)
    return NULL;

  /* Asked for here rather than left to the C message: these are the
   * arguments the caller has to add. */
  if (format && (units == SIF_PK_UNITS_UNKNOWN || z_obj == Py_None)) {
    PyErr_Format(PyExc_ValueError,
      "%s: with a format, units and z are required (the file does not say "
      "them)",
      filepath);
    return NULL;
  }
  if (!format && z_obj != Py_None) {
    PyErr_Format(PyExc_ValueError,
      "%s: z is read from the file's header; give it only with a format",
      filepath);
    return NULL;
  }

  PyArrayObject* z = NULL;
  if (z_obj != Py_None) {
    z = (PyArrayObject*)PyArray_FROM_OTF(
      z_obj, NPY_REAL_T, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    if (!z)
      return NULL;
    if (PyArray_NDIM(z) > 1) {
      Py_DECREF(z);
      PyErr_SetString(PyExc_ValueError, "z: expected a number or a 1-D array");
      return NULL;
    }
  }

  sif_power_spectrum_t* ps = NULL;
  const sif_real* zv = z ? (const sif_real*)PyArray_DATA(z) : NULL;
  const uint32_t n_z = z ? (uint32_t)PyArray_SIZE(z) : 0;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS ps =
    sif_power_spectrum_read_ascii(filepath, format, units, zv, n_z);
  PY_SIF_END_ALLOW_THREADS
  Py_XDECREF(z);

  if (!ps)
    return py_sif_raise(sif_error_status(), filepath);
  return py_sif_wrap_power_spectrum(ps);
}

PyObject* pysif_read_power_spectrum_ascii(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_call_with_path(
    read_power_spectrum_ascii_impl, self, args, kwds, "filepath");
}
