/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#define PYSIF_MAIN_MODULE
#include "model/py_model.h"
#include "py_common.h"
#include "py_convert.h"

#include "sif/core/clean.h"
#include "sif/core/settings.h"
#include "sif/core/system.h"

#include "structures/py_catalogue.h"
#include "structures/py_field.h"
#include "structures/py_grid.h"
#include "structures/py_power_spectrum.h"

/* --- Submodule Initialisation Hooks --- */
extern int py_sif_register_types(PyObject* module);
extern PyObject* py_sif_init_io(void);
extern PyObject* py_sif_init_measure(void);
extern PyObject* py_sif_init_model(void);
extern PyObject* py_sif_init_finders(void);

/* ============================================================================
 * GLOBAL LIBRARY FUNCTIONS
 * ========================================================================== */

static PyObject* py_sif_system_finalise(PyObject* module, PyObject* args) {
  py_sif_log_sync();
  sif_system_finalise();
  Py_RETURN_NONE;
}

static PyObject* py_sif_setting_set(
  PyObject* module, PyObject* args, PyObject* kwds) {
  const char* key;
  PyObject* value_obj;
  int persist = 0;

  static char* kwlist[] = {"key", "value", "persist", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "sO|p", kwlist, &key, &value_obj, &persist)) {
    return NULL;
  }

  /* pysif takes the level from Python's logging before every call, so a
   * value set here would be overwritten at once. */
  if (strcmp(key, "log_level") == 0) {
    PyErr_SetString(PyExc_ValueError,
      "log_level: set through Python's logging in pysif: "
      "logging.getLogger(\"pysif\").setLevel(\"DEBUG\")");
    return NULL;
  }

  /* The settings are text: a flag is written 1 or 0, a number as Python
   * writes it. */
  py_sif_value_t v;
  if (py_sif_value_from(value_obj, "set_setting: value", &v) < 0)
    return NULL;
  char digits[32];
  char* real = NULL;
  const char* value = v.s;
  if (v.kind == PY_SIF_VALUE_BOOL || v.kind == PY_SIF_VALUE_INT) {
    snprintf(digits, sizeof digits, "%" PRId64, v.i);
    value = digits;
  } else if (v.kind == PY_SIF_VALUE_REAL) {
    real = PyOS_double_to_string(v.d, 'r', 0, Py_DTSF_ADD_DOT_0, NULL);
    if (!real)
      return NULL;
    value = real;
  }

  if (!value && persist) {
    PyErr_SetString(PyExc_ValueError,
      "set_setting: value None only unsets a value set with persist=False");
    return NULL;
  }

  sif_error_clear();
  const int status =
    persist ? sif_setting_save(key, value) : sif_setting_set(key, value);
  PyMem_Free(real);
  py_sif_value_clear(&v);
  if (status != SIF_OK)
    return py_sif_raise(status, "set_setting");

  Py_RETURN_NONE;
}

static PyObject* py_sif_setting_get(
  PyObject* module, PyObject* args, PyObject* kwds) {
  const char* key;
  const char* fallback = NULL;

  static char* kwlist[] = {"key", "fallback", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "s|z", kwlist, &key, &fallback)) {
    return NULL;
  }

  /* The level in force, which in pysif is logging's, not the setting's. */
  if (strcmp(key, "log_level") == 0) {
    static const char* const levels[] = {
      "trace", "debug", "info", "warning", "error", "none"};
    py_sif_log_sync();
    return PyUnicode_FromString(
      levels[sif__log_level > SIF_LOG_LEVEL_NONE ? SIF_LOG_LEVEL_NONE
                                                 : sif__log_level]);
  }

  const char* result = sif_setting_get(key, fallback);

  if (!result) {
    Py_RETURN_NONE;
  }

  return PyUnicode_FromString(result);
}

static PyObject* py_sif_settings_reload(PyObject* module, PyObject* args) {
  py_sif_log_sync();
  sif_error_clear();
  const int status = sif_settings_reload();
  if (status != SIF_OK)
    return py_sif_raise(status, "reload_settings");
  Py_RETURN_NONE;
}

static PyObject* py_sif_clean(
  PyObject* module, PyObject* args, PyObject* kwds) {
  PyObject* targets_obj = NULL;
  PyObject* age_obj = Py_None;
  static char* kwlist[] = {"targets", "max_age_days", NULL};
  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "|OO", kwlist, &targets_obj, &age_obj))
    return NULL;

  static const struct {
    const char* name;
    unsigned bit;
  } names[] = {
    {"pk_cache", SIF_CLEAN_PK_CACHE}, {"scratch", SIF_CLEAN_SCRATCH}};

  unsigned targets = SIF_CLEAN_PK_CACHE | SIF_CLEAN_SCRATCH;
  if (targets_obj && targets_obj != Py_None) {
    PyObject* seq = PyUnicode_Check(targets_obj)
                      ? PyTuple_Pack(1, targets_obj)
                      : PySequence_Fast(targets_obj,
                          "targets: expected a sequence of 'pk_cache' and "
                          "'scratch'");
    if (!seq)
      return NULL;
    targets = 0;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    for (Py_ssize_t i = 0; i < n; i++) {
      PyObject* item = PySequence_Fast_GET_ITEM(seq, i);
      const char* name = PyUnicode_Check(item) ? PyUnicode_AsUTF8(item) : NULL;
      size_t j = 0;
      while (name && j < sizeof names / sizeof *names &&
             strcmp(name, names[j].name) != 0)
        j++;
      if (!name || j == sizeof names / sizeof *names) {
        PyErr_Format(PyExc_ValueError,
          "targets[%zd]: %R (expected 'pk_cache' or 'scratch')",
          i, item);
        Py_DECREF(seq);
        return NULL;
      }
      targets |= names[j].bit;
    }
    Py_DECREF(seq);
  }

  double age = -1.0;
  if (age_obj != Py_None) {
    age = PyFloat_AsDouble(age_obj);
    if (age == -1.0 && PyErr_Occurred())
      return NULL;
    if (!(age >= 0.0)) {
      PyErr_Format(
        PyExc_ValueError, "max_age_days: %R (expected >= 0)", age_obj);
      return NULL;
    }
  }

  uint64_t n_files = 0, n_bytes = 0;
  int status;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS status = sif_clean(targets, age, &n_files, &n_bytes);
  PY_SIF_END_ALLOW_THREADS
  if (status != SIF_OK)
    return py_sif_raise(status, "clean");
  return Py_BuildValue(
    "{s:K,s:K}", "files", (unsigned long long)n_files, "bytes",
    (unsigned long long)n_bytes);
}

/* ============================================================================
 * MODULE REGISTRATION
 * ========================================================================== */

static PyMethodDef sif_module_methods[] = {
  {"system_finalise", (PyCFunction)py_sif_system_finalise, METH_NOARGS,
    "system_finalise()\n"
    "--\n\n"
    "Releases sif's FFT state and the settings, saving changed settings;\n"
    "each starts again on next use. FFTW itself, which other code may share,\n"
    "stays up."},
  {"_log_install", (PyCFunction)py_sif_log_install, METH_VARARGS,
    "_log_install(emit, c_level)\n"
    "--\n\n"
    "Route sif's log through emit(level, tag, message), at the level\n"
    "c_level() returns. Private: pysif calls it on import."},
  {"_log_sync", (PyCFunction)py_sif_log_sync_py, METH_NOARGS,
    "_log_sync()\n"
    "--\n\n"
    "Set the library's level from the pysif loggers now. Private: called\n"
    "whenever the logging configuration changes."},
  {"_log_level", (PyCFunction)py_sif_log_level_py, METH_NOARGS,
    "_log_level()\n"
    "--\n\n"
    "The library's level, 0 (TRACE) to 5 (none). Private: for the tests."},
  {"_log_from_threads", (PyCFunction)py_sif_log_from_threads, METH_VARARGS,
    "_log_from_threads(message, n_threads, per_thread, release_gil, "
    "error=False)\n"
    "--\n\n"
    "Log a WARNING (an ERROR if error) per_thread times from each of\n"
    "n_threads threads Python does not know, as OpenMP's workers are.\n"
    "Private: for the tests."},
  {"field_from_numpy", (PyCFunction)pysif_field_from_numpy,
    METH_VARARGS | METH_KEYWORDS,
    "field_from_numpy(x=None, y=None, z=None, *, ra=None, dec=None, "
    "vx=None, vy=None, vz=None, weights=None)\n"
    "--\n\n"
    "New Field from NumPy arrays.\n\n"
    "Args:\n"
    "    x: x positions.\n"
    "    y: y positions.\n"
    "    z: z positions, or redshifts with ra and dec.\n"
    "    ra: Right ascensions in degrees, in place of x.\n"
    "    dec: Declinations in degrees, in place of y.\n"
    "    vx: x velocities; all three or none.\n"
    "    vy: y velocities.\n"
    "    vz: z velocities.\n"
    "    weights: Weights; None for none.\n\n"
    "Returns:\n"
    "    Field: The field."},
  {"catalogue_from_numpy", (PyCFunction)pysif_catalogue_from_numpy,
    METH_VARARGS | METH_KEYWORDS,
    "catalogue_from_numpy(cx=None, cy=None, cz=None, r=None, *, ra=None, "
    "dec=None, z=None, footprint=None, footprint_shell=None, "
    "r_error=None)\n"
    "--\n\n"
    "New Catalogue from NumPy arrays.\n\n"
    "Args:\n"
    "    cx: x centres.\n"
    "    cy: y centres.\n"
    "    cz: z centres.\n"
    "    r: Radii.\n"
    "    ra: Right ascensions in degrees, in place of cx.\n"
    "    dec: Declinations in degrees, in place of cy.\n"
    "    z: Redshifts, in place of cz.\n"
    "    footprint: Footprint fractions; both footprint columns or neither.\n"
    "    footprint_shell: Footprint fractions of the shells.\n"
    "    r_error: Errors of the radii.\n\n"
    "Returns:\n"
    "    Catalogue: The catalogue."},
  {"grid_from_numpy", (PyCFunction)pysif_grid_from_numpy,
    METH_VARARGS | METH_KEYWORDS,
    "grid_from_numpy(values, box_length, *, content, assignment=None, "
    "interlaced=False, shot_noise=None)\n"
    "--\n\n"
    "New Grid from a NumPy array.\n\n"
    "Args:\n"
    "    values: Cell values, (n, n, n), indexed [ix, iy, iz].\n"
    "    box_length: Side length of the box.\n"
    "    content: What the cells hold: 'density' or 'density-contrast'.\n"
    "    assignment: Scheme the cells were assigned with: 'ngp', 'cic',\n"
    "        'tsc' or 'pcs'; None is treated as 'cic'.\n"
    "    interlaced: Whether the assignment was interlaced.\n"
    "    shot_noise: Poisson shot noise of the particles assigned, box volume\n"
    "        * sum(w**2) / sum(w)**2; None if unknown.\n\n"
    "Returns:\n"
    "    Grid: The grid."},
  {"power_spectrum_from_numpy", (PyCFunction)pysif_power_spectrum_from_numpy,
    METH_VARARGS | METH_KEYWORDS,
    "power_spectrum_from_numpy(k, pk, *, z, units, kind=None, species=None, "
    "backend=None, backend_version=None, cosmology=None)\n"
    "--\n\n"
    "New PowerSpectrum from NumPy arrays.\n\n"
    "Args:\n"
    "    k: Wavenumbers, positive, ascending.\n"
    "    pk: P(k): (n_k,) for one z, (n_z, n_k) for an array of them.\n"
    "    z: Redshift, or an array of them.\n"
    "    units: 'h' (k in h/Mpc, P in (Mpc/h)^3) or 'physical' (1/Mpc,\n"
    "        Mpc^3).\n"
    "    kind: What the spectrum is, e.g. 'matter_linear'.\n"
    "    species: Which matter it is of: 'cb' or 'm'.\n"
    "    backend: The code that computed it.\n"
    "    backend_version: Its version.\n"
    "    cosmology: Dict of the parameters it was computed with, any of\n"
    "        those a cosmology can have.\n\n"
    "Returns:\n"
    "    PowerSpectrum: The power spectrum."},
  {"set_setting", (PyCFunction)py_sif_setting_set, METH_VARARGS | METH_KEYWORDS,
    "set_setting(key, value, persist=False)\n"
    "--\n\n"
    "Sets a runtime setting.\n\n"
    "Args:\n"
    "    key: Setting: fft_wisdom_dir, fft_tuning_max_gib,\n"
    "        cic_tile_particles, scratch_directory, pk_cache_directory,\n"
    "        pk_cache_enabled, cache_max_age_days or threads (this process\n"
    "        only). log_level is set through Python's logging.\n"
    "    value: Value; None, without persist, unsets it.\n"
    "    persist: Also save it to the settings file, written now."},
  {"_power_spectrum_convert", (PyCFunction)pysif_power_spectrum_convert,
    METH_VARARGS,
    "_power_spectrum_convert(power_spectrum, units)\n"
    "--\n\n"
    "The power spectrum in other units. Private: pysif.power.to_h_units()\n"
    "and to_physical() are the API."},
  {"_power_spectrum_with_cosmology",
    (PyCFunction)pysif_power_spectrum_with_cosmology, METH_VARARGS,
    "_power_spectrum_with_cosmology(power_spectrum, cosmology)\n"
    "--\n\n"
    "The power spectrum, given the cosmology if it has none. Private: for\n"
    "pysif.power."},
  {"_cosmology_resolve", (PyCFunction)py_sif_cosmology_resolve, METH_O,
    "_cosmology_resolve(cosmology)\n"
    "--\n\n"
    "The densities, w0 and wa of a dict of parameters. Private: for\n"
    "pysif.power."},
  {"clean", (PyCFunction)py_sif_clean, METH_VARARGS | METH_KEYWORDS,
    "clean(targets=('pk_cache', 'scratch'), max_age_days=None)\n"
    "--\n\n"
    "Removes sif's files not modified for max_age_days.\n\n"
    "Args:\n"
    "    targets: 'pk_cache' (pysif.power's power spectra) and/or\n"
    "        'scratch' (save_memory leftovers).\n"
    "    max_age_days: Age in days; None for the cache_max_age_days\n"
    "        setting, 0 for every file.\n\n"
    "Returns:\n"
    "    dict: 'files' removed and 'bytes' freed."},
  {"reload_settings", (PyCFunction)py_sif_settings_reload, METH_NOARGS,
    "reload_settings()\n"
    "--\n\n"
    "Reads the settings file and the SIF_* environment variables again,\n"
    "keeping what set_setting() set for this process."},
  {"get_setting", (PyCFunction)py_sif_setting_get, METH_VARARGS | METH_KEYWORDS,
    "get_setting(key, fallback=None)\n"
    "--\n\n"
    "Value of a runtime setting.\n\n"
    "Args:\n"
    "    key: Setting name; log_level gives the level in force, which is\n"
    "        Python's logging's.\n"
    "    fallback: Returned for an unknown key, or if the settings cannot\n"
    "        be loaded.\n\n"
    "Returns:\n"
    "    str: The value, or fallback."},
  {NULL, NULL, 0, NULL}};

/* The compiled half of the pysif package: python/pysif/__init__.py imports
 * everything from here and is what users see, docstring included. */
static struct PyModuleDef sif_module = {
  PyModuleDef_HEAD_INIT,
  .m_name = "pysif._pysif",
  .m_doc = "The compiled core of pysif. Import pysif, not this module.",
  .m_size = -1,
  .m_methods = sif_module_methods,
};

PyMODINIT_FUNC PyInit__pysif(void) {
  /* CRITICAL: Initialise NumPy C-API */
  import_array();

  /* 1. Create the Main Module */
  PyObject* m = PyModule_Create(&sif_module);
  if (m == NULL) {
    return NULL;
  }

  /* The NumPy scalar type matching sif_real, so callers can write
   * np.zeros(n, dtype=pysif.real) and get arrays the bindings take without a
   * conversion copy. It is the type object (np.float32 / np.float64) rather
   * than a dtype instance, which also makes pysif.real(value) work as a cast.
   */
  PyObject* real_type = PyArray_TypeObjectFromType(NPY_REAL_T);
  if (!real_type) {
    Py_DECREF(m);
    return NULL;
  }
  if (PyModule_AddObject(m, "real", real_type) < 0) {
    Py_DECREF(real_type);
    Py_DECREF(m);
    return NULL;
  }

  /* Of the compiled library, so they cannot disagree with it. */
  if (PyModule_AddStringConstant(m, "__version__", sif_version()) < 0 ||
      PyModule_AddObjectRef(
        m, "HAS_HDF5", sif_has_hdf5() ? Py_True : Py_False) < 0 ||
      PyModule_AddObjectRef(
        m, "HAS_FITS", sif_has_fits() ? Py_True : Py_False) < 0) {
    Py_DECREF(m);
    return NULL;
  }

  PyObject* sys_modules = PyImport_GetModuleDict();

  /* 2. The data structures live in the package root rather than a submodule.
   * They are the nouns the whole library is written in terms of, and every
   * submodule below takes or returns them, so pysif.Field is where a user
   * expects to find it. The submodules that follow are namespaces of
   * operations, which is a different thing and stays separate. */
  if (py_sif_register_types(m) < 0) {
    Py_DECREF(m);
    return NULL;
  }

  PyObject* mod_io = py_sif_init_io();
  if (mod_io) {
    PyDict_SetItemString(sys_modules, "pysif.io", mod_io);
    PyModule_AddObject(m, "io", mod_io);
  }

  PyObject* mod_measure = py_sif_init_measure();
  if (mod_measure) {
    PyDict_SetItemString(sys_modules, "pysif.measure", mod_measure);
    PyModule_AddObject(m, "measure", mod_measure);
  }

  PyObject* mod_model = py_sif_init_model();
  if (mod_model) {
    PyDict_SetItemString(sys_modules, "pysif.model", mod_model);
    PyModule_AddObject(m, "model", mod_model);
  }

  PyObject* mod_finders = py_sif_init_finders();
  if (mod_finders) {
    PyDict_SetItemString(sys_modules, "pysif.finders", mod_finders);
    PyModule_AddObject(m, "finders", mod_finders);
  }

  return m;
}
