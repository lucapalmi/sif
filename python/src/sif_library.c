/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#define PYSIF_MAIN_MODULE
#include "py_common.h"

#include "sif/core/clean.h"
#include "sif/core/settings.h"
#include "sif/core/system.h"

#include "structures/py_catalogue.h"
#include "structures/py_field.h"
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

/* The deprecated configuration call: its arguments are settings now. A
 * FutureWarning rather than a DeprecationWarning: the people calling it are
 * writing analysis scripts, not libraries, and DeprecationWarning is hidden
 * from them by default. */
static PyObject* py_sif_system_init(
  PyObject* module, PyObject* args, PyObject* kwds) {
  int threads = 0;
  int skip_tuning = 0;

  static char* kwlist[] = {"threads", "skip_tuning", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "|ip", kwlist, &threads, &skip_tuning)) {
    return NULL;
  }
  if (threads < 0) {
    PyErr_Format(PyExc_ValueError,
      "system_init: threads: %d (expected 0 for the default, or more)",
      threads);
    return NULL;
  }
  if (PyErr_WarnEx(PyExc_FutureWarning,
        "pysif.system_init(): deprecated, removed in the next release: use "
        "pysif.set_setting('threads', n) and "
        "pysif.set_setting('fft_tuning_max_gib', 0)",
        1) < 0)
    return NULL;

  sif_error_clear();
  int status = SIF_OK;
  if (threads > 0) {
    char n[16];
    snprintf(n, sizeof(n), "%d", threads);
    status = sif_setting_set("threads", n);
  }
  if (status == SIF_OK && skip_tuning)
    status = sif_setting_set("fft_tuning_max_gib", "0");
  if (status != SIF_OK)
    return py_sif_raise(status, "system_init");

  Py_RETURN_NONE;
}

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
  PyObject* text = NULL;
  if (PyBool_Check(value_obj))
    text = PyUnicode_FromString(value_obj == Py_True ? "1" : "0");
  else if (PyLong_Check(value_obj) || PyFloat_Check(value_obj))
    text = PyObject_Str(value_obj);
  else if (PyUnicode_Check(value_obj))
    text = Py_NewRef(value_obj);
  else if (value_obj != Py_None) {
    PyErr_Format(PyExc_TypeError,
      "set_setting: value: %R (expected str, int, float, bool or None)",
      value_obj);
    return NULL;
  }
  if (value_obj != Py_None && !text)
    return NULL;
  const char* value = text ? PyUnicode_AsUTF8(text) : NULL;
  if (text && !value) {
    Py_DECREF(text);
    return NULL;
  }

  if (!value && persist) {
    PyErr_SetString(PyExc_ValueError,
      "set_setting: value None only unsets a value set with persist=False");
    return NULL;
  }

  sif_error_clear();
  const int status =
    persist ? sif_setting_save(key, value) : sif_setting_set(key, value);
  Py_XDECREF(text);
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
  {"system_init", (PyCFunction)py_sif_system_init, METH_VARARGS | METH_KEYWORDS,
    "system_init(threads=0, skip_tuning=False)\n"
    "--\n\n"
    "Deprecated, removed in the next release: sets the threads setting and,\n"
    "for skip_tuning, fft_tuning_max_gib to 0, for this process.\n\n"
    "Args:\n"
    "    threads: Number of threads; 0 leaves the setting as it is.\n"
    "    skip_tuning: Use estimated FFTW plans instead of tuned ones."},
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
    "dec=None, z=None, footprint=None, footprint_shell=None)\n"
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
    "    footprint_shell: Footprint fractions of the shells.\n\n"
    "Returns:\n"
    "    Catalogue: The catalogue."},
  {"power_spectrum_from_numpy", (PyCFunction)pysif_power_spectrum_from_numpy,
    METH_VARARGS | METH_KEYWORDS,
    "power_spectrum_from_numpy(k, pk, *, z, units, kind=None, species=None, "
    "backend=None, backend_version=None, params=None)\n"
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
    "    params: Parameters it was computed with: name to int, float or\n"
    "        str; densities as frac_omega_* (Omega) or phys_omega_*\n"
    "        (Omega h^2).\n\n"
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
    "The power spectrum in other units. Private: pysif.wpow.to_h_units()\n"
    "and to_physical() are the API."},
  {"clean", (PyCFunction)py_sif_clean, METH_VARARGS | METH_KEYWORDS,
    "clean(targets=('pk_cache', 'scratch'), max_age_days=None)\n"
    "--\n\n"
    "Removes sif's files not modified for max_age_days.\n\n"
    "Args:\n"
    "    targets: 'pk_cache' (pysif.wpow's power spectra) and/or\n"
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
