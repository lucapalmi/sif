/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_model.h"

#include "py_delta_common.h"
#include "py_variance_kernel.h"
#include "sif/model/delta_moments.h"
#include "sif/model/excursion_set.h"
#include "sif/model/size_function.h"
#include "structures/py_size_function.h"
#include <numpy/arrayobject.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

/* Forward-declared: shared with the mapping entry points further down. */
static int py_sif_spherical_option(const char* method, PyObject* omega_m_obj,
  sif_option* opt, double* omega_m);

/* The units=, method= and omega_m= every model size function takes. */
static int py_sif_vsf_options(const char* units, const char* method,
  PyObject* omega_m_obj, sif_option* options, double* omega_m) {

  *options = SIF_DEFAULT;
  if (units == NULL || strcmp(units, "ln_r") == 0) {
    *options |= SIF_VSF_BIN_LN;
  } else if (strcmp(units, "r") == 0) {
    *options |= SIF_VSF_BIN_LINEAR;
  } else {
    PyErr_Format(PyExc_ValueError,
      "units must be None, 'ln_r' (dn/dlnR) or 'r' (dn/dR), not '%s'", units);
    return -1;
  }

  sif_option spherical;
  if (py_sif_spherical_option(method, omega_m_obj, &spherical, omega_m) != 0)
    return -1;
  *options |= spherical;
  return 0;
}

typedef enum { MODEL_SVDW, MODEL_VDN, MODEL_EVM } vsf_model;

/* multiplicity=, and the Monte Carlo's n_paths= and seed=, which it requires
 * and every other source ignores. */
static int py_sif_multiplicity_option(const char* multiplicity,
  PyObject* n_paths_obj, unsigned long long seed, sif_option* opt,
  sif_vsf_montecarlo_t* mc) {

  *opt = SIF_VSF_MULT_DEFAULT;
  mc->n_paths = 0;
  mc->seed = (uint64_t)seed;

  if (!multiplicity)
    return 0;
  if (strcmp(multiplicity, "analytic") == 0) {
    *opt = SIF_VSF_MULT_ANALYTIC;
    return 0;
  }
  if (strcmp(multiplicity, "emulator") == 0) {
    *opt = SIF_VSF_MULT_EMULATOR;
    return 0;
  }
  if (strcmp(multiplicity, "montecarlo") != 0) {
    PyErr_Format(PyExc_ValueError,
      "multiplicity: '%s' (expected 'analytic', 'montecarlo' or 'emulator')",
      multiplicity);
    return -1;
  }

  *opt = SIF_VSF_MULT_MONTECARLO;
  if (n_paths_obj == Py_None) {
    PyErr_SetString(
      PyExc_ValueError, "n_paths: required by multiplicity='montecarlo'");
    return -1;
  }
  const long long n = PyLong_AsLongLong(n_paths_obj);
  if (n == -1 && PyErr_Occurred())
    return -1;
  if (n <= 0) {
    PyErr_Format(PyExc_ValueError, "n_paths: %lld (expected positive)", n);
    return -1;
  }
  mc->n_paths = (uint64_t)n;
  return 0;
}

/*
 * The three models take the same arguments but one: delta_c for SvdW and Vdn,
 * h for EVM. The spectrum comes as k and pk, as a kernel and pk, or as a walk.
 */
static PyObject* size_function(
  PyObject* args, PyObject* kwds, vsf_model model, const char* name) {
  PyObject* k_obj = Py_None;
  PyObject* pk_obj = Py_None;
  PyObject* radii_obj = Py_None;
  const bool evm = model == MODEL_EVM;
  double delta_nl = evm ? NAN : -0.8;
  double second = evm ? NAN : 1.686; /* delta_c, or h */
  const char* units = NULL;
  const char* method = NULL;
  PyObject* omega_m_obj = Py_None;
  const char* multiplicity = NULL;
  PyObject* n_paths_obj = Py_None;
  unsigned long long seed = 0;
  PyObject* kernel_obj = Py_None;
  PyObject* walk_obj = Py_None;

  static char* kwlist_ex[] = {"k", "pk", "radii", "delta_nl", "delta_c",
    "units", "method", "omega_m", "multiplicity", "n_paths", "seed", "kernel",
    "walk", NULL};
  static char* kwlist_evm[] = {"k", "pk", "radii", "delta_nl", "h", "units",
    "method", "omega_m", "multiplicity", "n_paths", "seed", "kernel", "walk",
    NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "|OOOddzzO$zOKOO",
        evm ? kwlist_evm : kwlist_ex, &k_obj, &pk_obj, &radii_obj, &delta_nl,
        &second, &units, &method, &omega_m_obj, &multiplicity, &n_paths_obj,
        &seed, &kernel_obj, &walk_obj)) {
    return NULL;
  }

  if (radii_obj == Py_None) {
    PyErr_SetString(PyExc_TypeError, "radii: required");
    return NULL;
  }
  if (evm && (isnan(delta_nl) || isnan(second))) {
    PyErr_SetString(PyExc_TypeError, "delta_nl and h: required");
    return NULL;
  }

  sif_option options, source;
  double omega_m;
  sif_vsf_montecarlo_t mc;
  if (py_sif_vsf_options(units, method, omega_m_obj, &options, &omega_m) != 0 ||
      py_sif_multiplicity_option(
        multiplicity, n_paths_obj, seed, &source, &mc) != 0) {
    return NULL;
  }
  options |= source;

  if (!(delta_nl > -1.0 && delta_nl < 0.0)) {
    PyErr_SetString(
      PyExc_ValueError, "delta_nl must lie strictly between -1 and 0");
    return NULL;
  }
  if (!(second > 0.0)) {
    PyErr_SetString(PyExc_ValueError,
      evm ? "h must be strictly positive" : "delta_c must be strictly positive");
    return NULL;
  }

  /* Which spectrum. */
  const sif_walk_t* walk = NULL;
  const sif_variance_kernel_t* kernel = NULL;
  if (walk_obj != Py_None) {
    if (!PyObject_TypeCheck(walk_obj, &sifWalkType)) {
      PyErr_SetString(PyExc_TypeError, "walk: expected a Walk");
      return NULL;
    }
    if (k_obj != Py_None || pk_obj != Py_None || kernel_obj != Py_None) {
      PyErr_SetString(
        PyExc_ValueError, "walk: given with k, pk or kernel (expected alone)");
      return NULL;
    }
    walk = ((sifWalkObject*)walk_obj)->walk;
    if (!walk) {
      PyErr_SetString(PyExc_RuntimeError, "Walk: not initialised");
      return NULL;
    }
  } else if (kernel_obj != Py_None) {
    if (!PyObject_TypeCheck(kernel_obj, &sifVarianceKernelType)) {
      PyErr_SetString(PyExc_TypeError, "kernel: expected a VarianceKernel");
      return NULL;
    }
    if (k_obj != Py_None || pk_obj == Py_None) {
      PyErr_SetString(PyExc_ValueError,
        "kernel: expected with pk and without k (the kernel has its own)");
      return NULL;
    }
    kernel = ((sifVarianceKernelObject*)kernel_obj)->kernel;
    if (!kernel) {
      PyErr_SetString(PyExc_RuntimeError, "VarianceKernel: not initialised");
      return NULL;
    }
  } else if (k_obj == Py_None || pk_obj == Py_None) {
    PyErr_SetString(
      PyExc_TypeError, "k and pk: required without kernel or walk");
    return NULL;
  }

  PyArrayObject* k_arr = NULL;
  PyArrayObject* pk_arr = NULL;
  PyArrayObject* radii_arr = py_sif_as_real_array(radii_obj, "radii");
  if (!radii_arr)
    return NULL;
  if (!walk) {
    pk_arr = py_sif_as_real_array(pk_obj, "pk");
    if (!pk_arr)
      goto fail;
  }
  if (!walk && !kernel) {
    k_arr = py_sif_as_real_array(k_obj, "k");
    if (!k_arr)
      goto fail;
    if (PyArray_SIZE(k_arr) != PyArray_SIZE(pk_arr)) {
      PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
      goto fail;
    }
  }
  if (kernel && PyArray_SIZE(pk_arr) != (npy_intp)kernel->n_k) {
    PyErr_Format(PyExc_ValueError, "pk: %zd values (expected one per node, %u)",
      PyArray_SIZE(pk_arr), kernel->n_k);
    goto fail;
  }

  const uint32_t n_radii = (uint32_t)PyArray_SIZE(radii_arr);
  const sif_real* radii = (const sif_real*)PyArray_DATA(radii_arr);
  const sif_real dnl = (sif_real)delta_nl;
  const sif_real arg = (sif_real)second;
  const sif_real om = (sif_real)omega_m;
  sif_walk_t* own_walk = NULL;
  sif_size_function_t* vsf = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS

  if (kernel)
    walk = own_walk =
      sif_walk_pk(kernel, (const sif_real*)PyArray_DATA(pk_arr));

  if (walk) {
    if (model == MODEL_SVDW)
      vsf = sif_size_function_svdw_walk(
        walk, radii, n_radii, dnl, arg, om, &mc, options);
    else if (model == MODEL_VDN)
      vsf = sif_size_function_vdn_walk(
        walk, radii, n_radii, dnl, arg, om, &mc, options);
    else
      vsf = sif_size_function_evm_walk(
        walk, radii, n_radii, dnl, arg, om, &mc, options);
  } else if (!kernel) {
    const sif_real* k = (const sif_real*)PyArray_DATA(k_arr);
    const sif_real* pk = (const sif_real*)PyArray_DATA(pk_arr);
    const uint32_t n_points = (uint32_t)PyArray_SIZE(k_arr);
    if (model == MODEL_SVDW)
      vsf = sif_size_function_svdw(
        k, pk, n_points, radii, n_radii, dnl, arg, om, &mc, options);
    else if (model == MODEL_VDN)
      vsf = sif_size_function_vdn(
        k, pk, n_points, radii, n_radii, dnl, arg, om, &mc, options);
    else
      vsf = sif_size_function_evm(
        k, pk, n_points, radii, n_radii, dnl, arg, om, &mc, options);
  }

  sif_walk_free(own_walk);
  PY_SIF_END_ALLOW_THREADS

  Py_XDECREF(k_arr);
  Py_XDECREF(pk_arr);
  Py_DECREF(radii_arr);

  if (!vsf)
    return py_sif_raise(sif_error_status(), name);

  return py_sif_wrap_size_function(vsf);

fail:
  Py_XDECREF(k_arr);
  Py_XDECREF(pk_arr);
  Py_DECREF(radii_arr);
  return NULL;
}

PyObject* py_sif_size_function_svdw(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return size_function(args, kwds, MODEL_SVDW, "size_function_svdw");
}

PyObject* py_sif_size_function_vdn(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return size_function(args, kwds, MODEL_VDN, "size_function_vdn");
}

PyObject* py_sif_size_function_evm(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return size_function(args, kwds, MODEL_EVM, "size_function_evm");
}

PyObject* py_sif_delta_sigma_slope_pk(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* k_obj;
  PyObject* pk_obj;
  PyObject* radii_obj;
  const char* window = NULL;

  static char* kwlist[] = {"k", "pk", "radii", "window", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "OOO|z", kwlist, &k_obj, &pk_obj, &radii_obj, &window)) {
    return NULL;
  }

  sif_option options = SIF_DEFAULT;
  if (py_sif_delta_parse_options(NULL, window, 0, NULL, &options) < 0)
    return NULL;

  PyArrayObject* k_arr = py_sif_as_real_array(k_obj, "k");
  if (!k_arr)
    return NULL;

  PyArrayObject* pk_arr = py_sif_as_real_array(pk_obj, "pk");
  if (!pk_arr) {
    Py_DECREF(k_arr);
    return NULL;
  }

  PyArrayObject* radii_arr = py_sif_as_real_array(radii_obj, "radii");
  if (!radii_arr) {
    Py_DECREF(k_arr);
    Py_DECREF(pk_arr);
    return NULL;
  }

  if (PyArray_SIZE(k_arr) != PyArray_SIZE(pk_arr)) {
    Py_DECREF(k_arr);
    Py_DECREF(pk_arr);
    Py_DECREF(radii_arr);
    PyErr_SetString(PyExc_ValueError, "k and pk must have the same length");
    return NULL;
  }

  const npy_intp n_points = PyArray_SIZE(k_arr);
  const npy_intp n_radii = PyArray_SIZE(radii_arr);

  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values =
    sif_delta_sigma_slope_pk((const sif_real*)PyArray_DATA(k_arr),
      (const sif_real*)PyArray_DATA(pk_arr), (uint32_t)n_points,
      (const sif_real*)PyArray_DATA(radii_arr), (uint32_t)n_radii, options);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(k_arr);
  Py_DECREF(pk_arr);
  Py_DECREF(radii_arr);

  if (!values) {
    py_sif_raise_failed(PyExc_RuntimeError, "delta_sigma_slope_pk");
    return NULL;
  }

  return py_sif_owned_array(values, n_radii);
}

/* method= and omega_m=: omega_m is required by 'lcdm' and refused by the
 * others, so no cosmology is ever assumed. */
static int py_sif_spherical_option(const char* method, PyObject* omega_m_obj,
  sif_option* opt, double* omega_m) {
  *omega_m = 1.0;
  if (!method || strcmp(method, "b94") == 0) {
    *opt = SIF_SPHERICAL_B94;
  } else if (strcmp(method, "eds") == 0) {
    *opt = SIF_SPHERICAL_EDS;
  } else if (strcmp(method, "lcdm") == 0) {
    *opt = SIF_SPHERICAL_LCDM;
  } else {
    PyErr_Format(PyExc_ValueError,
      "method: '%s' (expected 'b94', 'eds' or 'lcdm')", method);
    return -1;
  }

  if (*opt != SIF_SPHERICAL_LCDM) {
    if (omega_m_obj != Py_None) {
      PyErr_SetString(
        PyExc_ValueError, "omega_m: given, but only method='lcdm' reads it");
      return -1;
    }
    return 0;
  }

  if (omega_m_obj == Py_None) {
    PyErr_SetString(PyExc_ValueError,
      "omega_m: required by method='lcdm' (Omega_m at the epoch of the voids)");
    return -1;
  }
  *omega_m = PyFloat_AsDouble(omega_m_obj);
  if (*omega_m == -1.0 && PyErr_Occurred())
    return -1;
  if (!(*omega_m > 0.0 && *omega_m <= 1.0)) {
    /* PyErr_Format has no %g (Python 3.12 rejects it), so format here. */
    char message[96];
    snprintf(message, sizeof message, "omega_m: %g (expected 0 < omega_m <= 1)",
      *omega_m);
    PyErr_SetString(PyExc_ValueError, message);
    return -1;
  }
  return 0;
}

/* Either spherical map, over a number or an array of contrasts: a number in,
 * a number out; an array in, an array of the same shape out. */
static PyObject* py_sif_spherical_map(PyObject* args, PyObject* kwds,
  char* name, bool to_nonlinear) {
  PyObject* delta_obj;
  const char* method = NULL;
  PyObject* omega_m_obj = Py_None;
  char* kwlist[] = {name, "method", "omega_m", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O|zO", kwlist, &delta_obj, &method, &omega_m_obj))
    return NULL;

  sif_option opt;
  double omega_m;
  if (py_sif_spherical_option(method, omega_m_obj, &opt, &omega_m) != 0)
    return NULL;

  PyArrayObject* in = (PyArrayObject*)PyArray_FROM_OTF(
    delta_obj, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
  if (!in)
    return NULL;

  const npy_intp n = PyArray_SIZE(in);
  const double* x = (const double*)PyArray_DATA(in);
  for (npy_intp i = 0; i < n; i++) {
    if (to_nonlinear ? x[i] < 0.0 : (x[i] < 0.0 && x[i] > -1.0))
      continue;
    char index[96], message[192];
    py_sif_format_index(
      PyArray_NDIM(in), PyArray_SHAPE(in), i, index, sizeof index);
    if (to_nonlinear)
      snprintf(message, sizeof message, "%s%s: %g (expected < 0)", name,
        index, x[i]);
    else
      snprintf(message, sizeof message, "%s%s: %g (expected -1 < %s < 0)",
        name, index, x[i], name);
    PyErr_SetString(PyExc_ValueError, message);
    Py_DECREF(in);
    return NULL;
  }

  PyArrayObject* out = (PyArrayObject*)PyArray_SimpleNew(
    PyArray_NDIM(in), PyArray_SHAPE(in), NPY_DOUBLE);
  if (!out) {
    Py_DECREF(in);
    return NULL;
  }
  double* y = (double*)PyArray_DATA(out);
  PY_SIF_BEGIN_ALLOW_THREADS
  for (npy_intp i = 0; i < n; i++)
    y[i] = to_nonlinear
           ? (double)sif_spherical_map_nonlinear(
               (sif_real)x[i], (sif_real)omega_m, opt)
           : (double)sif_spherical_map_linear(
               (sif_real)x[i], (sif_real)omega_m, opt);
  PY_SIF_END_ALLOW_THREADS
  Py_DECREF(in);

  if (PyArray_NDIM(out) == 0) {
    const double v = y[0];
    Py_DECREF(out);
    return PyFloat_FromDouble(v);
  }
  return (PyObject*)out;
}

PyObject* py_sif_spherical_map_nonlinear(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_spherical_map(args, kwds, "delta_linear", true);
}

PyObject* py_sif_spherical_map_linear(
  PyObject* self, PyObject* args, PyObject* kwds) {
  return py_sif_spherical_map(args, kwds, "delta_nonlinear", false);
}

PyObject* py_sif_svdw_multiplicity_function(
  PyObject* self, PyObject* args, PyObject* kwds) {
  PyObject* sigma_obj;
  double delta_v = -2.7;
  double delta_c = 1.686;

  static char* kwlist[] = {"sigma", "delta_v", "delta_c", NULL};

  if (!PyArg_ParseTupleAndKeywords(
        args, kwds, "O|dd", kwlist, &sigma_obj, &delta_v, &delta_c)) {
    return NULL;
  }

  if (!(delta_v < 0.0)) {
    PyErr_SetString(PyExc_ValueError, "delta_v must be strictly negative");
    return NULL;
  }
  if (!(delta_c > 0.0)) {
    PyErr_SetString(PyExc_ValueError, "delta_c must be strictly positive");
    return NULL;
  }

  PyArrayObject* sigma_arr = py_sif_as_real_array(sigma_obj, "sigma");
  if (!sigma_arr)
    return NULL;

  const npy_intp n = PyArray_SIZE(sigma_arr);
  sif_real* values = NULL;

  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS values =
    sif_svdw_multiplicity_function((const sif_real*)PyArray_DATA(sigma_arr),
      (uint32_t)n, (sif_real)delta_v, (sif_real)delta_c);
  PY_SIF_END_ALLOW_THREADS

    Py_DECREF(sigma_arr);

  if (!values) {
    py_sif_raise_failed(PyExc_RuntimeError, "svdw_multiplicity_function");
    return NULL;
  }

  return py_sif_owned_array(values, n);
}
