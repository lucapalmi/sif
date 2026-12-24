/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_STRUCTURES_PY_POWER_SPECTRUM_H
#define SIF_PY_STRUCTURES_PY_POWER_SPECTRUM_H

#include "py_common.h"
#include "sif/structures/power_spectrum.h"

typedef struct {
  PyObject_HEAD sif_power_spectrum_t* ps;
} sifPowerSpectrumObject;

extern PyTypeObject sifPowerSpectrumType;

/* Wraps a power spectrum, taking ownership on every path. */
PyObject* py_sif_wrap_power_spectrum(sif_power_spectrum_t* ps);

/* "h" -> SIF_PK_UNITS_H, "physical" -> SIF_PK_UNITS_PHYSICAL, None ->
 * SIF_PK_UNITS_UNKNOWN; -1 with a ValueError for anything else. */
int py_sif_parse_pk_units(PyObject* obj, sif_pk_units_t* out);

/* pysif.power_spectrum_from_numpy(): a new PowerSpectrum from NumPy arrays. */
PyObject* pysif_power_spectrum_from_numpy(
  PyObject* module, PyObject* args, PyObject* kwds);

/**
 * @brief The spectrum with a cosmology= argument, None or a dict: itself if it
 * has a cosmology, else a copy with the given one. NULL with the exception set.
 */
PyObject* py_sif_power_spectrum_with_cosmology(
  PyObject* ps_obj, PyObject* cosmology);

/** @brief _power_spectrum_with_cosmology(ps, cosmology). */
PyObject* pysif_power_spectrum_with_cosmology(PyObject* module, PyObject* args);

/** @brief _power_spectrum_convert(ps, units): ps in other units, a copy. */
PyObject* pysif_power_spectrum_convert(PyObject* module, PyObject* args);

#endif /* SIF_PY_STRUCTURES_PY_POWER_SPECTRUM_H */
