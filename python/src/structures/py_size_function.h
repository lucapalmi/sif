/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_STRUCTURES_PY_SIZE_FUNCTION_H
#define SIF_PY_STRUCTURES_PY_SIZE_FUNCTION_H

#include "py_common.h"
#include "sif/structures/size_function.h"

/* The size functions of a set are the set's: @p owner is then the set, kept
 * alive, and vsf is not freed here. NULL for one that owns its own. */
typedef struct {
  PyObject_HEAD sif_size_function_t* vsf;
  PyObject* owner;
} sifSizeFunctionObject;

typedef struct {
  PyObject_HEAD sif_size_function_set_t* set;
} sifSizeFunctionSetObject;

extern PyTypeObject sifSizeFunctionType;
extern PyTypeObject sifSizeFunctionSetType;

/*
 * @brief Wraps a freshly computed size function, taking ownership.
 *
 * Shared by the measure-side and (eventually) model-side producers.
 */
PyObject* py_sif_wrap_size_function(sif_size_function_t* vsf);

/* @brief The same, for a set. */
PyObject* py_sif_wrap_size_function_set(sif_size_function_set_t* set);

#endif /* SIF_PY_STRUCTURES_PY_SIZE_FUNCTION_H */
