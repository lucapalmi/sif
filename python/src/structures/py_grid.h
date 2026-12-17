/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_STRUCTURES_PY_GRID_H
#define SIF_PY_STRUCTURES_PY_GRID_H

#include "py_common.h"
#include "sif/structures/grid.h"

typedef struct {
  PyObject_HEAD sif_grid_t* grid;
  /* NumPy views of the cells that are still alive. While there are any,
   * nothing may free or replace the cells. */
  Py_ssize_t n_exports;
} sifGridObject;

extern PyTypeObject sifGridType;

/*
 * Refuse, with a BufferError, an operation that frees or replaces the cells
 * while NumPy views of them are alive, as py_sif_field_check_exports() does
 * for a field. The finders do it even when they restore the grid.
 *
 * @param action What was about to happen, for the message: "run the finder".
 * @return 0 if there are no views, -1 with the exception set if there are.
 */
int py_sif_grid_check_exports(sifGridObject* self, const char* action);

/* pysif.grid_from_numpy(): a new Grid from a NumPy array. */
PyObject* pysif_grid_from_numpy(
  PyObject* module, PyObject* args, PyObject* kwds);

#endif /* SIF_PY_STRUCTURES_PY_GRID_H */