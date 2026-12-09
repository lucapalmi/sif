/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_PY_FINDERS_PY_FINDERS_H
#define SIF_PY_FINDERS_PY_FINDERS_H

#include "py_common.h"

/* Module-level functional entry points */
PyObject* py_sif_finder_exodus(PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_exodus_raw(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_spherical(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_suggest_mesh_cells(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_exodus_survey(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_exodus_survey_raw(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_survey_box(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_grid_cells_from_size(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_fft_cells(
  PyObject* self, PyObject* args, PyObject* kwds);
PyObject* py_sif_finder_read_checkpoint(
  PyObject* self, PyObject* args, PyObject* kwds);

#endif /* SIF_PY_FINDERS_PY_FINDERS_H */