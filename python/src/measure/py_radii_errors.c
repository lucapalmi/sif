/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_radii_errors.h"

#include "sif/measure/radii_errors.h"
#include "structures/py_catalogue.h"
#include "structures/py_chain_mesh.h"

PyObject* py_sif_radii_errors(PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject *cat_obj, *mesh_obj;
  double threshold;
  static char* kwlist[] = {"catalogue", "mesh", "threshold", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O!d", kwlist,
        &sifCatalogueType, &cat_obj, &sifChainMeshType, &mesh_obj, &threshold))
    return NULL;

  sif_catalogue_t* cat = ((sifCatalogueObject*)cat_obj)->catalogue;
  const sif_chain_mesh_t* mesh = ((sifChainMeshObject*)mesh_obj)->mesh;
  int status;
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_radii_errors(cat, mesh, (sif_real)threshold);
  PY_SIF_END_ALLOW_THREADS
  if (status != SIF_OK)
    return py_sif_raise(status, "radii_errors");
  Py_RETURN_NONE;
}

PyObject* py_sif_radii_errors_survey(
  PyObject* self, PyObject* args, PyObject* kwds) {
  (void)self;
  PyObject *cat_obj, *data_obj, *random_obj;
  double o[3], threshold;
  static char* kwlist[] = {
    "catalogue", "data_mesh", "random_mesh", "offset", "threshold", NULL};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!O!O!(ddd)d", kwlist,
        &sifCatalogueType, &cat_obj, &sifChainMeshType, &data_obj,
        &sifChainMeshType, &random_obj, &o[0], &o[1], &o[2], &threshold))
    return NULL;

  sif_catalogue_t* cat = ((sifCatalogueObject*)cat_obj)->catalogue;
  const sif_chain_mesh_t* data = ((sifChainMeshObject*)data_obj)->mesh;
  const sif_chain_mesh_t* randoms = ((sifChainMeshObject*)random_obj)->mesh;
  const sif_real offset[3] = {(sif_real)o[0], (sif_real)o[1], (sif_real)o[2]};
  int status;
  PY_SIF_BEGIN_ALLOW_THREADS status =
    sif_radii_errors_survey(cat, data, randoms, offset, (sif_real)threshold);
  PY_SIF_END_ALLOW_THREADS
  if (status != SIF_OK)
    return py_sif_raise(status, "radii_errors_survey");
  Py_RETURN_NONE;
}
