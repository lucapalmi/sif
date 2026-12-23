/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_chain_mesh.h"
#include "py_convert.h"
#include "py_field.h"
#include <numpy/arrayobject.h>

/* --- Lifecycle Methods --- */

static void sifChainMesh_dealloc(PyObject* self_obj) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  if (self->mesh != NULL) {
    sif_chain_mesh_free(self->mesh);
    self->mesh = NULL;
  }
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifChainMesh_init(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  uint32_t n_cells;
  /* "d" writes a full double, so this must not be a sif_real. */
  double box_length_in;
  PyObject* field_obj = NULL;
  int drop_indices = 0;
  int consume_field = 0;
  int canonical = 1;

  static char* kwlist[] = {"n_cells", "box_length", "field", "drop_indices",
    "consume_field", "canonical", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&dO!|ppp", kwlist,
        py_sif_u32_arg, &n_cells, &box_length_in, &sifFieldType, &field_obj,
        &drop_indices, &consume_field, &canonical)) {
    return -1;
  }

  sifFieldObject* field = (sifFieldObject*)field_obj;
  if (py_sif_field_check_cartesian(field, "build a mesh from it") < 0)
    return -1;

  const sif_option opt = (drop_indices ? SIF_MESH_DROP_INDICES : SIF_DEFAULT) |
                         (canonical ? SIF_DEFAULT : SIF_MESH_NO_CANONICAL);

  /* The consuming form empties the field rather than copying it: it degrades
   * to an empty field, and every method still works on it. What must not
   * survive it is a NumPy view into the arrays it takes. */
  if (consume_field && py_sif_field_check_exports(
                         field, "consume the field into a ChainMesh") < 0)
    return -1;

  sif_error_clear();
  sif_chain_mesh_t* tmp = consume_field
                            ? sif_chain_mesh_alloc_consume(n_cells,
                                (sif_real)box_length_in, field->field, opt)
                            : sif_chain_mesh_alloc(n_cells,
                                (sif_real)box_length_in, field->field, opt);

  if (!tmp) {
    py_sif_field_raise_binning(sif_error_status(), "ChainMesh");
    return -1;
  }

  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  self->mesh = tmp;
  return 0;
}
/* --- Properties (Getters) --- */

static PyObject* sifChainMesh_get_n_cells(PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  return PyLong_FromUnsignedLong(self->mesh->n_cells);
}

static PyObject* sifChainMesh_get_total_cells(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->mesh->total_cells);
}

static PyObject* sifChainMesh_get_box_length(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  return PyFloat_FromDouble((double)self->mesh->box_length);
}

static PyObject* sifChainMesh_get_cell_length(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  return PyFloat_FromDouble((double)self->mesh->cell_length);
}

static PyObject* sifChainMesh_get_n_particles(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->mesh->n_particles);
}

/* Helper macro for extracting 1D float arrays */
#define GET_1D_REAL_ARRAY(member_name)                                         \
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;                    \
  if (!self->mesh->member_name)                                                \
    Py_RETURN_NONE;                                                            \
  npy_intp dims[1] = {self->mesh->n_particles};                                \
  PyObject* array =                                                            \
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->mesh->member_name);   \
  if (!array)                                                                  \
    return NULL;                                                               \
  Py_INCREF(self_obj);                                                         \
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);                      \
  return array;

static PyObject* sifChainMesh_get_x(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(x)
}
static PyObject* sifChainMesh_get_y(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(y)
}
static PyObject* sifChainMesh_get_z(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(z)
}
static PyObject* sifChainMesh_get_vx(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(vx)
}
static PyObject* sifChainMesh_get_vy(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(vy)
}
static PyObject* sifChainMesh_get_vz(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(vz)
}
static PyObject* sifChainMesh_get_weights(PyObject* self_obj, void* closure) {
  GET_1D_REAL_ARRAY(weights)
}

static PyObject* sifChainMesh_get_original_idx(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  if (!self->mesh->original_indices)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->mesh->n_particles};
  PyObject* array = PyArray_SimpleNewFromData(
    1, dims, NPY_UINT64, self->mesh->original_indices);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifChainMesh_get_cell_offsets(
  PyObject* self_obj, void* closure) {
  sifChainMeshObject* self = (sifChainMeshObject*)self_obj;
  if (!self->mesh->cell_offsets)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->mesh->total_cells + 1};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_UINT64, self->mesh->cell_offsets);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyGetSetDef sifChainMesh_getset[] = {
  {"n_cells", sifChainMesh_get_n_cells, NULL, "Number of cells", NULL},
  {"total_cells", sifChainMesh_get_total_cells, NULL, "Total cells", NULL},
  {"box_length", sifChainMesh_get_box_length, NULL, "Box length", NULL},
  {"cell_length", sifChainMesh_get_cell_length, NULL, "Cell length", NULL},
  {"n_particles", sifChainMesh_get_n_particles, NULL, "Number of particles",
    NULL},
  {"x", sifChainMesh_get_x, NULL, "X coordinates", NULL},
  {"y", sifChainMesh_get_y, NULL, "Y coordinates", NULL},
  {"z", sifChainMesh_get_z, NULL, "Z coordinates", NULL},
  {"vx", sifChainMesh_get_vx, NULL, "X velocities", NULL},
  {"vy", sifChainMesh_get_vy, NULL, "Y velocities", NULL},
  {"vz", sifChainMesh_get_vz, NULL, "Z velocities", NULL},
  {"weights", sifChainMesh_get_weights, NULL, "Per-particle weights", NULL},
  {"original_indices", sifChainMesh_get_original_idx, NULL,
    "Map from mesh order to field order, or None if dropped.",
    NULL},
  {"cell_offsets", sifChainMesh_get_cell_offsets, NULL, "Cell offsets", NULL},
  {NULL}};

/* --- Methods --- */

static PyMethodDef sifChainMesh_methods[] = {{NULL, NULL, 0, NULL}};

/* --- Type Object --- */

PyTypeObject sifChainMeshType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name =
    "pysif.ChainMesh", /* Updated Namespace and Capitalised */
  .tp_basicsize = sizeof(sifChainMeshObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifChainMesh_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc =
    "ChainMesh(n_cells, box_length, field, drop_indices=False,\n"
    "          consume_field=False, canonical=True)\n"
    "--\n\n"
    "A particle field binned into cells of a periodic box.\n\n"
    "Args:\n"
    "    n_cells: Cells per side.\n"
    "    box_length: Side length of the box.\n"
    "    field: Particle field; coordinates in [0, box_length).\n"
    "    drop_indices: Release the index map after construction.\n"
    "    consume_field: Build the mesh from the field's storage, leaving the\n"
    "        field empty.\n"
    "    canonical: Sort each cell by source index (deterministic order).",
  .tp_methods = sifChainMesh_methods,
  .tp_getset = sifChainMesh_getset,
  .tp_init = sifChainMesh_init,
  .tp_new = PyType_GenericNew,
};