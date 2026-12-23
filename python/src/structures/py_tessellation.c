/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "py_tessellation.h"
#include "py_chain_mesh.h"
#include "py_convert.h"
#include <numpy/arrayobject.h>

/* --- Lifecycle Methods --- */

static void sifTessellation_dealloc(PyObject* self_obj) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  if (self->tess != NULL) {
    sif_tessellation_free(self->tess);
    self->tess = NULL;
  }
  Py_TYPE(self)->tp_free(self_obj);
}

static int sifTessellation_init(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  PyObject* mesh_obj = NULL;
  uint32_t samples_per_tracer = SIF_TESSELLATION_DEFAULT_SAMPLES;
  unsigned long long seed = 0;
  int use_pbc = 1;

  static char* kwlist[] = {
    "mesh", "samples_per_tracer", "seed", "use_pbc", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|O&O&p", kwlist,
        &sifChainMeshType, &mesh_obj, py_sif_u32_arg, &samples_per_tracer,
        py_sif_u64_arg, &seed, &use_pbc)) {
    return -1;
  }

  sifChainMeshObject* mesh = (sifChainMeshObject*)mesh_obj;

  const sif_option opt = use_pbc ? SIF_PBC_PERIODIC : SIF_PBC_OPEN;

  sif_tessellation_t* tmp = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS tmp =
    sif_tessellation_alloc(mesh->mesh, samples_per_tracer, (uint64_t)seed, opt);
  PY_SIF_END_ALLOW_THREADS

    if (!tmp) {
    py_sif_raise_failed(PyExc_ValueError, "Tessellation");
    return -1;
  }

  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  sif_tessellation_free(self->tess);
  self->tess = tmp;
  return 0;
}

/* --- Properties (Getters) --- */

static PyObject* sifTessellation_get_n_tracers(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->tess->n_tracers);
}

static PyObject* sifTessellation_get_n_samples(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->tess->n_samples);
}

static PyObject* sifTessellation_get_n_empty(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  return PyLong_FromUnsignedLongLong(self->tess->n_empty);
}

static PyObject* sifTessellation_get_box_length(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  return PyFloat_FromDouble((double)self->tess->box_length);
}

static PyObject* sifTessellation_get_sample_volume(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  return PyFloat_FromDouble((double)self->tess->sample_volume);
}

static PyObject* sifTessellation_get_volumes(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  if (!self->tess->volumes)
    Py_RETURN_NONE;

  npy_intp dims[1] = {self->tess->n_tracers};
  PyObject* array =
    PyArray_SimpleNewFromData(1, dims, NPY_REAL_T, self->tess->volumes);
  if (!array)
    return NULL;

  Py_INCREF(self_obj);
  PyArray_SetBaseObject((PyArrayObject*)array, self_obj);
  return array;
}

static PyObject* sifTessellation_get_consumed(
  PyObject* self_obj, void* closure) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;
  const int gone =
    (!self->tess->samples || self->tess->samples->n_particles == 0);
  return PyBool_FromLong(gone);
}

static PyGetSetDef sifTessellation_getset[] = {
  {"n_tracers", sifTessellation_get_n_tracers, NULL,
    "Number of tracers.", NULL},
  {"n_samples", sifTessellation_get_n_samples, NULL,
    "Number of samples.", NULL},
  {"n_empty", sifTessellation_get_n_empty, NULL,
    "Number of tracers that received no sample.",
    NULL},
  {"box_length", sifTessellation_get_box_length, NULL,
    "Box length.", NULL},
  {"sample_volume", sifTessellation_get_sample_volume, NULL,
    "Volume of one sample.", NULL},
  {"volumes", sifTessellation_get_volumes, NULL,
    "Cell volume per tracer, in mesh order.",
    NULL},
  {"consumed", sifTessellation_get_consumed, NULL,
    "True once mesh(consume=True) has taken the samples.", NULL},
  {NULL}};

/* --- Methods --- */

static PyObject* sifTessellation_mesh(
  PyObject* self_obj, PyObject* args, PyObject* kwds) {
  sifTessellationObject* self = (sifTessellationObject*)self_obj;

  uint32_t n_cells;
  int drop_indices = 1;
  int consume = 0;

  static char* kwlist[] = {"n_cells", "drop_indices", "consume", NULL};

  if (!PyArg_ParseTupleAndKeywords(args, kwds, "O&|pp", kwlist, py_sif_u32_arg,
        &n_cells, &drop_indices, &consume)) {
    return NULL;
  }

  const sif_option opt = drop_indices ? SIF_MESH_DROP_INDICES : SIF_DEFAULT;

  sif_chain_mesh_t* tmp = NULL;
  sif_error_clear();
  PY_SIF_BEGIN_ALLOW_THREADS tmp =
    consume
      ? sif_chain_mesh_alloc_tessellation_consume(self->tess, n_cells, opt)
      : sif_chain_mesh_alloc_tessellation(self->tess, n_cells, opt);
  PY_SIF_END_ALLOW_THREADS

    if (!tmp) {
    py_sif_raise_failed(PyExc_ValueError, "Tessellation.to_chain_mesh");
    return NULL;
  }

  sifChainMeshObject* obj =
    (sifChainMeshObject*)sifChainMeshType.tp_alloc(&sifChainMeshType, 0);
  if (!obj) {
    sif_chain_mesh_free(tmp);
    return PyErr_NoMemory();
  }

  obj->mesh = tmp;
  return (PyObject*)obj;
}

static PyMethodDef sifTessellation_methods[] = {
  {"mesh", (PyCFunction)sifTessellation_mesh, METH_VARARGS | METH_KEYWORDS,
    "mesh($self, n_cells, drop_indices=True, consume=False)\n"
    "--\n\n"
    "Bin the samples into a ChainMesh.\n\n"
    "Args:\n"
    "    n_cells: Cells per side.\n"
    "    drop_indices: Release the index map.\n"
    "    consume: Move the samples into the mesh instead of copying them.\n\n"
    "Returns:\n"
    "    ChainMesh: The binned samples."},
  {NULL, NULL, 0, NULL}};

/* --- Type Object --- */

PyTypeObject sifTessellationType = {
  PyVarObject_HEAD_INIT(NULL, 0).tp_name = "pysif.Tessellation",
  .tp_basicsize = sizeof(sifTessellationObject),
  .tp_itemsize = 0,
  .tp_dealloc = sifTessellation_dealloc,
  .tp_flags = Py_TPFLAGS_DEFAULT,
  .tp_doc =
    "Tessellation(mesh, samples_per_tracer=32, seed=0, use_pbc=True)\n"
    "--\n\n"
    "Voronoi cell volumes of a tracer set, estimated by random sampling.\n\n"
    "Args:\n"
    "    mesh: ChainMesh of the tracers.\n"
    "    samples_per_tracer: Random samples per tracer.\n"
    "    seed: Random seed.\n"
    "    use_pbc: Whether the box is periodic.",
  .tp_new = PyType_GenericNew,
  .tp_init = sifTessellation_init,
  .tp_getset = sifTessellation_getset,
  .tp_methods = sifTessellation_methods,
};
