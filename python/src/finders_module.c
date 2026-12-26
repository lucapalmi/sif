/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "finders/py_finders.h"

static PyMethodDef finders_methods[] = {
  {"exodus", (PyCFunction)py_sif_finder_exodus, METH_VARARGS | METH_KEYWORDS,
    "exodus(grid, mesh, radii, threshold, variant='excursion-set', *, "
    "checkpoint=None, prior=None, keep_checkpoint=False, save_memory=False, "
    "radii_errors=True)\n"
    "--\n\n"
    "Exodus void finder on a periodic box.\n\n"
    "Args:\n"
    "    grid: Density contrast Grid; smoothed in place and restored.\n"
    "    mesh: ChainMesh of the tracers, over the same box.\n"
    "    radii: Radius ladder, positive.\n"
    "    threshold: Density contrast threshold, in (-1, 0).\n"
    "    variant: 'excursion-set' (default) or 'lagrangian-excursion-set'.\n"
    "    checkpoint: Checkpoint file, resumed if it exists; None for an\n"
    "        automatic name.\n"
    "    prior: Catalogue of voids to start from, in the caller's frame; "
    "None for\n"
    "        none.\n"
    "    keep_checkpoint: Keep the checkpoint after a successful run.\n"
    "    save_memory: Keep the grid in a scratch file, halving the memory.\n"
    "    radii_errors: Measure the errors of the radii.\n\n"
    "Returns:\n"
    "    Catalogue: The voids, prior voids first."},

  {"exodus_raw", (PyCFunction)py_sif_finder_exodus_raw,
    METH_VARARGS | METH_KEYWORDS,
    "exodus_raw(grid, mesh, radii, threshold, overlap_fraction=0.0, *, "
    "overlap_radius='eulerian', ordering='legacy', seeds='cells', "
    "refine_centres='none', overlap_rule='refuse', "
    "deconvolution='full', consume_grid=False, checkpoint=None, prior=None, "
    "keep_checkpoint=False, save_memory=False, "
    "radii_errors=True)\n"
    "--\n\n"
    "Exodus void finder on a periodic box, with every setting explicit.\n\n"
    "Args:\n"
    "    grid: Density contrast Grid; smoothed in place and restored.\n"
    "    mesh: ChainMesh of the tracers, over the same box.\n"
    "    radii: Radius ladder, positive.\n"
    "    threshold: Density contrast threshold, in (-1, 0).\n"
    "    overlap_fraction: Allowed overlap, as a fraction of the smaller "
    "radius,\n"
    "        in [0, 1].\n"
    "    overlap_radius: Radii the overlap is tested on: 'eulerian' "
    "(default) or\n"
    "        'lagrangian'.\n"
    "    ordering: Acceptance order: 'legacy' (default) or 'fast' by depth,\n"
    "        or 'radius'.\n"
    "    seeds: Candidates: 'cells' (default) or 'minima'.\n"
    "    refine_centres: Centre placement: 'none' (default),\n"
    "        'newton' or 'hill'.\n"
    "    overlap_rule: Collision rule: 'refuse' (default), 'displace' or\n"
    "        'max-volume'.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default),\n"
    "        'aliasing' or 'none'.\n"
    "    consume_grid: Do not restore the grid.\n"
    "    checkpoint: Checkpoint file, resumed if it exists; None for an\n"
    "        automatic name; False for no checkpoint.\n"
    "    prior: Catalogue of voids to start from, in the caller's frame; "
    "None for\n"
    "        none.\n"
    "    keep_checkpoint: Keep the checkpoint after a successful run.\n"
    "    save_memory: Keep the grid in a scratch file, halving the memory.\n"
    "    radii_errors: Measure the errors of the radii.\n\n"
    "Returns:\n"
    "    Catalogue: The voids, prior voids first."},

  {"exodus_survey", (PyCFunction)py_sif_finder_exodus_survey,
    METH_VARARGS | METH_KEYWORDS,
    "exodus_survey(data_grid, random_grid, data_mesh, random_mesh, offset, "
    "radii, threshold, variant='excursion-set', *, checkpoint=None, "
    "prior=None, keep_checkpoint=False, save_memory=False, "
    "radii_errors=True)\n"
    "--\n\n"
    "Exodus void finder on a survey.\n\n"
    "Args:\n"
    "    data_grid: Density Grid of the data (not a contrast); smoothed in "
    "place\n"
    "        and restored.\n"
    "    random_grid: Density Grid of the randoms, on the same cells.\n"
    "    data_mesh: ChainMesh of the data, over the same box.\n"
    "    random_mesh: ChainMesh of the randoms, over the same box.\n"
    "    offset: Offset from survey_box(), 3 values; None for none.\n"
    "    radii: Radius ladder, positive.\n"
    "    threshold: Density contrast threshold, in (-1, 0).\n"
    "    variant: 'excursion-set' (default) or 'lagrangian-excursion-set'.\n"
    "    checkpoint: Checkpoint file, resumed if it exists; None for an\n"
    "        automatic name.\n"
    "    prior: Catalogue of voids to start from, in the caller's frame; "
    "None for\n"
    "        none.\n"
    "    keep_checkpoint: Keep the checkpoint after a successful run.\n"
    "    save_memory: Keep the grid in a scratch file, halving the memory.\n"
    "    radii_errors: Measure the errors of the radii.\n\n"
    "Returns:\n"
    "    Catalogue: The voids, with footprint columns, in the caller's frame,\n"
    "    prior voids first."},

  {"exodus_survey_raw", (PyCFunction)py_sif_finder_exodus_survey_raw,
    METH_VARARGS | METH_KEYWORDS,
    "exodus_survey_raw(data_grid, random_grid, data_mesh, random_mesh, "
    "offset, radii, threshold, overlap_fraction=0.0, *, "
    "overlap_radius='eulerian', ordering='legacy', seeds='cells', "
    "refine_centres='none', overlap_rule='refuse', deconvolution='full', "
    "consume_grid=False, checkpoint=None, prior=None, keep_checkpoint=False, "
    "save_memory=False, radii_errors=True)\n"
    "--\n\n"
    "Exodus void finder on a survey, with every setting explicit.\n\n"
    "Args:\n"
    "    data_grid: Density Grid of the data (not a contrast); smoothed in "
    "place\n"
    "        and restored.\n"
    "    random_grid: Density Grid of the randoms, on the same cells.\n"
    "    data_mesh: ChainMesh of the data, over the same box.\n"
    "    random_mesh: ChainMesh of the randoms, over the same box.\n"
    "    offset: Offset from survey_box(), 3 values; None for none.\n"
    "    radii: Radius ladder, positive.\n"
    "    threshold: Density contrast threshold, in (-1, 0).\n"
    "    overlap_fraction: Allowed overlap, as a fraction of the smaller "
    "radius,\n"
    "        in [0, 1].\n"
    "    overlap_radius: Radii the overlap is tested on: 'eulerian' "
    "(default) or\n"
    "        'lagrangian'.\n"
    "    ordering: Acceptance order: 'legacy' (default) or 'fast' by depth,\n"
    "        or 'radius'.\n"
    "    seeds: Candidates: 'cells' (default) or 'minima'.\n"
    "    refine_centres: Centre placement: 'none' (default),\n"
    "        'newton' or 'hill'.\n"
    "    overlap_rule: Collision rule: 'refuse' (default), 'displace' or\n"
    "        'max-volume'.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default),\n"
    "        'aliasing' or 'none'.\n"
    "    consume_grid: Do not restore the grids.\n"
    "    checkpoint: Checkpoint file, resumed if it exists; None for an\n"
    "        automatic name; False for no checkpoint.\n"
    "    prior: Catalogue of voids to start from, in the caller's frame; "
    "None for\n"
    "        none.\n"
    "    keep_checkpoint: Keep the checkpoint after a successful run.\n"
    "    save_memory: Keep the grid in a scratch file, halving the memory.\n"
    "    radii_errors: Measure the errors of the radii.\n\n"
    "Returns:\n"
    "    Catalogue: The voids, with footprint columns, in the caller's frame,\n"
    "    prior voids first."},

  {"read_checkpoint", (PyCFunction)py_sif_finder_read_checkpoint,
    METH_VARARGS | METH_KEYWORDS,
    "read_checkpoint(path)\n"
    "--\n\n"
    "Reads an exodus checkpoint.\n\n"
    "Args:\n"
    "    path: Checkpoint file, str or os.PathLike.\n\n"
    "Returns:\n"
    "    tuple: (Catalogue, dict). The voids found so far, in the caller's "
    "frame,\n"
    "    and the run's settings and progress."},

  {"survey_box", (PyCFunction)py_sif_finder_survey_box,
    METH_VARARGS | METH_KEYWORDS,
    "survey_box(data, randoms, radii)\n"
    "--\n\n"
    "Box and offset for exodus_survey().\n\n"
    "Args:\n"
    "    data: Field of the data, in Cartesian coordinates.\n"
    "    randoms: Field of the randoms, in the same frame.\n"
    "    radii: Radius ladder of the run, positive.\n\n"
    "Returns:\n"
    "    tuple: (offset, box_length). offset, 3 values, is to be added to "
    "every\n"
    "    position."},

  {"spherical", (PyCFunction)py_sif_finder_spherical,
    METH_VARARGS | METH_KEYWORDS,
    "spherical(grid, radii, threshold, overlap_fraction=0.0, "
    "consume_grid=False, *, deconvolution='full')\n"
    "--\n\n"
    "Spherical void finder on a periodic box.\n\n"
    "Args:\n"
    "    grid: Density contrast Grid; smoothed in place and restored.\n"
    "    radii: Radius ladder, positive.\n"
    "    threshold: Density contrast threshold, in (-1, 0).\n"
    "    overlap_fraction: Allowed overlap, as a fraction of the smaller "
    "radius,\n"
    "        in [0, 1].\n"
    "    consume_grid: Do not restore the grid.\n"
    "    deconvolution: Assignment-window deconvolution: 'full' (default),\n"
    "        'aliasing' or 'none'.\n\n"
    "Returns:\n"
    "    Catalogue: The voids."},

  {"fft_cells", (PyCFunction)py_sif_finder_fft_cells,
    METH_VARARGS | METH_KEYWORDS,
    "fft_cells(n)\n"
    "--\n\n"
    "Smallest grid size at least n that FFTW transforms fast: even, with no\n"
    "prime factor above 7 but for at most one 11 or 13.\n\n"
    "Args:\n"
    "    n: Cells per side wanted, positive.\n\n"
    "Returns:\n"
    "    int: Cells per side."},

  {"grid_cells_from_size", (PyCFunction)py_sif_finder_grid_cells_from_size,
    METH_VARARGS | METH_KEYWORDS,
    "grid_cells_from_size(n_particles, box_length, cell_size, units=\"mps\", "
    "volume=None)\n"
    "--\n\n"
    "Grid resolution for a given cell size: the smallest fft_cells() size\n"
    "whose cells are no larger than cell_size.\n\n"
    "Args:\n"
    "    n_particles: Number of tracers; read only for units=\"mps\".\n"
    "    box_length: Side length of the box.\n"
    "    cell_size: Cell size, in units, positive.\n"
    "    units: \"mps\" (default) for mean tracer separations, \"physical\" "
    "for box\n"
    "        units.\n"
    "    volume: Volume the tracers occupy; None for the whole box. Read "
    "only for\n"
    "        units=\"mps\".\n\n"
    "Returns:\n"
    "    int: Cells per side."},

  {"suggest_mesh_cells", (PyCFunction)py_sif_finder_suggest_mesh_cells,
    METH_VARARGS | METH_KEYWORDS,
    "suggest_mesh_cells(n_particles, box_length, max_radius=0.0, "
    "volume=None)\n"
    "--\n\n"
    "ChainMesh resolution for the exodus finder.\n\n"
    "Args:\n"
    "    n_particles: Number of tracers.\n"
    "    box_length: Side length of the box.\n"
    "    max_radius: Largest radius of the ladder; 0 to ignore.\n"
    "    volume: Volume the tracers occupy; None for the whole box.\n\n"
    "Returns:\n"
    "    int: Cells per side."},

  {NULL, NULL, 0, NULL}};

static struct PyModuleDef finders_module = {PyModuleDef_HEAD_INIT,
  .m_name = "pysif.finders",
  .m_doc =
    "Void finders.",
  .m_size = -1, .m_methods = finders_methods};

PyObject* py_sif_init_finders(void) { return PyModule_Create(&finders_module); }