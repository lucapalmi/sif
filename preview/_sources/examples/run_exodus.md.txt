# Running exodus

Example scripts for exodus

This page contains complete scripts to run exodus on both boxes and surveys, in
Python, C and a sif-exodus configuration. 

Every setting is written out at its default value; see [Variants and settings](../guide/exodus.md#variants-and-settings)
for a more detailed description.

## exodus for N-body simulations

:::::{tab-set}

::::{tab-item} Python
```python
import logging

import numpy as np
import pysif

# what sif logs goes to the logging module, under "pysif"
# level: logging.WARNING (default) | logging.INFO (a line per rung)
#        | logging.DEBUG | 5 (trace)
logging.basicConfig()
logging.getLogger("pysif").setLevel(logging.INFO)

# threads: unset (default) is OpenMP's own choice, OMP_NUM_THREADS included
# fft_tuning_max_gib: 16 (default) | 0: never tune FFTs, starts faster
pysif.set_setting("threads", 16)
pysif.set_setting("fft_tuning_max_gib", 0)


# ---- particles ----

# ptype: 0 to 5; 1 (default) is dark matter
# velocities: None (default) | "raw" | "peculiar". not used by exodus
# masses: False (default) | True: read them as weights
# length: the file's unit: "auto" (default, HDF5 only) | "kpc" | "mpc", per h
# fraction: share of the particles to keep, in (0, 1]
# seed: of that subsample
# format: "auto" (default) | 1 | 2 | "hdf5"
field, box_length = pysif.io.read_gadget(
    "path/to/snapshot",
    ptype=1,
    velocities=None,
    masses=False,
    length="mpc",
    fraction=1.0,
    seed=0,
    format="auto",
)


# ---- grid ----

# cells per side: a number, or from the size of a cell, rounded up to a size
# the FFT is fast on (a number of your own: pysif.finders.fft_cells(n)):
#   units: "mps" (default, mean particle separations) | "physical" (Mpc/h)
#   volume: the volume the particles fill; None (default) is the whole box
# n_cells = pysif.finders.grid_cells_from_size(
#     n_particles=field.n_particles, box_length=box_length,
#     cell_size=1.0, units="mps", volume=None,
# )
n_cells = 512

grid = pysif.Grid(n_cells=n_cells, box_length=box_length)

# scheme: "ngp" | "cic" (default) | "tsc" | "pcs"
# interlace: False (default) | True: less aliasing, a second deposit
grid.assign(field, scheme="cic", interlace=False)

# on a box, exodus takes a density contrast
grid.to_density_contrast()


# ---- radii and chain mesh ----

# any array of radii, in Mpc/h. the smallest should span two grid cells
radii = np.geomspace(2 * box_length / n_cells, 50, 100, dtype=pysif.real)

# cells of the chain mesh: only speed and memory depend on it
# max_radius: largest radius of the run; 0 (default) for no constraint
# volume: as above
n_cells_mesh = pysif.finders.suggest_mesh_cells(
    n_particles=field.n_particles,
    box_length=box_length,
    max_radius=float(radii.max()),
    volume=None,
)

# drop_indices: False (default) | True: drop the particle indices to save
#               memory. fine for exodus
# consume_field: False (default) | True: free the field to save memory.
#                it cannot be used afterwards
# canonical: True (default) | False: skip sorting within the cells; weighted
#            runs are then not reproducible to the last bit
mesh = pysif.ChainMesh(
    n_cells=n_cells_mesh,
    box_length=box_length,
    field=field,
    drop_indices=True,
    consume_field=True,
    canonical=True,
)


# ---- exodus ----

# the defaults, i.e. the "excursion-set" variant of pysif.finders.exodus().
# every option and its values: guide/exodus, "Variants and settings"
# threshold: density contrast of a void, in (-1, 0)
# consume_grid: True leaves the grid smoothed and saves an FFT
# save_memory: True keeps the grid on disk (directory: the
#   "scratch_directory" setting)
# radii_errors: False leaves out catalogue.radii_errors
# checkpoint: path, resumed if it exists | None: a new name | False: none
# prior: None | a Catalogue to add to
threshold = -0.7
catalogue = pysif.finders.exodus_raw(
    grid=grid,
    mesh=mesh,
    radii=radii,
    threshold=threshold,
    seeds="cells",
    refine_centres="none",
    overlap_fraction=0.0,
    overlap_radius="eulerian",
    overlap_rule="refuse",
    ordering="legacy",
    deconvolution="full",
    consume_grid=True,
    save_memory=False,
    radii_errors=True,
    checkpoint="path/to/voids.ckpt",
    keep_checkpoint=False,
    prior=None,
)


# ---- output ----

# named values (int, float or str) that every format keeps
catalogue.set_metadata("threshold", threshold)

# writers: write_catalogue_ascii | write_catalogue_hdf5 | write_catalogue_fits
pysif.io.write_catalogue_ascii("path/to/voids.txt", catalogue)

pysif.system_finalise()
```
::::

::::{tab-item} C
```c
#include "sif/core/settings.h"
#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/io/catalogue_io.h"
#include "sif/io/gadget_io.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"
#include "sif/utils/align.h"
#include "sif/utils/array.h"

#include <math.h>

int main(void) {
  sif_field_t* field = NULL;
  sif_grid_t* grid = NULL;
  sif_real* radii = NULL;
  sif_chain_mesh_t* mesh = NULL;
  sif_catalogue_t* catalogue = NULL;
  int status = -1;

  // log_level: "info" (default, a line per rung) | "trace" (everything)
  //   | "warning" | "error" | "none"
  // threads: unset (default) is OpenMP's own choice
  // fft_tuning_max_gib: "16" (default) | "0": never tune FFTs, quicker start
  // (sif/core/settings.h)
  if (sif_setting_set("log_level", "info") != SIF_OK ||
      sif_setting_set("threads", "16") != SIF_OK ||
      sif_setting_set("fft_tuning_max_gib", "0") != SIF_OK)
    return 1;

  // ---- particles ----

  // format:   SIF_GADGET_FORMAT_AUTO | _1 | _2 | _HDF5
  // ptype:    SIF_GADGET_PTYPE_0 ... _5   (1 is dark matter)
  // velocity: SIF_GADGET_VELOCITY_SKIP | _RAW | _PECULIAR (not used here)
  // mass:     SIF_GADGET_MASS_SKIP | _READ (as weights)
  // length:   SIF_GADGET_LENGTH_KPC | _MPC, per h | _AUTO (HDF5 only)
  // then the share of particles to keep, in (0, 1], and its seed
  double box_length = 0.0;
  field = sif_field_read_gadget("path/to/snapshot", SIF_GADGET_FORMAT_AUTO,
    SIF_GADGET_PTYPE_1, SIF_GADGET_VELOCITY_SKIP, SIF_GADGET_MASS_SKIP,
    SIF_GADGET_LENGTH_MPC, 1.0, 0, &box_length);
  if (!field)
    goto done;

  // ---- grid ----

  // cells per side: a number, or from the size of a cell, rounded up to a
  // size the FFT is fast on (a number of your own: sif_finder_fft_cells(n)):
  //   sif_finder_grid_cells_from_size(field->n_particles, box_length, 1.0f,
  //     SIF_FINDER_UNITS_MPS, 0)
  //   units:  SIF_FINDER_UNITS_MPS (mean separations) | _PHYSICAL (Mpc/h)
  //   volume: the volume the particles fill; 0 is the whole box
  const uint32_t n_cells = 512;
  grid = sif_grid_alloc(n_cells, (sif_real)box_length);

  // scheme: SIF_ASSIGNMENT_NGP | _CIC | _TSC | _PCS
  // options: SIF_DEFAULT | SIF_GRID_INTERLACE (less aliasing, 2nd deposit)
  if (!grid ||
      sif_grid_assign(grid, field, SIF_ASSIGNMENT_CIC, SIF_DEFAULT) != SIF_OK)
    goto done;

  // on a box, exodus takes a density contrast
  if (sif_grid_to_density_contrast(grid) != SIF_OK)
    goto done;

  // ---- radii and chain mesh ----

  // any array of radii, in Mpc/h; here 100, evenly spaced in log. the
  // smallest should span two grid cells
  const uint32_t n_radii = 100;
  const double r_min = 2.0 * box_length / n_cells;
  const double r_max = 50.0;
  radii = sif_array_logspace(
    (sif_real)log10(r_min), (sif_real)log10(r_max), n_radii, 10.0f);
  if (!radii)
    goto done;

  // cells of the chain mesh: only speed and memory depend on it. the last
  // two arguments: the largest radius of the run (0: no constraint) and the
  // volume the particles fill (0: the whole box). returns 0 if the largest
  // radius is too large for the box
  const uint32_t n_cells_mesh = sif_finder_suggest_mesh_cells(
    field->n_particles, (sif_real)box_length, (sif_real)r_max, 0);
  if (n_cells_mesh == 0)
    goto done;

  // sif_chain_mesh_alloc_consume takes over the field's memory, leaving it
  // empty; sif_chain_mesh_alloc keeps the field
  // options: SIF_DEFAULT
  //   | SIF_MESH_DROP_INDICES: save memory, fine for exodus
  //   | SIF_MESH_NO_CANONICAL: skip sorting within the cells; weighted runs
  //     are then not reproducible to the last bit
  mesh = sif_chain_mesh_alloc_consume(
    n_cells_mesh, (sif_real)box_length, field, SIF_MESH_DROP_INDICES);

  // the field is empty now, but it still has to be released
  sif_field_free(field);
  field = NULL;
  if (!mesh)
    goto done;

  // ---- exodus ----

  // the defaults, i.e. SIF_EXODUS_EXCURSION_SET of sif_finder_exodus().
  // options (guide/exodus) are SIF_FINDER_* flags, joined with |:
  //   seeds           SEEDS_CELLS | SEEDS_MINIMA
  //   refine_centres  REFINE_NONE | REFINE_NEWTON | REFINE_HILL
  //   overlap_radius  LAGRANGIAN_OVERLAP for "lagrangian"
  //   overlap_rule    OVERLAP_REFUSE | OVERLAP_DISPLACE | OVERLAP_MAX_VOLUME
  //   ordering        ORDER_LEGACY | ORDER_FAST | ORDER_RADIUS
  //   deconvolution   (full) | ALIASING_WINDOW | KEEP_CIC_WINDOW (none)
  //   CONSUME_GRID leaves the grid smoothed; NO_CHECKPOINT writes none
  const sif_option options = SIF_FINDER_SEEDS_CELLS | SIF_FINDER_REFINE_NONE |
                             SIF_FINDER_OVERLAP_REFUSE |
                             SIF_FINDER_ORDER_LEGACY | SIF_FINDER_CONSUME_GRID;

  // checkpoint: a path, resumed if it exists | NULL: a new name every run
  // prior: NULL | voids to add to, e.g.
  //   sif_catalogue_read_hdf5("path/to/large_voids.h5")  (sif/io/hdf5_io.h)
  // keep_checkpoint: 1 keeps it after the run completes
  // save_memory: 1 keeps the grid on disk: half the memory, slower. the
  //   directory: sif_setting_set("scratch_directory", "path")
  // skip_radii_errors: 1 leaves out catalogue->radii_errors
  const sif_finder_exodus_extras_t extras = {
    .checkpoint = "path/to/voids.ckpt",
    .prior = NULL,
    .keep_checkpoint = 0,
    .save_memory = 0,
    .skip_radii_errors = 0,
  };

  // threshold: density contrast of a void, in (-1, 0)
  // overlap_fraction: 0 (no overlap) to 1, of the smaller radius
  const sif_real threshold = -0.7f;
  const sif_real overlap_fraction = 0.0f;
  catalogue = sif_finder_exodus_raw(grid, mesh, radii, n_radii, threshold,
    overlap_fraction, options, &extras);
  if (!catalogue)
    goto done;

  // ---- output ----

  // named values every format keeps: sif_catalogue_meta_real_set,
  // _int_set and _string_set
  if (sif_catalogue_meta_real_set(catalogue, "threshold", threshold) != SIF_OK)
    goto done;

  // writers: sif_catalogue_write_ascii (sif/io/catalogue_io.h)
  //   | sif_catalogue_write_hdf5 (sif/io/hdf5_io.h)
  //   | sif_catalogue_write_fits (sif/io/fits_io.h)
  status = sif_catalogue_write_ascii("path/to/voids.txt", catalogue);

done:
  sif_catalogue_free(catalogue);
  sif_chain_mesh_free(mesh);
  sif_free_aligned(radii);
  sif_grid_free(grid);
  sif_field_free(field);
  sif_system_finalise();
  return status == SIF_OK ? 0 : 1;
}
```

To build it against an installed **sif**, put this `CMakeLists.txt` next to it:

```cmake
cmake_minimum_required(VERSION 3.15)
project(run_exodus LANGUAGES C)

find_package(sif REQUIRED)

add_executable(run_exodus run_exodus.c)
target_link_libraries(run_exodus PRIVATE sif::sif m)
```
::::

::::{tab-item} sif-exodus
```lua
-- box.lua
-- `sif-exodus --template box` prints the keys of every input format

-- mode: "box" (a simulation) | "survey"
mode = "box"

input = {
  path = "path/to/snapshot",
  -- format: "xfield" | "ascii" | "binary" | "gadget" | "fits" | "hdf5";
  --         may be left out for .xfield and FITS files. the keys below are
  --         those of "gadget"
  format = "gadget",
  -- snapformat: "auto" (default) | 1 | 2 | 3 (HDF5)
  snapformat = "auto",
  -- ptype: 0 to 5; 1 (default) is dark matter
  ptype = 1,
  -- length: the file's unit: "auto" (default, HDF5 only) | "kpc" | "mpc"
  length = "mpc",
  -- masses: false (default) | true: particle masses as weights
  masses = false,
  -- fraction: share of the particles to keep, in (0, 1], and its seed
  fraction = 1,
  seed = 0,
  -- box_length: overrides the file's; needed by ascii, binary, fits, hdf5
  -- box_length = 1000,
}

grid = {
  -- n_cells: per side; "auto" (default): one cell per mean separation
  n_cells = "auto",
  -- assignment: "ngp" | "cic" (default) | "tsc" | "pcs"
  assignment = "cic",
  -- interlace: false (default) | true: less aliasing, a second deposit
  interlace = false,
}

mesh = {
  -- n_cells: "auto" (default) | a number; only speed and memory depend on it
  n_cells = "auto",
}

finder = {
  -- radii, in Mpc/h: ladder(r_min, r_max, step), log-spaced by `step` |
  -- geomspace(a, b, n) | linspace(a, b, n) | a list of numbers.
  -- the smallest should span two grid cells (--check reports the grid)
  radii = ladder(10, 60, 0.03),
  -- threshold: density contrast of a void, in (-1, 0)
  threshold = -0.7,

  -- variant = "excursion-set" | "lagrangian-excursion-set", and/or
  -- exodus_params, which overrides it. below: the defaults, which are
  -- "excursion-set"; every option and its values: guide/exodus
  exodus_params = {
    seeds = "cells",
    refine_centres = "none",
    overlap_fraction = 0,
    overlap_radius = "eulerian",
    overlap_rule = "refuse",
    ordering = "legacy",
    deconvolution = "full",
  },

  -- checkpoint: default the output's path + ".ckpt", resumed if it exists |
  --        another path | false: none
  -- checkpoint = "path/to/voids.ckpt",
  -- save_memory: false (default) | true: grid on disk, half the memory,
  --        slower
  save_memory = false,
  -- radii_errors: true (default) | false: no r_error column
  radii_errors = true,
}

-- voids to add to. format: "hdf5" | "ascii" | "fits"; an ASCII catalogue
-- from elsewhere also takes columns, e.g. "* x y z * r"
-- prior = { path = "path/to/large_voids.h5", format = "hdf5" }

-- .h5 or .hdf5: HDF5; .fits: FITS; anything else: ASCII. or
-- { path = ..., format = "hdf5" | "ascii" | "fits" }
output = "path/to/voids.txt"

-- log_file: log to a file instead of the terminal, appending
-- log_file = "exodus.log"

-- the library's settings, for this run only (guide/settings)
settings = {
  -- threads: OpenMP's own (default) | a number
  -- threads = 16,
  -- log_level: "trace" | "debug" | "info" (default) | "warning" | "error"
  --        | "none"
  -- log_level = "info",
  -- fft_tuning_max_gib: 0 is quicker to start, with slower FFTs
  -- fft_tuning_max_gib = 0,
  -- scratch_directory = "path/to/scratch",  -- where save_memory writes
}
```

Check it, then run it. `--check --deep` also reads the input:

```bash
sif-exodus --check box.lua
```

```bash
sif-exodus box.lua
```
::::

:::::

## exodus for surveys

:::::{tab-set}

::::{tab-item} Python
```python
import logging

import numpy as np
import pysif

# level: logging.WARNING (default) | logging.INFO (a line per rung)
#        | logging.DEBUG | 5 (trace)
logging.basicConfig()
logging.getLogger("pysif").setLevel(logging.INFO)

# threads: unset (default) is OpenMP's own choice
# fft_tuning_max_gib: 16 (default) | 0: never tune FFTs, starts faster
pysif.set_setting("threads", 16)
pysif.set_setting("fft_tuning_max_gib", 0)


# ---- galaxies and randoms ----

# paths: one file, or a list read as one table
# positions: x, y, z (comoving), or ra, dec, z (degrees and redshift)
# vx, vy, vz: velocities. not used by exodus
# w: weight, a column or an expression over columns; None (default): none
# where: row filter; None (default): every row
# hdu: the table, by name or number; None (default): the first
# fraction: share of the rows to keep, in (0, 1]; seed: of that subsample
cut = "Z > 0.43 && Z < 0.7"
data = pysif.io.read_fits(
    ["path/to/galaxies_NGC.fits", "path/to/galaxies_SGC.fits"],
    ra="RA", dec="DEC", z="Z",
    w="WEIGHT_SYSTOT * WEIGHT_CP",
    where=cut, hdu=None, fraction=1.0, seed=0,
)
randoms = pysif.io.read_fits(
    ["path/to/randoms_NGC.fits", "path/to/randoms_SGC.fits"],
    ra="RA", dec="DEC", z="Z",
    w=None,
    where=cut, hdu=None, fraction=0.5, seed=1,
)

# to comoving Mpc/h, with the observer at the origin
# Omega_k: curvature (default 0)
# Omega_r: radiation (default 0)
# w0, wa: dark energy equation of state (default -1, 0)
cosmology = dict(Omega_m=0.31, Omega_k=0.0, Omega_r=0.0, w0=-1.0, wa=0.0)
data.convert_sky_coordinates(cosmology)
randoms.convert_sky_coordinates(cosmology)

# the footprint's volume, measured from the randoms
# observer: None (default) is the origin. after the translation below,
#           pass observer=offset
footprint_volume = pysif.measure.survey_volume(randoms, observer=None)


# ---- radii and box ----

# in a survey the radii also set how much empty space the box needs
radii = np.geomspace(10, 60, 60, dtype=pysif.real)

# the box around the survey, and the offset that moves the survey into it
offset, box_length = pysif.finders.survey_box(
    data=data, randoms=randoms, radii=radii
)
data.translate(offset)
randoms.translate(offset)


# ---- grids ----

# cells per side: a number, or from the size of a cell, rounded up to a size
# the FFT is fast on (a number of your own: pysif.finders.fft_cells(n)). the
# smallest radius should span two cells, and must span one:
#   units: "mps" (default, mean separations) | "physical" (Mpc/h)
# n_cells = pysif.finders.grid_cells_from_size(
#     n_particles=data.n_particles, box_length=box_length,
#     cell_size=1.0, units="mps", volume=footprint_volume,
# )
n_cells = 512

# scheme: "ngp" | "cic" (default) | "tsc" | "pcs"
# interlace: False (default) | True: less aliasing, a second deposit
data_grid = pysif.Grid(n_cells=n_cells, box_length=box_length)
data_grid.assign(data, scheme="cic", interlace=False)

random_grid = pysif.Grid(n_cells=n_cells, box_length=box_length)
random_grid.assign(randoms, scheme="cic", interlace=False)

# unlike on a box, the grids are NOT turned into density contrast


# ---- chain meshes ----

# one per catalogue; only speed and memory depend on their cells
max_radius = float(radii.max())
n_cells_data = pysif.finders.suggest_mesh_cells(
    n_particles=data.n_particles, box_length=box_length,
    max_radius=max_radius, volume=footprint_volume,
)
n_cells_randoms = pysif.finders.suggest_mesh_cells(
    n_particles=randoms.n_particles, box_length=box_length,
    max_radius=max_radius, volume=footprint_volume,
)

# drop_indices: False (default) | True: save memory, fine for exodus
# consume_field: False (default) | True: free the field to save memory.
#                it cannot be used afterwards
# canonical: True (default) | False: skip sorting within the cells; weighted
#            runs are then not reproducible to the last bit
data_mesh = pysif.ChainMesh(
    n_cells=n_cells_data, box_length=box_length, field=data,
    drop_indices=True, consume_field=True, canonical=True,
)
random_mesh = pysif.ChainMesh(
    n_cells=n_cells_randoms, box_length=box_length, field=randoms,
    drop_indices=True, consume_field=True, canonical=True,
)


# ---- exodus ----

# the defaults, i.e. the "excursion-set" variant of
# pysif.finders.exodus_survey(); options as in guide/exodus
# offset: from survey_box(); the voids come back in the catalogues' frame
# threshold: density contrast against the randoms, in (-1, 0)
# consume_grid, save_memory, radii_errors, checkpoint: as for a box
# prior: None | a Catalogue to add to, Cartesian (prior.to_cartesian(...))
threshold = -0.7
catalogue = pysif.finders.exodus_survey_raw(
    data_grid=data_grid,
    random_grid=random_grid,
    data_mesh=data_mesh,
    random_mesh=random_mesh,
    offset=offset,
    radii=radii,
    threshold=threshold,
    seeds="cells",
    refine_centres="none",
    overlap_fraction=0.0,
    overlap_radius="eulerian",
    overlap_rule="refuse",
    ordering="legacy",
    deconvolution="full",
    consume_grid=True,
    save_memory=False,
    radii_errors=True,
    checkpoint="path/to/voids.ckpt",
    keep_checkpoint=False,
    prior=None,
)


# ---- size function ----

# voids with at least min_footprint of their sphere observed, each weighted by
# the volume such a void could be centred in, V_eff(R)
# r_edges: from pysif.measure.size_function_bins(), or any array
# grid: one that exodus ran on; only its geometry is read, so a consumed grid
#       works
# units: "ln_r" (dn/dlnR) | "r" (dn/dR)
r_edges = pysif.measure.size_function_bins(15, 60, 12)
vsf = pysif.measure.size_function_survey_poisson(
    catalogue, random_mesh, data_grid, offset, r_edges, min_footprint=0.9,
    units="ln_r",
)
# with the covariance of the bins, from a jackknife over 100 patches of sky; a
# list of catalogues (thresholds) gives the covariance between them too
vsf = pysif.measure.size_function_survey_covariance(
    catalogue, random_mesh, data_grid, offset, r_edges, min_footprint=0.9,
    n_regions=100, units="ln_r",
)
# V_eff itself, at any radii
v_eff = pysif.measure.survey_effective_volume(
    random_mesh, data_grid, radii, min_footprint=0.9, n_centres=100000
)


# ---- output ----

# optionally, the void centres back to ra, dec and redshift
catalogue.to_sky(cosmology)

# named values (int, float or str) that every format keeps
catalogue.set_metadata("threshold", threshold)
catalogue.set_metadata("frac_omega_m", cosmology["Omega_m"])

# writers: write_catalogue_ascii | write_catalogue_hdf5 | write_catalogue_fits
pysif.io.write_catalogue_fits("path/to/voids.fits", catalogue)

pysif.system_finalise()
```
::::

::::{tab-item} C
```c
#include "sif/core/settings.h"
#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/io/fits_io.h"
#include "sif/measure/size_function.h"
#include "sif/measure/survey_volume.h"
#include "sif/model/cosmology.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"
#include "sif/utils/align.h"
#include "sif/utils/array.h"

#include <math.h>

int main(void) {
  sif_field_t* data = NULL;
  sif_field_t* randoms = NULL;
  sif_real* radii = NULL;
  sif_grid_t* data_grid = NULL;
  sif_grid_t* random_grid = NULL;
  sif_chain_mesh_t* data_mesh = NULL;
  sif_chain_mesh_t* random_mesh = NULL;
  sif_catalogue_t* catalogue = NULL;
  sif_size_function_t* vsf = NULL;
  sif_real* r_edges = NULL;
  int status = -1;

  // log_level: "info" (default, a line per rung) | "trace" (everything)
  //   | "warning" | "error" | "none"; threads, fft_tuning_max_gib: as for
  //   a box (sif/core/settings.h)
  if (sif_setting_set("log_level", "info") != SIF_OK)
    return 1;

  // ---- galaxies and randoms ----

  // columns: .x .y .z (comoving) or .ra .dec .z (degrees and redshift);
  //   .vx .vy .vz and .w are optional. each a column or an expression
  // the reader takes: files, their number, the table's name (NULL: the
  //   first), columns, row filter (NULL: every row), the share of rows to
  //   keep in (0, 1] and its seed
  const char* cut = "Z > 0.43 && Z < 0.7";
  const char* data_files[] = {
    "path/to/galaxies_NGC.fits", "path/to/galaxies_SGC.fits"};
  const char* random_files[] = {
    "path/to/randoms_NGC.fits", "path/to/randoms_SGC.fits"};
  const sif_field_columns_t data_columns = {
    .ra = "RA", .dec = "DEC", .z = "Z", .w = "WEIGHT_SYSTOT * WEIGHT_CP"};
  const sif_field_columns_t random_columns = {
    .ra = "RA", .dec = "DEC", .z = "Z"};
  data = sif_field_read_fits(data_files, 2, NULL, &data_columns, cut, 1.0, 0);
  randoms =
    sif_field_read_fits(random_files, 2, NULL, &random_columns, cut, 0.5, 1);
  if (!data || !randoms)
    goto done;

  // to comoving Mpc/h, with the observer at the origin. dark energy
  // is 1 - Omega_m - Omega_k - Omega_r; w0, wa: its equation of state
  const sif_cosmology_t cosmology = {
    .Omega_m = 0.31, .Omega_k = 0.0, .Omega_r = 0.0, .w0 = -1.0, .wa = 0.0};
  if (sif_field_convert_sky_coordinates(data, &cosmology) != SIF_OK ||
      sif_field_convert_sky_coordinates(randoms, &cosmology) != SIF_OK)
    goto done;

  // the footprint's volume, measured from the randoms. the NULL is the
  // observer's position, the origin; after the translation below, pass the
  // offset
  sif_real footprint_volume;
  if (sif_survey_volume(randoms, NULL, &footprint_volume) != SIF_OK)
    goto done;

  // ---- radii and box ----

  // in a survey the radii also set how much empty space the box needs
  const uint32_t n_radii = 60;
  const double r_min = 10.0, r_max = 60.0;
  radii = sif_array_logspace(
    (sif_real)log10(r_min), (sif_real)log10(r_max), n_radii, 10.0f);
  if (!radii)
    goto done;

  // the box around the survey, and the offset that moves the survey into it
  sif_real offset[3], box_length;
  if (sif_finder_exodus_survey_box(
        data, randoms, radii, n_radii, offset, &box_length) != SIF_OK)
    goto done;

  if (sif_field_translate(data, offset) != SIF_OK ||
      sif_field_translate(randoms, offset) != SIF_OK)
    goto done;

  // ---- grids ----

  // cells per side: the smallest radius should span two cells, and must
  // span one. a number (sif_finder_fft_cells(n) rounds it up to a size the
  // FFT is fast on), or, so rounded already,
  //   sif_finder_grid_cells_from_size(data->n_particles, box_length, 1.0f,
  //     SIF_FINDER_UNITS_MPS, footprint_volume)
  const uint32_t n_cells = 512;
  data_grid = sif_grid_alloc(n_cells, box_length);
  random_grid = sif_grid_alloc(n_cells, box_length);

  // scheme: SIF_ASSIGNMENT_NGP | _CIC | _TSC | _PCS
  // options: SIF_DEFAULT | SIF_GRID_INTERLACE (less aliasing, 2nd deposit)
  // unlike on a box, the grids are NOT turned into density contrast
  if (!data_grid || !random_grid ||
      sif_grid_assign(data_grid, data, SIF_ASSIGNMENT_CIC, SIF_DEFAULT) !=
        SIF_OK ||
      sif_grid_assign(random_grid, randoms, SIF_ASSIGNMENT_CIC, SIF_DEFAULT) !=
        SIF_OK)
    goto done;

  // ---- chain meshes ----

  // one per catalogue; only speed and memory depend on their cells
  const uint32_t n_cells_data = sif_finder_suggest_mesh_cells(
    data->n_particles, box_length, (sif_real)r_max, footprint_volume);
  const uint32_t n_cells_randoms = sif_finder_suggest_mesh_cells(
    randoms->n_particles, box_length, (sif_real)r_max, footprint_volume);
  if (n_cells_data == 0 || n_cells_randoms == 0)
    goto done;

  // options: SIF_DEFAULT
  //   | SIF_MESH_DROP_INDICES: save memory, fine for exodus
  //   | SIF_MESH_NO_CANONICAL: skip sorting within the cells
  data_mesh = sif_chain_mesh_alloc_consume(
    n_cells_data, box_length, data, SIF_MESH_DROP_INDICES);
  random_mesh = sif_chain_mesh_alloc_consume(
    n_cells_randoms, box_length, randoms, SIF_MESH_DROP_INDICES);

  // the fields are empty now, but they still have to be released
  sif_field_free(data);
  sif_field_free(randoms);
  data = randoms = NULL;
  if (!data_mesh || !random_mesh)
    goto done;

  // ---- exodus ----

  // the defaults, i.e. SIF_EXODUS_EXCURSION_SET of sif_finder_exodus_survey().
  // flags as for a box
  const sif_option options = SIF_FINDER_SEEDS_CELLS | SIF_FINDER_ORDER_LEGACY |
                             SIF_FINDER_CONSUME_GRID;

  // checkpoint: a path, resumed if it exists | NULL: a new name every run
  // prior: NULL | voids to add to, in comoving coordinates
  // keep_checkpoint: 1 keeps it after the run completes
  // save_memory: 1 keeps the grids on disk: half the memory, slower
  // skip_radii_errors: 1 leaves out catalogue->radii_errors
  const sif_finder_exodus_extras_t extras = {
    .checkpoint = "path/to/voids.ckpt",
    .prior = NULL,
    .keep_checkpoint = 0,
    .save_memory = 0,
    .skip_radii_errors = 0,
  };

  // the offset: the voids come back in the catalogues' frame
  // threshold: density contrast of a void against the randoms, in (-1, 0)
  // overlap_fraction: 0 (no overlap) to 1, of the smaller radius
  const sif_real threshold = -0.7f;
  const sif_real overlap_fraction = 0.0f;
  catalogue = sif_finder_exodus_survey_raw(data_grid, random_grid, data_mesh,
    random_mesh, offset, radii, n_radii, threshold, overlap_fraction, options,
    &extras);
  if (!catalogue)
    goto done;

  // ---- size function ----

  // voids with at least min_footprint of their sphere observed, each weighted
  // by the volume such a void could be centred in, V_eff(R). only the grid's
  // geometry is read, so a consumed grid works.
  // 100000: the void centres tried for V_eff.
  // sif_size_function_survey_covariance() adds the covariance of the bins, and
  // sif_survey_effective_volume() gives V_eff itself, at any radii
  uint32_t n_bins = 0;
  r_edges =
    sif_size_function_bins(15.0, 60.0, 12, 0.0, SIF_VSF_BIN_LN, &n_bins);
  if (!r_edges)
    goto done;
  const sif_catalogue_t* catalogues[1] = {catalogue};
  const sif_survey_footprint_t footprint = {
    random_mesh, data_grid, {offset[0], offset[1], offset[2]}};
  vsf = sif_size_function_survey_poisson(catalogues, &footprint, 1, r_edges,
    n_bins, 0.9f, 100000, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);
  if (!vsf)
    goto done;

  // ---- output ----

  // optionally, the void centres back to ra, dec and redshift
  if (sif_catalogue_to_sky(catalogue, &cosmology) != SIF_OK)
    goto done;

  // named values every format keeps, then the catalogue
  status = sif_catalogue_meta_real_set(catalogue, "threshold", threshold);
  if (status == SIF_OK)
    status =
      sif_catalogue_meta_real_set(catalogue, "frac_omega_m", cosmology.Omega_m);
  if (status == SIF_OK)
    status = sif_catalogue_write_fits("path/to/voids.fits", catalogue);

done:
  sif_size_function_free(vsf);
  sif_free_aligned(r_edges);
  sif_catalogue_free(catalogue);
  sif_chain_mesh_free(random_mesh);
  sif_chain_mesh_free(data_mesh);
  sif_grid_free(random_grid);
  sif_grid_free(data_grid);
  sif_free_aligned(radii);
  sif_field_free(randoms);
  sif_field_free(data);
  sif_system_finalise();
  return status == SIF_OK ? 0 : 1;
}
```

It builds with the same `CMakeLists.txt` as the simulation example.
::::

::::{tab-item} sif-exodus
```lua
-- survey.lua
-- `sif-exodus --template survey` prints a commented configuration

mode = "survey"

local cut = "Z > 0.43 && Z < 0.7"

input = {
  -- coordinates: "sky" (default): ra, dec, z | "cartesian": x, y, z
  coordinates = "sky",
  -- sky only. Omega_k left out: a flat model
  cosmology = { Omega_m = 0.31, Omega_r = 0, w0 = -1, wa = 0 },
  -- cartesian only: the observer, if not at the origin
  -- observer = { 0, 0, 0 },
  -- in (Mpc/h)^3; measured from the randoms if left out
  -- footprint_volume = 1e9,

  -- data and randoms are read as the input of a box is, in any format
  data = {
    path = { "path/to/galaxies_NGC.fits", "path/to/galaxies_SGC.fits" },
    format = "fits",
    -- w, optional: a weight, a column or an expression
    columns = { ra = "RA", dec = "DEC", z = "Z", w = "WEIGHT_SYSTOT * WEIGHT_CP" },
    -- where: row filter. hdu: table, by name or number (default: the first)
    where = cut,
    -- hdu = 1,
    -- fraction: share of the rows to keep, in (0, 1], and its seed
    fraction = 1,
    seed = 0,
  },
  random = {
    path = { "path/to/randoms_NGC.fits", "path/to/randoms_SGC.fits" },
    format = "fits",
    columns = { ra = "RA", dec = "DEC", z = "Z" },
    where = cut,
    fraction = 0.5,
    seed = 1,
  },
}

grid = {
  -- n_cells: per side, over the box built around the survey; "auto"
  -- (default): one cell per mean separation of the data
  n_cells = 512,
  -- assignment: "ngp" | "cic" (default) | "tsc" | "pcs"
  assignment = "cic",
  -- interlace: false (default) | true: less aliasing, a second deposit
  interlace = false,
}

mesh = {
  -- "auto" (default) | a number; only speed and memory depend on them
  n_cells_data = "auto",
  n_cells_random = "auto",
}

finder = {
  -- radii, in Mpc/h: ladder(r_min, r_max, step) | geomspace(a, b, n)
  -- | linspace(a, b, n) | a list of numbers
  radii = geomspace(10, 60, 60),
  -- threshold: density contrast of a void against the randoms, in (-1, 0)
  threshold = -0.7,

  -- variant and/or exodus_params, as for a box
  exodus_params = {
    seeds = "cells",
    refine_centres = "none",
    overlap_fraction = 0,
    overlap_radius = "eulerian",
    overlap_rule = "refuse",
    ordering = "legacy",
    deconvolution = "full",
  },

  -- checkpoint: default the output's path + ".ckpt", resumed if it exists |
  --        another path | false: none
  -- checkpoint = "path/to/voids.ckpt",
  -- save_memory: false (default) | true: grids on disk, half the memory,
  --        slower
  save_memory = false,
  -- radii_errors: true (default) | false: no r_error column
  radii_errors = true,
}

-- voids to add to, e.g. from an earlier run
-- prior = { path = "path/to/large_voids.fits", format = "fits" }

-- .h5 or .hdf5: HDF5; .fits: FITS; anything else: ASCII
output = "path/to/voids.fits"

-- log_file: log to a file instead of the terminal, appending
-- log_file = "exodus.log"

-- the library's settings, as for a box
settings = {
  -- threads: OpenMP's own (default) | a number
  -- threads = 16,
  -- log_level: "trace" | "debug" | "info" (default) | "warning" | "error"
  --        | "none"
  -- log_level = "info",
  -- fft_tuning_max_gib: 0 is quicker to start, with slower FFTs
  -- fft_tuning_max_gib = 0,
  -- scratch_directory = "path/to/scratch",  -- where save_memory writes
}
```

Check it, then run it:

```bash
sif-exodus --check survey.lua
```

```bash
sif-exodus survey.lua
```
::::

:::::
