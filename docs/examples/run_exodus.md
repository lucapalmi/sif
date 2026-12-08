# Running exodus

Complete scripts for a simulation and for a survey, in Python, in C and as a
configuration of the **sif-exodus** program. Every setting of the finder is
written out, with the values it takes above it; what they do is explained in
{doc}`../guide/exodus`.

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

# needed by the finder
# threads: 0 (default) is OpenMP's own choice, OMP_NUM_THREADS included
# skip_tuning: False (default) | True: starts faster, slower FFTs
pysif.system_init(threads=0, skip_tuning=False)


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

# fold positions outside the periodic box back into it
field.wrap(box_length=box_length)


# ---- grid ----

# cells per side: a number, or from the size of a cell:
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

# the values below are the defaults: the "excursion-set" variant of
# pysif.finders.exodus(). the other variant is
#   "lagrangian-excursion-set": overlap_radius="lagrangian"
#
# threshold: density contrast of a void, in (-1, 0)
#
# -- candidates and centres --
# seeds: "cells" (default): every cell below the threshold
#        | "minima": only the local minima of the smoothed field
# refine_centres: "none" (default): on the grid nodes
#        | "newton": between the nodes, one Newton step
#        | "gaussian-grid": between the nodes, at the minimum of a
#          Gaussian smoothing; one more FFT per rung
# smoothing: None (default) | the Gaussian's width over the rung, in (0, 1];
#        required with "gaussian-grid", only with it
#        | "hill": where the radius is largest; slow, unweighted only
# extend_reach: False (default) | True: follow a crossing past a rung's reach
#
# -- overlaps --
# overlap_fraction: 0 (default, no overlap) to 1, of the smaller radius
# overlap_radius: "eulerian" (default) | "lagrangian": the radii tested
# overlap_rule: "refuse" (default): the candidate is refused
#        | "displace": a grown void removes the smaller ones it overlaps
#        | "max-volume": keep the set with most volume; needs
#          seeds="minima" and overlap_fraction=0
#
# -- search and ordering --
# search_factor: 1.25 | 1.5 (default) | 1.75 | 2.0: reach, in rung radii
# ordering: "legacy" (default) | "fast": for equal depths, quicker
# deconvolution: "full" (default) | "aliasing" | "none": of the assignment
#        window
#
# -- memory --
# consume_grid: False (default) | True: leave the grid smoothed, saves an FFT
# save_memory: False (default) | True: grid on disk, half the memory, slower.
#        the file's directory:
#        pysif.set_setting("scratch_directory", "path", persist=False)
#
# -- restarts --
# checkpoint: a path, resumed if it exists | None (default): a new name at
#        every run | False: no checkpoint
# keep_checkpoint: False (default) | True: keep it after the run completes
# prior: None (default) | a Catalogue of voids to add to, e.g.
#        pysif.io.read_catalogue_hdf5("path/to/large_voids.h5")
threshold = -0.7
catalogue = pysif.finders.exodus_raw(
    grid=grid,
    mesh=mesh,
    radii=radii,
    threshold=threshold,
    seeds="cells",
    refine_centres="none",
    smoothing=None,
    extend_reach=False,
    overlap_fraction=0.0,
    overlap_radius="eulerian",
    overlap_rule="refuse",
    search_factor=1.5,
    ordering="legacy",
    deconvolution="full",
    consume_grid=True,
    save_memory=False,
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

  // needed by the finder
  // SIF_CONFIG_STANDARD (a line per rung) | SIF_CONFIG_VERBOSE (everything)
  // | SIF_CONFIG_QUIET (warnings and errors) | your own:
  //   sif_omp_config_t omp = {.n_threads = 16};     // 0: OpenMP's choice
  //   sif_fft_config_t fft = {.skip_tuning = true}; // quicker start
  //   sif_config_t config = {.omp_config = &omp, .fft_config = &fft,
  //     .log_level = SIF_LOG_LEVEL_INFO};  // always set it: 0 is trace
  if (sif_system_init(SIF_CONFIG_STANDARD) != SIF_OK)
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

  // fold positions outside the periodic box back into it. the NULLs are
  // optional counts: on the edge, wrapped, not finite
  if (sif_field_wrap_periodic(field, (sif_real)box_length, NULL, NULL, NULL) !=
      SIF_OK)
    goto done;

  // ---- grid ----

  // cells per side: a number, or from the size of a cell:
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

  // the values below are the defaults: SIF_EXODUS_EXCURSION_SET of
  // sif_finder_exodus(). the other variant is
  //   lagrangian-excursion-set: LAGRANGIAN_OVERLAP
  //
  // options are flags SIF_FINDER_*, joined with |
  //
  // candidates and centres
  //   SEEDS_CELLS (default): every cell below the threshold
  //     | SEEDS_MINIMA: only the local minima of the smoothed field
  //   REFINE_NONE (default): on the grid nodes
  //     | REFINE_NEWTON: between the nodes, one Newton step
  //     | REFINE_GAUSSIAN_GRID: between the nodes, at the minimum of a
  //       Gaussian smoothing of extras.smoothing; one more FFT per rung
  //     | REFINE_HILL: where the radius is largest; slow, unweighted only
  //   EXTEND_REACH: follow a crossing past a rung's reach
  // overlaps
  //   LAGRANGIAN_OVERLAP: test them on Lagrangian, not measured, radii
  //   OVERLAP_REFUSE (default): the candidate is refused
  //     | OVERLAP_DISPLACE: a grown void removes smaller ones it overlaps
  //     | OVERLAP_MAX_VOLUME: keep the set with most volume; needs
  //       SEEDS_MINIMA and an overlap fraction of 0
  // search and ordering
  //   SEARCH_1_25 | SEARCH_1_50 (default) | SEARCH_1_75 | SEARCH_2_00:
  //     reach, in rung radii
  //   ORDER_LEGACY (default) | ORDER_FAST: for equal depths, quicker
  //   deconvolution of the assignment window: full (default)
  //     | ALIASING_WINDOW | KEEP_CIC_WINDOW (none)
  // memory and restarts
  //   CONSUME_GRID: leave the grid smoothed, saves an FFT
  //   NO_CHECKPOINT: write none
  const sif_option options = SIF_FINDER_SEEDS_CELLS | SIF_FINDER_REFINE_NONE |
                             SIF_FINDER_OVERLAP_REFUSE |
                             SIF_FINDER_SEARCH_1_50 | SIF_FINDER_ORDER_LEGACY |
                             SIF_FINDER_CONSUME_GRID;

  // checkpoint: a path, resumed if it exists | NULL: a new name every run
  // prior: NULL | voids to add to, e.g.
  //   sif_catalogue_read_hdf5("path/to/large_voids.h5")  (sif/io/hdf5_io.h)
  // keep_checkpoint: 1 keeps it after the run completes
  // save_memory: 1 keeps the grid on disk: half the memory, slower. the
  //   directory: sif_setting_override("scratch_directory", "path")
  //   (sif/core/settings.h)
  // smoothing: with REFINE_GAUSSIAN_GRID, the Gaussian's width over the
  //   rung, in (0, 1]; 0 otherwise
  const sif_finder_exodus_extras_t extras = {
    .checkpoint = "path/to/voids.ckpt",
    .prior = NULL,
    .keep_checkpoint = 0,
    .save_memory = 0,
    .smoothing = 0.0,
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

  -- instead of exodus_params, or under it: variant = "excursion-set"
  -- | "lagrangian-excursion-set". exodus_params overrides it.
  -- the values below are the defaults, which are "excursion-set"; the
  -- other variant is
  --   lagrangian-excursion-set: overlap_radius = "lagrangian"
  exodus_params = {
    -- seeds: "cells" (default): every cell below the threshold
    --        | "minima": only the local minima of the smoothed field
    seeds = "cells",
    -- refine_centres: "none" (default): on the grid nodes
    --        | "newton": between the nodes, one Newton step
    --        | "gaussian-grid": between the nodes, at the minimum of a
    --          Gaussian smoothing; one more FFT per rung
    --        | "hill": where the radius is largest; slow, unweighted only
    refine_centres = "none",
    -- smoothing: the Gaussian's width over the rung, in (0, 1]; only, and
    --        required, with "gaussian-grid"
    -- smoothing = 0.15,
    -- extend_reach: false (default) | true: follow a crossing past a
    --        rung's reach
    extend_reach = false,
    -- overlap_fraction: 0 (default, no overlap) to 1, of the smaller radius
    overlap_fraction = 0,
    -- overlap_radius: "eulerian" (default) | "lagrangian": the radii tested
    overlap_radius = "eulerian",
    -- overlap_rule: "refuse" (default): the candidate is refused
    --        | "displace": a grown void removes smaller ones it overlaps
    --        | "max-volume": keep the set with most volume; needs
    --          seeds = "minima" and overlap_fraction = 0
    overlap_rule = "refuse",
    -- search_factor: 1.25 | 1.5 (default) | 1.75 | 2: reach, in rung radii
    search_factor = 1.5,
    -- ordering: "legacy" (default) | "fast": for equal depths, quicker
    ordering = "legacy",
    -- deconvolution: "full" (default) | "aliasing" | "none": of the
    --        assignment window
    deconvolution = "full",
  },
}

-- voids to add to. format: "hdf5" | "ascii" | "fits"; an ASCII catalogue
-- from elsewhere also takes columns, e.g. "* x y z * r"
-- prior = { path = "path/to/large_voids.h5", format = "hdf5" }

-- .h5 or .hdf5: HDF5; .fits: FITS; anything else: ASCII. or
-- { path = ..., format = "hdf5" | "ascii" | "fits" }
output = "path/to/voids.txt"

run = {
  -- threads: "auto" (default) | a number
  threads = "auto",
  -- log_level: "trace" | "debug" | "info" (default) | "warning" | "error"
  --        | "none"
  log_level = "info",
  -- tune_fft: true (default) | false: quicker to start, slower FFTs
  tune_fft = true,
  -- save_memory: false (default) | true: grid on disk, half the memory,
  --        slower
  save_memory = false,
  -- checkpoint: default the output's path + ".ckpt", resumed if it exists |
  --        another path | false: none
  -- checkpoint = "path/to/voids.ckpt",
  -- log_file: log to a file instead of the terminal, appending
  -- log_file = "exodus.log",
}

-- the library's settings, for this run only: scratch_directory,
-- fft_wisdom_dir, fft_tuning_max_gib, cache_directory, grid_cache_enabled,
-- cic_tile_particles
settings = {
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

# threads: 0 (default) is OpenMP's own choice
# skip_tuning: False (default) | True: starts faster, slower FFTs
pysif.system_init(threads=0, skip_tuning=False)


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
# omega_de: None (default): a flat model
# omega_r: radiation (default 0)
# w0, wa: dark energy equation of state (default -1, 0)
cosmology = dict(omega_m=0.31, omega_de=None, omega_r=0.0, w0=-1.0, wa=0.0)
data.convert_sky_coordinates(**cosmology)
randoms.convert_sky_coordinates(**cosmology)

# the footprint's volume, measured from the randoms
# observer: None (default) is the origin. after the translation below,
#           pass observer=offset
footprint_volume = pysif.measure.survey_volume(randoms, observer=None)


# ---- radii and box ----

# in a survey the radii also set how much empty space the box needs
radii = np.geomspace(10, 60, 60, dtype=pysif.real)

# search_factor: 1.25 | 1.5 (default) | 1.75 | 2.0: reach, in rung radii.
# the box and the finder take the same one
search_factor = 1.5

# the box around the survey, and the offset that moves the survey into it
offset, box_length = pysif.finders.survey_box(
    data=data, randoms=randoms, radii=radii, search_factor=search_factor
)
data.translate(offset)
randoms.translate(offset)


# ---- grids ----

# cells per side: a number, or from the size of a cell. the smallest radius
# should span two cells, and must span one:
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

# the values below are the defaults: the "excursion-set" variant of
# pysif.finders.exodus_survey(). the other one on a survey is
#   "lagrangian-excursion-set": overlap_radius="lagrangian"
#
# offset: from survey_box(); the voids come back in the catalogues' frame
# threshold: density contrast of a void against the randoms, in (-1, 0)
#
# seeds: "cells" only, on a survey, for now
# overlap_fraction: 0 (default, no overlap) to 1, of the smaller radius
# overlap_radius: "eulerian" (default) | "lagrangian": the radii tested
# search_factor: as given to survey_box()
# ordering: "legacy" (default) | "fast": for equal depths, quicker
# deconvolution: "full" (default) | "aliasing" | "none": of the assignment
#        window
# consume_grid: False (default) | True: leave the grids smoothed
# save_memory: False (default) | True: grids on disk, half the memory,
#        slower. the files' directory:
#        pysif.set_setting("scratch_directory", "path", persist=False)
# checkpoint: a path, resumed if it exists | None (default): a new name at
#        every run | False: no checkpoint
# keep_checkpoint: False (default) | True: keep it after the run completes
# prior: None (default) | a Catalogue of voids to add to, in comoving
#        coordinates; one on the sky: prior.to_cartesian(**cosmology)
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
    overlap_fraction=0.0,
    overlap_radius="eulerian",
    search_factor=search_factor,
    ordering="legacy",
    deconvolution="full",
    consume_grid=True,
    save_memory=False,
    checkpoint="path/to/voids.ckpt",
    keep_checkpoint=False,
    prior=None,
)


# ---- output ----

# optionally, the void centres back to ra, dec and redshift
catalogue.to_sky(**cosmology)

# named values (int, float or str) that every format keeps
catalogue.set_metadata("threshold", threshold)
catalogue.set_metadata("omega_m", cosmology["omega_m"])

# writers: write_catalogue_ascii | write_catalogue_hdf5 | write_catalogue_fits
pysif.io.write_catalogue_fits("path/to/voids.fits", catalogue)

pysif.system_finalise()
```
::::

::::{tab-item} C
```c
#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/io/fits_io.h"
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
  int status = -1;

  // SIF_CONFIG_STANDARD (a line per rung) | SIF_CONFIG_VERBOSE (everything)
  // | SIF_CONFIG_QUIET (warnings and errors) | your own sif_config_t
  if (sif_system_init(SIF_CONFIG_STANDARD) != SIF_OK)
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

  // to comoving Mpc/h, with the observer at the origin. the curvature is
  // 1 - omega_m - omega_de - omega_r; w0, wa: dark energy equation of state
  const sif_cosmology_t cosmology = {
    .omega_m = 0.31, .omega_de = 0.69, .omega_r = 0.0, .w0 = -1.0, .wa = 0.0};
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

  // SIF_FINDER_SEARCH_1_25 | _1_50 (default) | _1_75 | _2_00: reach, in rung
  // radii. the box and the finder take the same one
  const sif_option search = SIF_FINDER_SEARCH_1_50;

  // the box around the survey, and the offset that moves the survey into it
  sif_real offset[3], box_length;
  if (sif_finder_exodus_survey_box(
        data, randoms, radii, n_radii, search, offset, &box_length) != SIF_OK)
    goto done;

  if (sif_field_translate(data, offset) != SIF_OK ||
      sif_field_translate(randoms, offset) != SIF_OK)
    goto done;

  // ---- grids ----

  // cells per side: the smallest radius should span two cells, and must
  // span one. a number, or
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

  // the values below are the defaults: SIF_EXODUS_EXCURSION_SET of
  // sif_finder_exodus_survey(). the other variant on a survey,
  // lagrangian-excursion-set, adds SIF_FINDER_LAGRANGIAN_OVERLAP
  //
  // options are flags SIF_FINDER_*, joined with |. on a survey:
  //   SEEDS_CELLS only, for now
  //   LAGRANGIAN_OVERLAP: test overlaps on Lagrangian, not measured, radii
  //   SEARCH_*: as given to the box
  //   ORDER_LEGACY (default) | ORDER_FAST: for equal depths, quicker
  //   deconvolution of the assignment window: full (default)
  //     | ALIASING_WINDOW | KEEP_CIC_WINDOW (none)
  //   CONSUME_GRID: leave the grids smoothed
  //   NO_CHECKPOINT: write none
  const sif_option options = SIF_FINDER_SEEDS_CELLS | search |
                             SIF_FINDER_ORDER_LEGACY | SIF_FINDER_CONSUME_GRID;

  // checkpoint: a path, resumed if it exists | NULL: a new name every run
  // prior: NULL | voids to add to, in comoving coordinates
  // keep_checkpoint: 1 keeps it after the run completes
  // save_memory: 1 keeps the grids on disk: half the memory, slower
  const sif_finder_exodus_extras_t extras = {
    .checkpoint = "path/to/voids.ckpt",
    .prior = NULL,
    .keep_checkpoint = 0,
    .save_memory = 0,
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

  // ---- output ----

  // optionally, the void centres back to ra, dec and redshift
  if (sif_catalogue_to_sky(catalogue, &cosmology) != SIF_OK)
    goto done;

  // named values every format keeps, then the catalogue
  status = sif_catalogue_meta_real_set(catalogue, "threshold", threshold);
  if (status == SIF_OK)
    status =
      sif_catalogue_meta_real_set(catalogue, "omega_m", cosmology.omega_m);
  if (status == SIF_OK)
    status = sif_catalogue_write_fits("path/to/voids.fits", catalogue);

done:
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
  -- sky only. omega_de left out: a flat model
  cosmology = { omega_m = 0.31, omega_r = 0, w0 = -1, wa = 0 },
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

  -- instead of exodus_params, or under it: variant = "excursion-set"
  -- | "lagrangian-excursion-set". exodus_params overrides it. the values below
  -- are the defaults, which are "excursion-set"; "lagrangian-excursion-set" is
  -- overlap_radius = "lagrangian"
  exodus_params = {
    -- seeds: "cells" only, on a survey, for now
    seeds = "cells",
    -- overlap_fraction: 0 (default, no overlap) to 1, of the smaller radius
    overlap_fraction = 0,
    -- overlap_radius: "eulerian" (default) | "lagrangian": the radii tested
    overlap_radius = "eulerian",
    -- search_factor: 1.25 | 1.5 (default) | 1.75 | 2: reach, in rung radii
    search_factor = 1.5,
    -- ordering: "legacy" (default) | "fast": for equal depths, quicker
    ordering = "legacy",
    -- deconvolution: "full" (default) | "aliasing" | "none"
    deconvolution = "full",
  },
}

-- voids to add to, e.g. from an earlier run
-- prior = { path = "path/to/large_voids.fits", format = "fits" }

-- .h5 or .hdf5: HDF5; .fits: FITS; anything else: ASCII
output = "path/to/voids.fits"

run = {
  -- threads: "auto" (default) | a number
  threads = "auto",
  -- log_level: "trace" | "debug" | "info" (default) | "warning" | "error"
  --        | "none"
  log_level = "info",
  -- tune_fft: true (default) | false: quicker to start, slower FFTs
  tune_fft = true,
  -- save_memory: false (default) | true: grids on disk, half the memory,
  --        slower
  save_memory = false,
  -- checkpoint: default the output's path + ".ckpt", resumed if it exists |
  --        another path | false: none
  -- checkpoint = "path/to/voids.ckpt",
  -- log_file: log to a file instead of the terminal, appending
  -- log_file = "exodus.log",
}

settings = {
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
