# The exodus finder

Fast spherical voids, in periodic boxes and in surveys.

## Definition

A sphere of centre $\mathbf{q}$ and radius $R$ is a void if

1. $\mathbf{q}$ is a minimum of the density field smoothed on the scale $R$;
2. $R$ is the largest scale at which that field, at $\mathbf{q}$, crosses the
   threshold;
3. $\mathbf{q}$ lies in no other void.

## Algorithm

For each radius of the ladder, largest first:

1. smooth the grid with a top-hat of that radius;
2. take every unclaimed cell below the threshold as a candidate;
3. deepest first, rescale each candidate on the tracers and keep it if it does
   not overlap an earlier void.

The rescaling looks for the crossing out to 1.5 times the search radius; in a
box, it follows a field still below the threshold further out.

% One image per colour theme; see exodus_flowchart.tex.
:::{figure} ../figures/exodus_flowchart.svg
:width: 100%
:align: center
:figclass: light-only

The steps of exodus with its default settings, on a periodic box.
:::

:::{figure} ../figures/exodus_flowchart_dark.svg
:width: 100%
:align: center
:figclass: dark-only

The steps of exodus with its default settings, on a periodic box.
:::

## Variants and settings

A variant is a ready-made configuration:

| Variant | Overlap tested on |
|---|---|
| `excursion-set` (default) | the void radii $R$[^same-definition] |
| `lagrangian-excursion-set` | the Lagrangian radii $R(1+\delta)^{1/3}$, $\delta$ the threshold |

To set each option yourself, use `exodus_raw` in C and Python, or
`exodus_params` in a sif-exodus config, which overrides the variant.

:::::{tab-set}

::::{tab-item} Python
```python
voids = pysif.finders.exodus(grid, mesh, radii, -0.7,
                             variant="lagrangian-excursion-set")

voids = pysif.finders.exodus_raw(grid, mesh, radii, -0.7,
                                 overlap_radius="lagrangian")
```
::::

::::{tab-item} C
```c
sif_catalogue_t* a = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_LAGRANGIAN_EXCURSION_SET, NULL);

/* the overlap fraction, then the option flags */
sif_catalogue_t* b = sif_finder_exodus_raw(grid, mesh, radii, n_radii, -0.7f,
  0.0f, SIF_FINDER_LAGRANGIAN_OVERLAP, NULL);
```
::::

::::{tab-item} sif-exodus
```lua
finder = { radii = ladder(10, 40, 0.05), threshold = -0.7,
  variant = "lagrangian-excursion-set" }

finder = { radii = ladder(10, 40, 0.05), threshold = -0.7,
  exodus_params = { overlap_radius = "lagrangian" } }
```
::::

:::::

Defaults come first.

| Option | Value | Effect |
|---|---|---|
| `seeds` | `"cells"` | every cell below the threshold is a candidate |
| | `"minima"` | only cells lower than their 26 neighbours |
| `refine_centres`[^box] | `"none"` | centres stay on grid nodes |
| | `"newton"` | one Newton step on the smoothed field, at most one cell |
| | `"hill"` | climbs to the largest radius nearby, at most $R/2$; slow, unweighted tracers only |
| `overlap_fraction` | `0` to `1` | how much two voids may overlap |
| `overlap_radius` | `"eulerian"` | overlap tested on $R$ |
| | `"lagrangian"` | overlap tested on $R(1+\delta)^{1/3}$ |
| `overlap_rule`[^box] | `"refuse"` | a colliding candidate is dropped |
| | `"displace"` | once grown, a candidate evicts the smaller voids it hits |
| | `"max-volume"` | per rung, keeps the colliding set with the largest $\sum R^3$; needs `"minima"` and overlap `0` |
| `ordering` | `"legacy"` | deepest first, ties as in earlier versions |
| | `"fast"` | deepest first, ties by position; parallel sort, quicker on millions of candidates |
| | `"radius"`[^box] | rescale the whole rung, then largest first; needs `"refuse"` |
| `deconvolution` | `"full"` | divides out the assignment window |
| | `"aliasing"` | also corrects the power aliased from above Nyquist |
| | `"none"` | keeps the window |

Centre refinement moves strict minima only.

[^same-definition]: The definition used by the finders of
    [Pylians3](https://pylians3.readthedocs.io/en/master/index.html) and
    [VERSUS](https://github.com/ntbfin00/VERSUS).

[^box]: Periodic boxes only, for now.

## Choosing the ladder and the grid

- **Top of the ladder:** above the largest void you expect. The first rung
  should find nothing; voids found there were never compared with larger ones.
- **Bottom of the ladder:** about 1.5 times below the smallest radius you want.
  Voids are lost near the last rung.
- **Grid:** the size function depends slightly on the cell size $\Delta x$;
  `"excursion-set"` is stable for $R > 10\,\Delta x$.

## Memory

Each smoothing keeps two grid-sized buffers: the grid and its Fourier
transform. `save_memory` keeps the grid in a scratch file, at the cost
of one more FFT and one read per rung. The output catalogue is the same,
bit for bit.

The scratch file is as large as the grid and goes in `scratch_directory`
(default `~/.sif/scratch`); on a cluster, point it at a fast filesystem. It is
deleted however the run ends.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
run = { save_memory = true }
settings = { scratch_directory = "/ptmp/me/sif-scratch" }
```
For one job, `export SIF_SCRATCH_DIRECTORY=...` does the same.
::::

::::{tab-item} Python
```python
pysif.set_setting("scratch_directory", "/ptmp/me/sif-scratch", persist=False)
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, save_memory=True)
```
::::

::::{tab-item} C
```c
if (sif_setting_override("scratch_directory", "/ptmp/me/sif-scratch") !=
    SIF_OK)
  return 1;
const sif_finder_exodus_extras_t extras = {.save_memory = 1};
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_EXCURSION_SET, &extras);
```
::::

:::::

## Checkpoints and prior catalogues

- **Checkpoints:** progress is saved after every rung. A stopped run resumes
  from there and gives the same catalogue; the checkpoint is removed once the
  run completes.
- **Prior catalogue:** a run can start from earlier voids and add to them, e.g.
  the small radii after the large ones. The result matches a single run as long
  as consecutive radii are within a factor 1.5 (in a survey, both runs must use
  the box sized for the whole ladder). Under `"displace"`, a larger new void
  can remove prior ones.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
-- checkpoint: <output>.ckpt by default, so resubmitting resumes;
-- run.checkpoint = "path" or false (--checkpoint, --no-checkpoint)
finder = { radii = ladder(10, 20, 0.05), threshold = -0.7,
  variant = "excursion-set" }
prior = "voids_large.h5"
output = "voids.h5"
```

```bash
sif-inspect voids.h5.ckpt   # how far a stopped run got
```
::::

::::{tab-item} Python
```python
# resumes from run.ckpt if it exists; None (default): exodus-<hex>.ckpt,
# exodus_raw(..., checkpoint=False): none
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, checkpoint="run.ckpt")

done, info = pysif.finders.read_checkpoint("run.ckpt")  # how far it got
print(info["rungs_done"], "of", len(info["radii"]), "rungs,", done.n_voids, "voids")

voids = pysif.finders.exodus(grid, mesh, small_radii, -0.7, prior=large_voids)
```
::::

::::{tab-item} C
```c
const sif_finder_exodus_extras_t extras = {
  .checkpoint = "run.ckpt", /* NULL: exodus-<hex>.ckpt */
  .prior = large_voids,     /* NULL: start from nothing */
};
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii,
  -0.7f, SIF_EXODUS_EXCURSION_SET, &extras);
/* sif_finder_exodus_raw() with SIF_FINDER_NO_CHECKPOINT: no checkpoint */
```
::::

:::::

## Checking files before a run

Catch a bad input before a long job, from the quickest check to the fullest:

| Command | Reads | Reports |
|---|---|---|
| `sif-inspect FILE` | the headers | format, metadata, tables and columns |
| `sif-inspect --check FILE` | the whole file | each column's range, then every problem with its line, record or HDU |
| `sif-exodus --check run.lua` | the configuration | the run as resolved, with every setting |
| `sif-exodus --check --deep run.lua` | every input of the run | the inputs as the run would read them, every bad row |

`sif-inspect --check` exits with 2 if it finds an error, so a job script can
stop on it. The format is guessed from the contents; `--format` sets it.

```bash
sif-inspect --check galaxies.txt          # ASCII table
sif-inspect --check snapdir_010/snap_010  # GADGET snapshot, every file
sif-inspect voids.h5.ckpt                 # how far a stopped run got
```

In Python, `pysif.io.describe()` and `pysif.io.check()` return the same reports
as dicts. What each format reports, and what a check looks for, is in
[Inspecting files](fields.md#inspecting-files).
