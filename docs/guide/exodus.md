# The exodus finder

Fast spherical voids, in periodic boxes and in surveys.

## Definition

The finder recognises a sphere of centre $\mathbf{q}$ and radius $R$ as a void if

1. $\mathbf{q}$ is a minimum of the density field smoothed on the scale $R$;
2. $R$ is the largest scale at which that field, at $\mathbf{q}$, crosses the
   threshold;
3. $\mathbf{q}$ lies in no other void.

## Algorithm

For each radius of the ladder, in descending order, the following operations 
are performed:

1. smoothing of the grid with a top-hat filter of that radius;
2. take every unclaimed cell below the threshold as a candidate;
3. rescale each candidate on the tracers and keep it if it does not overlap 
    an earlier void.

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

Variants are ready-made configuration of exodus:

- `excursion-set`: this variant implements the definition presented 
    [above](#definition), which is also implemented by the finder of 
    [Pylians3](https://pylians3.readthedocs.io/en/master/index.html) and
    [VERSUS](https://github.com/ntbfin00/VERSUS).

- `lagrangian-excursion-set`: same as `excursion-set`, but checks the overlap
    using the lagrangian radius $R_L = R_E\cdot(1+\delta_v)^{1/3}$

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

Here is a list of all the available options

| Option | Value | Effect |
|---|---|---|
| `seeds` | `"cells"` | every cell below the threshold is a candidate |
| | `"minima"` | only cells lower than their 26 neighbours |
| `refine_centres` | `"none"` | centres stay on grid nodes |
| | `"newton"` | one Newton step on the smoothed field, at most one cell |
| | `"hill"` | climbs to the largest radius nearby, at most $R/2$; slow, unweighted tracers only on boxes |
| `overlap_fraction` | `0` to `1` | how much two voids may overlap |
| `overlap_radius` | `"eulerian"` | overlap tested on $R$ |
| | `"lagrangian"` | overlap tested on $R(1+\delta)^{1/3}$ |
| `overlap_rule` | `"refuse"` | a colliding candidate is dropped |
| | `"displace"` | once grown, a candidate evicts the smaller voids it hits |
| | `"max-volume"` | per rung, keeps the colliding set with the largest $\sum R^3$; needs `"minima"` and overlap `0` |
| `ordering` | `"legacy"` | deepest first, ties as in earlier versions |
| | `"fast"` | deepest first, ties by position; parallel sort, quicker on millions of candidates |
| | `"radius"` | rescale the whole rung, then largest first; needs `"refuse"` |
| `deconvolution` | `"full"` | divides out the assignment window |
| | `"aliasing"` | also corrects the power aliased from above Nyquist |
| | `"none"` | keeps the window |

:::{admonition} Centre refinement
:class: note
Centre refinement moves strict minima only.
:::

## Choosing the ladder and the grid

When choosing the radii ladder and the grid, you should follow these guidelines

- **Top of the ladder:** above the largest void you expect. The first rung
  should find nothing; voids found there were never compared with larger ones.
- **Bottom of the ladder:** about 1.5 times below the smallest radius you want.
  Voids are lost near the last rung.
- **Spacing between the radii:** about 5% (i.e. $R_{i+1} = R_i * 1.05$) is a 
  conservatively safe value. The catalogues become unstable above 10%.
- **Grid:** the size function depends slightly on the cell size $\Delta x$;
  `"excursion-set"` is stable for $R > 10\,\Delta x$.

## Errors of the radii

The radius of a void is measured on tracers, so it has the shot noise of the
tracers inside. Exodus measures it for every void it returns, in
`radii_errors` (`r_error` in ASCII and FITS files): half the range of radii at
which the tracers inside are within $\sqrt{\mu}$ of the number $\mu(R)$ that the
threshold asks for. To first order this is

$$
\frac{\sigma_R}{R} = \frac{1}{\sqrt{N}}
\left|\frac{\mathrm{d}\ln(1+\Delta)}{\mathrm{d}\ln R}\right|^{-1}
$$

- In a survey $\mu(R)$ comes from the randoms inside $R$, whose own noise is
  added to that of the data: with ten times as many randoms as data, or more, it
  is negligible.
- An error of $R/2$ or more is that of a void that the noise could shrink to
  nothing.
- The centre is taken as exact. Noise also moves it, and between catalogues of
  different tracers of the same field the radii scatter 5-40% more than this.

`radii_errors=False` leaves them out (`skip_radii_errors` in C), and
`pysif.measure.radii_errors()` or `sif_radii_errors()` adds them to a catalogue
that has none, from the tracers and the threshold it was found with. For a
survey these are `radii_errors_survey()` and `sif_radii_errors_survey()`, which
take the meshes of the data and the randoms and the offset of `survey_box()`.

## Memory

Each smoothing keeps two grid-sized buffers to save one FFT per rung. The 
`save_memory` options keeps the grid in a scratch file, at the cost
of one more FFT and one read per rung. The output catalogue is the same,
bit for bit.

The scratch file is as large as the grid and goes in `scratch_directory`
(default `~/.sif/scratch`; see [settings](./settings.md)); on a cluster, point
it at a fast filesystem. The file is deleted however when run ends.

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
pysif.set_setting("scratch_directory", "/ptmp/me/sif-scratch")
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, save_memory=True)
```
::::

::::{tab-item} C
```c
if (sif_setting_set("scratch_directory", "/ptmp/me/sif-scratch") != SIF_OK)
  return 1;
const sif_finder_exodus_extras_t extras = {.save_memory = 1};
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_EXCURSION_SET, &extras);
```
::::

:::::

## Checkpoints and prior catalogues

After every rung, the current void catalogue is saved into a checkpoint file.
This allows to partially recover crashed and/or interrupted runs, without any
consequence on the final output.

Following the same principle, a run can start from an existing catalogue and
extend it. The result matches a single run as long as consecutive radii are 
within a factor 1.5 (in a survey, both runs must use the box sized for the 
whole ladder). Under `"displace"`, a larger new void can remove prior ones.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
-- checkpoint: <output>.ckpt by default, so resubmitting resumes;
-- finder.checkpoint = "path" or false (--checkpoint, --no-checkpoint)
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

The `sif-inspect` command line tool can be used to inspect files before
submitting a run, to verify their integrity and/or information. Configuration
files for `sif-exodus` can also be checked directly from the finder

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
as dicts. [Inspecting files](inspecting.md) describes this feature
in greater detail.
