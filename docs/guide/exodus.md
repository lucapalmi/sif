# The exodus finder

An efficient, spherical void-finding algorithm that works on both surveys and
simulations.

## Adopted definition of void

A sphere with centre $\mathbf{q}$ and radius $R$ is a void if:

1. $\mathbf{q}$ is a minimum of the density field smoothed on the scale $R$;
2. $R$ is the largest scale at which the smoothed field at $\mathbf{q}$ crosses
   the void threshold;
3. $\mathbf{q}$ is not contained in any other void.

## Algorithm description

exodus starts from a grid holding the density contrast field. For each of the
input search radii, from the largest to the smallest, the grid is smoothed with
a top-hat filter of that radius, and every cell below the chosen threshold that
no void has claimed becomes a void candidate. The candidates are then taken from
the deepest to the shallowest: the radius of each one is rescaled on the
particle field, and the candidate enters the catalogue if it does not overlap a
void already found.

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

## The variants

exodus comes in two variants, which are simply configurations of the
algorithm that follow different definitions of void:


:::{confval} excursion-set
Considers each cell below threshold as a candidate, and voids
follow a strict, non-overlapping rule.[^same-definition]
:::

:::{confval} lagrangian-excursion-set
Uses the Lagrangian radius of the voids, $R_L = R(1+\delta)^{1/3}$
with $\delta$ the threshold, to check the overlap between voids. The void definition is the same as `"excursion-set"`.
:::

:::::{tab-set}

::::{tab-item} Python
```python
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, variant="lagrangian-excursion-set")
```
::::

::::{tab-item} C
```c
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_LAGRANGIAN_EXCURSION_SET, NULL);
```
::::

::::{tab-item} sif-exodus
```lua
finder = {
  radii = ladder(10, 40, 0.05),
  threshold = -0.7,
  variant = "lagrangian-excursion-set",
}
```
::::

:::::


[^same-definition]: This configuration follows the same definition adopted by the
    finder of [Pylians3](https://pylians3.readthedocs.io/en/master/index.html)
    and [Versus](https://github.com/ntbfin00/VERSUS).

## The settings

The variants are pre-configured versions of exdous. To access the full setting lits,
use the `exodus_raw` API from C and Python, or use the `exodus_param` table in a Lua
config file

:::::{tab-set}

::::{tab-item} Python
```python
# a variant
voids = pysif.finders.exodus(grid, mesh, radii, -0.7,
                             variant="lagrangian-excursion-set")

# setting by setting
voids = pysif.finders.exodus_raw(grid, mesh, radii, -0.7,
                                 overlap_radius="lagrangian")
```
::::

::::{tab-item} C
```c
/* a variant */
sif_catalogue_t* a = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_LAGRANGIAN_EXCURSION_SET, NULL);

/* setting by setting: the overlap fraction, then the options */
sif_catalogue_t* b = sif_finder_exodus_raw(grid, mesh, radii, n_radii, -0.7f,
  0.0f, SIF_FINDER_LAGRANGIAN_OVERLAP, NULL);
```
::::

::::{tab-item} sif-exodus
```lua
-- a variant
finder = { radii = ladder(10, 40, 0.05), threshold = -0.7,
  variant = "lagrangian-excursion-set" }

-- or, setting by setting
finder = { radii = ladder(10, 40, 0.05), threshold = -0.7,
  exodus_params = { overlap_radius = "lagrangian" } }
```
::::

:::::

:::{admonition} Raw api in sif-exodus
:class: note
In sif-exodus, `finder.exodus_params` overrides the settings of any selected 
variant. At least one of `finder.variant` and `finder.exodus_params` is required. 
:::

Apart from `"max-volume"`, each setting goes with any value of the others:

:::{confval} seeds
Which points of a rung are candidates.

- `"cells"` (default): every cell below the threshold.
- `"minima"`: only the local minima of the smoothed field: cells lower than
  all 26 of their neighbours.

Either way, the candidates are taken in order of the smoothed field's value at
their node, lowest first.
:::

:::{confval} refine_centres
Where the candidates are placed, once they and their order are fixed. Only
the candidates that are local minima are moved; with `seeds="cells"`, the
other cells stay on their nodes.

- `"none"` (default): on their grid nodes.
- `"newton"`: one Newton step on the smoothed field around the node, by at most
  one cell.
- `"gaussian-grid"`: at the minimum of the smoothed field smoothed once more by
  a Gaussian of {confval}`smoothing` times the rung's radius, looked for within
  that width of the node, and placed between the nodes by a Newton step there.
  A candidate whose minimum lies on the edge of that range, or outside the
  cells below the threshold, stays on its node. It costs one more FFT per
  rung.
- `"hill"`: from the node, moved to where the void's radius is largest nearby,
  by at most half that radius. It is much slower, above all with
  `seeds="cells"`, and does not take weighted tracers, for now.
:::

:::{confval} smoothing
The width of the Gaussian of `refine_centres="gaussian-grid"`, as a fraction of
the rung's radius, in (0, 1]. Required with that mode, and refused with any
other.
:::

:::{confval} search_factor
How far the radius of a candidate is searched, as a multiple
of the rung: 1.25, 1.5 (default), 1.75 or 2. The search always reaches at
least the rung above.
:::

:::{confval} extend_reach
What happens when the crossing lies past that reach.

- off (default): the candidate is refused.
- on: the crossing is followed, up to the reach of the first rung.
:::

:::{confval} overlap_fraction
From 0 (default) to 1, how much two voids may overlap.
Two voids collide when their centres are closer than
$R_1 + R_2 - f\,\min(R_1, R_2)$: 0 forbids any overlap, 1 lets the smaller
void's centre reach the edge of the larger.
:::

:::{confval} overlap_radius
The radii used in that test.

- `"eulerian"` (default): the radii of the catalogue.
- `"lagrangian"`: the Lagrangian radii.
:::

:::{confval} overlap_rule
What a collision does.

- `"refuse"` (default): the candidate is refused.
- `"displace"`: a candidate that collides at its rung's radius is refused.
  Once grown, it is refused only by a void at least as large, and displaces
  the smaller ones it collides with, which may come from the same rung, an
  earlier one or the `prior` catalogue.
- `"max-volume"`: of the candidates of a rung that collide with each other,
  the set with the most volume (the sum of $R^3$) is kept, and the voids of
  earlier rungs stay. Clusters are solved exactly up to 24 candidates, and
  approximately beyond. It needs `seeds="minima"` and `overlap_fraction=0`.
:::

:::{confval} ordering
Candidates are taken deepest first; this orders those of equal
depth.

- `"legacy"` (default): reproduces the catalogues of earlier versions.
- `"fast"`: by position, with a parallel radix sort, much quicker on millions
  of candidates.
:::

:::{confval} deconvolution
How the window of the particle assignment is undone before
smoothing.

- `"full"` (default): divides it out.
- `"aliasing"`: also allows for the power folded back from above the Nyquist
  frequency.
- `"none"`: keeps it.
:::

On a survey, only `seeds="cells"` on their nodes with the `"refuse"` rule is
available for now: `refine_centres`, `extend_reach` and the other overlap rules
are for periodic boxes. Both variants run on a survey.

## Choosing the ladder and the grid

exodus walks the ladder from the largest radius down, and a void is accepted
only if its centre is not inside a larger one. This can only be checked
against voids already found, so the first rung of the ladder should find no
void at all: start the ladder above the largest void you expect, and make sure
that the first rung (at least) comes out empty. Otherwise, the voids found
there were never compared with the larger ones the ladder does not reach.

The void size function slightly depends on the grid resolution. Given a grid with 
cell size $\Delta x$:

- `"excursion-set"` is stable for scales $R > 10\,\Delta x$

Finally, the algorithm causes a "loss of voids" at the scales close to the smallest 
radius. Run the finder slightly below the minimum scale you want to consider, 
indicatively by a factor 1.5x.

## Memory

At every rung exodus smooths the grid from its Fourier transform, which it
keeps in memory next to the smoothed field: two grid-sized buffers, which for
a large grid are most of the run's memory (about 2 x 108 GB at $3000^3$ in
single precision, and twice that for a survey, whose randoms are smoothed
too). With `save_memory` the grid is written to a scratch file instead and
transformed again at every smoothing, so each grid takes one buffer, at the
cost of one more FFT and one read of the grid per smoothing. The catalogue is
the same, bit for bit, and a checkpoint resumes with or without it.

The scratch file is as large as the grid. It goes in the `scratch_directory`
setting, `$SIF_HOME/scratch` (`~/.sif/scratch`) by default: on a cluster,
point it at a fast filesystem with room. The file is deleted as soon as it is
created, so it goes when the run does, however that ends, and a run that
finds too little room fails before the first rung.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
run = { save_memory = true }
settings = { scratch_directory = "/ptmp/me/sif-scratch" }
```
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

For a single job, `export SIF_SCRATCH_DIRECTORY=...` does the same without
touching the configuration.

## Long runs: checkpoints and extending a catalogue

exodus saves its progress after every rung of the ladder: the voids found so
far, and how many rungs they cover. A run that stops -- a job hitting its
time limit, a node going down -- resumes from there, and returns exactly the
catalogue it would have returned uninterrupted. The checkpoint is removed
when the run completes. A checkpoint written by sif 0.4 still resumes, as
`"excursion-set"` on a CIC grid.

A run can also start from a catalogue of voids, and add to it. Running the
large radii first and the small ones later from that catalogue gives the
same voids as one run over the whole ladder, as long as consecutive radii
are no further apart than the search factor. In a survey the search box
depends on both ends of the ladder, so the two runs only match if both use
the box sized for the whole ladder.

:::::{tab-set}

::::{tab-item} sif-exodus
The checkpoint is the output's path plus `.ckpt`, so resubmitting the same
job resumes it. `run.checkpoint` (or `--checkpoint PATH`) puts it elsewhere,
and `false` (or `--no-checkpoint`) turns it off. A checkpoint from a
different run is refused before anything is read.

```lua
-- the small radii, starting from the voids of a run over the large ones
finder = { radii = ladder(10, 20, 0.05), threshold = -0.7,
  variant = "excursion-set" }
prior = "voids_large.h5"
output = "voids.h5"
```

```bash
# how far a stopped run got: rungs_done, next_radius and the voids so far
sif-inspect voids.h5.ckpt
```
::::

::::{tab-item} Python
```python
# progress goes to run.ckpt; if it already exists, the run resumes from it
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, checkpoint="run.ckpt")

# how far a stopped run got
done, info = pysif.finders.read_checkpoint("run.ckpt")
print(info["rungs_done"], "of", len(info["radii"]), "rungs,", done.n_voids, "voids")

# the small radii, starting from the voids of the large ones
voids = pysif.finders.exodus(grid, mesh, small_radii, -0.7, prior=large_voids)
```
`checkpoint=None` (the default) writes to `exodus-<hex>.ckpt` in the working
directory. A variant always checkpoints; `exodus_raw(..., checkpoint=False)`
writes nothing.
::::

::::{tab-item} C
```c
const sif_finder_exodus_extras_t extras = {
  .checkpoint = "run.ckpt", /* NULL: exodus-<hex>.ckpt */
  .prior = large_voids,     /* NULL: start from nothing */
};
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii,
  -0.7f, SIF_EXODUS_EXCURSION_SET, &extras);
```
With `extras` NULL the run checkpoints under a name of its own;
`sif_finder_exodus_raw()` with `SIF_FINDER_NO_CHECKPOINT` writes nothing.
::::

:::::

:::{note}
The `prior` voids are returned first and unchanged, except under the
`"displace"` overlap rule: there a void that grows into a smaller prior one
displaces it.
:::

## Checking files before a run

`sif-inspect FILE` says what a data file holds -- its format, metadata,
tables and columns -- and `sif-inspect --check FILE` checks it, the way
`sif-exodus --check` checks a configuration, reading all of it. It tells
what the file is from its contents, and checks three things:

1. the file is whole: sizes agree with the headers, record framing is
   intact, checksums match where the format keeps them, every file of a
   multi-file snapshot is there and the counts add up;
2. every value reads: each column is read through and its range given, and
   every field of an ASCII table is of its column's type;
3. the contents make sense: a snapshot's positions inside its box and its
   masses not negative, a catalogue's radii positive and its count what its
   header says, a checkpoint one a run could resume from.

Every problem is listed with where it is -- the line of an ASCII table, the
record and byte offset of a GADGET file, the HDU of a FITS file -- as an
error, or a warning for a file that is readable but not as it should be. It
exits with 0 when there is no error and 2 otherwise.

```bash
# an ASCII table: every row has the fields of the first, every number parses
sif-inspect --check galaxies.txt

# a GADGET snapshot, by its base name: every file, every block
sif-inspect --check snapdir_010/snap_010

# a FITS or HDF5 file: every table and dataset
sif-inspect --check randoms.fits
```

It reads the whole file, so it takes as long as reading it. `--format`
overrides the guess: `--format hdf5` checks an HDF5 GADGET snapshot as a
plain HDF5 file.

On a configuration, `sif-exodus --check --deep` reads the inputs as the run
would, before anything is computed. Every bad row of an ASCII input is
listed, instead of the run stopping at the first. A simulation's input also gets its ranges
reported, and positions that are not finite are flagged:

```bash
sif-exodus --check --deep exodus.lua
```
