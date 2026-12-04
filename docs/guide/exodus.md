# The exodus finder

An efficient, spherical void-finding algorithm that works on both surveys and
simulations.

## Adopted definition of void

A sphere with centre $\mathbf{q}$ and radius $R$ is a void if:

1. $\mathbf{q}$ is not inside a larger void (the overlap fraction sets how much two voids
   may share);
2. $\mathbf{q}$ is a minimum of the density field smoothed at $R$;
3. $R$ is the largest scale at which the contrast inside the sphere of radius $R$
   about $\mathbf{q}$ crosses the threshold.

## Algorithm description

exodus walks a ladder of radii, largest first. At each rung it smooths the
grid with a top-hat of that radius, takes candidates below the threshold,
grows each candidate's radius on the tracers until the enclosed contrast
crosses the threshold (point 3), and accepts it if it does not overlap a void
already found (point 1).

## The variants

exodus comes in three variants, which are simply configurations of the
algorithm that follow different definitions of void:

| Variant | Candidates | Centre | Overlap |
|---|---|---|---|
| `"excursion-set"` (default) | every cell below the threshold | its grid node | 0 | 
| `"excursion-peak"` | local minima of the rung's field | their grid node | 1 |
| `"lagrangian-overlap"` | every cell below the threshold | its grid node | 0, on the Lagrangian radii |

With `"excursion-set"`, each cell below threshold is a candidate, and voids 
follow a strict, non-overlapping rule. This configuration follows the same
definition adopted by the finder of [Pylians3](https://pylians3.readthedocs.io/en/master/index.html)

`"excursion-peak"` follows a slightly different definition of void, where
a cell below threshold is a candidate only if it's a strict minimum of the 
field. Also, voids can overlap up to their centres: a candidate is refused if
its centre falls inside a larger void, and a void that grows past its rung
displaces the smaller ones whose centres it then covers. It also follows a crossing past a rung's reach instead of
refusing the candidate. It runs on periodic boxes only, for now.

`"lagrangian-overlap"` is `"excursion-set"` with the overlap tested on each
void's Lagrangian radius, $R_L = R\,(1+\delta)^{1/3}$ with $\delta$ the
threshold: the size of the void's mass at the mean density. The overlap fraction,
the masked cells and the exact radius check all use $R_L$, but the catalogue
keeps $R$, so its spheres can overlap.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
finder = {
  radii = ladder(10, 40, 0.05),
  threshold = -0.7,
  variant = "excursion-peak",
}
```
::::

::::{tab-item} Python
```python
voids = pysif.finders.exodus(grid, mesh, radii, -0.7, variant="excursion-peak")
```
::::

::::{tab-item} C
```c
sif_catalogue_t* voids = sif_finder_exodus(grid, mesh, radii, n_radii, -0.7f,
  SIF_EXODUS_EXCURSION_PEAK, NULL);
```
::::

:::::

## The settings

A variant is just a preset of the finder's settings. Any other combination can
be run with the raw finder, which takes each setting separately; apart from
`"max-volume"` (see below), each one goes with any value of the others.

| Setting | Values (default first) | What it decides |
|---|---|---|
| `seeds` | `"cells"`, `"minima"` | which points are candidates |
| `refine_centres` | `"none"`, `"gaussian"`, `"tracers"`, `"hill"` | where a candidate is centred |
| `extend_reach` | off, on | whether a crossing past a rung's reach is measured |
| `overlap_rule` | `"refuse"`, `"displace"`, `"max-volume"` | what a collision between voids decides |
| `overlap_fraction` | 0 to 1, default 0 | how much two voids may overlap |
| `overlap_radius` | `"eulerian"`, `"lagrangian"` | the radii the overlap is tested on |
| `ordering` | `"legacy"`, `"fast"` | the order of equally deep candidates |
| `search_factor` | 1.5; 1.25, 1.75, 2 | how far past a rung the crossing is searched |
| `deconvolution` | `"full"`, `"aliasing"`, `"none"` | how the assignment window is undone |

### Candidates and centres

`seeds` picks the candidates of a rung: every cell below the threshold
(`"cells"`), or only the local minima of the smoothed field (`"minima"`).

`refine_centres` then places them:

- `"none"`: on their grid nodes.
- `"gaussian"`: the minima are found on the rung's field smoothed by a further
  Gaussian of 0.15 times the rung's radius, and placed between the nodes. It
  costs one more FFT per rung. With `seeds="cells"`, the other cells stay on
  their nodes.
- `"tracers"`: centres sit on tracers. With `seeds="cells"` the candidates are
  the tracers below the threshold; with `"minima"` each minimum moves to its
  nearest tracer. Tracers avoid the centres of voids, so voids are lost.
- `"hill"`: placed as with `"gaussian"`, then moved to where the void's radius
  is largest nearby. A centre that would move by more than half its radius
  stays where it was. It is much slower, above all with `seeds="cells"`, and
  does not take weighted tracers, for now.

The threshold is always tested on the top-hat smoothing alone.

### Overlaps

Two voids collide when their centres are closer than
$R_1 + R_2 - f\,\min(R_1, R_2)$, with $f$ the `overlap_fraction`: 0 forbids any
overlap, 1 lets the smaller void's centre reach the edge of the larger. With
`overlap_radius="lagrangian"` the radii in this test are the Lagrangian ones.

`overlap_rule` says what a collision does:

- `"refuse"`: the candidate is refused.
- `"displace"`: a candidate that collides at its rung's radius is refused.
  Once grown, it is refused only by a void at least as large, and displaces the
  smaller ones it collides with. A void can grow past its rung, so those may
  come from the same rung or from an earlier one, or from the `prior` catalogue
  a run was started from.
- `"max-volume"`: of the candidates of a rung that collide with each other, the
  set with the most volume (the sum of $R^3$) is kept. Voids of earlier rungs
  stay. Each cluster of colliding candidates is solved exactly up to 24 of
  them, and approximately beyond. It needs `seeds="minima"` and
  `overlap_fraction=0`.

### Search and ordering

A candidate's radius is searched up to `search_factor` times the rung, and at
least up to the rung above. A crossing further out refuses the candidate, unless
`extend_reach` is on, which follows it up to the reach of the first rung.

Candidates are taken deepest first. `ordering` only concerns those of equal
depth: `"legacy"` reproduces the catalogues of earlier versions, while
`"fast"` orders them by position with a parallel radix sort, which is much
quicker on millions of candidates.

`deconvolution` undoes the window the particles were assigned to the grid with,
before smoothing: `"full"` divides it out, `"aliasing"` also allows for the
power folded back from above the Nyquist frequency, and `"none"` keeps it.

### Surveys

On a survey, only `seeds="cells"` on their nodes with the `"refuse"` rule is
available for now: `refine_centres`, `extend_reach` and the other overlap rules
are for periodic boxes. `"excursion-set"` and `"lagrangian-overlap"` run on a
survey, `"excursion-peak"` does not.

### Changing the settings

In **sif-exodus**, `finder.exodus_params` overrides the settings of the
variant, or sets all of them on its own, starting from the default variant. At
least one of `finder.variant` and `finder.exodus_params` is required.

:::::{tab-set}

::::{tab-item} sif-exodus
```lua
finder = {
  radii = ladder(10, 40, 0.05),
  threshold = -0.7,
  variant = "excursion-peak",
  exodus_params = { overlap_fraction = 0.5 },
}
```
::::

::::{tab-item} Python
```python
voids = pysif.finders.exodus_raw(grid, mesh, radii, -0.7, overlap_fraction=0.5,
                                 seeds="minima", refine_centres="gaussian",
                                 extend_reach=True, overlap_rule="displace")
```
::::

::::{tab-item} C
```c
sif_catalogue_t* voids = sif_finder_exodus_raw(grid, mesh, radii, n_radii,
  -0.7f, 0.5f,
  SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_GAUSSIAN |
    SIF_FINDER_EXTEND_REACH | SIF_FINDER_OVERLAP_DISPLACE,
  NULL);
```

The other settings are the `SIF_FINDER_*` options of
`sif/core/macros.h`.
::::

:::::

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
- `"excursion-peak"` puts its centres on nodes, like `"excursion-set"`; set
  `refine_centres = "gaussian"` to place them between the nodes, which
  makes it stable from $R \approx 6\,\Delta x$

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
  SIF_EXODUS_EXCURSION_PEAK, &extras);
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
  variant = "excursion-peak" }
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
  -0.7f, SIF_EXODUS_EXCURSION_PEAK, &extras);
```
With `extras` NULL the run checkpoints under a name of its own;
`sif_finder_exodus_raw()` with `SIF_FINDER_NO_CHECKPOINT` writes nothing.
::::

:::::

:::{note}
The `prior` voids are returned first and unchanged, except under the
`"displace"` overlap rule, which `"excursion-peak"` uses: there a void that
grows into a smaller prior one displaces it.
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
