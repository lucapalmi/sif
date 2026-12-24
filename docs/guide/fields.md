# Fields, Grids, and Meshes

Handling tracers

Fields, grids, and meshes are the three data structures used by **sif** to
interact with tracers. Fields store their positions and, optionally, their
velocities; grids condense the information of a field into an array of cells,
usually containing the tracer density or density contrast; meshes are
used to store the tracer positions in a way that is optimised for spatial 
queries.

## Fields

Fields are represented by a structure (`sif_field_t`, `pysif.Field`) that
contains the following data:

- Particle positions, in Cartesian or sky coordinates
- Particle velocities, optional
- Particle weights, optional

The arrays can be accessed directly from the structure. In Python, `x`, `y`,
`z`, `vx`, `vy`, `vz` and `weights` are read-only views (`None` if absent); on
the sky, `x`, `y`, `z` hold RA, Dec and redshift. `to_numpy()` returns a copy of
the whole field as a `(N, k)` array. In C, they are members of `sif_field_t`
(`NULL` if absent).

:::::{tab-set}

::::{tab-item} Python
```python
print(field.n_particles, field.units)  # 'cartesian' or 'sky'
print(field.x[0], field.y[0], field.z[0])

if field.has_weights:
    print(field.weights.mean())

table = field.to_numpy()  # columns x, y, z, [vx, vy, vz], [w]
```
::::

::::{tab-item} C
```c
#include "sif/structures/field.h"
#include <inttypes.h> /* PRIu64 */

const bool sky = field->units == SIF_COORDINATES_SKY;
printf("%" PRIu64 " particles, %s\n", field->n_particles,
  sky ? "sky" : "cartesian");

for (uint64_t i = 0; i < field->n_particles; i++) {
  printf("%g %g %g", field->x[i], field->y[i], field->z[i]);
  if (field->weights) /* NULL if absent */
    printf(" %g", field->weights[i]);
  printf("\n");
}
```
::::

:::::

:::{admonition} Views block changes
:class: note
While a view of a field is stored in a variable, anything that moves or frees
its arrays (`ChainMesh(..., consume_field=True)`, `Field.sort_morton()`) raises
a `BufferError`. Copy the view (`np.array(field.x)`) or `del` it first. Views
used on the spot, like `field.x.max()`, are not a problem. The same holds for
[grids](#grids), whose cells the finders free and restore while they run.
:::

### Reading and writing

Fields can be read from the following formats:

- **.xfield**, sif's own format: the fastest to read, and the only one fields
  are written to. It can be read back by builds of the same precision.
- **ASCII** tables, described by a format string that names the columns in
  order: `x y z` or `ra dec z`, `vx vy vz`, `w`, and `*` for a column to skip.
- **Binary** tables, described in the same way; `*8` skips 8 bytes.
- **GADGET** snapshots (formats 1, 2 and HDF5), one particle type at a time,
  from all of their files. Positions and box length are converted to Mpc/h.
- **HDF5** datasets of any layout, given by name, from one or more files.
- **FITS** tables, with columns given by name or as expressions; `where`
  filters the rows.

Only .xfield files and GADGET snapshots store the box length.
HDF5 and FITS require the optional modules (see
[Installation](../installation.md)).

:::::{tab-set}

::::{tab-item} Python
```python
# .xfield
pysif.io.write_field("tracers.xfield", box_length, field.x, field.y, field.z,
                     weights=field.weights)
field = pysif.io.read_field("tracers.xfield")
box_length = pysif.io.read_field_header("tracers.xfield")["box_length"]

# ASCII: comma-separated, one header line, ID first
field = pysif.io.read_field_ascii("halos.csv", format="* x y z w",
                                  delimiter=",", skip_lines=1)

# binary: a 16-byte header, then rows of a 64-bit ID and x, y, z, w
field = pysif.io.read_field_binary("halos.bin", format="*8 x y z w",
                                   layout="rows", precision="float64",
                                   header_bytes=16)

# GADGET: dark matter, positions in kpc/h in the file
field, box_length = pysif.io.read_gadget("snapdir_010/snap_010", ptype=1,
                                         length="kpc")

# HDF5: kpc/h to Mpc/h
field = pysif.io.read_hdf5(["snap_099.0.hdf5", "snap_099.1.hdf5"],
                           x="PartType1/Coordinates[0]",
                           y="PartType1/Coordinates[1]",
                           z="PartType1/Coordinates[2]", length_scale=1e-3)

# FITS: sky coordinates
field = pysif.io.read_fits("galaxies.fits", ra="RA", dec="DEC", z="Z",
                           w="WEIGHT_SYSTOT * WEIGHT_CP",
                           where="Z > 0.43 && Z < 0.7")
```
::::

::::{tab-item} C
```c
#include "sif/io/field_io.h"
#include "sif/io/fits_io.h"
#include "sif/io/gadget_io.h"
#include "sif/io/hdf5_io.h"

/* .xfield */
if (sif_field_write("tracers.xfield", field, box_length) != SIF_OK)
  goto done;
field = sif_field_read("tracers.xfield", &box_length);

/* ASCII: comma-separated, one header line, ID first */
field = sif_field_read_ascii("halos.csv", "* x y z w", ',', 1);

/* binary: a 16-byte header, then rows of a 64-bit ID and x, y, z, w */
field = sif_field_read_binary("halos.bin", "*8 x y z w",
  SIF_BINARY_ROWS, SIF_BINARY_FLOAT64, SIF_BINARY_NATIVE, 16);

/* GADGET: dark matter, positions in kpc/h in the file; every particle (1.0) */
field = sif_field_read_gadget("snapdir_010/snap_010", SIF_GADGET_FORMAT_AUTO,
  SIF_GADGET_PTYPE_1, SIF_GADGET_VELOCITY_SKIP, SIF_GADGET_MASS_SKIP,
  SIF_GADGET_LENGTH_KPC, 1.0, 0, &box_length);

/* HDF5: kpc/h to Mpc/h; unset columns are not read */
const char* snapshot[] = {"snap_099.0.hdf5", "snap_099.1.hdf5"};
const sif_field_columns_t positions = {
  .x = "PartType1/Coordinates[0]",
  .y = "PartType1/Coordinates[1]",
  .z = "PartType1/Coordinates[2]",
};
field = sif_field_read_hdf5(snapshot, 2, &positions, 1e-3, 1.0, 0);

/* FITS: sky coordinates, from the first table (NULL) */
const char* survey[] = {"galaxies.fits"};
const sif_field_columns_t sky = {
  .ra = "RA", .dec = "DEC", .z = "Z", .w = "WEIGHT_SYSTOT * WEIGHT_CP"};
field = sif_field_read_fits(
  survey, 1, NULL, &sky, "Z > 0.43 && Z < 0.7", 1.0, 0);
```
Readers return `NULL` on failure; the fields are released with
`sif_field_free()`.
::::

::::{tab-item} sif-exodus
```lua
-- .xfield
input = { path = "tracers.xfield" }

-- ASCII
input = { path = "halos.csv", format = "ascii", columns = "* x y z w",
          delimiter = ",", skip_header = 1, box_length = 1000 }

-- binary
input = { path = "halos.bin", format = "binary", columns = "*8 x y z w",
          layout = "rows", precision = "float64", header_bytes = 16,
          box_length = 1000 }

-- GADGET
input = { path = "snapdir_010/snap_010", format = "gadget", ptype = 1,
          length = "kpc" }

-- HDF5
input = {
  path = { "snap_099.0.hdf5", "snap_099.1.hdf5" },
  format = "hdf5",
  columns = { x = "PartType1/Coordinates[0]", y = "PartType1/Coordinates[1]",
              z = "PartType1/Coordinates[2]" },
  length_scale = 1e-3,
  box_length = 205,
}

-- FITS, for a survey: the same for input.random
input = {
  data = {
    path = "galaxies.fits",
    format = "fits",
    columns = { ra = "RA", dec = "DEC", z = "Z",
                w = "WEIGHT_SYSTOT * WEIGHT_CP" },
    where = "Z > 0.43 && Z < 0.7",
  },
  random = { --[[ ... ]] },
}
```
::::

:::::

GADGET, HDF5 and FITS readers can also keep a random subsample of the particles,
given a `fraction` in (0, 1] and a `seed`.

### Fields from arrays

A field can also be constructed from arrays. Fields always own their arrays, so
the data are copied in them.

:::::{tab-set}

::::{tab-item} Python
```python
# arrays of dtype pysif.real are not converted
field = pysif.field_from_numpy(x, y, z, weights=mass)  # vx, vy, vz optional
survey = pysif.field_from_numpy(ra=ra, dec=dec, z=redshift)
```
::::

::::{tab-item} C
```c
#include "sif/structures/field.h"

field = sif_field_alloc(n);
if (!field)
  goto done;

/* copy arrays in ... */
if (sif_field_assign_positions(field, x, y, z) != SIF_OK ||
    sif_field_assign_weights(field, w) != SIF_OK)
  goto done;

/* ... or write into the field */
if (sif_field_reserve_positions(field) != SIF_OK)
  goto done;
for (uint64_t i = 0; i < n; i++) {
  field->x[i] = xyz[3 * i];
  field->y[i] = xyz[3 * i + 1];
  field->z[i] = xyz[3 * i + 2];
}

field->units = SIF_COORDINATES_SKY; /* sky coordinates */
```
::::

:::::

sif-exodus can only read files: write the field to file first.

## Grids

Grids are represented by a structure (`sif_grid_t`, `pysif.Grid`) that contains
the following data:

- The cell values
- What they are (`content`): a density or a density contrast
- The number of cells per side, the box length and the cell length
- The mass-assignment scheme, and whether the grid is interlaced

In Python, `values` is a read-only view of the cells, with shape
`(n_cells, n_cells, n_cells)` and indexed `[ix, iy, iz]`; `to_numpy()` returns a
copy. In C, `values` is a one-dimensional array, with $z$ running fastest.

:::::{tab-set}

::::{tab-item} Python
```python
print(grid.n_cells, grid.box_length, grid.cell_length)
print(grid.content)                      # 'density', 'density-contrast' or None
print(grid.assignment, grid.interlaced)  # e.g. 'cic', False

print(grid.values[1, 2, 3], grid.values.std())
```
::::

::::{tab-item} C
```c
#include "sif/structures/grid.h"

printf("%u %g %g\n", grid->n_cells, grid->box_length, grid->cell_length);

const bool contrast = grid->content == SIF_GRID_DENSITY_CONTRAST;
const bool cic = grid->assignment == SIF_ASSIGNMENT_CIC;

/* the cell (ix, iy, iz) */
const uint64_t n = grid->n_cells;
printf("%g\n", grid->values[(ix * n + iy) * n + iz]);
```
::::

:::::

### Grids from a field

The particles of a field are assigned to a grid by spreading each of them over
1 to 4 cells per axis:

| Scheme | Cells per axis | |
|---|---|---|
| NGP | 1 | nearest grid point |
| CIC | 2 | cloud-in-cell, the default |
| TSC | 3 | triangular-shaped cloud |
| PCS | 4 | piecewise cubic spline |

Higher orders alias less, at the cost of touching more cells. **Interlacing**
deposits a second time, shifted by half a cell, and averages the two, which
cancels the leading aliases. 

The result of an assignment is a density. The finders need the density contrast
on periodic boxes, and the density itself on surveys.

:::::{tab-set}

::::{tab-item} Python
```python
grid = pysif.Grid(n_cells=512, box_length=box_length)
grid.assign(field, "tsc", interlace=True)
grid.to_density_contrast()
```
::::

::::{tab-item} C
```c
#include "sif/structures/grid.h"

sif_grid_t* grid = sif_grid_alloc(512, (sif_real)box_length);
if (!grid ||
    sif_grid_assign(grid, field, SIF_ASSIGNMENT_TSC, SIF_GRID_INTERLACE) !=
      SIF_OK ||
    sif_grid_to_density_contrast(grid) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
grid = { n_cells = 512, assignment = "tsc", interlace = true }
```
::::

:::::

:::{admonition} Domain of the assignment
:class: note
Positions must be inside the box, in `[0, box_length)`, and a particle out
of this interval blocks the assignment.
:::


### Grids from arrays

A grid can also be built from values computed elsewhere. `content` says what they
are, and `assignment` the scheme they were assigned with, if any.

:::::{tab-set}

::::{tab-item} Python
```python
# delta has shape (n, n, n), indexed [ix, iy, iz]
grid = pysif.grid_from_numpy(delta, box_length, content="density-contrast",
                             assignment="cic")
```
::::

::::{tab-item} C
```c
#include "sif/structures/grid.h"

sif_grid_t* grid = sif_grid_alloc(n, (sif_real)box_length);
if (!grid)
  goto done;
for (uint64_t i = 0; i < grid->total_cells; i++)
  grid->values[i] = delta[i]; /* z fastest */

grid->content = SIF_GRID_DENSITY_CONTRAST;
grid->assignment = SIF_ASSIGNMENT_CIC;
```
::::

:::::

:::{admonition} Values that do not come from particles
:class: warning
Exodus corrects the grid for its assignment scheme, and a grid without one is
treated as CIC. If the values were not assigned from particles, pass 
`deconvolution="none"` to the finder.
:::

## Meshes

Chain meshes are represented by a structure (`sif_chain_mesh_t`,
`pysif.ChainMesh`) that contains the following data:

- The particle positions, velocities and weights, sorted by cell
- The index at which each cell starts (`cell_offsets`)
- The index of each particle in the original field (`original_indices`),
  optional
- The number of cells per side, the box length and the cell length

Cells are ordered with $z$ running fastest, and the particles of
each cell are contiguous. In Python, the arrays are read-only views.

:::::{tab-set}

::::{tab-item} Python
```python
# the particles in the cell (ix, iy, iz)
c = (ix * mesh.n_cells + iy) * mesh.n_cells + iz
start, end = mesh.cell_offsets[c], mesh.cell_offsets[c + 1]
print(mesh.x[start:end], mesh.y[start:end], mesh.z[start:end])
```
::::

::::{tab-item} C
```c
#include "sif/structures/chain_mesh.h"

/* the particles in the cell (ix, iy, iz) */
const uint64_t n = mesh->n_cells;
const uint64_t c = (ix * n + iy) * n + iz;
for (uint64_t i = mesh->cell_offsets[c]; i < mesh->cell_offsets[c + 1]; i++)
  printf("%g %g %g\n", mesh->x[i], mesh->y[i], mesh->z[i]);
```
::::

:::::

### Meshes from a field

A mesh is built from a field, whose particles are sorted across the cells.
`suggest_mesh_cells()` returns a good number for the finders, and 
`profiles_suggest_mesh_cells()` for the void profiles.

To save memory, a mesh can drop the original indices, which the finders and the
profiles don't use, and consume the field, taking over its memory. The field is
left empty, so the grid must be assigned first.

:::::{tab-set}

::::{tab-item} Python
```python
n_cells = pysif.finders.suggest_mesh_cells(field.n_particles, box_length,
                                           radii.max())
mesh = pysif.ChainMesh(n_cells=n_cells, box_length=box_length, field=field,
                       drop_indices=True, consume_field=True)
```
::::

::::{tab-item} C
```c
#include "sif/finder/exodus_finder.h"
#include "sif/structures/chain_mesh.h"

const uint32_t n_cells =
  sif_finder_suggest_mesh_cells(field->n_particles, box_length, r_max, 0);

/* or sif_chain_mesh_alloc(), to keep the field */
sif_chain_mesh_t* mesh = sif_chain_mesh_alloc_consume(
  n_cells, (sif_real)box_length, field, SIF_MESH_DROP_INDICES);
if (!mesh)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
mesh = { n_cells = "auto" }
```
::::

:::::

## Surveys

(sky-coordinates)=
### Sky coordinates

Fields read with `ra`, `dec`, `z` are marked as sky, and grids, chain meshes
and `translate` refuse them until they are converted to comoving Cartesian
positions: w0waCDM, observer at the origin, Mpc/h. the
cosmology is flat unless `Omega_k` is given. An out-of-range coordinate leaves
the field unchanged.

A survey has two fields, the galaxies (`data`) and the randoms, converted with
the same cosmology.

:::::{tab-set}

::::{tab-item} Python
```python
cosmology = dict(Omega_m=0.31, w0=-1.0, wa=0.0)
data.convert_sky_coordinates(cosmology)
randoms.convert_sky_coordinates(cosmology)
```
::::

::::{tab-item} C
```c
#include "sif/model/cosmology.h"

const sif_cosmology_t cosmology = {
  .Omega_m = 0.31, .Omega_k = 0.0, .Omega_r = 0.0, .w0 = -1.0, .wa = 0.0};
if (sif_field_convert_sky_coordinates(data, &cosmology) != SIF_OK ||
    sif_field_convert_sky_coordinates(randoms, &cosmology) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  coordinates = "sky",             -- default; "cartesian" for x, y, z
  cosmology = { Omega_m = 0.31 },  -- flat unless Omega_k is given
  data = { --[[ ... ]] },
  random = { --[[ ... ]] },
}
```
::::

:::::

Surveys already in comoving Cartesian coordinates, observer at the origin, are
read with `x`, `y`, `z` as they are.

(preparing-a-survey)=
### Shifting

Exodus on a survey needs a padded box, and the `survey_box` function computes
its length and offset from the data, the randoms and the radii, for any grid 
with cells no larger than the smallest radius. Shift the data and randoms by 
the offset, and pass the same offset to `exodus_survey`.
It is suggested to give the data as well as the randoms, so that the padding is
checked around both.

:::::{tab-set}

::::{tab-item} Python
```python
offset, box_length = pysif.finders.survey_box(data=data, randoms=randoms,
                                              radii=radii)
data.translate(offset)
randoms.translate(offset)
# ... grids, chain meshes, then exodus_survey(..., offset, ...)
```
::::

::::{tab-item} C
```c
#include "sif/finder/exodus_finder.h"

sif_real offset[3], box;
if (sif_finder_exodus_survey_box(
      data, randoms, radii, n_radii, offset, &box) != SIF_OK ||
    sif_field_translate(data, offset) != SIF_OK ||
    sif_field_translate(randoms, offset) != SIF_OK)
  goto done;
/* ... grids, chain meshes, then sif_finder_exodus_survey(..., offset, ...) */
```
::::

::::{tab-item} sif-exodus
Automatic in survey mode.
::::

:::::

(cosmology)=
### Cosmology

In Python a cosmology is a dictionary, and in `sif-exodus` a table with the same
names. It is passed whole to every function that needs one, which reads the
parameters it uses and ignores the others: the same dictionary converts the
coordinates, computes a [power spectrum](./power_spectra.md) and predicts a
[size function](./models.md). Unknown names are refused.

- `Omega_m`, `Omega_b`, `Omega_cdm`, `Omega_k`, `Omega_r` are fractions of the
  critical density today; `omega_m`, `omega_b`, ... are the physical densities
  $\omega_i = \Omega_i h^2$, and need `h`. If a density is given in both forms they
  must agree within 0.1%, and the physical one is used.
- `Omega_m` is the total matter, massive neutrinos (`m_nu`) included. Any two of
  `m`, `b` and `cdm` give the third.
- Dark energy closes the sum of the densities, so it is not a parameter. By
  default `Omega_k` and `Omega_r` are 0, `w0` is -1 and `wa` is 0.
