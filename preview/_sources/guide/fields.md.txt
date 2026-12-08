# Fields

Load particles from any source and get them ready for a grid or a chain mesh.

## Contents

| Member | Holds |
|---|---|
| `x` `y` `z` | Cartesian positions, or [sky coordinates](#sky-coordinates); see `units` |
| `vx` `vy` `vz` | optional; used by the velocity profiles |
| `w` | optional weights; equal weights if absent |

The field always owns its arrays: readers and array constructors copy the data
in.

## Reading from files

| Format | Python (`pysif.io`) | C | sif-exodus `format` | Box length |
| --- | --- | --- | --- | --- |
| `.xfield` | `read_field` | `sif_field_read` | `"xfield"` | in the file |
| GADGET snapshot | `read_gadget` | `sif_field_read_gadget` | `"gadget"` | in the file |
| HDF5 (any) | `read_hdf5` | `sif_field_read_hdf5` | `"hdf5"` | yours to give |
| FITS table | `read_fits` | `sif_field_read_fits` | `"fits"` | yours to give |
| ASCII table | `read_field_ascii` | `sif_field_read_ascii` | `"ascii"` | yours to give |
| Raw binary | `read_field_binary` | `sif_field_read_binary` | `"binary"` | yours to give |

The box length matters only for a simulation box; a survey gets
[a box of its own](#preparing-a-survey). In sif-exodus, `input.box_length`
overrides the file's.

C readers return `NULL` on failure, with the reason in the log; Python readers
raise. In the C snippets, `field` is a `sif_field_t*` released with
`sif_field_free()`, `box_length` a `double`, and `goto done` jumps to the
cleanup.

### .xfield files

sif's own format: a 64-byte header (box length, which columns, checksum), then
the arrays as they sit in memory. The fastest to read, for data read many times.
Portable between builds of the same byte order and precision.

:::::{tab-set}

::::{tab-item} Python
```python
header = pysif.io.read_field_header("tracers.xfield")  # no particles read
box_length = header["box_length"]

field = pysif.io.read_field("tracers.xfield")  # wrap=True folds into the box

# writing: weights and velocities only if given
pysif.io.write_field("tracers.xfield", box_length,
                     field.x, field.y, field.z, weights=field.weights)
```
::::

::::{tab-item} C
```c
#include "sif/io/field_io.h"

field = sif_field_read("tracers.xfield", &box_length); /* NULL: skip it */
if (!field)
  goto done;

/* writing: weights and velocities only if the field has them */
if (sif_field_write("tracers.xfield", field, box_length) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = { path = "tracers.xfield" }  -- the extension tells the format
```
::::

:::::

### GADGET snapshots

Binary formats 1 and 2, and HDF5 (format 3, with a build with HDF5). A
multi-file snapshot is read as one from any of its files or its base name
(`snap_010` for `snap_010.0`, `snap_010.1`, ..., also in `snapdir_010/`).

One particle type per read. The length unit is required: `kpc` (kpc/h), `mpc`
(Mpc/h), or `auto` for HDF5. Positions and box length come out in Mpc/h.

:::::{tab-set}

::::{tab-item} Python
```python
pysif.io.inspect_gadget("snapdir_010/snap_010")          # prints the header
header = pysif.io.gadget_header("snapdir_010/snap_010")  # the same, as a dict

field, box_length = pysif.io.read_gadget(
    "snapdir_010/snap_010",
    ptype=1,
    velocities="peculiar",  # None | "raw" (u = v / sqrt(a)) | "peculiar"
    masses=False,           # True: per-particle masses as weights
    length="kpc",
)
```
::::

::::{tab-item} C
```c
#include "sif/io/gadget_io.h"

sif_gadget_inspect("snapdir_010/snap_010"); /* header, to stdout */

/* ..., subsampling fraction, seed, box length (Mpc/h) out */
field = sif_field_read_gadget("snapdir_010/snap_010",
  SIF_GADGET_FORMAT_AUTO, SIF_GADGET_PTYPE_1, SIF_GADGET_VELOCITY_PECULIAR,
  SIF_GADGET_MASS_SKIP, SIF_GADGET_LENGTH_KPC, 1.0, 0, &box_length);
if (!field)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  path = "snapdir_010/snap_010",
  format = "gadget",
  snapformat = "auto",  -- 1 | 2 | 3 (HDF5) | "auto"
  ptype = 1,
  length = "kpc",       -- kpc | mpc | auto (HDF5 only)
  masses = false,       -- true: particle masses as weights
}
```
sif-exodus never reads velocities.
::::

:::::

### HDF5 files

Any HDF5 layout, from one or several files. Name the dataset for each column;
`length_scale` converts the positions to Mpc/h. Needs a build with HDF5.

:::::{tab-set}

::::{tab-item} Python
```python
files = ["snap_099.0.hdf5", "snap_099.1.hdf5"]
field = pysif.io.read_hdf5(
    files,
    x="PartType1/Coordinates[0]",
    y="PartType1/Coordinates[1]",
    z="PartType1/Coordinates[2]",
    length_scale=1e-3,  # kpc/h -> Mpc/h
)
box_length = 205.0

halos = pysif.io.read_hdf5("halos.hdf5", x="pos_x", y="pos_y", z="pos_z", w="mass")
```
::::

::::{tab-item} C
```c
#include "sif/io/hdf5_io.h"

const char* files[] = {"snap_099.0.hdf5", "snap_099.1.hdf5"};
const sif_field_columns_t columns = { /* unset columns are not read */
  .x = "PartType1/Coordinates[0]",
  .y = "PartType1/Coordinates[1]",
  .z = "PartType1/Coordinates[2]",
};
/* ..., length scale, subsampling fraction, seed */
field = sif_field_read_hdf5(files, 2, &columns, 1e-3, 1.0, 0);
box_length = 205.0;
if (!field)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  path = { "snap_099.0.hdf5", "snap_099.1.hdf5" },
  format = "hdf5",
  columns = {
    x = "PartType1/Coordinates[0]",
    y = "PartType1/Coordinates[1]",
    z = "PartType1/Coordinates[2]",
  },
  length_scale = 1e-3,
  box_length = 205,
}
```
::::

:::::

### FITS tables

- A column is a name or a cfitsio expression: `"WEIGHT_SYSTOT * WEIGHT_CP"`,
  `"POS[1]"` for a vector element.
- `ra`, `dec`, `z` instead of `x`, `y`, `z` read [sky coordinates](#sky-coordinates).
- `where` filters rows before reading; `hdu` picks the table by extension
  number or `EXTNAME` (default: the first table); several files read as one
  table.
- NaN or null values in the selected rows are an error: exclude them with
  `where` (e.g. `"!ISNULL(Z)"`).

Needs a build with cfitsio.

:::::{tab-set}

::::{tab-item} Python
```python
pysif.io.inspect_fits("galaxies_NGC.fits")  # tables and columns

galaxies = pysif.io.read_fits(
    ["galaxies_NGC.fits", "galaxies_SGC.fits"],
    ra="RA", dec="DEC", z="Z",
    w="WEIGHT_SYSTOT * WEIGHT_CP",
    where="Z > 0.43 && Z < 0.7",
)

mock = pysif.io.read_fits("mock.fits", x="POS[1]", y="POS[2]", z="POS[3]",
                          hdu="MOCK")
```
::::

::::{tab-item} C
```c
#include "sif/io/fits_io.h"

sif_fits_inspect("galaxies_NGC.fits"); /* tables and columns */

const char* files[] = {"galaxies_NGC.fits", "galaxies_SGC.fits"};
const sif_field_columns_t columns = {
  .ra = "RA", .dec = "DEC", .z = "Z", .w = "WEIGHT_SYSTOT * WEIGHT_CP"};
/* files, count, hdu (NULL: first table), columns, filter, fraction, seed */
field = sif_field_read_fits(
  files, 2, NULL, &columns, "Z > 0.43 && Z < 0.7", 1.0, 0);
if (!field)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
-- survey: input.data or input.random, on the sky
data = {
  path = { "galaxies_NGC.fits", "galaxies_SGC.fits" },
  format = "fits",
  columns = { ra = "RA", dec = "DEC", z = "Z", w = "WEIGHT_SYSTOT * WEIGHT_CP" },
  where = "Z > 0.43 && Z < 0.7",
}

-- box, Cartesian
input = {
  path = "mock.fits",
  columns = { x = "POS[1]", y = "POS[2]", z = "POS[3]" },
  hdu = "MOCK",
  box_length = 1000,
}
```
::::

:::::

### ASCII tables

A format string names the columns in order:

| Name | Column |
| --- | --- |
| `x` `y` `z` | positions |
| `ra` `dec` `z` | sky coordinates (degrees, redshift) |
| `vx` `vy` `vz` | velocities |
| `w` | weight |
| `*` | skipped |

Case and separators don't matter: `"x y z * w"`, `"x,y,z,*,w"` and `"xyz*w"`
are the same. Blank lines and lines starting with `#` or `;` are skipped; a
malformed row is an error with its line number.

:::::{tab-set}

::::{tab-item} Python
```python
# comma-separated, one header line, ID first
field = pysif.io.read_field_ascii("halos.csv", format="* x y z w",
                                  delimiter=",", skip_lines=1)
```
::::

::::{tab-item} C
```c
#include "sif/io/field_io.h"

/* format, delimiter (' ': any whitespace), header lines to skip */
field = sif_field_read_ascii("halos.csv", "* x y z w", ',', 1);
if (!field)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  path = "halos.csv",
  format = "ascii",
  columns = "* x y z w",
  delimiter = ",",
  skip_header = 1,
  box_length = 1000,
}
```
::::

:::::

### Raw binary files

Give the layout; the particle count follows from the file size.

| Setting | Values |
|---|---|
| columns | as for ASCII; `*N` skips `N` bytes (`*8` for a 64-bit ID) |
| layout | `rows` (`x0 y0 z0 x1 ...`) or `blocks` (`x0 x1 ... y0 y1 ...`) |
| precision | `float32` or `float64` |
| byte order | `native`, `little` or `big` |
| header | bytes to skip |

:::::{tab-set}

::::{tab-item} Python
```python
# 16-byte header, then rows of a 64-bit ID and x, y, z, w in float64
field = pysif.io.read_field_binary(
    "halos.bin", format="*8 x y z w", layout="rows",
    precision="float64", byteorder="little", header_bytes=16,
)
```
::::

::::{tab-item} C
```c
#include "sif/io/field_io.h"

field = sif_field_read_binary("halos.bin", "*8 x y z w",
  SIF_BINARY_ROWS, SIF_BINARY_FLOAT64, SIF_BINARY_LITTLE, 16);
if (!field)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  path = "halos.bin",
  format = "binary",
  columns = "*8 x y z w",
  layout = "rows",
  precision = "float64",  -- required
  endian = "little",
  header_bytes = 16,
  box_length = 1000,
}
```
::::

:::::

#### Columns from several files

Binary and ASCII readers can add columns to an existing field. The particles
must be in the same order in every file.

:::::{tab-set}

::::{tab-item} Python
```python
field = pysif.io.read_field_binary("positions.bin", format="x y z", layout="blocks")
pysif.io.read_field_binary("masses.bin", format="w", field=field)
```
::::

::::{tab-item} C
```c
field = sif_field_read_binary("positions.bin", "x y z",
  SIF_BINARY_BLOCKS, SIF_BINARY_FLOAT32, SIF_BINARY_NATIVE, 0);
if (!field ||
    sif_field_read_binary_into(field, "masses.bin", "w",
      SIF_BINARY_BLOCKS, SIF_BINARY_FLOAT32, SIF_BINARY_NATIVE, 0) != SIF_OK)
  goto done;
/* sif_field_read_ascii_into() for ASCII */
```
::::

:::::

### Subsampling

GADGET, HDF5 and FITS readers take a `fraction` in (0, 1] and a `seed`.
Exactly `round(fraction * N)` particles are kept, in file order; for FITS,
after `where`.

:::::{tab-set}

::::{tab-item} Python
```python
field, box_length = pysif.io.read_gadget("snapshot", ptype=1, length="mpc",
                                         fraction=0.1, seed=42)
```
::::

::::{tab-item} C
```c
field = sif_field_read_gadget("snapshot", SIF_GADGET_FORMAT_AUTO,
  SIF_GADGET_PTYPE_1, SIF_GADGET_VELOCITY_SKIP, SIF_GADGET_MASS_SKIP,
  SIF_GADGET_LENGTH_MPC, 0.1, 42, &box_length);
```
::::

::::{tab-item} sif-exodus
```lua
input = { path = "snapshot", format = "gadget", length = "mpc",
          fraction = 0.1, seed = 42 }
```
::::

:::::

### Inspecting files

`sif-inspect FILE` (`pysif.io.describe()`, `sif_file_info_read()`) describes
any file sif reads in the same terms, from its headers only: metadata, tables
of named, typed columns, and arrays (datasets that aren't columns, like a
grid).

```bash
sif-inspect snapdir_010/snap_010
```

```text
file      snapdir_010/snap_010
format    GADGET, SnapFormat 1, GADGET-2/3 header, single precision
files     3
size      1.41 GB

metadata
  BoxSize       1000
  Time          1
  Redshift      0
  ...

table PartType1, 134217728 rows, 3 columns
  POS           float32[3]
  VEL           float32[3]
  ID            uint32
  metadata
    MassTable     0.0123
```

| Format | Tables | Metadata |
|---|---|---|
| ASCII | one, named by a header line or the last comment | `#key=value` lines |
| FITS | one per table HDU; images are arrays | header keywords |
| HDF5 | one per group, of its same-length datasets | attributes |
| GADGET | one per particle type present | the snapshot header |
| .xfield | one: the particles | the header |
| .xgrid | none; the cells are an array | the header |
| checkpoint | one: the voids so far | the run's parameters |

`sif-inspect --check FILE` (`pysif.io.check()`, `sif_file_check()`) reads the
whole file: that it is complete (sizes, record framing, checksums, every file
of a snapshot), that every value reads, and that the contents make sense
(positions inside the box, positive radii). It prints the description with
each column's range, then every error and warning.

```python
check = pysif.io.check("halos.csv")
if not check["ok"]:
    for p in check["problems"]:
        print(p["severity"], p["message"])
```

## Building a field from arrays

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

sif-exodus only reads files: write the field to an [.xfield](#xfield-files)
first.

## Accessing the data

In Python, `x`, `y`, `z`, `vx`, `vy`, `vz` and `weights` are read-only views
(`None` if absent); `to_numpy()` copies everything into an `(N, k)` array. In
C, they are the members of `sif_field_t` (`NULL` if absent).

```python
print(field.n_particles, field.units, field.has_weights, field.has_velocities)
table = field.to_numpy()  # x, y, z, [vx, vy, vz], [w]
```

A stored view blocks anything that moves or frees the arrays
(`ChainMesh(..., consume_field=True)`, `Field.sort_morton()`) with a
`BufferError`. Copy it (`np.array(field.x)`) or `del` it first. Views used on
the spot, like `field.x.max()`, are released at once.

## Wrapping

Grids and chain meshes need positions in `[0, box_length)`. Rounding at the
edges is handled; anything further out is folded back by `wrap`, which counts
the coordinates on the edge, outside, and not finite.

:::::{tab-set}

::::{tab-item} Python
```python
counts = field.wrap(box_length=box_length)
# {'boundary': ..., 'wrapped': ..., 'nonfinite': ...}
```
::::

::::{tab-item} C
```c
uint64_t n_boundary, n_wrapped, n_nonfinite; /* each may be NULL */
if (sif_field_wrap_periodic(field, (sif_real)box_length, &n_boundary,
      &n_wrapped, &n_nonfinite) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
Always in box mode; `sif-exodus --check --deep` reports particles outside the
box.
::::

:::::

Wrapping is for periodic boxes only, never surveys. Many wrapped coordinates
usually mean a wrong box length or length unit.

(sky-coordinates)=
## Sky coordinates

Fields read with `ra`, `dec`, `z` are marked as sky, and grids, chain meshes,
`wrap` and `translate` refuse them until they are converted to comoving
Cartesian positions: w0waCDM, observer at the origin, Mpc/h. Python assumes a
flat cosmology unless `omega_de` is given; C takes every parameter. An
out-of-range coordinate leaves the field unchanged.

:::::{tab-set}

::::{tab-item} Python
```python
cosmology = dict(omega_m=0.31, w0=-1.0, wa=0.0)
data.convert_sky_coordinates(**cosmology)
randoms.convert_sky_coordinates(**cosmology)

field.units = "sky"  # mark only, no conversion
```
::::

::::{tab-item} C
```c
#include "sif/model/cosmology.h"

const sif_cosmology_t cosmology = {
  .omega_m = 0.31, .omega_de = 0.69, .omega_r = 0.0, .w0 = -1.0, .wa = 0.0};
if (sif_field_convert_sky_coordinates(data, &cosmology) != SIF_OK ||
    sif_field_convert_sky_coordinates(randoms, &cosmology) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
input = {
  coordinates = "sky",             -- default; "cartesian" for x, y, z
  cosmology = { omega_m = 0.31 },  -- flat unless omega_de is given
  data = { --[[ ... ]] },
  random = { --[[ ... ]] },
}
```
::::

:::::

Surveys already in comoving Cartesian coordinates, observer at the origin, are
read with `x`, `y`, `z` as they are.

(preparing-a-survey)=
## Shifting surveys

A survey needs a padded box. `survey_box` computes its length and offset from
the data, the randoms and the radii, for any grid with cells no larger than
the smallest radius. Shift data and randoms by the offset, and pass the same
offset to `exodus_survey`, which returns the voids shifted back, in the
frame the survey was read in.
Give it the data as well as the randoms: the padding is checked around both.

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

## Onto a grid

The finders and `pysif.measure` work on a density grid. Each particle is
spread over 1 to 4 cells per axis:

| Scheme | Cells per axis | |
|---|---|---|
| NGP | 1 | nearest grid point |
| CIC | 2 | cloud-in-cell, the default |
| TSC | 3 | triangular-shaped cloud |
| PCS | 4 | piecewise cubic spline |

Higher orders alias less, at the cost of touching more cells. **Interlacing**
deposits a second time, shifted by half a cell, and averages the two, which
cancels the leading aliases. How exodus undoes the scheme is its
[`deconvolution`](exodus.md#variants-and-settings) option.

:::::{tab-set}

::::{tab-item} Python
```python
grid = pysif.Grid(n_cells=n_cells, box_length=box_length)
grid.assign(field, "tsc", interlace=True)  # assign(field): CIC
grid.to_density_contrast()
```
::::

::::{tab-item} C
```c
#include "sif/structures/grid.h"

if (sif_grid_assign(grid, field, SIF_ASSIGNMENT_TSC, SIF_GRID_INTERLACE) !=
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

## Memory

A chain mesh can take over a field's memory instead of copying it
(`consume_field=True`, `sif_chain_mesh_alloc_consume()`). The field is left
empty, so assign the grid first. In C, still free the field.

```python
grid.assign_cic(field=field)
mesh = pysif.ChainMesh(n_cells=n_cells_mesh, box_length=box_length,
                       field=field, drop_indices=True, consume_field=True)
```
