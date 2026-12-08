# Catalogues

Read, write, build and convert void catalogues.

## Contents

| Member | Holds |
|---|---|
| centres | Cartesian positions, or RA, Dec (degrees) and redshift; see `units` |
| radii | comoving, in Mpc/h |
| footprint, footprint_shell | survey finder only: the fraction of each sphere, and of the shell from $R$ to $2R$, inside the survey |
| metadata | named integers, reals or strings: finder settings, cosmology, ... |

## Reading and writing

Every format keeps the footprint and the metadata.

| Format | Python (`pysif.io`) | C |
| --- | --- | --- |
| ASCII | `write_catalogue_ascii` / `read_catalogue_ascii` | `sif_catalogue_write_ascii` / `sif_catalogue_read_ascii` |
| HDF5 | `write_catalogue_hdf5` / `read_catalogue_hdf5` | `sif_catalogue_write_hdf5` / `sif_catalogue_read_hdf5` |
| FITS | `write_catalogue_fits` / `read_catalogue_fits` | `sif_catalogue_write_fits` / `sif_catalogue_read_fits` |

In the C snippets, `catalogue` is a `sif_catalogue_t*` released with
`sif_catalogue_free()`, and `goto done` jumps to the cleanup.

### ASCII

A `#` header (count, `#key=value` metadata, column names), then one row per
void, readable with `numpy.loadtxt` and written with enough digits to read back
exactly:

```text
#n=1024
#threshold=-0.7
#cx cy cz r footprint footprint_shell
101.25 250.5 33.125 12.5 1 0.84
```

:::::{tab-set}

::::{tab-item} Python
```python
pysif.io.write_catalogue_ascii("voids.txt", catalogue)
catalogue = pysif.io.read_catalogue_ascii("voids.txt")

# another finder's output: ID, centre, volume, radius
other = pysif.io.read_catalogue_ascii("other.txt", format="* x y z * r")
```
::::

::::{tab-item} C
```c
#include "sif/io/catalogue_io.h"

if (sif_catalogue_write_ascii("voids.txt", catalogue) != SIF_OK)
  goto done;
catalogue = sif_catalogue_read_ascii("voids.txt", NULL); /* columns from the header */

/* another finder's output: ID, centre, volume, radius */
catalogue = sif_catalogue_read_ascii("other.txt", "* x y z * r");
```
::::

:::::

For other finders, a string lists the columns in order, as for
[fields](fields.md#ascii-tables): `x y z` (or `cx cy cz`) or `ra dec z` for
the centre, `r` for the radius, `*` for a column to skip. For any other format, read the columns yourself and
[build the catalogue from arrays](#building-a-catalogue-from-arrays).

### HDF5 and FITS

| | HDF5 | FITS |
|---|---|---|
| Where | group `/catalogue` | table `VOIDS` |
| Columns | `centres` (N, 3), `radii`, `footprint`, `footprint_shell` | `CX CY CZ R` (or `RA DEC Z R`), `FOOTPRINT`, `FOOTPRINT_SHELL` |
| Metadata | group attributes | table keywords |
| Needs | a build with HDF5 | a build with cfitsio |

One file can also hold the profiles and the size function: each writer creates
the file if needed and replaces only its own group or table. Neither touches a
file sif did not write. Without HDF5, the HDF5 writers fall back to text
(`<path>.<group>.txt`) with a warning, and the readers fail.

:::::{tab-set}

::::{tab-item} Python
```python
pysif.io.write_catalogue_hdf5("voids.h5", catalogue)
catalogue = pysif.io.read_catalogue_hdf5("voids.h5")

pysif.io.write_catalogue_fits("voids.fits", catalogue)
catalogue = pysif.io.read_catalogue_fits("voids.fits")
```
::::

::::{tab-item} C
```c
#include "sif/io/hdf5_io.h"
#include "sif/io/fits_io.h"

if (sif_catalogue_write_hdf5("voids.h5", catalogue) != SIF_OK)
  goto done;
catalogue = sif_catalogue_read_hdf5("voids.h5");

if (sif_catalogue_write_fits("voids.fits", catalogue) != SIF_OK)
  goto done;
catalogue = sif_catalogue_read_fits("voids.fits");
```
::::

:::::

### sif-exodus

The extension of `output` picks the format (`.h5`/`.hdf5`, `.fits`, anything
else ASCII), unless `format` is given. The run's settings go in the metadata.

```lua
output = "voids.h5"
output = { path = "voids.dat", format = "ascii" }  -- hdf5 | ascii | fits
```

## Building a catalogue from arrays

:::::{tab-set}

::::{tab-item} Python
```python
catalogue = pysif.catalogue_from_numpy(cx, cy, cz, r)

catalogue = pysif.catalogue_from_numpy(
    ra=ra, dec=dec, z=redshift, r=r,
    footprint=footprint, footprint_shell=footprint_shell,
)
```
::::

::::{tab-item} C
```c
#include "sif/structures/catalogue.h"

catalogue = sif_catalogue_alloc(n); /* initial capacity; grows as needed */
if (!catalogue)
  goto done;
for (uint64_t i = 0; i < n; i++)
  if (sif_catalogue_append(catalogue, cx[i], cy[i], cz[i], r[i]) != SIF_OK)
    goto done;

catalogue->units = SIF_COORDINATES_SKY;           /* sky centres */
if (sif_catalogue_reserve_footprint(catalogue) != SIF_OK || /* optional */
    sif_catalogue_trim(catalogue) != SIF_OK)      /* drop spare capacity */
  goto done;
```
::::

:::::

## Accessing the data

In Python, `cx`, `cy`, `cz`, `radii`, `footprint` and `footprint_shell` are
read-only views (`None` without a footprint; on the sky, `cx`, `cy`, `cz` hold
RA, Dec and redshift). `centres` is an `(N, 3)` copy, since the columns are
stored apart, and `to_numpy()` copies everything into a structured array named
as the ASCII columns.

```python
print(catalogue.n_voids, catalogue.units, catalogue.radii.max())
df = pandas.DataFrame(catalogue.to_numpy())

# a subset: voids mostly inside the survey
keep = catalogue.footprint > 0.9
selected = pysif.catalogue_from_numpy(
    catalogue.cx[keep], catalogue.cy[keep], catalogue.cz[keep],
    catalogue.radii[keep],
    footprint=catalogue.footprint[keep],
    footprint_shell=catalogue.footprint_shell[keep],
)
```

A catalogue built from arrays has no metadata; copy what you need with
`set_metadata()`.

In C, the arrays are members of `sif_catalogue_t` (`cx`, `cy`, `cz`, `radii`,
`footprint`, `footprint_shell`). `sif_catalogue_append()` and
`sif_catalogue_trim()` reallocate them: don't keep pointers across those calls.

## Metadata

Keys are case-insensitive identifiers, stored lower case; values are integers,
reals or strings. Setting a key again replaces it.

:::::{tab-set}

::::{tab-item} Python
```python
catalogue.set_metadata("threshold", -0.7)
catalogue.set_metadata("survey", "BOSS DR12")
catalogue.set_metadata("survey", None)  # removes it
print(catalogue.metadata)               # a dict copy
```
::::

::::{tab-item} C
```c
if (sif_catalogue_meta_real_set(catalogue, "threshold", -0.7) != SIF_OK ||
    sif_catalogue_meta_string_set(catalogue, "survey", "BOSS DR12") != SIF_OK)
  goto done;

const double threshold = sif_catalogue_meta_real_get(catalogue, "threshold");
for (uint32_t i = 0; i < sif_catalogue_meta_count(catalogue); i++)
  printf("%s\n", sif_catalogue_meta_name(catalogue, i)); /* in set order */
```
::::

:::::

(surveys)=
## Surveys

The survey finder returns its centres shifted back, in the Cartesian frame the
survey was read in (observer at the origin). `to_sky(...)`, with the fields'
cosmology, turns them into RA, Dec and redshift; `to_cartesian(...)` undoes it.
Radii stay in Mpc/h.

:::::{tab-set}

::::{tab-item} Python
```python
catalogue.to_sky(**cosmology)
```
::::

::::{tab-item} C
```c
if (sif_catalogue_to_sky(catalogue, &cosmology) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
Automatic: `coordinates = "sky"` writes the catalogue on the sky,
`"cartesian"` in the input frame.
::::

:::::

Measurements and `translate` refuse sky catalogues. To measure profiles with
the grids and chain meshes of the shifted box, translate a Cartesian catalogue
by the same `offset` first.
