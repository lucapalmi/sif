# Catalogues

Reading, writing, building and converting void catalogues.

## Contents

Catalogues are represented by a structure (`sif_catalogue_t`, `pysif.Catalogue`)
that contains the following data:

- void centres, as either Cartesian positions or (RA, Dec, redshift) 
    coordinates.
- void radii, in Mpc/h
- footprint and footprint_shell, exclusively for catalogues from exodus on 
    surveys, that indicate the fraction of each void and the shell from $R$ to
    $2R$ that is inside the survey's footprint
- radii_errors, exclusively for catalogues from exodus on boxes, with the error
    of each radius (see [exodus](./exodus.md#errors-of-the-radii))
- metadata, as a small key-value database

The data contained in a catalogue can be accessed directly from the structure.
In Python, `cx`, `cy`, `cz`, `radii`, `radii_errors`, `footprint` and
`footprint_shell` are read-only views (`None` for a column the catalogue does
not have; on the sky, `cx`, `cy`, `cz` hold
RA, Dec and redshift). 

In C, the arrays are members of `sif_catalogue_t` (`cx`, `cy`, `cz`, `radii`,
`radii_errors`, `footprint`, `footprint_shell`), and can be accessed directly.

::::{tab-set}

:::{tab-item} Python
```python
# access the catalogue data (read-only)
print(catalogue.n_voids, catalogue.units)  # 'cartesian' or 'sky'
print(catalogue.cx[0], catalogue.cy[0], catalogue.cz[0], catalogue.radii[0])

large = catalogue.radii > 20.0
print(large.sum(), catalogue.radii[large].mean())

if catalogue.footprint is not None:
    print(catalogue.footprint.min(), catalogue.footprint_shell.min())
```
:::

:::{tab-item} C
```c
#include "sif/structures/catalogue.h"
#include <inttypes.h> /* PRIu64 */

const bool sky = catalogue->units == SIF_COORDINATES_SKY;
printf("%" PRIu64 " voids, %s\n", catalogue->n_voids, sky ? "sky" : "cartesian");

for (uint64_t i = 0; i < catalogue->n_voids; i++) {
  printf("%g %g %g %g", catalogue->cx[i], catalogue->cy[i], catalogue->cz[i],
    catalogue->radii[i]);
  if (catalogue->footprint) /* NULL if absent */
    printf(" %g %g", catalogue->footprint[i], catalogue->footprint_shell[i]);
  printf("\n");
}
```
:::

::::

:::{admonition} Dangling pointers
:class: note
`sif_catalogue_append()` and `sif_catalogue_trim()` reallocate them: don't keep
pointers across those calls.
:::

:::{admonition} pysif.Catalogue.centres
:class: note
`centres` gives a `(N, 3)` copy, since internally the columns are stored apart.
`metadata` also gives a copy, in the form of a python dictionary. Keys must be
modified through the `set_metadata()` API.
:::


## Catalogue I/O

Catalogues can be exported (read) to (from) the three formats supported by 
**sif**. hdf5 and fits I/O require the optional modules 
(see [Installation](../installation.md))

### ASCII

A catalogue in ASCII format is made of a `#` header (count, `#key=value`
metadata, column names), then one row per void. This format is also readable
by `numpy.loadtxt`, and catalogues are written with enough digits to read back
exactly:

```text
#n=1024
#threshold=-0.7
#cx cy cz r footprint footprint_shell
101.25 250.5 33.125 12.5 1 0.84
```

For generic catalogues that lack sif-style headers, a format string is used to
instruct the library on how to interpret the data. Specifically, `x y z` 
(or `cx cy cz`) or `ra dec z` define the columns with the centre coordinates,
`r` for the radii, `*` for a column to skip. For more complicated formats it is
suggested to load the file manually and build the catalogue from the arrays
(see [below](#catalogues-and-arrays)).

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


### hdf5 and FITS

Catalogues saved in hdf5 and FITS format by **sif** are organised as follows:

- **hdf5:** data are stored as arrays in the `/catalogue` group, with columns
    `centres` (N, 3), `radii`, `radii_errors`, `footprint`, `footprint_shell`. The metadata are
    saved as the group attributes.

- **FITS:** data are stored as a binary table in the `CATALOGUE` HDU, with
    columns `CX CY CZ R` (or `RA DEC Z R`), `FOOTPRINT`, `FOOTPRINT_SHELL`. Metadata
    are stored in the HDU's header

Each writer creates the file (if needed) or adds its group or HDU to an existing
one. A group or HDU of the same name is replaced if **sif** wrote it; otherwise
the file is left unchanged and the data are saved as text (see below). The file
is modified in place, so a crash may corrupt it.

The writers save a text file instead, with a warning, when the file holds a
group or HDU of that name that **sif** did not write, when it is not an HDF5
or FITS file, or when **sif** was built without HDF5 or cfitsio. The name of 
the group is added to the full path: `voids.h5` becomes `voids.h5.catalogue.txt`,
and `voids.fits` becomes `voids.fits.catalogue.txt`.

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

The output catalogue of a sif-exodus run is specified by the `output` key in
the configuration file. The format is automatically deduced, unless `format` is
given. The run's settings are recorded in the metadata.

```lua
output = "voids.h5"
output = { path = "voids.dat", format = "ascii" }  -- hdf5 | ascii | fits
```

## Catalogues and arrays

A catalogue can be built from any centres and radii arrays. 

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

A catalogue built from arrays has no metadata; you can copy what you need with
`set_metadata()`. Keys are case-insensitive identifiers, internally stored as
lower case, and values can be integers, reals or strings, NumPy scalars
included. Setting a key again
replaces it, and setting it to `None` removes it.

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


In Python, `to_numpy()` returns a copy of the catalogue as a NumPy structured
array, with one field per column, named as in an ASCII file: `cx`, `cy`, `cz` 
(`ra`, `dec`, `z` on the sky), `r`, `footprint` and `footprint_shell`[^footprint], and
`r_error`.
The python method `select()` copies a subset of a catalogue into a new one, given
a boolean mask or the indices of the voids; `sif_catalogue_select()` does the
same in C, from the indices only.

[^footprint]: These fields are only present for survey catalogues made with exodus.

:::::{tab-set}

::::{tab-item} Python
```python
# convert it to a pandas dataframe
df = pandas.DataFrame(catalogue.to_numpy())

# take a subset of a catalogue
selected = catalogue.select(catalogue.footprint > 0.9)

first_ten = catalogue.select(range(10))
```
::::

::::{tab-item} C
```c
/* the indices of the voids to keep */
uint64_t* indices = malloc(catalogue->n_voids * sizeof(*indices));
if (!indices)
  goto done;
uint64_t n_selected = 0;
for (uint64_t i = 0; i < catalogue->n_voids; i++)
  if (catalogue->footprint[i] > 0.9)
    indices[n_selected++] = i;

/* a new catalogue, released with sif_catalogue_free() */
sif_catalogue_t* selected = sif_catalogue_select(catalogue, indices, n_selected);
free(indices);
if (!selected)
  goto done;
```
::::

:::::

(surveys)=
## Catalogue from exodus survey

The catalogues of `exodus_survey()` have their centres already shifted back to
the observer's frame, in Cartesian coordinates. With a given cosmology, 
`to_sky(...)` turns Cartesian coordinates into (RA, Dec, z), `to_cartesian(...)` 
does the opposite.

Functions that use the void positions (profiles, `translate()`, `prior`
catalogues in exodus) refuse sky coordinates: convert them to Cartesian ones
first.

:::::{tab-set}

::::{tab-item} Python
```python
catalogue.to_sky(cosmology)
```
::::

::::{tab-item} C
```c
if (sif_catalogue_to_sky(catalogue, &cosmology) != SIF_OK)
  goto done;
```
::::

::::{tab-item} sif-exodus
```lua
-- the catalogue is written in the same coordinates as the input
input = { coordinates = "sky", ... }  -- sky | cartesian
```
::::

:::::

:::{admonition} Profiles from survey catalogues
:class: warning
`pysif.measure.profiles()` (`sif_profiles()` in C) is meant for simulation boxes
only: on a survey catalogue it gives wrong results, even with Cartesian 
coordinates. A dedicated function is in development.
:::
