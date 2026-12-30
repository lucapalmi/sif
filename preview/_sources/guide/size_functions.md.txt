# Size function measurements

Measuring the void size function

The library offers two functions to measure the void size function from a
[catalogue](./catalogues.md):

- `size_function_poisson`, with the Poisson error of each bin;
- `size_function_covariance`, which adds the covariance between the bins.

For the theoretical predictions, see [Size function models](./models.md).

## Bins, units and boxes

The two functions are called in the same way: they take the catalogue, the side
of the box and the edges of the radius bins, and return a `SizeFunction`.

:::::{tab-set}

::::{tab-item} Python
```python
r_edges = pysif.measure.size_function_bins(10, 50, n_bins=12)
vsf = pysif.measure.size_function_poisson(voids, box_length, r_edges,
                                          units="ln_r")

vsf.r_centres, vsf.values, vsf.poisson_error, vsf.counts
```
::::

::::{tab-item} C
```c
#include "sif/measure/size_function.h"

uint32_t n_bins;
sif_real* r_edges =
  sif_size_function_bins(10, 50, 12, 0.0, SIF_VSF_BIN_LN, &n_bins);

const sif_catalogue_t* boxes[] = {voids};
sif_size_function_t* vsf = sif_size_function_poisson(boxes, 1, box_length,
  r_edges, n_bins, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);

/* vsf->r_centres, vsf->values, vsf->poisson_error, vsf->counts */
```
::::

:::::

The edges can be any increasing array, and voids outside them are left out.
`size_function_bins` creates bins of equal size in $\ln R$ (or in $R$ with
`scale="linear"`), from either their number (`n_bins`) or their size
(`bin_size`).

`units="ln_r"` gives $\mathrm{d}n/\mathrm{d}\ln R$ and `units="r"`
gives $\mathrm{d}n/\mathrm{d}R$. The bin centres follow the units, halfway
between the edges in $\ln R$ or in $R$.

Multiple boxes of the same size can be measured as a single volume, by passing
one catalogue for each (in a list) and saying how the boxes are related with 
`join`: `"independent"` for independent realisations, `"inverted_phases"` for a
pair with inverted phases.

:::::{tab-set}

::::{tab-item} Python
```python
vsf = pysif.measure.size_function_poisson([voids_a, voids_b], box_length,
                                          r_edges, units="ln_r",
                                          join="inverted_phases")
```
::::

::::{tab-item} C
```c
const sif_catalogue_t* pair[] = {voids_a, voids_b};
sif_size_function_t* vsf = sif_size_function_poisson(pair, 2, box_length,
  r_edges, n_bins, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_INVERTED_PHASES);
```
::::

:::::

## Poisson errors or covariance

`size_function_poisson` treats the voids as independent, and its errors come
from the counts. `size_function_covariance` also measures how the bins vary
together, using a delete-one jackknife algorithm (with `regions_per_side`$^3$
equal cubic regions).

:::::{tab-set}

::::{tab-item} Python
```python
vsf = pysif.measure.size_function_covariance(voids, box_length, r_edges,
                                             regions_per_side=5, units="ln_r")

vsf.covariance          # (n_bins, n_bins)
vsf.covariance_error    # square root of its diagonal
```
::::

::::{tab-item} C
```c
sif_size_function_t* vsf = sif_size_function_covariance(boxes, 1, box_length,
  r_edges, n_bins, 5, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);

double c_ij = vsf->covariance[i * n_bins + j];
```
::::

:::::

The Poisson errors are still available in `poisson_error`.

:::{admonition} Number of regions
:class: tip
Use many more regions than bins, or the covariance cannot be inverted.
:::

`size_function_covariance` can also measure several size functions of the same
box at once, for example voids found at different thresholds.
Given a list of catalogues without `join`, the function returns a
`SizeFunctionSet`, which also contains the covariance between their size
functions. `r_edges` can be a list too, with one array for each catalogue.

:::::{tab-set}

::::{tab-item} Python
```python
vsfs = pysif.measure.size_function_covariance(
    [voids_05, voids_07], box_length, r_edges, regions_per_side=5,
    units="ln_r")

vsfs[0].values                 # each one is a SizeFunction
vsfs.covariance                # all the bins, one size function after the other
vsfs.cross_covariance(0, 1)    # only between the first and the second
```
::::

::::{tab-item} C
```c
const sif_catalogue_t* catalogues[] = {voids_05, voids_07};
const sif_real* edges[] = {r_edges, r_edges};
const uint32_t bins[] = {n_bins, n_bins};
sif_size_function_set_t* vsfs = sif_size_function_set_covariance(catalogues, 2,
  1, box_length, edges, bins, 5, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);

/* vsfs->size_functions[0]->values, vsfs->covariance; between two of them,
 * sif_size_function_set_cross_covariance() */
```
::::

:::::

With `join`, each catalogue of the list becomes a list of boxes. For two
thresholds, each measured in the same two boxes:

:::::{tab-set}

::::{tab-item} Python
```python
vsfs = pysif.measure.size_function_covariance(
    [[voids_05_a, voids_05_b],     # first threshold, boxes a and b
     [voids_07_a, voids_07_b]],    # second threshold, same boxes
    box_length, r_edges, regions_per_side=5, units="ln_r",
    join="inverted_phases")

vsfs[0].values                 # first threshold, both boxes as one volume
vsfs.cross_covariance(0, 1)    # between the two thresholds
```
::::

::::{tab-item} C
```c
/* Every box of the first threshold, then of the second. */
const sif_catalogue_t* catalogues[] = {
  voids_05_a, voids_05_b, voids_07_a, voids_07_b};
const sif_real* edges[] = {r_edges, r_edges};
const uint32_t bins[] = {n_bins, n_bins};
sif_size_function_set_t* vsfs = sif_size_function_set_covariance(catalogues, 2,
  2, box_length, edges, bins, 5, SIF_VSF_UNITS_LN_R,
  SIF_VSF_JOIN_INVERTED_PHASES);
```
::::

:::::

The boxes must be in the same order for every threshold.

### Inverse covariance

To obtain the inverse covariance, `inverse_covariance` cuts the matrix to the
chosen bins and inverts it. A `SizeFunctionSet` has it too, and there `bins` are
rows of its `covariance`.

:::::{tab-set}

::::{tab-item} Python
```python
bins = vsf.r_centres > 10    # indices or a slice also work; None for all
inverse = vsf.inverse_covariance(bins, hartlap=True)

residual = vsf.values[bins] - model[bins]
chi2 = residual @ inverse @ residual
```
::::

::::{tab-item} C
```c
const uint32_t bins[] = {2, 3, 4, 5};
double inverse[4 * 4];
if (sif_size_function_inverse_covariance(vsf, bins, 4, true, inverse) != SIF_OK)
  return 1;
```
::::

:::::

With the `hartlap` option, the inverse is multiplied by the correction of Hartlap
et al. (2007) for $N$ regions and the $p$ bins chosen,

$$\frac{N - p - 2}{N - 1}.$$

The correction needs more than $p + 2$ regions. `covariance` and
`covariance_error` are not corrected.

## Surveys

`size_function_survey_poisson` and `size_function_survey_covariance` do the same
for a catalogue found in a survey. They keep the voids with at least
`min_footprint` of their volume observed, and they use the effective volume of
the survey at each radius, computed from the randoms.

The randoms, the box and the grid must be the same exodus ran on. The data are
only needed to build the box:

:::::{tab-set}

::::{tab-item} Python
```python
import numpy as np
import pysif

# the void catalogue, in comoving coordinates. if it was saved on the sky:
# voids.to_cartesian(cosmology)
voids = pysif.io.read_catalogue_fits("path/to/voids.fits")

# data and randoms, with the cuts, the fraction and the seed of the exodus run
data = pysif.io.read_fits("path/to/galaxies.fits", ra="RA", dec="DEC", z="Z")
randoms = pysif.io.read_fits("path/to/randoms.fits", ra="RA", dec="DEC", z="Z")

cosmology = dict(Omega_m=0.31)
data.convert_sky_coordinates(cosmology)
randoms.convert_sky_coordinates(cosmology)

# the box, from the radii of the exodus run
radii = np.geomspace(10, 60, 60, dtype=pysif.real)
offset, box_length = pysif.finders.survey_box(data, randoms, radii)
randoms.translate(offset)

# an empty grid, with the cells of the exodus run: only its geometry is read
grid = pysif.Grid(n_cells=512, box_length=box_length)

# the cells of the mesh only change speed and memory
n_cells_mesh = pysif.finders.suggest_mesh_cells(
    randoms.n_particles, box_length, max_radius=60)
random_mesh = pysif.ChainMesh(n_cells_mesh, box_length, randoms)

r_edges = pysif.measure.size_function_bins(15, 60, n_bins=12)
vsf = pysif.measure.size_function_survey_covariance(
    voids, random_mesh, grid, offset, r_edges, min_footprint=0.9,
    n_regions=100, units="ln_r")

vsf.values, vsf.covariance
vsf.effective_volume    # one for each bin
```
::::

::::{tab-item} C
```c
#include "sif/finder/exodus_finder.h"
#include "sif/io/fits_io.h"
#include "sif/measure/size_function.h"
#include "sif/model/cosmology.h"
#include "sif/utils/align.h"
#include "sif/utils/array.h"

#include <math.h>

int main(void) {
  sif_catalogue_t* voids = NULL;
  sif_field_t *data = NULL, *randoms = NULL;
  sif_real *radii = NULL, *r_edges = NULL;
  sif_grid_t* grid = NULL;
  sif_chain_mesh_t* random_mesh = NULL;
  sif_size_function_t* vsf = NULL;
  int status = 1;

  /* the void catalogue, in comoving coordinates. if it was saved on the sky:
   * sif_catalogue_to_cartesian(voids, &cosmology) */
  voids = sif_catalogue_read_fits("path/to/voids.fits");

  /* data and randoms, with the cuts, the fraction and the seed of the exodus
   * run */
  const char* data_file[] = {"path/to/galaxies.fits"};
  const char* random_file[] = {"path/to/randoms.fits"};
  const sif_field_columns_t columns = {.ra = "RA", .dec = "DEC", .z = "Z"};
  data = sif_field_read_fits(data_file, 1, NULL, &columns, NULL, 1.0, 0);
  randoms = sif_field_read_fits(random_file, 1, NULL, &columns, NULL, 1.0, 0);
  if (!voids || !data || !randoms)
    goto done;

  const sif_cosmology_t cosmology = {.Omega_m = 0.31, .w0 = -1.0};
  if (sif_field_convert_sky_coordinates(data, &cosmology) != SIF_OK ||
      sif_field_convert_sky_coordinates(randoms, &cosmology) != SIF_OK)
    goto done;

  /* the box, from the radii of the exodus run */
  const uint32_t n_radii = 60;
  sif_real offset[3], box_length;
  radii = sif_array_logspace(
    (sif_real)log10(10.0), (sif_real)log10(60.0), n_radii, 10.0f);
  if (!radii ||
      sif_finder_exodus_survey_box(
        data, randoms, radii, n_radii, offset, &box_length) != SIF_OK ||
      sif_field_translate(randoms, offset) != SIF_OK)
    goto done;

  /* an empty grid, with the cells of the exodus run: only its geometry is
   * read */
  grid = sif_grid_alloc(512, box_length);

  /* the cells of the mesh only change speed and memory */
  const uint32_t n_cells_mesh = sif_finder_suggest_mesh_cells(
    randoms->n_particles, box_length, 60.0f, 0);
  random_mesh =
    sif_chain_mesh_alloc(n_cells_mesh, box_length, randoms, SIF_DEFAULT);

  uint32_t n_bins;
  r_edges = sif_size_function_bins(15, 60, 12, 0.0, SIF_VSF_BIN_LN, &n_bins);
  if (!grid || !random_mesh || !r_edges)
    goto done;

  /* min_footprint 0.9, 100 regions, the observer at the origin (NULL), and
   * 300000 void centres tried for the effective volume */
  const sif_catalogue_t* catalogues[] = {voids};
  const sif_survey_footprint_t footprint = {
    random_mesh, grid, {offset[0], offset[1], offset[2]}};
  vsf = sif_size_function_survey_covariance(catalogues, &footprint, 1, r_edges,
    n_bins, 0.9f, 100, NULL, 300000, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);

  if (!vsf)
    goto done;

  /* vsf->values, vsf->covariance, vsf->effective_volume */
  status = 0;

done:
  sif_size_function_free(vsf);
  sif_free_aligned(r_edges);
  sif_chain_mesh_free(random_mesh);
  sif_grid_free(grid);
  sif_free_aligned(radii);
  sif_field_free(randoms);
  sif_field_free(data);
  sif_catalogue_free(voids);
  return status;
}
```
::::

:::::

The regions of the jackknife are `n_regions` patches of sky of equal volume, as
deep as the survey. Several footprints can only be joined as `"independent"`.

## Saving and loading

Size functions can be saved to HDF5 or FITS, also in the file of their
catalogue, and to text files. A `SizeFunctionSet` has its own functions, and is
saved whole:

:::::{tab-set}

::::{tab-item} Python
```python
# HDF5
pysif.io.write_size_function_hdf5("voids.h5", vsf)
vsf = pysif.io.read_size_function_hdf5("voids.h5")

pysif.io.write_size_function_set_hdf5("voids.h5", vsfs)
vsfs = pysif.io.read_size_function_set_hdf5("voids.h5")

# FITS
pysif.io.write_size_function_fits("voids.fits", vsf)
vsf = pysif.io.read_size_function_fits("voids.fits")

pysif.io.write_size_function_set_fits("voids.fits", vsfs)
vsfs = pysif.io.read_size_function_set_fits("voids.fits")

# text
pysif.io.write_size_function_ascii("vsf.txt", vsf)
vsf = pysif.io.read_size_function_ascii("vsf.txt")

pysif.io.write_size_function_set_ascii("vsfs.txt", vsfs)
vsfs = pysif.io.read_size_function_set_ascii("vsfs.txt")
```
::::

::::{tab-item} C
```c
#include "sif/io/fits_io.h"
#include "sif/io/hdf5_io.h"
#include "sif/io/size_function_io.h"

// HDF5
if (sif_size_function_write_hdf5("voids.h5", vsf) != SIF_OK)
  return 1;
vsf = sif_size_function_read_hdf5("voids.h5");

if (sif_size_function_set_write_hdf5("voids.h5", vsfs) != SIF_OK)
  return 1;
vsfs = sif_size_function_set_read_hdf5("voids.h5");

// FITS
if (sif_size_function_write_fits("voids.fits", vsf) != SIF_OK)
  return 1;
vsf = sif_size_function_read_fits("voids.fits");

if (sif_size_function_set_write_fits("voids.fits", vsfs) != SIF_OK)
  return 1;
vsfs = sif_size_function_set_read_fits("voids.fits");

// text
if (sif_size_function_write_ascii("vsf.txt", vsf) != SIF_OK)
  return 1;
vsf = sif_size_function_read_ascii("vsf.txt");

if (sif_size_function_set_write_ascii("vsfs.txt", vsfs) != SIF_OK)
  return 1;
vsfs = sif_size_function_set_read_ascii("vsfs.txt");
```
::::

:::::

An HDF5 or FITS file can hold one size function and one set at the same time;
writing another one replaces it. A text file holds only one of the two, as a
table with a row per bin, where the covariance takes one column per bin; it can
also be loaded with `numpy.loadtxt`.
The last line of the header names the columns. In a set, the first one is the
number of the size function, from 1; in a survey, `effective_volume` comes
before the covariance.

```python
table = np.loadtxt("vsf.txt")
r_centres, values = table[:, 2], table[:, 3]
covariance = table[:, 6:6 + len(table)]
```

Size functions have metadata saved with them. The size functions of a survey
record their `min_footprint` there, while other fields need to be manually
recorded. In a set, each size function has its own metadata table:

:::::{tab-set}

::::{tab-item} Python
```python
vsfs[0].set_metadata("threshold", -0.5)
vsfs[1].set_metadata("threshold", -0.7)

vsfs[0].metadata    # {'threshold': -0.5}
```
::::

::::{tab-item} C
```c
if (sif_size_function_meta_real_set(
      vsfs->size_functions[0], "threshold", -0.5) != SIF_OK)
  return 1;

double threshold =
  sif_size_function_meta_real_get(vsfs->size_functions[0], "threshold");
```
::::

:::::
