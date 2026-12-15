# Void profiles

Example scripts to compute void profiles

This page contains complete scripts to compute density and velocity profiles of
a void catalogue, in Python and C.

:::{admonition} Profiles from survey catalogues
:class: warning
`pysif.measure.profiles()` (`sif_profiles()` in C) is meant for simulation boxes
only: on a survey catalogue it gives wrong results, even with Cartesian 
coordinates. A dedicated function is in development.
:::

:::::{tab-set}

::::{tab-item} Python
```python
import numpy as np
import pysif

# any catalogue, from any finder
catalogue = pysif.io.read_catalogue_ascii("path/to/voids.txt")

# the full tracer sample the voids were found in; velocities for the
# velocity profiles
field, box_length = pysif.io.read_gadget(
    "path/to/snapshot", ptype=1, velocities="peculiar", length="mpc"
)

field.wrap(box_length=box_length)

n_cells_mesh = pysif.measure.profiles_suggest_mesh_cells(field.n_particles)
mesh = pysif.ChainMesh(
    n_cells=n_cells_mesh,
    box_length=box_length,
    field=field,
    drop_indices=True,
    consume_field=True
)

# ext: outer edge, in void radii, split into n_bins
# differential: False (default): contrast enclosed within each bin's edge
#               | True: contrast of each shell
# compute_velocity: needs a mesh with velocities
profiles = pysif.measure.profiles(
    catalogue=catalogue,
    mesh=mesh,
    n_bins=30,
    ext=3.0,
    compute_velocity=True,
    differential=True
)

# profiles and their catalogue, in one file
pysif.io.write_profiles_ascii("path/to/profiles.txt", profiles, catalogue)
```
::::

::::{tab-item} C
```c
#include "sif/io/catalogue_io.h"
#include "sif/io/gadget_io.h"
#include "sif/io/profiles_io.h"
#include "sif/measure/profiles.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"

int main(void) {
  sif_catalogue_t* catalogue = NULL;
  sif_field_t* field = NULL;
  sif_chain_mesh_t* mesh = NULL;
  sif_density_profiles_t* dens = NULL;
  sif_velocity_profiles_t* vel = NULL;
  int status = -1;

  // any catalogue, from any finder; NULL: columns from the header
  catalogue = sif_catalogue_read_ascii("path/to/voids.txt", NULL);
  if (!catalogue)
    goto done;

  // the full tracer sample the voids were found in; velocities for the
  // velocity profiles
  double box_length = 0.0;
  field = sif_field_read_gadget("path/to/snapshot", SIF_GADGET_FORMAT_AUTO,
    SIF_GADGET_PTYPE_1, SIF_GADGET_VELOCITY_PECULIAR, SIF_GADGET_MASS_SKIP,
    SIF_GADGET_LENGTH_MPC, 1.0, 0, &box_length);
  if (!field)
    goto done;

  if (sif_field_wrap_periodic(field, (sif_real)box_length, NULL, NULL, NULL) !=
      SIF_OK)
    goto done;

  const uint32_t n_cells_mesh =
    sif_profiles_suggest_mesh_cells(field->n_particles);
  mesh = sif_chain_mesh_alloc_consume(
    n_cells_mesh, (sif_real)box_length, field, SIF_MESH_DROP_INDICES);

  sif_field_free(field); // emptied by the mesh, still to be freed
  field = NULL;
  if (!mesh)
    goto done;

  // ext: outer edge, in void radii, split into n_bins
  // SIF_PROFILES_CUMULATIVE (default) | SIF_PROFILES_DIFFERENTIAL
  // &vel needs a mesh with velocities; NULL skips them
  const sif_real ext = 3.0f;
  const uint32_t n_bins = 30;
  const sif_option opt = SIF_PBC_PERIODIC | SIF_PROFILES_DIFFERENTIAL |
                         SIF_PROFILES_VELOCITY_NUMBER;
  if (sif_profiles(catalogue, mesh, ext, n_bins, opt, &dens, &vel) != SIF_OK)
    goto done;

  // profiles and their catalogue, in one file
  status = sif_profiles_write_ascii("path/to/profiles.txt", dens, vel, catalogue);

done:
  sif_velocity_profiles_free(vel);
  sif_density_profiles_free(dens);
  sif_chain_mesh_free(mesh);
  sif_field_free(field);
  sif_catalogue_free(catalogue);
  return status == SIF_OK ? 0 : 1;
}
```

It builds with the same `CMakeLists.txt` as the {doc}`exodus example
<run_exodus>`.
::::

:::::

## Weighting the velocity profiles

Each velocity bin is the mean radial velocity in its shell. Its weighting
depends on the velocity option and on the mesh:

| Mesh built from | Velocity option | Velocity profile |
|---|---|---|
| Tracers | number (the default) | Number-weighted, $\sum v / N$ |
| Tracers with masses as weights | weighted | Mass-weighted, $\sum m v / \sum m$ |
| Tessellation samples | number (the default) | Volume-weighted |

- The option is `weighted_velocity=` in Python,
  `SIF_PROFILES_VELOCITY_NUMBER` / `_WEIGHTED` in C; without weights it does
  nothing.
- A tessellation fills the box with random samples, each taking the velocity
  of its nearest tracer. Every sample stands for the same volume, so their
  plain mean is volume-weighted: keep the option on number.
- Densities ignore the option: they are weighted whenever the mesh is.

:::::{tab-set}

::::{tab-item} Python
```python
# mass-weighted: read the particle masses into the weights, then weight
# the velocities by them
field, box_length = pysif.io.read_gadget(
    "path/to/snapshot", ptype=1, velocities="peculiar", masses=True,
    length="mpc"
)
# ... wrap the field and build the mesh as above ...
profiles = pysif.measure.profiles(
    catalogue=catalogue, mesh=mesh, n_bins=30, ext=3.0,
    compute_velocity=True, weighted_velocity=True
)

# volume-weighted: tessellate the tracer mesh and measure from the samples,
# keeping the default number-weighted mean
tess = pysif.Tessellation(mesh, seed=42)
sample_mesh = tess.mesh(
    n_cells=pysif.measure.profiles_suggest_mesh_cells(tess.n_samples)
)
profiles = pysif.measure.profiles(
    catalogue=catalogue, mesh=sample_mesh, n_bins=30, ext=3.0,
    compute_velocity=True, differential=True
)
```
::::

::::{tab-item} C
```c
// mass-weighted: read with SIF_GADGET_MASS_READ instead of
// SIF_GADGET_MASS_SKIP, build the mesh as above, then
const sif_option opt_mass = SIF_PBC_PERIODIC | SIF_PROFILES_DIFFERENTIAL |
                            SIF_PROFILES_VELOCITY_WEIGHTED;

// volume-weighted: tessellate the tracer mesh and measure from the samples,
// keeping the number-weighted mean
sif_tessellation_t* tess = sif_tessellation_alloc(
  mesh, SIF_TESSELLATION_DEFAULT_SAMPLES, 42, SIF_PBC_PERIODIC);
if (!tess)
  goto done;
sif_chain_mesh_t* sample_mesh = sif_chain_mesh_alloc_tessellation(tess,
  sif_profiles_suggest_mesh_cells(tess->n_samples), SIF_MESH_DROP_INDICES);
sif_tessellation_free(tess);
if (!sample_mesh)
  goto done;

const sif_option opt_vol = SIF_PBC_PERIODIC | SIF_PROFILES_DIFFERENTIAL |
                           SIF_PROFILES_VELOCITY_NUMBER;
const int rc = sif_profiles(catalogue, sample_mesh, ext, n_bins, opt_vol,
  &dens, &vel);
sif_chain_mesh_free(sample_mesh);
if (rc != SIF_OK)
  goto done;
```
::::

:::::
