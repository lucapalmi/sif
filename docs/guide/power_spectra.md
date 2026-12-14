# Power spectra

Handling and computing power spectra

The power spectrum is the input of many functions in **sif**, which however 
cannot compute it. The library offers a data structure to handle power spectra
(k, pk and metadata), with useful I/O and integration into the library's 
ecosystem. **pysif** also has an exclusive module (`pysif.wpow`) that wraps
several backends to compute the power spectrum into a single, uniform API and 
adds some useful features.

## Data structure and I/O

A power spectrum can be represented with the `sif_power_spectrum_t`
(`pysif.PowerSpectrum`) structure, which contains the arrays for k and pk and
a metadata table with the cosmological parameters, its units and more. This object
can be constructed from two arrays, by loading the power spectrum from a file,
or via the `pysif.wpow` module.

::::{tab-set}

:::{tab-item} Python
```python
import pysif

# build it from arrays
ps = pysif.power_spectrum_from_numpy(k, pk, z=0.0, units="h")

# load it from a file
ps = pysif.io.read_power_spectrum_ascii("path", format="k pk", units="h", z=0.0)

# save it into a file
pysif.io.write_power_spectrum_hdf5("path", ps)
```
:::

:::{tab-item} C
```c
#include "sif/io/hdf5_io.h"
#include "sif/io/power_spectrum_io.h"
#include "sif/structures/power_spectrum.h"

// build it from arrays: n_k wavenumbers at one redshift
sif_power_spectrum_t* ps = sif_power_spectrum_alloc(n_k, 1, SIF_PK_UNITS_H);
const sif_real z[] = {0};
if (sif_power_spectrum_assign(ps, k, pk, z) != SIF_OK) {
  // handle the error
}
sif_power_spectrum_free(ps);

// load it from a file
ps = sif_power_spectrum_read_ascii("path", "k pk", SIF_PK_UNITS_H, z, 1);

// save it into a file
if (sif_power_spectrum_write_hdf5("path", ps) != SIF_OK) {
  // handle the error
}
sif_power_spectrum_free(ps);
```
:::


:::: 

:::{admonition} pysif.PowerSpectrum
:class: note
The `pysif.PowerSpectrum` object can be used like a tuple that contains (k, pk)
so that 
```python
k, pk = ps

pysif.model.sigma(*ps, radii)
```
are both valid and correctly parsed by LSPs.
:::

## Computing spectra with **pysif**

The `pysif.wpow` module wraps other Python packages into a simple and standard
API, directly integrated into the **pysif** ecosystem. The backends (i.e. 
the packages that actually compute the results) are not dependencies of **pysif**
and must be installed separately. Using a backend that is not installed triggers
an `ImportError`.


### Supported backends

This is a list of the currently supported backends:

- [CAMB](https://camb.readthedocs.io/en/latest/)
    
    Supports: 
    - $\Lambda$CDM, w0waCDM, curvature, running models
    - Massive neutrinos
    - Customisable `k_pivot`, `T_cmb`, `N_eff`, `Y_He`

    Curvature, running and the customisable parameters need
    `matter_linear_raw()`.

    Install with
    ```shell
    pip install camb
    ```
    Credits: [Lewis, 2026](https://arxiv.org/abs/2607.14854)

- [CosmoBolognaLib](https://federicomarulli.gitlab.io/CosmoBolognaLib/) CAMB emulator

    Supports:
    - $\Lambda$CDM, w0waCDM, curvature models

    Limitations:
    - $0.0136 < \omega_b < 0.0318$
    - $0.027 < \omega_{cdm} < 0.318$
    - Maximum redshift of 9999

    Install with
    ```shell
    git clone https://gitlab.com/federicomarulli/CosmoBolognaLib.git
    cd CosmoBolognaLib
    make
    make python PY=python3
    export PYTHONPATH="$PWD/Python${PYTHONPATH:+:$PYTHONPATH}"
    ```

    Credits: [Marulli et al., 2016](https://arxiv.org/abs/1511.00012), Emmanuel Agati









Power spectra objects carry their units (physical or h), and can be 
easily converted with the dedicated functions

```python
import pysif

# convert a spectrum to physical units
ps = pysif.wpow.(k, pk, ...)

```

## The cache

% pk_cache_enabled, pk_cache_directory, cache_max_age_days; pysif.clean().
