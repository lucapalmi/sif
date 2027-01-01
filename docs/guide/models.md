# Size function models

Three models to predict the void size function from the **linear** power
spectrum.

## SvdW and Vdn

These are the standard excursion-set based model for the void size function,
with a constant void barrier and a collapse barrier $\delta_c$ for 
void-in-cloud. For the mapping to non-linear space, Svdw
([Sheth & van de Weygaert, 2004](https://arxiv.org/abs/astro-ph/0311260)) 
conserves number, Vdn ([Jennings et al., 2013](https://arxiv.org/abs/1304.6087))
volume.

:::::{tab-set}

::::{tab-item} Python
```python
import pysif

# k [h/Mpc], pk [(Mpc/h)^3], radii [Mpc/h]
vsf = pysif.model.size_function_svdw(k, pk, radii, delta_nl=-0.7,
                                     delta_c=1.686)
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7)
```
::::

::::{tab-item} C
```c
#include "sif/model/size_function.h"

sif_size_function_t* vsf = sif_size_function_vdn(k, pk, n_k, radii,
  n_radii, -0.7f, 1.686f, NULL, 0.0, NULL, SIF_DEFAULT);
```
::::

:::::

The functions require the power spectrum (k, pk) in h units, an array of radii,
and the **non-linear** void threshold `delta_nl`. The threshold is converted to
linear with the method specified by the `linearisation` parameter ([Bernardeau94](https://arxiv.org/abs/astro-ph/9403020) 
by default; `'exact'` follows the background of a given `cosmology` up to the
redshift `z` of the voids), and the spherical collapse barrier can be specified
with `delta_c` (by default, the standard 1.686). Finally, the function outputs
the void size function in `dn/dlnR` units by default, or in `dn/dR` units with
`units='r'`.

## EVM

This is the calibration of the excursion-peak model ([Verza et al., 2024](https://arxiv.org/abs/2401.14451))
with an effective mapping to non-linear space, also calibrated on simulations.

:::::{tab-set}

::::{tab-item} Python
```python
cosmology = dict(h=0.67, Omega_m=0.31)
vsf = pysif.model.size_function_evm(k, pk, radii, delta_nl=-0.7,
                                    cosmology=cosmology)
```
::::

::::{tab-item} C
```c
const sif_cosmology_t cosmology = {.Omega_m = 0.31, .w0 = -1.0, .h = 0.67};
sif_size_function_t* vsf = sif_size_function_evm(k, pk, n_k, radii,
  n_radii, -0.7f, &cosmology, 0.0, NULL, SIF_DEFAULT);
```
::::

:::::

This model accepts the same parameters as [Svdw and Vdn](#svdw-and-vdn), but it
also requires a `cosmology` with `h` to compute internally the value of $\sigma_{12}$ (i.e. 
$\sigma$ at 12 Mpc). 

The domain of the mapping is $0.39 < \sigma_{12} < 1.0$  and, at z = 0, 
$-0.84 < \delta_{\rm NL} < -0.19$; outside of it, the library warns.


## Multiplicity function

The multiplicity function is the quantity computed by the excursion-set 
framework, from which the void size function is then derived. The SvdW and Vdn
analytical formula assumes uncorrelated steps of the random walk (sharp-k 
filter). Voids are better represented by a top-hat filter, whose steps are 
correlated and have no closed form. `multiplicity` selects how the multiplicity
function is computed.

| `multiplicity` | | Models |
|---|---|---|
| `"analytic"` | the sharp-k formula | SvdW, Vdn (default) |
| `"montecarlo"` | correlated top-hat walks | all |
| `"emulator"` | emulated Monte Carlo | all; EVM default |

### Monte Carlo

The code computes the random walks of the top-hat smoothed field, drawn with 
its covariance between every pair of radii. `n_paths` is required, `seed` is
optional; both are ignored by the other sources. The Monte Carlo computation 
is the one developed by [Verza et al., 2024](https://arxiv.org/abs/2401.14451).

:::::{tab-set}

::::{tab-item} Python
```python
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7,
            multiplicity="montecarlo", n_paths=10**6, seed=1)
```
::::

::::{tab-item} C
```c
const sif_vsf_montecarlo_t mc = {.n_paths = 1000000, .seed = 1};
sif_size_function_t* vsf = sif_size_function_vdn(k, pk, n_k, radii,
  n_radii, -0.7f, 1.686f, NULL, 0.0, &mc, SIF_VSF_MULT_MONTECARLO);
```
::::

:::::

Expect several seconds from $10^6$-$10^7$ walks, depending on your hardware.

### Emulator

This is a neural network trained on converged Monte Carlo runs: it gives the 
same answer in ~0.2 ms.

```python
vsf = pysif.model.size_function_vdn(k, pk, radii, delta_nl=-0.7,
            multiplicity="emulator")

if not vsf.domain["in_domain"]:
    print("outside the trained domain, expect", vsf.domain["expected_error"])
```

**Accuracy**, against $10^{10}$-path Monte Carlo: 0.03% median, 0.10% rms
(0.12% with a collapse barrier, as in SvdW and Vdn).

Single curves can be off by up to 2%, mostly irregular barriers and walks that
cross only at large $R$, and up to 4% below $R$ = 1 Mpc/h with void in cloud.

Any call outside the trained domain is flagged: `SizeFunction.domain` reports
`in_domain`, `n_bins_outside` and the `expected_error`. It is `None` when the
emulator was not used.

The emulator has a version of its own, `pysif.model.EMULATOR_VERSION`. The
report of a size function, `domain["emulator_version"]`, keeps the one that made
it, also in files.

## Repeated evaluations for MCMC

For inference, where the model runs once per step of a chain, build a
`VarianceKernel`, which is a linear map from P(k) on fixed nodes to $\sigma(R)$.
Building it takes ~80 ms; each spectrum then costs ~0.1 ms instead of a full
integration.

:::::{tab-set}

::::{tab-item} Python
```python
kernel = pysif.model.VarianceKernel()

for theta in chain:
    pk = linear_pk(theta, kernel.k)    # P(k) on the kernel's nodes, from any source
    vsf = pysif.model.size_function_evm(pk=pk, kernel=kernel, radii=radii,
                delta_nl=-0.7, cosmology=cosmology)

```
::::

::::{tab-item} C
```c
sif_variance_kernel_t* kernel = sif_variance_kernel_alloc(k, n_k, 0.5f,
  400.0f, 0.02f, SIF_DELTA_FILTER_TOP_HAT);

/* per step */
sif_walk_t* walk = sif_walk_pk(kernel, pk);  /* pk at kernel->k */
sif_size_function_t* vsf = sif_size_function_evm_walk(walk, radii, n_radii,
  -0.7f, &cosmology, 0.0, NULL, SIF_DEFAULT);
sif_walk_free(walk);
```
::::

:::::

Every model takes `kernel=` with `pk=`, or the `Walk` itself, `walk=kernel(pk)`;
in C, `sif_size_function_*_walk()`.
