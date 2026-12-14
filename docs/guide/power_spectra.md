# Power spectra

% pysif.wpow: linear matter P(k) from Boltzmann codes and emulators, as
% PowerSpectrum objects. Python only.

## Backends

% camb (pip install pysif[camb]), cbl_emulator (CosmoBolognaLib).

## Linear matter power spectrum

```python
import pysif

```

% matter_linear(): models and their fixed values; matter_linear_raw().

A spectrum behaves as the pair `(k, pk)`, so it can be passed straight into the
functions of `pysif.model`:

```python
sigma = pysif.model.sigma(*ps, radii)
```

:::{admonition} Quirk
:class: note

So that editors accept `*ps`, a `PowerSpectrum` is typed as a tuple. It is not
one: `isinstance(ps, tuple)` is `False`, and tuple methods such as `count()` or
`+` are missing.
:::

## Redshifts

% Several redshifts at once; z < 0 through the growth factor.

## Units

% to_h_units() / to_physical().

## The cache

% pk_cache_enabled, pk_cache_directory, cache_max_age_days; pysif.clean().
