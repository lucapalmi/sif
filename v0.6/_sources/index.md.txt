# sif

**sif** is a high-performance C library for cosmic voids, with a Python
interface, **pysif**.

- **exodus:** a fast spherical void finder for simulations and surveys
- **measurements:** size functions, and density and velocity profiles, of any
  void catalogue
- **models:** the [SvdW](https://arxiv.org/abs/astro-ph/0311260),
  [Vdn](https://arxiv.org/abs/1304.6087) and
  [excursion-peak](https://arxiv.org/abs/2401.14451) void abundances

```{toctree}
:hidden:
:maxdepth: 2

installation
examples/index
guide/index
python/index
api/index
changelog
```

## Start here

::::{grid} 1 2 3 3
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

pip, or a build from source
:::

:::{grid-item-card} Fields
:link: guide/fields
:link-type: doc

Reading particles and preparing them
:::

:::{grid-item-card} Catalogues
:link: guide/catalogues
:link-type: doc

Reading, writing and converting voids
:::

:::{grid-item-card} Running **exodus**
:link: examples/run_exodus
:link-type: doc

Complete scripts for a box and a survey
:::

:::{grid-item-card} Void profiles
:link: examples/void_profiles
:link-type: doc

Density and velocity profiles
:::

:::{grid-item-card} The **exodus** finder
:link: guide/exodus
:link-type: doc

How it works, and every option
:::

:::{grid-item-card} Python API
:link: python/index
:link-type: doc

pysif, module by module
:::

:::{grid-item-card} C API
:link: api/index
:link-type: doc

Every header and function
:::

::::
