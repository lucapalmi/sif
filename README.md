# Sif void library

[![tests](https://github.com/lucapalmi/sif/actions/workflows/tests.yml/badge.svg)](https://github.com/lucapalmi/sif/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/pysif.svg)](https://pypi.org/project/pysif/)
[![Python versions](https://img.shields.io/pypi/pyversions/pysif.svg)](https://pypi.org/project/pysif/)
[![Documentation](https://img.shields.io/badge/docs-lucapalmi.github.io%2Fsif-blue.svg)](https://lucapalmi.github.io/sif/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/lucapalmi/sif/blob/main/COPYING)

![C99](https://img.shields.io/badge/C-C99-informational.svg)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS-informational.svg)

**sif** is a high performance library to study cosmic voids, both in 
simulations and surveys.

The library is written in ANSI-C99, with Python bindings available via the 
**pysif** package. The complete documentation is available 
[here](https://lucapalmi.github.io/sif/).

## Main features

These are the main features of **sif**:

- **exodus:** a spherical void finder for N-body simulations and surveys;
fast and reliable
- **measuring:** functions to measure the size function, velocity and density
profiles for any void catalogue
- **modelling:** functions to compute the [SvdW](https://arxiv.org/abs/astro-ph/0311260),
[Vdn](https://arxiv.org/abs/1304.6087), [excursion-peak](https://arxiv.org/abs/2401.14451)
models for void abundances

## Project status

**sif** is under active development. There is no regular schedule for the 
releases.

## Installation

You can install the Python package with pip or conda (conda might not be available yet)
```
pip install pysif
conda install -c conda-forge pysif 
```
To use the C library, clone and compile the repository. A complete guide to 
the installation is available 
[here](https://lucapalmi.github.io/sif/installation.html).

## Licence

Copyright (C) 2026 Luca Palmieri.

sif is free software: you can redistribute it and/or modify it under the terms
of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.

sif is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR
PURPOSE. See the GNU General Public License for more details.

The full licence text is in [COPYING](COPYING). Every source file carries an
`SPDX-License-Identifier: GPL-3.0-or-later` tag.

Note that this applies to the Python bindings as well: `pysif` links the same
GPL-licensed code, so anything distributed against it is bound by the same
terms.

## Third-party components

**FFTW3** — sif links [FFTW 3](https://www.fftw.org/) for its transforms. FFTW
is not bundled; it is located at configure time and must be installed
separately. FFTW is licensed under the GNU General Public License, version 2 or
later.

**OpenMP** — sif is parallelised with OpenMP and links the runtime provided by
the compiler (LLVM's `libomp` or GCC's `libgomp`) under its
own licence.

**HDF5** — Optionally, sif uses the [HDF5](https://www.hdfgroup.org/solutions/hdf5/) library
for binary I/O. HDF5 is not bundled; it is located at configure time and must be installed
separately. HDF5 is licensed under the 3-clause BSD License.

**CFITSIO** — Optionally, sif uses the [CFITSIO](https://heasarc.gsfc.nasa.gov/docs/software/fitsio/) library
for FITS I/O. CFITSIO is not bundled; it is located at configure time and must be installed
separately.

**Lua** — the CLI version of exodus (sif-exodus) uses the Lua interpreter to parse the
configuration files. The source code for Lua 5.5.1 is bundled as a part of sif. Lua is distributed
under the MIT License.

## AI policy

All the functions and algorithms in **sif** have been designed by humans. 
Implementations, refactoring and bug-hunting are mostly done with coding agents. 
The code comments and the Doxygen API documentation are mostly written by 
agents; the documentation, except for the API reference, is always reviewed.
