# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

# SIF_CONDA: every library from the active conda environment, and nothing from
# Homebrew, the system or a module. What it is for is the OpenMP runtime: numpy,
# scipy and scikit-learn from conda load the environment's, and a second one
# in the same process aborts or deadlocks it.
#
# Included before project(), which is where the compiler and the flags in the
# environment are read.

if(NOT DEFINED ENV{CONDA_PREFIX} OR NOT EXISTS "$ENV{CONDA_PREFIX}/conda-meta")
  message(FATAL_ERROR
    "SIF_CONDA=ON needs an active conda environment (conda activate <env>)")
endif()
file(TO_CMAKE_PATH "$ENV{CONDA_PREFIX}" _prefix)

# A build directory last used with another environment: forget what was found
# there, the compiler and its tools included. One environment can lie inside
# the other (base holds envs/), so what is already the new one's is kept.
if(DEFINED SIF_CONDA_PREFIX AND NOT SIF_CONDA_PREFIX STREQUAL _prefix)
  message(STATUS "conda environment changed: was ${SIF_CONDA_PREFIX}")
  string(FIND "${_prefix}/" "${SIF_CONDA_PREFIX}/" _new_in_old)
  get_cmake_property(_vars CACHE_VARIABLES)
  foreach(_var IN LISTS _vars)
    get_property(_value CACHE ${_var} PROPERTY VALUE)
    string(FIND "${_value}" "${SIF_CONDA_PREFIX}/" _old)
    string(FIND "${_value}" "${_prefix}/" _new)
    if(_var MATCHES "^(FFTW3|HDF5_|SIF_HDF5_IS_PARALLEL|CFITSIO_|(pkgcfg_lib_)?PC_CFITSIO|OpenMP_)"
        OR (NOT _old EQUAL -1 AND NOT (_new_in_old EQUAL 0 AND NOT _new EQUAL -1)))
      unset(${_var} CACHE)
    endif()
  endforeach()
  # What CMake recorded about the compiler, for project() to work out again.
  file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/CMakeFiles/${CMAKE_VERSION}")
endif()
set(SIF_CONDA_PREFIX "${_prefix}" CACHE INTERNAL "conda environment of this build")
set(SIF_CONDA_PREFIX "${_prefix}")

# As a conda package would be: with both, unless told otherwise.
foreach(_opt SIF_HDF5_SUPPORT SIF_FITS_SUPPORT)
  if(NOT DEFINED ${_opt})
    set(${_opt} ON CACHE STRING "ON|OFF|AUTO")
  endif()
endforeach()

# The compiler. On Linux the environment's, whose OpenMP runtime is conda's
# libgomp. On macOS Apple's: the runtime is a separate library there, taken
# from the environment either way, and conda's linker cannot always read the
# newest SDK. CC is ignored, -DCMAKE_C_COMPILER is not.
set(_missing "")
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin")
  set(_cc /usr/bin/cc)
  if(NOT EXISTS "${_prefix}/include/omp.h")
    list(APPEND _missing llvm-openmp)
  endif()
else()
  file(GLOB _cc "${_prefix}/bin/*-conda-linux-gnu-cc")
  if(NOT _cc AND NOT CMAKE_C_COMPILER)
    list(APPEND _missing c-compiler)
  endif()
endif()

# All that is missing at once, rather than one failed build after another.
if(NOT EXISTS "${_prefix}/include/fftw3.h")
  list(APPEND _missing fftw)
endif()
if(SIF_HDF5_SUPPORT STREQUAL "ON" AND NOT EXISTS "${_prefix}/include/hdf5.h")
  list(APPEND _missing hdf5)
endif()
if(SIF_FITS_SUPPORT STREQUAL "ON" AND NOT EXISTS "${_prefix}/include/fitsio.h")
  list(APPEND _missing cfitsio)
endif()
if(_missing)
  string(REPLACE ";" " " _missing "${_missing}")
  message(FATAL_ERROR
    "missing from the conda environment ${_prefix}: install with\n"
    "  conda install -c conda-forge ${_missing}\n")
endif()

if(NOT CMAKE_C_COMPILER)
  list(GET _cc 0 _cc)
  set(CMAKE_C_COMPILER "${_cc}" CACHE FILEPATH "C compiler")
endif()

# Flags and paths exported by a shell profile, which conda's activation keeps
# and adds to. -DCMAKE_C_FLAGS still works.
foreach(_var CFLAGS CPPFLAGS LDFLAGS CPATH C_INCLUDE_PATH LIBRARY_PATH
             CMAKE_PREFIX_PATH PKG_CONFIG_PATH FFTW3_ROOT FFTW_HOME)
  unset(ENV{${_var}})
endforeach()
set(ENV{PKG_CONFIG_LIBDIR} "${_prefix}/lib/pkgconfig:${_prefix}/share/pkgconfig")

# Libraries, headers and CMake packages from the environment only. Programs
# are not restricted: ninja, say, may come from anywhere.
set(CMAKE_FIND_ROOT_PATH "${_prefix}")
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
# The h5cc wrapper is a program, and would bring in the HDF5 it belongs to:
# with a root given, no other is looked at.
set(HDF5_ROOT "${_prefix}")
set(OpenMP_ROOT "${_prefix}")
set(CFITSIO_ROOT "${_prefix}")

# Where the libraries are found at run time: the environment's lib/ and nothing
# else, in the build tree too. The directories of the libraries linked would
# include conda's sysroot on Linux (libm, libpthread), whose glibc is there to
# link against: a program that loads it crashes on starting.
if(NOT DEFINED SIF_RECORD_RPATH OR SIF_RECORD_RPATH)
  set(CMAKE_INSTALL_RPATH "${_prefix}/lib")
  set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
endif()

message(STATUS "conda environment: ${_prefix}")

# Fails unless each library given, by full path, is the environment's. Names
# and targets are let through: they come from packages searched for there.
function(sif_conda_check)
  foreach(_lib IN LISTS ARGN)
    if(IS_ABSOLUTE "${_lib}")
      string(FIND "${_lib}" "${SIF_CONDA_PREFIX}/" _at)
      if(NOT _at EQUAL 0)
        message(FATAL_ERROR
          "SIF_CONDA=ON, but ${_lib} is outside ${SIF_CONDA_PREFIX}")
      endif()
    endif()
  endforeach()
endfunction()
