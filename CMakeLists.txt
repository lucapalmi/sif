# Copyright (C) 2026 Luca Palmieri
# SPDX-License-Identifier: GPL-3.0-or-later
#
# This file is part of sif. See COPYING for the full license text.

cmake_minimum_required(VERSION 3.15)

# Take FFTW, HDF5, cfitsio and OpenMP from the active conda environment only,
# so that pysif shares one OpenMP runtime with the rest of it. With pip:
#   SIF_CONDA=1 pip install .
option(SIF_CONDA "Use the libraries of the active conda environment, and no others" OFF)
if(SIF_CONDA)
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/conda.cmake)
endif()

project(sif VERSION 0.8.0 LANGUAGES C)

# The version everything reads is the two together. Between releases it is the
# next one's with ".dev0", which pip sorts before it: 0.7.0 < 0.8.0.dev0 < 0.8.0.
# For a release, empty the suffix and tag; then raise the version above and put
# ".dev0" back.
set(SIF_VERSION_SUFFIX ".dev0")
set(SIF_VERSION "${PROJECT_VERSION}${SIF_VERSION_SUFFIX}")

# Configuration
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)

# Set build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Set compile flags
#
# -ffast-math, less one of the promises it makes: -ffinite-math-only tells the
# compiler no value is ever NaN or infinite, which entitles it to delete every
# check that asks. sif validates its inputs with exactly those checks --
# `!(x >= 0 && x < box)` rejects a NaN coordinate because the comparison is
# false for it -- and GCC does delete them: a NaN coordinate then passes the
# chain mesh's validation and becomes a cell index. Keeping NaN semantics costs
# nothing measurable in the hot loops, which never meet one.
#
# A compile option rather than part of the flags below, which also reach the
# link line, where a compiler-only flag draws an "unused argument" warning per
# executable. Compile options follow CMAKE_C_FLAGS_RELEASE on the command line,
# so it lands after -ffast-math and takes the one promise back.
set(CMAKE_C_FLAGS_RELEASE "-O3 -ffast-math")
add_compile_options($<$<CONFIG:Release>:-fno-finite-math-only>)
set(CMAKE_C_FLAGS_DEBUG "-g -O2 -Wall -Wextra -fno-omit-frame-pointer")

# Tuning for the CPU of the machine doing the build. Right for a build that
# runs where it was compiled; wrong for one that runs elsewhere, where the
# first instruction the other CPU lacks kills the process with SIGILL. Turn it
# off for a binary meant to be shipped (a Python wheel), and on a cluster
# whose login nodes differ from its compute nodes -- there, name the target
# instead: -DSIF_NATIVE_ARCH=OFF -DCMAKE_C_FLAGS="-march=znver3".
option(SIF_NATIVE_ARCH "Optimise for the build machine's CPU (-march=native)" ON)
if(SIF_NATIVE_ARCH)
  string(APPEND CMAKE_C_FLAGS_RELEASE " -march=native")
  message(STATUS "CPU tuning: native (SIF_NATIVE_ARCH=ON)")
else()
  message(STATUS "CPU tuning: generic, plus whatever CMAKE_C_FLAGS names")
endif()

option(SIF_VECTORISATION_REPORT "Enable compiler vectorisation reports" OFF)

# A sanitizer build: the value goes to -fsanitize=, so "thread", or
# "address,undefined". On everything, the library, the tests and the programs
# alike, since a race between the library and its caller is still a race. The
# tests scale their problem sizes down when they see one (tests/test_util.h).
#
# ThreadSanitizer only understands OpenMP's synchronisation through LLVM's
# archer tool: build with Clang against LLVM's libomp, and run with
# OMP_TOOL_LIBRARIES pointing at libarcher -- without it every barrier reads as
# a race -- and TSAN_OPTIONS=ignore_noninstrumented_modules=1, for libomp's own
# internals. GCC's libgomp has no such tool. See the tsan job in
# .github/workflows/tests.yml for a working setup.
set(SIF_SANITIZE "" CACHE STRING "Sanitizers to build with (-fsanitize=), e.g. thread")
if(SIF_SANITIZE)
  add_compile_options(-fsanitize=${SIF_SANITIZE} -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${SIF_SANITIZE})
  message(STATUS "Sanitizers: ${SIF_SANITIZE}")
endif()

# Build the tests when sif is the project being built, but not when it is
# pulled in as a subdirectory, nor when pip is building the Python extension.
# SKBUILD is set by scikit-build-core, the build backend in pyproject.toml.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT SKBUILD)
  set(SIF_TESTS_DEFAULT ON)
else()
  set(SIF_TESTS_DEFAULT OFF)
endif()
option(SIF_BUILD_TESTS "Build the sif test suite" ${SIF_TESTS_DEFAULT})

# Debug-only invariant checks (bounds asserts in the hot accessors). Not tied
# to NDEBUG, which the release preset never defines.
option(SIF_DEBUG_CHECKS "Enable internal assertions" OFF)

# The Python extension, pysif. On whenever pip builds the project; a plain
# CMake build can ask for it too, to work on the bindings without pip.
if(SKBUILD)
  set(SIF_PYTHON_DEFAULT ON)
else()
  set(SIF_PYTHON_DEFAULT OFF)
endif()
option(SIF_BUILD_PYTHON "Build the Python extension (pysif)" ${SIF_PYTHON_DEFAULT})

# The command-line programs in bin/ (sif-exodus, sif-inspect). On by default,
# pip included: a wheel ships them inside pysif, with launchers on PATH.
option(SIF_BUILD_PROGRAMS "Build the command-line programs in bin/" ON)

# Offline data-generation programs. Not part of the library and not built by
# default: they exist to produce emulator training sets on a cluster.

# OpenMP
#
# 4.5 or newer. The measured histograms reduce into array sections
# (`reduction(+ : counts[ : n_bins])`), which is a 4.5 feature; GCC has had it
# since 6.1 and Clang since 9, so the floor costs nothing in practice. Stated
# here rather than discovered as a compile error in one file.
find_package(OpenMP REQUIRED)

if(OpenMP_C_FOUND AND OpenMP_C_VERSION VERSION_LESS 4.5)
  message(FATAL_ERROR
    "sif needs OpenMP 4.5 or newer for array-section reductions; "
    "the compiler reports ${OpenMP_C_VERSION}")
endif()

# fftw3

# this might need to be modified depending on the destination system
set(FFTW_HINTS $ENV{FFTW3_ROOT} $ENV{FFTW_HOME})

# FFTW's threading backend.
#
#   omp     - shares the OpenMP runtime with sif, so FFTW and the rest of the
#             library do not oversubscribe the machine. Correct ONLY when FFTW
#             was built against the same OpenMP runtime as this project.
#   threads - FFTW's pthreads backend. Always safe, at the cost of FFTW keeping
#             its own thread pool.
#
# Mixing two OpenMP runtimes in one process aborts at startup with
# "OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
# initialized". That happens on a stock Homebrew FFTW built against a different
# compiler than the one used here; switch to `threads` in that case.
set(SIF_FFTW_THREADING "omp" CACHE STRING "FFTW threading backend (omp|threads)")
set_property(CACHE SIF_FFTW_THREADING PROPERTY STRINGS omp threads)

if(NOT SIF_FFTW_THREADING MATCHES "^(omp|threads)$")
  message(FATAL_ERROR "SIF_FFTW_THREADING must be 'omp' or 'threads'")
endif()

find_library(FFTW3_LIB  NAMES fftw3 HINTS ${FFTW_HINTS} PATH_SUFFIXES lib lib64 REQUIRED)
find_library(FFTW3F_LIB NAMES fftw3f HINTS ${FFTW_HINTS} PATH_SUFFIXES lib lib64 REQUIRED)
find_library(FFTW3_THREAD_LIB
  NAMES fftw3_${SIF_FFTW_THREADING} HINTS ${FFTW_HINTS} PATH_SUFFIXES lib lib64 REQUIRED)
find_library(FFTW3F_THREAD_LIB
  NAMES fftw3f_${SIF_FFTW_THREADING} HINTS ${FFTW_HINTS} PATH_SUFFIXES lib lib64 REQUIRED)
find_path(FFTW3_INCLUDE NAMES fftw3.h HINTS ${FFTW_HINTS} PATH_SUFFIXES include REQUIRED)

message(STATUS "FFTW threading backend: ${SIF_FFTW_THREADING}")

# HDF5
#
# Optional: the HDF5 readers and writers are an interchange format on top of
# the native .xfield and the ASCII paths, not something the library needs.
#
#   ON   - required; configuring fails without a usable HDF5.
#   OFF  - never looked for. Nothing in sif references HDF5, so a project that
#          embeds sif and has no use for it sets this and never sees it:
#            set(SIF_HDF5_SUPPORT OFF CACHE STRING "" FORCE)
#            add_subdirectory(sif)
#   AUTO - used when found, skipped otherwise. Convenient, and exactly as
#          dependent on the machine as it sounds: a cluster build where the
#          HDF5 module was not loaded comes out without it. The status line
#          below says which.
#
# Only a serial HDF5 is accepted. A parallel build needs MPI headers and the
# MPI compiler wrappers everywhere HDF5's own headers are seen, and sif is not
# an MPI code. Asked for it with ON, that is an error; under AUTO it is
# skipped as if absent.
set(SIF_HDF5_SUPPORT "AUTO" CACHE STRING "HDF5 I/O support (ON|OFF|AUTO)")
set_property(CACHE SIF_HDF5_SUPPORT PROPERTY STRINGS ON OFF AUTO)

string(TOUPPER "${SIF_HDF5_SUPPORT}" _sif_hdf5_mode)
if(NOT _sif_hdf5_mode MATCHES "^(ON|OFF|AUTO)$")
  message(FATAL_ERROR
    "SIF_HDF5_SUPPORT must be ON, OFF or AUTO, not '${SIF_HDF5_SUPPORT}'")
endif()

set(SIF_WITH_HDF5 OFF)
set(_sif_hdf5_why "disabled (SIF_HDF5_SUPPORT=OFF)")

if(NOT _sif_hdf5_mode STREQUAL "OFF")
  if(_sif_hdf5_mode STREQUAL "ON")
    find_package(HDF5 REQUIRED COMPONENTS C)
  else()
    find_package(HDF5 QUIET COMPONENTS C)
  endif()

  if(HDF5_FOUND)
    # Asked of HDF5's own configuration header rather than of the variables
    # find_package() leaves behind: which of those exist depends on whether
    # HDF5 was found through its CMake package or through the h5cc wrapper,
    # and on the CMake version. H5_HAVE_PARALLEL is the one answer every
    # HDF5 install gives the same way.
    include(CheckSymbolExists)
    set(CMAKE_REQUIRED_INCLUDES ${HDF5_C_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
    set(CMAKE_REQUIRED_QUIET ON)
    check_symbol_exists(H5_HAVE_PARALLEL "H5pubconf.h" SIF_HDF5_IS_PARALLEL)
    unset(CMAKE_REQUIRED_INCLUDES)
    unset(CMAKE_REQUIRED_QUIET)

    if(SIF_HDF5_IS_PARALLEL)
      if(_sif_hdf5_mode STREQUAL "ON")
        message(FATAL_ERROR
          "the HDF5 found (${HDF5_VERSION}) is a parallel (MPI) build, which "
          "sif does not support. Point CMake at a serial HDF5 "
          "(-DHDF5_ROOT=...), or set SIF_HDF5_SUPPORT=OFF")
      endif()
      set(_sif_hdf5_why
        "skipped: the HDF5 found (${HDF5_VERSION}) is a parallel build")
    else()
      set(SIF_WITH_HDF5 ON)
      set(_sif_hdf5_why "HDF5 ${HDF5_VERSION}")
    endif()
  else()
    set(_sif_hdf5_why
      "not found (SIF_HDF5_SUPPORT=AUTO; set it to ON to require HDF5)")
  endif()
endif()

message(STATUS "HDF5 I/O: ${_sif_hdf5_why}")

# Readable from a project that adds sif as a subdirectory, which cannot see
# this directory's variables otherwise.
set(SIF_WITH_HDF5 ${SIF_WITH_HDF5} CACHE INTERNAL "sif was built with HDF5")

# cfitsio
#
# Optional, for reading survey catalogues from FITS tables. ON, OFF and AUTO
# mean what they do for HDF5 above.
#
# Found by path rather than through a CMake package: cfitsio only ships one
# when it was itself built with CMake, and the autotools builds on most
# clusters do not. pkg-config, where present, supplies the hints; CFITSIO_ROOT
# (or -DCFITSIO_ROOT=...) points at an install it does not know about.
set(SIF_FITS_SUPPORT "AUTO" CACHE STRING "FITS input support (ON|OFF|AUTO)")
set_property(CACHE SIF_FITS_SUPPORT PROPERTY STRINGS ON OFF AUTO)

string(TOUPPER "${SIF_FITS_SUPPORT}" _sif_fits_mode)
if(NOT _sif_fits_mode MATCHES "^(ON|OFF|AUTO)$")
  message(FATAL_ERROR
    "SIF_FITS_SUPPORT must be ON, OFF or AUTO, not '${SIF_FITS_SUPPORT}'")
endif()

set(SIF_WITH_FITS OFF)
set(_sif_fits_why "disabled (SIF_FITS_SUPPORT=OFF)")

if(NOT _sif_fits_mode STREQUAL "OFF")
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(PC_CFITSIO QUIET cfitsio)
  endif()

  set(_cfitsio_hints ${CFITSIO_ROOT} $ENV{CFITSIO_ROOT})
  find_path(CFITSIO_INCLUDE NAMES fitsio.h
    HINTS ${_cfitsio_hints} ${PC_CFITSIO_INCLUDE_DIRS}
    PATH_SUFFIXES include include/cfitsio)
  find_library(CFITSIO_LIB NAMES cfitsio
    HINTS ${_cfitsio_hints} ${PC_CFITSIO_LIBRARY_DIRS}
    PATH_SUFFIXES lib lib64)

  if(CFITSIO_INCLUDE AND CFITSIO_LIB)
    set(SIF_WITH_FITS ON)
    set(_sif_fits_why "cfitsio at ${CFITSIO_LIB}")
  elseif(_sif_fits_mode STREQUAL "ON")
    message(FATAL_ERROR
      "cfitsio not found. Point CMake at it (-DCFITSIO_ROOT=...), or set "
      "SIF_FITS_SUPPORT=OFF")
  else()
    set(_sif_fits_why
      "not found (SIF_FITS_SUPPORT=AUTO; set it to ON to require cfitsio)")
  endif()
endif()

message(STATUS "FITS input: ${_sif_fits_why}")

set(SIF_WITH_FITS ${SIF_WITH_FITS} CACHE INTERNAL "sif was built with cfitsio")

if(SIF_CONDA)
  sif_conda_check(${FFTW3_LIB} ${FFTW3F_LIB}
    ${FFTW3_THREAD_LIB} ${FFTW3F_THREAD_LIB} ${FFTW3_INCLUDE})
  if(SIF_WITH_HDF5)
    # Its libraries may list the system's too (libm, libz); its headers do not.
    sif_conda_check(${HDF5_C_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
  endif()
  if(SIF_WITH_FITS)
    sif_conda_check(${CFITSIO_LIB} ${CFITSIO_INCLUDE})
  endif()
  foreach(_lib IN LISTS OpenMP_C_LIB_NAMES)
    if(_lib MATCHES "omp")
      sif_conda_check(${OpenMP_${_lib}_LIBRARY})
    endif()
  endforeach()
endif()

# Source files
set(SOURCES
  # data structures
    src/structures/grid.c
    src/structures/catalogue.c
    src/structures/power_spectrum.c
    src/structures/chain_mesh.c
    src/structures/tessellation.c
    src/structures/cell_linked_list.c
    src/structures/field.c
    src/structures/bitmask.c
    src/structures/delta_distribution.c
    src/structures/size_function.c

  # finder
    src/finder/spherical_finder.c
    src/finder/exodus_finder.c
    src/finder/exodus_rescale.c
    src/finder/exodus_survey.c
    src/finder/exodus_volume.c
    src/finder/exodus_checkpoint.c
    src/finder/utils.c

  # measure
    src/measure/power_spectrum.c
    src/measure/profiles.c
    src/measure/radii_errors.c
    src/measure/size_function.c
    src/measure/size_function_survey.c
    src/measure/survey_volume.c
    src/measure/survey_effective_volume.c
    src/measure/delta_common.c
    src/measure/delta_distribution.c

  # model
    src/model/sigma.c
    src/model/variance_kernel.c
    src/model/bbks.c
    src/model/size_function.c
    src/model/cosmology.c
    src/model/cosmology_params.c
    src/model/excursion_set.c
    src/model/ep_upcrossing.c
    src/model/ep_emu.c
    src/model/ep_vic.c

  # io -- the HDF5 half is added below, one file or the other
    src/io/core_io.c
    src/io/file_info.c
    src/io/file_check.c
    src/io/scratch.c
    src/io/replace.c
    src/io/catalogue_io.c
    src/io/power_spectrum_io.c
    src/io/size_function_io.c
    src/io/profiles_io.c
    src/io/field_io.c
    src/io/gadget_io.c

  # math
    src/math/fft.c
    src/math/nn.c

  # utils
    src/utils/timer.c
    src/utils/logger.c
    src/utils/align.c
    src/utils/array.c
    src/utils/crc32.c
    src/utils/meta.c
    src/utils/names.c

  # library
    src/core/system.c
    src/core/threads.c
    src/core/settings.c
    src/core/clean.c
)


# The HDF5 entry points always exist; which file implements them decides
# whether they do the work or report that this build cannot.
if(SIF_WITH_HDF5)
  list(APPEND SOURCES src/io/hdf5.c src/io/gadget_hdf5.c src/io/hdf5_util.c)
else()
  list(APPEND SOURCES src/io/hdf5_off.c)
endif()
list(APPEND SOURCES src/io/hdf5_common.c)

# Likewise for FITS.
if(SIF_WITH_FITS)
  list(APPEND SOURCES src/io/fits_io.c)
else()
  list(APPEND SOURCES src/io/fits_off.c)
endif()

# What the writers of either do when it is missing, or the file is not theirs.
list(APPEND SOURCES src/io/text_fallback.c)

# Create library
add_library(sif STATIC ${SOURCES})

# The version, for the library to stamp into the files it writes.
# PRIVATE: it is the build's own idea of itself, not something a caller
# compiles against.
target_compile_definitions(sif PRIVATE SIF_VERSION_STRING="${SIF_VERSION}")

# Internal assertions. PUBLIC because the guarded macros live in headers that
# callers (and the tests) include, so both sides must agree.
if(SIF_DEBUG_CHECKS)
  target_compile_definitions(sif PUBLIC SIF_DEBUG_CHECKS)
endif()

# Include directories
target_include_directories(sif
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${FFTW3_INCLUDE}
    src
)

# HDF5 is private to the sources that use it: no public sif header includes
# hdf5.h, so nothing compiled against sif needs HDF5's headers, and a build
# without it has no trace of it at all.
if(SIF_WITH_HDF5)
  target_include_directories(sif PRIVATE
    ${HDF5_C_INCLUDE_DIRS} ${HDF5_INCLUDE_DIRS})
  target_compile_definitions(sif PRIVATE
    SIF_HAVE_HDF5 ${HDF5_C_DEFINITIONS} ${HDF5_DEFINITIONS})
  target_link_libraries(sif PRIVATE ${HDF5_C_LIBRARIES})
endif()

# The same for cfitsio: fitsio.h is seen by fits_io.c alone. A static
# libcfitsio.a carries undefined references to zlib (and, depending on how it
# was configured, libcurl), which pkg-config lists and the linker then needs.
if(SIF_WITH_FITS)
  target_include_directories(sif PRIVATE ${CFITSIO_INCLUDE})
  target_compile_definitions(sif PRIVATE SIF_HAVE_FITS)
  target_link_libraries(sif PRIVATE ${CFITSIO_LIB})
  if(CFITSIO_LIB MATCHES "\\.a$" AND PC_CFITSIO_STATIC_LIBRARIES)
    list(REMOVE_ITEM PC_CFITSIO_STATIC_LIBRARIES cfitsio)
    target_link_directories(sif PRIVATE ${PC_CFITSIO_STATIC_LIBRARY_DIRS})
    target_link_libraries(sif PRIVATE ${PC_CFITSIO_STATIC_LIBRARIES})
  endif()
endif()

# Linking
target_link_libraries(sif PRIVATE
    ${FFTW3_LIB}
    ${FFTW3F_LIB}
    ${FFTW3_THREAD_LIB}
    ${FFTW3F_THREAD_LIB}
    m
    $<$<BOOL:${OpenMP_C_FOUND}>:OpenMP::OpenMP_C>
)

if(SIF_VECTORISATION_REPORT)
  if(CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(sif PRIVATE -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize)
  elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
    target_compile_options(sif PRIVATE -fopt-info-vec-optimized -fopt-info-vec-missed)
  endif()
endif()

# tests

if(SIF_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# Where the libraries pysif and the programs link are found at run time.
#
# A build from source runs where it was built, against the FFTW, HDF5 and
# OpenMP it was linked with -- which on a cluster usually live in module
# directories the loader does not search. Without their paths recorded in the
# binary, `import pysif` or `sif-exodus` fails on libfftw3.so or libhdf5.so
# unless LD_LIBRARY_PATH is set in every job. So they are recorded: every
# directory a linked library came from, the compiler's OpenMP runtime
# included, less the system's own, which the loader searches anyway.
#
# A wheel for distribution must say OFF, as it does in pyproject.toml: it
# carries its own copies of the libraries, and must not point at directories
# on the machine that built it.
option(SIF_RECORD_RPATH
  "Record the linked libraries' directories in pysif and the programs (off for distributed wheels)"
  ON)

function(sif_record_rpath target)
  if(NOT SIF_RECORD_RPATH)
    return()
  endif()

  # One directory in a conda environment, set in cmake/conda.cmake.
  if(SIF_CONDA)
    return()
  endif()

  set_target_properties(${target} PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)

  # The OpenMP runtime arrives as a compiler flag (-fopenmp) rather than as a
  # library path, so the line above does not see it; FindOpenMP knows where it
  # is. Not a problem with the system compiler, whose runtime is in a system
  # directory -- exactly the case of a gcc loaded from a module.
  set(_omp_dirs "")
  foreach(_lib IN LISTS OpenMP_C_LIB_NAMES)
    if(OpenMP_${_lib}_LIBRARY)
      get_filename_component(_dir "${OpenMP_${_lib}_LIBRARY}" DIRECTORY)
      list(APPEND _omp_dirs "${_dir}")
    endif()
  endforeach()
  if(_omp_dirs)
    list(REMOVE_DUPLICATES _omp_dirs)
    list(REMOVE_ITEM _omp_dirs ${CMAKE_PLATFORM_IMPLICIT_LINK_DIRECTORIES})
    set_property(TARGET ${target} APPEND PROPERTY INSTALL_RPATH ${_omp_dirs})
  endif()
endfunction()

# Built in <build>/programs/, which leaves <build>/bin/ to the executables:
# the default, <build>/bin/, would hold a directory per program with the very
# names the executables need.
if(SIF_BUILD_PROGRAMS)
  add_subdirectory(bin programs)
endif()

if(SIF_BUILD_PYTHON)
  add_subdirectory(python)
endif()

# installation
#
# Not under pip: a wheel carries the extension and the programs, which have
# sif linked in, and has no place for a static library, headers and CMake
# files.

if(SKBUILD)
  return()
endif()

install(TARGETS sif
    EXPORT sifTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h"
)

install(EXPORT sifTargets
    FILE sifTargets.cmake
    NAMESPACE sif::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sif
)

# A static library carries its private dependencies into whatever links it,
# and HDF5 can arrive as an imported target rather than a path -- so a sif
# built with HDF5 has to find it again on the consumer's side. Built without,
# the consumer never hears of it.
if(SIF_WITH_HDF5)
  set(_sif_config_hdf5 "find_dependency(HDF5 COMPONENTS C)\n")
else()
  set(_sif_config_hdf5 "")
endif()

file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/sifConfig.cmake
"include(CMakeFindDependencyMacro)\n"
"find_dependency(OpenMP)\n"
"${_sif_config_hdf5}"
"include(\"\${CMAKE_CURRENT_LIST_DIR}/sifTargets.cmake\")\n"
)

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/sifConfig.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sif
)
