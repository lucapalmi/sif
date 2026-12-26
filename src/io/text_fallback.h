/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * What the HDF5 and FITS writers do when they cannot write: in a build without
 * their library, or when the file holds something sif did not write and will
 * not replace. A writer is called at the end of a run, with the results in
 * hand, so rather than lose them it dumps the product as plain text beside the
 * requested path, at <path>.<product>.txt, warns naming that file, and
 * succeeds.
 */

#ifndef SIF__IO_TEXT_FALLBACK_H
#define SIF__IO_TEXT_FALLBACK_H

#include "sif/measure/profiles.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/power_spectrum.h"
#include "sif/structures/size_function.h"

#include <stddef.h>
#include <stdio.h>

/** @brief Who falls back, and why. */
typedef struct {
  const char* tag;    /**< Log tag of the format's module. */
  const char* format; /**< "HDF5" or "FITS". */
  /** The CMake option that builds the format in; NULL in a build that has it,
   * where the reason is the file, already logged as an error. */
  const char* option;
} sif__fallback_t;

/* Each takes the writer's own arguments and returns its status: SIF_OK once
 * the data are in the text file. */
int sif__text_fallback_catalogue(const sif__fallback_t* from,
  const char* filepath, const sif_catalogue_t* catalogue);
int sif__text_fallback_profiles(const sif__fallback_t* from,
  const char* filepath, const sif_density_profiles_t* dens,
  const sif_velocity_profiles_t* vel);
int sif__text_fallback_size_function(const sif__fallback_t* from,
  const char* filepath, const sif_size_function_t* vsf);
int sif__text_fallback_size_function_set(const sif__fallback_t* from,
  const char* filepath, const sif_size_function_set_t* set);
int sif__text_fallback_power_spectrum(const sif__fallback_t* from,
  const char* filepath, const sif_power_spectrum_t* ps);

/* Their parts, for a dump of anything else: the path, the warning, and the
 * close that says whether every byte reached the file. */
int sif__text_fallback_path(const sif__fallback_t* from, char* buf, size_t len,
  const char* filepath, const char* product);
void sif__text_fallback_warn(
  const sif__fallback_t* from, const char* filepath, const char* dump);
int sif__text_fallback_close(
  const sif__fallback_t* from, FILE* f, const char* dump);

#endif /* SIF__IO_TEXT_FALLBACK_H */
