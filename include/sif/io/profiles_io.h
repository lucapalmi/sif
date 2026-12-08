/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file profiles_io.h
 * @brief Plain-text stacked void profiles.
 */

#ifndef SIF_IO_PROFILES_IO_H
#define SIF_IO_PROFILES_IO_H

#include "sif/core/macros.h"
#include "sif/measure/profiles.h"
#include "sif/structures/catalogue.h"

/**
 * @brief Writes profiles to a text file.
 *
 * @param filepath Output file, overwritten if it exists
 * @param dens Density profiles; NULL to leave out
 * @param vel Velocity profiles; NULL to leave out
 * @param cat Catalogue the profiles were measured on
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a write
 * error.
 */
int sif_profiles_write_ascii(const char* filepath,
  const sif_density_profiles_t* dens, const sif_velocity_profiles_t* vel,
  const sif_catalogue_t* cat);

/**
 * @brief Reads the header of a profile file.
 *
 * @param filepath Input file
 * @param[out] out_n_voids Number of voids; NULL to skip
 * @param[out] out_n_bins Number of bins; NULL to skip
 * @param[out] out_ext Outer edge, in units of the void radius; NULL to skip
 * @param[out] out_has_density Non-zero if densities are present; NULL to skip
 * @param[out] out_has_velocity Non-zero if velocities are present; NULL to
 * skip
 * @param[out] out_differential Non-zero for shell contrasts; NULL to skip
 *
 * @return SIF_OK, or SIF_ERR_INVALID on an unreadable header.
 */
SIF_NODISCARD int sif_profiles_read_header_ascii(const char* filepath,
  uint64_t* out_n_voids, uint32_t* out_n_bins, sif_real* out_ext,
  int* out_has_density, int* out_has_velocity, int* out_differential);

/**
 * @brief Reads a profile file.
 *
 * @param filepath Input file
 * @param[out] out_cat Catalogue of the voids; NULL to skip
 * @param[out] out_dens Density profiles; NULL to skip
 * @param[out] out_vel Velocity profiles; NULL to skip
 *
 * @return SIF_OK, SIF_ERR_INVALID on an invalid file or request,
 * SIF_ERR_ALLOC on a failed allocation. On failure all outputs are NULL.
 */
SIF_NODISCARD int sif_profiles_read_ascii(const char* filepath,
  sif_catalogue_t** out_cat, sif_density_profiles_t** out_dens,
  sif_velocity_profiles_t** out_vel);

#endif /* SIF_IO_PROFILES_IO_H */
