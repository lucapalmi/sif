/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file survey_volume.h
 * @brief Comoving volume of a survey from its random catalogue.
 */

#ifndef SIF_MEASURE_SURVEY_VOLUME_H
#define SIF_MEASURE_SURVEY_VOLUME_H

#include "sif/core/macros.h"
#include "sif/structures/field.h"

/**
 * @brief Comoving volume of a survey footprint from its randoms.
 *
 * @param randoms Random catalogue, in Cartesian coordinates; not modified
 * @param observer Observer position; NULL for the origin
 * @param[out] volume Volume, in the cube of the position units
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
SIF_NODISCARD int sif_survey_volume(
  const sif_field_t* randoms, const sif_real observer[3], sif_real* volume);

#endif /* SIF_MEASURE_SURVEY_VOLUME_H */
