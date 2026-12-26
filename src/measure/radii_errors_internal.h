/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__MEASURE_RADII_ERRORS_INTERNAL_H
#define SIF__MEASURE_RADII_ERRORS_INTERNAL_H

/**
 * @file radii_errors_internal.h
 * @brief sif_radii_errors() for the finder, whose catalogue may hold voids of
 * another run.
 */

#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"

/** @brief sif_radii_errors(), or with a @p random_mesh its _survey(), without
 * the checks: voids that do not enclose the threshold are left unknown, and
 * counted in @p n_other. A NULL @p offset is none. */
SIF_NODISCARD int sif__radii_errors_fill(sif_catalogue_t* catalogue,
  const sif_chain_mesh_t* mesh, const sif_chain_mesh_t* random_mesh,
  const sif_real offset[3], sif_real threshold, uint64_t* n_other);

#endif /* SIF__MEASURE_RADII_ERRORS_INTERNAL_H */
