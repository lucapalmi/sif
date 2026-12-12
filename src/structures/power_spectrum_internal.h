/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file power_spectrum_internal.h
 * @brief What the power spectrum readers share. Private.
 */

#ifndef SIF__STRUCTURES_POWER_SPECTRUM_INTERNAL_H
#define SIF__STRUCTURES_POWER_SPECTRUM_INTERNAL_H

#include "sif/structures/power_spectrum.h"
#include "utils/meta.h"

#include <stdbool.h>

/** @brief Whether the setters would accept @p name, without logging: for the
 * readers, which skip a name the setters would refuse. */
bool sif__power_spectrum_param_name_ok(const char* name);

/** @brief The parameter store's owner, for the readers that fill it. */
const sif__meta_owner_t* sif__power_spectrum_param_owner(void);

/** @brief "h" or "physical"; NULL for anything else. */
const char* sif__pk_units_name(sif_pk_units_t units);

/** @brief The units a name says, or SIF_PK_UNITS_UNKNOWN. */
sif_pk_units_t sif__pk_units_parse(const char* name);

#endif /* SIF__STRUCTURES_POWER_SPECTRUM_INTERNAL_H */
