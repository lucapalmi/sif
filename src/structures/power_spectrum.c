/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/structures/power_spectrum.h"

#include "sif/utils/logger.h"
#include "utils/logger_internal.h"
#include "structures/power_spectrum_internal.h"
#include "utils/meta.h"

#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TAG "structures.power_spectrum"

/*
 * A table and what it is. sif's models never read the metadata -- they take
 * k and P -- but a spectrum that has been saved and loaded a month later is
 * only worth something if it still says its units, its redshifts and the
 * cosmology behind it, so the struct carries them and every writer keeps them.
 */

/* A bare omega_*: Omega_b and omega_b differ only by case, which the
 * case-insensitive store cannot tell apart, so the kind goes in the name. */
static bool param_reserved(const char* key) {
  return strncmp(key, "omega_", 6) == 0;
}

static const sif__meta_owner_t OWNER = {TAG, "power spectrum parameter",
  param_reserved,
  "omega_* is ambiguous: frac_omega_* for Omega, phys_omega_* for Omega h^2"};

static bool units_ok(sif_pk_units_t units) {
  return units == SIF_PK_UNITS_H || units == SIF_PK_UNITS_PHYSICAL;
}

sif_power_spectrum_t* sif_power_spectrum_alloc(
  uint32_t n_k, uint32_t n_z, sif_pk_units_t units) {

  if (n_k < 2 || n_z < 1 || !units_ok(units)) {
    SIF_LOG_ERROR(TAG,
      "power spectrum: n_k %u, n_z %u, units %d (expected n_k >= 2, n_z >= 1, "
      "units h or physical)",
      n_k, n_z, (int)units);
    return NULL;
  }

  sif_power_spectrum_t* ps = calloc(1, sizeof *ps);
  if (!ps) {
    SIF_LOG_ERROR(TAG, "power spectrum: out of memory");
    return NULL;
  }
  ps->n_k = n_k;
  ps->n_z = n_z;
  ps->units = units;
  ps->_params = sif__meta_empty();
  ps->k = calloc(n_k, sizeof(sif_real));
  ps->z = calloc(n_z, sizeof(sif_real));
  ps->pk = calloc((size_t)n_k * n_z, sizeof(sif_real));
  if (!ps->k || !ps->z || !ps->pk) {
    SIF_LOG_ERROR(TAG, "power spectrum: %u x %u values: out of memory", n_z,
      n_k);
    sif_power_spectrum_free(ps);
    return NULL;
  }
  return ps;
}

void sif_power_spectrum_free(sif_power_spectrum_t* ps) {
  if (!ps)
    return;
  free(ps->k);
  free(ps->z);
  free(ps->pk);
  free(ps->n_modes);
  free(ps->shot_noise);
  free(ps->kind);
  free(ps->species);
  free(ps->backend);
  free(ps->backend_version);
  sif__meta_clear(&ps->_params);
  free(ps);
}

int sif__power_spectrum_reserve_n_modes(sif_power_spectrum_t* ps) {
  if (!ps->n_modes)
    ps->n_modes = calloc(ps->n_k, sizeof(uint64_t));
  if (!ps->n_modes) {
    SIF_LOG_ERROR(TAG, "power spectrum: n_modes: out of memory");
    return SIF_ERR_ALLOC;
  }
  return SIF_OK;
}

int sif__power_spectrum_reserve_shot_noise(sif_power_spectrum_t* ps) {
  if (!ps->shot_noise)
    ps->shot_noise = calloc(ps->n_k, sizeof(sif_real));
  if (!ps->shot_noise) {
    SIF_LOG_ERROR(TAG, "power spectrum: shot_noise: out of memory");
    return SIF_ERR_ALLOC;
  }
  return SIF_OK;
}

/* A copy of an origin string, into *slot; NULL stays NULL. */
static int set_string(char** slot, const char* name, const char* value) {
  if (!value) {
    free(*slot);
    *slot = NULL;
    return SIF_OK;
  }
  if (strpbrk(value, "\n\r\"")) {
    SIF_LOG_ERROR(TAG,
      "power spectrum %s: \"%s\": holds a line break or a double quote", name,
      value);
    return SIF_ERR_INVALID;
  }
  char* copy = strdup(value);
  if (!copy) {
    SIF_LOG_ERROR(TAG, "power spectrum %s: out of memory", name);
    return SIF_ERR_ALLOC;
  }
  free(*slot);
  *slot = copy;
  return SIF_OK;
}

int sif_power_spectrum_set_origin(sif_power_spectrum_t* ps, const char* kind,
  const char* species, const char* backend, const char* backend_version) {
  if (!ps) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_set_origin: NULL power spectrum");
    return SIF_ERR_INVALID;
  }
  int status;
  if ((status = set_string(&ps->kind, "kind", kind)) != SIF_OK ||
      (status = set_string(&ps->species, "species", species)) != SIF_OK ||
      (status = set_string(&ps->backend, "backend", backend)) != SIF_OK ||
      (status = set_string(&ps->backend_version, "backend_version",
         backend_version)) != SIF_OK)
    return status;
  return SIF_OK;
}

int sif_power_spectrum_check(const sif_power_spectrum_t* ps) {
  if (!ps) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_check: NULL power spectrum");
    return SIF_ERR_INVALID;
  }
  if (!units_ok(ps->units)) {
    SIF_LOG_ERROR(TAG, "power spectrum: units %d (expected h or physical)",
      (int)ps->units);
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < ps->n_k; i++) {
    if (!(ps->k[i] > 0.0f) || !isfinite((double)ps->k[i])) {
      SIF_LOG_ERROR(TAG, "power spectrum: k[%u]: %g (expected > 0)", i,
        (double)ps->k[i]);
      return SIF_ERR_INVALID;
    }
    if (i > 0 && !(ps->k[i] > ps->k[i - 1])) {
      SIF_LOG_ERROR(TAG,
        "power spectrum: k[%u]: %g after %g (expected ascending)", i,
        (double)ps->k[i], (double)ps->k[i - 1]);
      return SIF_ERR_INVALID;
    }
  }
  for (uint32_t i = 0; i < ps->n_z; i++)
    if (!(ps->z[i] > -1.0f) || !isfinite((double)ps->z[i])) {
      SIF_LOG_ERROR(TAG, "power spectrum: z[%u]: %g (expected > -1)", i,
        (double)ps->z[i]);
      return SIF_ERR_INVALID;
    }
  for (size_t i = 0; i < (size_t)ps->n_k * ps->n_z; i++)
    if (!isfinite((double)ps->pk[i])) {
      SIF_LOG_ERROR(TAG, "power spectrum: pk[%zu, %zu]: %g (expected finite)",
        i / ps->n_k, i % ps->n_k, (double)ps->pk[i]);
      return SIF_ERR_INVALID;
    }
  if ((ps->n_modes || ps->shot_noise) && ps->n_z != 1) {
    SIF_LOG_ERROR(TAG,
      "power spectrum: %s at %u redshifts (expected 1 for a measurement)",
      ps->n_modes ? "n_modes" : "shot_noise", ps->n_z);
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; ps->n_modes && i < ps->n_k; i++)
    if (ps->n_modes[i] == 0) {
      SIF_LOG_ERROR(TAG, "power spectrum: n_modes[%u]: 0 (expected > 0)", i);
      return SIF_ERR_INVALID;
    }
  for (uint32_t i = 0; ps->shot_noise && i < ps->n_k; i++)
    if (!(ps->shot_noise[i] >= 0.0f) || !isfinite((double)ps->shot_noise[i])) {
      SIF_LOG_ERROR(TAG, "power spectrum: shot_noise[%u]: %g (expected >= 0)",
        i, (double)ps->shot_noise[i]);
      return SIF_ERR_INVALID;
    }
  return SIF_OK;
}

int sif_power_spectrum_assign(sif_power_spectrum_t* ps, const sif_real* k,
  const sif_real* pk, const sif_real* z) {
  if (!ps || !k || !pk || !z) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_assign: NULL %s",
      !ps ? "power spectrum" : !k ? "k" : !pk ? "pk" : "z");
    return SIF_ERR_INVALID;
  }

  /* Checked through a view of the caller's arrays, before anything of ps is
   * overwritten. The check reads them only. */
  sif_power_spectrum_t view = *ps;
  view.k = (sif_real*)k;
  view.pk = (sif_real*)pk;
  view.z = (sif_real*)z;
  const int status = sif_power_spectrum_check(&view);
  if (status != SIF_OK)
    return status;

  memcpy(ps->k, k, ps->n_k * sizeof(sif_real));
  memcpy(ps->z, z, ps->n_z * sizeof(sif_real));
  memcpy(ps->pk, pk, (size_t)ps->n_k * ps->n_z * sizeof(sif_real));
  return SIF_OK;
}

sif_power_spectrum_t* sif_power_spectrum_copy(const sif_power_spectrum_t* ps) {
  if (!ps) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_copy: NULL power spectrum");
    return NULL;
  }
  sif_power_spectrum_t* out =
    sif_power_spectrum_alloc(ps->n_k, ps->n_z, ps->units);
  if (!out)
    return NULL;
  memcpy(out->k, ps->k, ps->n_k * sizeof(sif_real));
  memcpy(out->z, ps->z, ps->n_z * sizeof(sif_real));
  memcpy(out->pk, ps->pk, (size_t)ps->n_k * ps->n_z * sizeof(sif_real));
  if ((ps->n_modes && sif__power_spectrum_reserve_n_modes(out) != SIF_OK) ||
      (ps->shot_noise &&
        sif__power_spectrum_reserve_shot_noise(out) != SIF_OK)) {
    sif_power_spectrum_free(out);
    return NULL;
  }
  if (ps->n_modes)
    memcpy(out->n_modes, ps->n_modes, ps->n_k * sizeof(uint64_t));
  if (ps->shot_noise)
    memcpy(out->shot_noise, ps->shot_noise, ps->n_k * sizeof(sif_real));
  if (sif_power_spectrum_set_origin(out, ps->kind, ps->species, ps->backend,
        ps->backend_version) != SIF_OK ||
      sif__meta_copy(&out->_params, &OWNER, &ps->_params) != SIF_OK) {
    sif_power_spectrum_free(out);
    return NULL;
  }
  return out;
}

int sif_power_spectrum_convert_units(
  sif_power_spectrum_t* ps, sif_pk_units_t units) {
  if (!ps || !units_ok(units)) {
    SIF_LOG_ERROR(TAG,
      "sif_power_spectrum_convert_units: %s (expected units h or physical)",
      ps ? "invalid units" : "NULL power spectrum");
    return SIF_ERR_INVALID;
  }
  if (ps->units == units)
    return SIF_OK;

  const sif_meta_kind_t kind = sif__meta_kind(&ps->_params, "h");
  const double h = sif__meta_real_get(&ps->_params, "h");
  if ((kind != SIF_META_REAL && kind != SIF_META_INT) || !(h > 0.0)) {
    SIF_LOG_ERROR(TAG,
      "power spectrum: no positive parameter h, cannot convert units. Set h "
      "first.");
    return SIF_ERR_INVALID;
  }

  /* k [h/Mpc] = k [1/Mpc] / h, P [(Mpc/h)^3] = P [Mpc^3] h^3. */
  const double fk = units == SIF_PK_UNITS_H ? 1.0 / h : h;
  const double fp = units == SIF_PK_UNITS_H ? h * h * h : 1.0 / (h * h * h);
  for (uint32_t i = 0; i < ps->n_k; i++)
    ps->k[i] = (sif_real)((double)ps->k[i] * fk);
  for (size_t i = 0; i < (size_t)ps->n_k * ps->n_z; i++)
    ps->pk[i] = (sif_real)((double)ps->pk[i] * fp);
  for (uint32_t i = 0; ps->shot_noise && i < ps->n_k; i++)
    ps->shot_noise[i] = (sif_real)((double)ps->shot_noise[i] * fp);
  ps->units = units;
  return SIF_OK;
}

/* --- parameters --- */

static int need(const sif_power_spectrum_t* ps) {
  if (!ps) {
    SIF_LOG_ERROR(TAG, "power spectrum: NULL");
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif_power_spectrum_param_int_set(
  sif_power_spectrum_t* ps, const char* name, int64_t value) {
  return need(ps) != SIF_OK
           ? SIF_ERR_INVALID
           : sif__meta_int_set(&ps->_params, &OWNER, name, value);
}

int sif_power_spectrum_param_real_set(
  sif_power_spectrum_t* ps, const char* name, double value) {
  return need(ps) != SIF_OK
           ? SIF_ERR_INVALID
           : sif__meta_real_set(&ps->_params, &OWNER, name, value);
}

int sif_power_spectrum_param_string_set(
  sif_power_spectrum_t* ps, const char* name, const char* value) {
  return need(ps) != SIF_OK
           ? SIF_ERR_INVALID
           : sif__meta_string_set(&ps->_params, &OWNER, name, value);
}

sif_meta_kind_t sif_power_spectrum_param_kind(
  const sif_power_spectrum_t* ps, const char* name) {
  return ps ? sif__meta_kind(&ps->_params, name) : SIF_META_MISSING;
}

int64_t sif_power_spectrum_param_int_get(
  const sif_power_spectrum_t* ps, const char* name) {
  return ps ? sif__meta_int_get(&ps->_params, name) : 0;
}

double sif_power_spectrum_param_real_get(
  const sif_power_spectrum_t* ps, const char* name) {
  return ps ? sif__meta_real_get(&ps->_params, name) : 0.0;
}

const char* sif_power_spectrum_param_string_get(
  const sif_power_spectrum_t* ps, const char* name) {
  return ps ? sif__meta_string_get(&ps->_params, name) : NULL;
}

uint32_t sif_power_spectrum_param_count(const sif_power_spectrum_t* ps) {
  return ps ? sif__meta_count(&ps->_params) : 0;
}

const char* sif_power_spectrum_param_name(
  const sif_power_spectrum_t* ps, uint32_t index) {
  return ps ? sif__meta_name(&ps->_params, index) : NULL;
}

const sif__meta_owner_t* sif__power_spectrum_param_owner(void) {
  return &OWNER;
}


const char* sif__pk_units_name(sif_pk_units_t units) {
  return units == SIF_PK_UNITS_H          ? "h"
         : units == SIF_PK_UNITS_PHYSICAL ? "physical"
                                          : NULL;
}

sif_pk_units_t sif__pk_units_parse(const char* name) {
  if (!name)
    return SIF_PK_UNITS_UNKNOWN;
  if (strcmp(name, "h") == 0)
    return SIF_PK_UNITS_H;
  if (strcmp(name, "physical") == 0)
    return SIF_PK_UNITS_PHYSICAL;
  return SIF_PK_UNITS_UNKNOWN;
}
