/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Cosmological parameters by name, as a Python dict or a Lua table gives
 * them. One place for the rules, so that no two callers read the same names
 * differently:
 *
 *   Omega_x is a fraction of the critical density, omega_x = Omega_x h^2;
 *   given both ways, they must agree, and omega_x is used;
 *   Omega_m = Omega_b + Omega_cdm + neutrinos: any two give the third;
 *   dark energy closes the sum, so it is not a parameter;
 *   a name that is a parameter but that the caller has no use for is fine,
 *   one that is not a parameter is refused.
 */

#include "sif/model/cosmology.h"

#include "sif/core/macros.h"

#include "utils/names.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>

/* Relative difference allowed between two values of one density, and the
 * absolute one that lets a rounded curvature near 0 through. */
#define AGREE_REL 1e-3
#define AGREE_ABS 1e-5

/* m_nu / (Omega_nu h^2) in eV, for three neutrinos at N_eff = 3.044: CAMB's. */
#define NEUTRINO_MASS_EV 93.04

static const char* const DENSITIES[SIF__N_DENSITIES] = {
  "m", "b", "cdm", "k", "r"};

/* The parameters other than densities. */
static const char* const NUMBERS[] = {"h", "w0", "wa", "n_s", "A_s", "sigma8",
  "sigma12", "m_nu", "T_cmb", "N_eff", "alpha_s", "k_pivot"};
static const char* const TEXTS[] = {"nu_hierarchy"};
/* Y_He is a number or "bbn". */
static const char* const EITHER[] = {"Y_He"};

/* What a power spectrum's parameters say of how it was computed: accepted, so
 * that they can be passed on as a cosmology, and never suggested. */
static const char* const RECORDS[] = {
  "de_model", "rescaled_from_z", "rescaled_method"};

/* Dark energy, by the names it goes by. */
static const char* const DARK_ENERGY[] = {
  "Omega_de", "Omega_lambda", "Omega_L", "Omega_l", "Omega_v"};

#define N_OF(a) (sizeof(a) / sizeof((a)[0]))

static int refuse(char* why, size_t cap, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(why, cap, fmt, ap);
  va_end(ap);
  return SIF_ERR_INVALID;
}

static bool in(const char* name, const char* const* names, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (strcmp(name, names[i]) == 0)
      return true;
  return false;
}

/* Which density a name is, or -1, and in which form. */
static int density_of(const char* name, bool* physical) {
  *physical = strncmp(name, "omega_", 6) == 0;
  if (!*physical && strncmp(name, "Omega_", 6) != 0)
    return -1;
  for (int d = 0; d < SIF__N_DENSITIES; d++)
    if (strcmp(name + 6, DENSITIES[d]) == 0)
      return d;
  return -1;
}

/* Name @p i of every parameter, or NULL past the last. */
static const char* name_at(size_t i, char* buf, size_t cap) {
  if (i < 2 * SIF__N_DENSITIES) {
    snprintf(buf, cap, "%s_%s", i % 2 ? "omega" : "Omega", DENSITIES[i / 2]);
    return buf;
  }
  i -= 2 * SIF__N_DENSITIES;
  if (i < N_OF(NUMBERS))
    return NUMBERS[i];
  i -= N_OF(NUMBERS);
  if (i < N_OF(TEXTS))
    return TEXTS[i];
  i -= N_OF(TEXTS);
  return i < N_OF(EITHER) ? EITHER[i] : NULL;
}

bool sif__cosmology_is_param(const char* name) {
  bool physical;
  return density_of(name, &physical) >= 0 || in(name, NUMBERS, N_OF(NUMBERS)) ||
         in(name, TEXTS, N_OF(TEXTS)) || in(name, EITHER, N_OF(EITHER));
}

/* Why a name is not a parameter: the closest ones, or all of them. */
static int refuse_unknown(const char* name, char* why, size_t cap) {
  for (size_t i = 0; i < N_OF(DARK_ENERGY); i++)
    if (strcasecmp(name, DARK_ENERGY[i]) == 0)
      return refuse(why, cap,
        "%s: not a parameter, dark energy closes the sum of the densities. "
        "Give Omega_k (0 if flat, the default)",
        name);

  char buf[16];
  const char* known;
  size_t best = (size_t)-1;
  for (size_t i = 0; (known = name_at(i, buf, sizeof buf)); i++) {
    const size_t d = sif__name_distance(name, known);
    if (d < best)
      best = d;
  }
  /* Up to a third of the name wrong, but never all of it. */
  const size_t n = strlen(name);
  const bool close = best < n && best <= (n / 3 > 1 ? n / 3 : 1);

  /* Of equally close ones, those in the case it was written in. */
  bool same_case = false;
  for (size_t i = 0; (known = name_at(i, buf, sizeof buf)); i++)
    same_case |= known[0] == name[0] && sif__name_distance(name, known) == best;

  int len = snprintf(why, cap, "%s: unknown parameter%s", name,
    close ? " (did you mean " : " (expected ");
  bool first = true;
  for (size_t i = 0;
    (known = name_at(i, buf, sizeof buf)) && len > 0 && (size_t)len < cap;
    i++) {
    if (close && (sif__name_distance(name, known) != best ||
                   (same_case && known[0] != name[0])))
      continue;
    len += snprintf(why + len, cap - (size_t)len, "%s%s",
      first ? "" : (close ? " or " : ", "), known);
    first = false;
  }
  if (len > 0 && (size_t)len < cap)
    snprintf(why + len, cap - (size_t)len, close ? "?)" : ")");
  return SIF_ERR_INVALID;
}

static bool agree(double a, double b) {
  return fabs(a - b) <= AGREE_REL * fabs(b) + AGREE_ABS;
}

int sif__cosmology_resolve(const sif__cosmology_param_t* params, uint32_t n,
  bool need_matter, sif__cosmology_resolved_t* out, char* why, size_t cap) {

  double f[SIF__N_DENSITIES] = {0}, p[SIF__N_DENSITIES] = {0};
  bool has_f[SIF__N_DENSITIES] = {0}, has_p[SIF__N_DENSITIES] = {0};
  double h = 0.0, w0 = -1.0, wa = 0.0, m_nu = 0.0;

  for (uint32_t i = 0; i < n; i++) {
    const char* name = params[i].name;
    const double v = params[i].value;
    bool physical;
    const int d = density_of(name, &physical);
    const bool text = in(name, TEXTS, N_OF(TEXTS));
    const bool either = in(name, EITHER, N_OF(EITHER));

    if (in(name, RECORDS, N_OF(RECORDS)))
      continue;
    if (!sif__cosmology_is_param(name))
      return refuse_unknown(name, why, cap);
    if (params[i].is_text ? !(text || either) : text)
      return refuse(
        why, cap, "%s: expected %s", name, text ? "text" : "a number");
    if (params[i].is_text)
      continue;
    if (!isfinite(v))
      return refuse(why, cap, "%s: %g (expected a finite number)", name, v);

    if (d >= 0) {
      if (v < 0.0 && d != SIF__DENSITY_K)
        return refuse(why, cap, "%s: %g (expected >= 0)", name, v);
      (physical ? p : f)[d] = v;
      (physical ? has_p : has_f)[d] = true;
    } else if (strcmp(name, "h") == 0) {
      if (!(v > 0.0))
        return refuse(why, cap, "h: %g (expected > 0)", v);
      h = v;
    } else if (strcmp(name, "w0") == 0) {
      w0 = v;
    } else if (strcmp(name, "wa") == 0) {
      wa = v;
    } else if (strcmp(name, "m_nu") == 0) {
      if (v < 0.0)
        return refuse(why, cap, "m_nu: %g (expected >= 0)", v);
      m_nu = v;
    }
  }

  const double h2 = h * h;
  for (int d = 0; d < SIF__N_DENSITIES; d++) {
    const char* x = DENSITIES[d];
    if (!has_p[d])
      continue;
    if (!(h > 0.0))
      return refuse(why, cap,
        "omega_%s: %g without h (omega_%s = Omega_%s h^2). Give h, or the "
        "fraction as Omega_%s",
        x, p[d], x, x, x);
    const double fraction = p[d] / h2;
    if (has_f[d] && !agree(f[d], fraction))
      return refuse(why, cap,
        "Omega_%s: %g, but omega_%s / h^2 = %g (expected the same)", x, f[d], x,
        fraction);
    f[d] = fraction;
    has_f[d] = true;
  }

  const int M = SIF__DENSITY_M, B = SIF__DENSITY_B, C = SIF__DENSITY_CDM;
  const bool matter = has_f[M] || (has_f[B] && has_f[C]);
  if (need_matter && !matter)
    return refuse(why, cap,
      "missing the matter density: Omega_m, or Omega_b and Omega_cdm (or "
      "omega_*, with h)");
  if (matter && (has_f[B] || has_f[C])) {
    if (m_nu > 0.0 && !(h > 0.0))
      return refuse(why, cap, "missing h, which m_nu needs");
    const double nu = m_nu > 0.0 ? m_nu / NEUTRINO_MASS_EV / h2 : 0.0;

    if (has_f[B] && has_f[C]) {
      const double sum = f[B] + f[C] + nu;
      if (has_f[M] && !agree(f[M], sum))
        return refuse(why, cap,
          "Omega_m: %g, but Omega_b + Omega_cdm%s = %g (expected the same)",
          f[M], nu > 0.0 ? " + neutrinos" : "", sum);
      if (!has_f[M])
        f[M] = sum;
      has_f[M] = true;
    } else {
      const int given = has_f[B] ? B : C, other = has_f[B] ? C : B;
      f[other] = f[M] - f[given] - nu;
      if (f[other] < -1e-12)
        return refuse(why, cap, "Omega_m: %g, below Omega_%s%s = %g", f[M],
          DENSITIES[given], nu > 0.0 ? " + neutrinos" : "", f[given] + nu);
      if (f[other] < 0.0)
        f[other] = 0.0;
      has_f[other] = true;
    }
  }
  has_f[SIF__DENSITY_K] = has_f[SIF__DENSITY_R] = true;

  const double sum = f[M] + f[SIF__DENSITY_K] + f[SIF__DENSITY_R];
  if (sum > 1.0 + 1e-12)
    return refuse(why, cap,
      "Omega_m + Omega_k + Omega_r: %g (expected <= 1, dark energy is the "
      "rest)",
      sum);

  out->background = (sif_cosmology_t){.Omega_m = f[M],
    .Omega_k = f[SIF__DENSITY_K],
    .Omega_r = f[SIF__DENSITY_R],
    .w0 = w0,
    .wa = wa,
    .h = h};
  out->m_nu = m_nu;
  for (int d = 0; d < SIF__N_DENSITIES; d++) {
    out->known[d] = has_f[d];
    out->fraction[d] = f[d];
    out->physical[d] = has_p[d] ? p[d] : f[d] * h2;
  }
  return SIF_OK;
}

#undef AGREE_REL
#undef AGREE_ABS
#undef NEUTRINO_MASS_EV
#undef N_OF
