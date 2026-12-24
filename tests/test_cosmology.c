/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Comoving distances, and the conversion of sky coordinates that uses them.
 *
 * The distance is checked against the three universes where it has a closed
 * form, and a w0waCDM one against a brute-force integral written here; the
 * conversion against directions whose positions are known exactly; and every
 * function that reads positions as lengths against a field still holding sky
 * coordinates, which it has to refuse. The way back -- void centres to the
 * sky -- is checked as the inverse of the way in.
 */

#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/io/catalogue_io.h"
#include "sif/io/field_io.h"
#include "sif/measure/profiles.h"
#include "sif/model/cosmology.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model/cosmology_internal.h"
#include "test_util.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define DH SIF_HUBBLE_DISTANCE

static double rel(double a, double b) {
  return fabs(a - b) / fmax(fabs(b), 1e-300);
}

/* --- distances ---------------------------------------------------------- */

static void check_closed_form(
  const char* label, const sif_cosmology_t* c, double (*exact)(double)) {

  static const double zs[] = {0.0, 0.01, 0.3, 1.0, 2.5, 7.0};
  for (size_t i = 0; i < sizeof(zs) / sizeof(zs[0]); i++) {
    double d = -1.0;
    const int s = sif_cosmology_comoving_distance(c, zs[i], &d);
    const double want = exact(zs[i]);
    CHECK(s == SIF_OK && (want == 0.0 ? d == 0.0 : rel(d, want) < 1e-12),
      "%s: D_C(%g) = %.15g, expected %.15g", label, zs[i], d, want);
  }
}

static double eds(double z) { return 2.0 * DH * (1.0 - 1.0 / sqrt(1.0 + z)); }
static double milne(double z) { return DH * log1p(z); }
static double de_sitter(double z) { return DH * z; }

/* The integral by brute force: Simpson with a million intervals. */
static double brute(const sif_cosmology_t* c, double z) {
  const int n = 1000000;
  const double h = z / n;
  double sum = 0.0;
  for (int i = 0; i <= n; i++) {
    const double x = i * h, a1 = 1.0 + x;
    const double de = 1.0 - c->Omega_m - c->Omega_k - c->Omega_r;
    const double e2 =
      c->Omega_r * pow(a1, 4) + c->Omega_m * pow(a1, 3) + c->Omega_k * a1 * a1 +
      de * pow(a1, 3.0 * (1.0 + c->w0 + c->wa)) * exp(-3.0 * c->wa * x / a1);
    const double w = (i == 0 || i == n) ? 1.0 : (i % 2 ? 4.0 : 2.0);
    sum += w / sqrt(e2);
  }
  return DH * sum * h / 3.0;
}

static void test_distances(void) {
  printf("comoving distances\n");

  check_closed_form("Einstein-de Sitter",
    &(sif_cosmology_t){1.0, 0.0, 0.0, -1.0, 0.0, 0.0}, eds);
  check_closed_form(
    "empty (Milne)", &(sif_cosmology_t){0.0, 1.0, 0.0, -1.0, 0.0, 0.0}, milne);
  check_closed_form(
    "de Sitter", &(sif_cosmology_t){0.0, 0.0, 0.0, -1.0, 0.0, 0.0}, de_sitter);

  /* w0waCDM, open, with radiation: nothing is special about it. */
  const sif_cosmology_t w0wa = {0.3, 0.05, 8.5e-5, -0.8, -0.6, 0.0};
  static const double zs[] = {0.5, 1.2, 3.0};
  for (size_t i = 0; i < 3; i++) {
    double d;
    CHECK(sif_cosmology_comoving_distance(&w0wa, zs[i], &d) == SIF_OK &&
            rel(d, brute(&w0wa, zs[i])) < 1e-10,
      "w0waCDM: D_C(%g) = %.12g, brute force %.12g", zs[i], d,
      brute(&w0wa, zs[i]));
  }

  /* The flat LambdaCDM preset is what it says. */
  double a, b;
  CHECK(sif_cosmology_comoving_distance(
          SIF_COSMOLOGY_FLAT_LCDM(0.31), 1.0, &a) == SIF_OK &&
          sif_cosmology_comoving_distance(
            &(sif_cosmology_t){0.31, 0.0, 0.0, -1.0, 0.0, 0.0}, 1.0, &b) ==
            SIF_OK &&
          a == b,
    "the flat LambdaCDM preset differs from the parameters it stands for");

  /* What it refuses. */
  double d = 0.0;
  CHECK(sif_cosmology_comoving_distance(NULL, 1.0, &d) == SIF_ERR_INVALID,
    "accepted no cosmology");
  CHECK(sif_cosmology_comoving_distance(&w0wa, -0.1, &d) == SIF_ERR_INVALID,
    "accepted a negative redshift");
  CHECK(sif_cosmology_comoving_distance(&w0wa, NAN, &d) == SIF_ERR_INVALID,
    "accepted a NaN redshift");
  CHECK(sif_cosmology_comoving_distance(
          &(sif_cosmology_t){-0.1, 0.0, 0.0, -1.0, 0.0, 0.0}, 1.0, &d) ==
          SIF_ERR_INVALID,
    "accepted a negative density");
  CHECK(sif_cosmology_comoving_distance(
          SIF_COSMOLOGY_FLAT_LCDM(1.1), 1.0, &d) == SIF_ERR_INVALID,
    "accepted a negative dark energy");
  /* No matter, Omega_k = -2 and so dark energy 3: E^2 = 3 - 2 (1+z)^2, which
   * turns negative past z = 0.22 -- a bounce, with no past beyond it. */
  CHECK(sif_cosmology_comoving_distance(
          &(sif_cosmology_t){0.0, -2.0, 0.0, -1.0, 0.0, 0.0}, 3.0, &d) ==
          SIF_ERR_RANGE,
    "accepted a cosmology with no expansion history out to z = 3");
}

/* --- another epoch ------------------------------------------------------- */

/* The cosmology seen from z has the same expansion history. */
static void test_epoch(void) {
  printf("the cosmology at another epoch\n");

  const sif_cosmology_t c = {0.3, 0.05, 8.5e-5, -0.8, -0.6, 0.7};
  sif_cosmology_t at, back;
  CHECK(sif__cosmology_at(&c, 1.5, &at) == SIF_OK &&
          sif__cosmology_at(&at, 1.0 / 2.5 - 1.0, &back) == SIF_OK,
    "no cosmology at z = 1.5");
  CHECK(rel(back.Omega_m, c.Omega_m) < 1e-12 &&
          rel(back.Omega_k, c.Omega_k) < 1e-12 &&
          rel(back.Omega_r, c.Omega_r) < 1e-12 && rel(back.w0, c.w0) < 1e-12 &&
          rel(back.wa, c.wa) < 1e-12 && rel(back.h, c.h) < 1e-12,
    "z = 1.5 and back is another cosmology");

  /* D(0 to 4) - D(0 to 1.5), from here and, in units of c / H(z), from there:
   * 1 + z = 5 is 1 + z = 2 seen from 1.5. */
  double far, near, there;
  CHECK(sif_cosmology_comoving_distance(&c, 4.0, &far) == SIF_OK &&
          sif_cosmology_comoving_distance(&c, 1.5, &near) == SIF_OK &&
          sif_cosmology_comoving_distance(&at, 1.0, &there) == SIF_OK,
    "no distances");
  /* H(z) = at.h, comoving lengths 1 + z shorter there. */
  CHECK(rel(there * (c.h / at.h) * 2.5, far - near) < 1e-10,
    "distances from z = 1.5: %.12g, expected %.12g", there * (c.h / at.h) * 2.5,
    far - near);

  const double m = 0.31 * 8.0;
  CHECK(sif__cosmology_at(SIF_COSMOLOGY_FLAT_LCDM(0.31), 1.0, &at) == SIF_OK &&
          rel(at.Omega_m, m / (m + 0.69)) < 1e-14 && at.w0 == -1.0,
    "Omega_m(z = 1) = %.15g", at.Omega_m);
  CHECK(sif__cosmology_at(&c, -1.0, &at) == SIF_ERR_INVALID, "accepted z = -1");
}

/* --- functions of redshift ----------------------------------------------- */

static void test_functions(void) {
  printf("expansion, matter density and growth\n");
  const double z[4] = {1100.0, 1.0, 0.0, -0.5};
  double v[4], w[4];

  /* Einstein-de Sitter: E = (1 + z)^3/2, D = a, f = 1, whichever way D is
   * normalised. */
  const sif_cosmology_t* eds = SIF_COSMOLOGY_FLAT_LCDM(1.0);
  CHECK(sif_cosmology_expansion_rate(eds, z, 4, v) == SIF_OK, "no E");
  for (int i = 0; i < 4; i++)
    CHECK(
      rel(v[i], pow(1.0 + z[i], 1.5)) < 1e-14, "EdS: E(%g) = %g", z[i], v[i]);
  for (int normalised = 0; normalised < 2; normalised++) {
    CHECK(sif_cosmology_growth_factor(eds, z, 4, normalised, v) == SIF_OK &&
            sif_cosmology_growth_rate(eds, z, 4, w) == SIF_OK,
      "no growth");
    for (int i = 0; i < 4; i++)
      CHECK(rel(v[i], 1.0 / (1.0 + z[i])) < 1e-13 && rel(w[i], 1.0) < 1e-13,
        "EdS: D(%g) = %.15g, f = %.15g", z[i], v[i], w[i]);
  }

  /* Matter and radiation: D = a + (2/3) a_eq (Meszaros 1974). */
  const sif_cosmology_t early = {0.999, 0.0, 0.001, -1.0, 0.0, 0.0};
  CHECK(sif_cosmology_growth_factor(&early, z, 4, false, v) == SIF_OK &&
          sif_cosmology_growth_rate(&early, z, 4, w) == SIF_OK,
    "no growth with radiation");
  for (int i = 0; i < 4; i++) {
    const double a = 1.0 / (1.0 + z[i]), d = a + 2.0 / 3.0 * 0.001 / 0.999;
    CHECK(rel(v[i], d) < 1e-9 && rel(w[i], a / d) < 1e-9,
      "matter and radiation: D(%g) = %.12g, expected %.12g", z[i], v[i], d);
  }

  /* As the cosmology of another epoch has them. */
  const sif_cosmology_t c = {0.3, 0.05, 8.5e-5, -0.8, -0.6, 0.7};
  sif_cosmology_t at;
  CHECK(sif_cosmology_Omega_m(&c, z, 4, v) == SIF_OK &&
          sif_cosmology_hubble_rate(&c, z, 4, w) == SIF_OK,
    "no Omega_m or H");
  for (int i = 0; i < 4; i++)
    CHECK(sif__cosmology_at(&c, z[i], &at) == SIF_OK &&
            rel(v[i], at.Omega_m) < 1e-14 && rel(w[i], 100.0 * at.h) < 1e-14,
      "z = %g: Omega_m %g, H %g", z[i], v[i], w[i]);

  /* D(0) = 1, and D at a redshift does not depend on the others. */
  double one;
  CHECK(sif_cosmology_growth_factor(&c, z, 4, true, v) == SIF_OK &&
          sif_cosmology_growth_factor(&c, &z[1], 1, true, &one) == SIF_OK &&
          v[2] == 1.0 && v[1] == one,
    "normalised: D(0) = %.17g, D(1) = %.17g and %.17g", v[2], v[1], one);
  CHECK(sif_cosmology_growth_factor(&c, NULL, 0, true, NULL) == SIF_OK,
    "refused no redshifts");

  const double bad = -1.0;
  const sif_cosmology_t no_matter = {0.0, 0.0, 0.0, -1.0, 0.0, 0.0};
  const sif_cosmology_t loiter = {0.01, -2.0, 0.0, -1.0, 0.0, 0.0};
  const double three = 3.0;
  CHECK(sif_cosmology_expansion_rate(&c, &bad, 1, v) == SIF_ERR_INVALID &&
          sif_cosmology_growth_rate(&c, &bad, 1, v) == SIF_ERR_INVALID,
    "accepted z = -1");
  CHECK(
    sif_cosmology_hubble_rate(eds, z, 4, v) == SIF_ERR_INVALID, "H without h");
  CHECK(sif_cosmology_growth_rate(&no_matter, z, 4, v) == SIF_ERR_INVALID,
    "growth without matter");
  CHECK(sif_cosmology_expansion_rate(&loiter, &three, 1, v) == SIF_ERR_RANGE &&
          sif_cosmology_growth_rate(&loiter, &three, 1, v) == SIF_ERR_RANGE,
    "accepted a cosmology with no expansion history");
  CHECK(sif_cosmology_growth_factor(&c, z, 4, true, NULL) == SIF_ERR_INVALID &&
          sif_cosmology_Omega_m(&c, NULL, 4, v) == SIF_ERR_INVALID &&
          sif_cosmology_growth_rate(NULL, z, 4, v) == SIF_ERR_INVALID,
    "accepted NULL");
}

/* --- parameters by name -------------------------------------------------- */

#define P(...)                                                                 \
  (const sif__cosmology_param_t[]){__VA_ARGS__},                               \
    sizeof((const sif__cosmology_param_t[]){__VA_ARGS__}) /                    \
      sizeof(sif__cosmology_param_t)

static void test_params(void) {
  printf("parameters by name\n");
  sif__cosmology_resolved_t r;
  char why[512];

  CHECK(sif__cosmology_resolve(
          P({"Omega_m", 0.31}), true, &r, why, sizeof why) == SIF_OK &&
          r.background.Omega_m == 0.31 && r.background.Omega_k == 0.0 &&
          r.background.Omega_r == 0.0 && r.background.w0 == -1.0 &&
          r.background.wa == 0.0 && r.background.h == 0.0 &&
          !r.known[SIF__DENSITY_B],
    "Omega_m alone: %s", why);

  /* Both forms, neutrinos, and parameters no background needs. */
  CHECK(
    sif__cosmology_resolve(
      P({"h", 0.7}, {"omega_b", 0.0224}, {"Omega_cdm", 0.25}, {"m_nu", 0.09304},
        {"nu_hierarchy", 0.0, true}, {"n_s", 0.96}, {"A_s", 2.1e-9}),
      true, &r, why, sizeof why) == SIF_OK &&
      rel(r.background.Omega_m, (0.0224 + 0.001) / 0.49 + 0.25) < 1e-12 &&
      r.physical[SIF__DENSITY_B] == 0.0224 &&
      r.fraction[SIF__DENSITY_CDM] == 0.25 &&
      rel(r.physical[SIF__DENSITY_CDM], 0.1225) < 1e-12,
    "mixed forms: %s", why);

  /* The third of Omega_m, Omega_b and Omega_cdm. */
  CHECK(sif__cosmology_resolve(P({"Omega_m", 0.31}, {"Omega_b", 0.05}), true,
          &r, why, sizeof why) == SIF_OK &&
          rel(r.fraction[SIF__DENSITY_CDM], 0.26) < 1e-12,
    "Omega_cdm from the others: %s", why);

  /* Given twice: the physical one is used, if they agree. */
  CHECK(sif__cosmology_resolve(
          P({"h", 0.7}, {"Omega_m", 0.3001}, {"omega_m", 0.147}), true, &r, why,
          sizeof why) == SIF_OK &&
          r.background.Omega_m == 0.147 / (0.7 * 0.7),
    "the physical density is not the one used: %s", why);

  const struct {
    sif__cosmology_param_t p[4];
    uint32_t n;
    const char* want;
  } bad[] = {
    {{{"h", 0.7}, {"Omega_m", 0.31}, {"omega_m", 0.147}}, 3,
      "expected the same"},
    {{{"Omega_m", 0.31}, {"Omega_b", 0.05}, {"Omega_cdm", 0.2}}, 3,
      "Omega_b + Omega_cdm = 0.25"},
    {{{"Omega_m", 0.04}, {"Omega_b", 0.05}}, 2, "below Omega_b"},
    {{{"omega_m", 0.147}}, 1, "without h"},
    {{{"Omega_b", 0.05}}, 1, "missing the matter density"},
    {{{"Omega_m", 0.3}, {"Omega_de", 0.7}}, 2, "Give Omega_k"},
    {{{"Omega_m", 0.3}, {"omega_lambda", 0.7}}, 2, "Give Omega_k"},
    {{{"Omega_m", 0.3}, {"sigma_8", 0.8}}, 2, "did you mean sigma8?"},
    {{{"Omega_m", 0.3}, {"banana", 1.0}}, 2, "expected Omega_m, omega_m"},
    {{{"Omega_m", 1.1}}, 1, "expected <= 1"},
    {{{"Omega_m", -0.1}}, 1, "expected >= 0"},
    {{{"Omega_m", NAN}}, 1, "finite"},
    {{{"Omega_m", 0.0, true}}, 1, "expected a number"},
    {{{"Omega_m", 0.3}, {"nu_hierarchy", 1.0}}, 2, "expected text"},
    {{{"Omega_m", 0.3}, {"h", 0.0}}, 2, "h: 0 (expected > 0)"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    why[0] = '\0';
    CHECK(sif__cosmology_resolve(
            bad[i].p, bad[i].n, true, &r, why, sizeof why) == SIF_ERR_INVALID &&
            strstr(why, bad[i].want),
      "case %zu: '%s' (expected '%s')", i, why, bad[i].want);
  }

  /* h alone, for who needs no matter; what is given is checked all the same. */
  CHECK(sif__cosmology_resolve(P({"h", 0.7}, {"Omega_b", 0.05}), false, &r, why,
          sizeof why) == SIF_OK &&
          r.background.h == 0.7 && !r.known[SIF__DENSITY_M] &&
          !r.known[SIF__DENSITY_CDM] && r.fraction[SIF__DENSITY_B] == 0.05,
    "no matter density: %s", why);
  CHECK(sif__cosmology_resolve(P({"h", -0.7}), false, &r, why, sizeof why) ==
          SIF_ERR_INVALID,
    "accepted h < 0");

  /* How a spectrum was computed is no parameter, but passes. */
  CHECK(sif__cosmology_resolve(P({"Omega_m", 0.3}, {"de_model", 0.0, true},
                                 {"rescaled_from_z", 1.0}),
          true, &r, why, sizeof why) == SIF_OK &&
          !sif__cosmology_is_param("de_model") &&
          sif__cosmology_is_param("omega_cdm") &&
          !sif__cosmology_is_param("omega_de"),
    "a spectrum's records: %s", why);

  /* A message longer than its buffer is cut, not overrun. */
  char tiny[24];
  memset(tiny, 'x', sizeof tiny);
  CHECK(sif__cosmology_resolve(P({"banana", 1.0}), true, &r, tiny, 16) ==
            SIF_ERR_INVALID &&
          strlen(tiny) == 15 && tiny[16] == 'x',
    "the message overran its buffer");
}

/* --- conversion --------------------------------------------------------- */

static sif_field_t* sky_field(
  const sif_real* ra, const sif_real* dec, const sif_real* z, uint64_t n) {
  sif_field_t* f = sif_field_alloc(n);
  if (sif_field_assign_positions(f, ra, dec, z) != SIF_OK) {
    sif_field_free(f);
    return NULL;
  }
  f->units = SIF_COORDINATES_SKY;
  return f;
}

static void test_conversion(void) {
  printf("sky coordinates to positions\n");

  const sif_cosmology_t* c = SIF_COSMOLOGY_FLAT_LCDM(0.31);
  double d1 = NAN;
  CHECK(sif_cosmology_comoving_distance(c, 1.0, &d1) == SIF_OK,
    "no distance to z = 1");

  /* Along x, along y, along z, and down -z; the last at z = 0, the origin. */
  const sif_real ra[] = {0.0f, 90.0f, 17.0f, 250.0f, 33.0f};
  const sif_real dec[] = {0.0f, 0.0f, 90.0f, -90.0f, 12.0f};
  const sif_real red[] = {1.0f, 1.0f, 1.0f, 1.0f, 0.0f};
  sif_field_t* fresh = sif_field_alloc(1);
  CHECK(fresh && fresh->units == SIF_COORDINATES_CARTESIAN,
    "a new field is not Cartesian");
  sif_field_free(fresh);

  sif_field_t* f = sky_field(ra, dec, red, 5);

  CHECK(
    sif_field_convert_sky_coordinates(f, c) == SIF_OK, "the conversion failed");
  CHECK(f->units == SIF_COORDINATES_CARTESIAN, "the field is still marked sky");

  const double tol = 1e-5 * d1; /* single-precision positions */
  const double want[5][3] = {
    {d1, 0, 0}, {0, d1, 0}, {0, 0, d1}, {0, 0, -d1}, {0, 0, 0}};
  for (int i = 0; i < 5; i++)
    CHECK(fabs(f->x[i] - want[i][0]) < tol &&
            fabs(f->y[i] - want[i][1]) < tol &&
            fabs(f->z[i] - want[i][2]) < tol,
      "tracer %d at (%g, %g, %g), expected (%g, %g, %g)", i, (double)f->x[i],
      (double)f->y[i], (double)f->z[i], want[i][0], want[i][1], want[i][2]);

  /* Converted twice would read x as a right ascension. */
  CHECK(sif_field_convert_sky_coordinates(f, c) == SIF_ERR_INVALID,
    "converted a field that was already Cartesian");
  sif_field_free(f);

  /* Many tracers through the table against the integral itself, and each at
   * its own distance from the observer. */
  const uint64_t n = 20000;
  sif_real* a = malloc(n * sizeof(sif_real));
  sif_real* b = malloc(n * sizeof(sif_real));
  sif_real* z = malloc(n * sizeof(sif_real));
  for (uint64_t i = 0; i < n; i++) {
    a[i] = (sif_real)(360.0 * i / n);
    b[i] = (sif_real)(-90.0 + 180.0 * ((i * 7919) % n) / n);
    z[i] = (sif_real)(3.0 * ((i * 104729) % n) / n);
  }
  f = sky_field(a, b, z, n);
  CHECK(sif_field_convert_sky_coordinates(f, c) == SIF_OK,
    "the conversion of %llu tracers failed", (unsigned long long)n);
  double worst = 0.0;
  for (uint64_t i = 0; i < n; i++) {
    double want_d = NAN;
    CHECK(sif_cosmology_comoving_distance(c, (double)z[i], &want_d) == SIF_OK,
      "no distance to z = %g", (double)z[i]);
    const double got =
      sqrt((double)f->x[i] * f->x[i] + (double)f->y[i] * f->y[i] +
           (double)f->z[i] * f->z[i]);
    worst = fmax(worst, fabs(got - want_d) / fmax(want_d, 1.0));
  }
  CHECK(worst < 1e-6, "a tracer's distance is off by %.2e of itself", worst);
  sif_field_free(f);

  /* Refused before anything changes. */
  const sif_real bad_dec[] = {0.0f, 95.0f};
  const sif_real ok_ra[] = {10.0f, 20.0f}, ok_z[] = {0.5f, 0.6f};
  f = sky_field(ok_ra, bad_dec, ok_z, 2);
  CHECK(sif_field_convert_sky_coordinates(f, c) == SIF_ERR_INVALID,
    "accepted a declination of 95");
  CHECK(f->units == SIF_COORDINATES_SKY && f->x[0] == 10.0f &&
          f->y[1] == 95.0f && f->z[0] == 0.5f,
    "a refused conversion changed the field");
  sif_field_free(f);

  const sif_real neg_z[] = {0.5f, -0.01f};
  const sif_real ok_dec[] = {0.0f, 1.0f};
  f = sky_field(ok_ra, ok_dec, neg_z, 2);
  CHECK(sif_field_convert_sky_coordinates(f, c) == SIF_ERR_INVALID,
    "accepted a negative redshift");
  sif_field_free(f);

  free(a);
  free(b);
  free(z);
}

/* --- void centres back to the sky ---------------------------------------- */

static void test_catalogue_to_sky(void) {
  printf("void centres to the sky\n");

  /* Tracers on the sky, taken to positions and back through a catalogue:
   * the two conversions have to be each other's inverse. */
  const sif_cosmology_t cosmo = {0.3, 0.05, 8.5e-5, -0.9, -0.3, 0.0};
  const uint64_t n = 5000;
  sif_real* a = malloc(n * sizeof(sif_real));
  sif_real* b = malloc(n * sizeof(sif_real));
  sif_real* z = malloc(n * sizeof(sif_real));
  for (uint64_t i = 0; i < n; i++) {
    a[i] = (sif_real)(360.0 * i / n);
    b[i] = (sif_real)(-89.0 + 178.0 * ((i * 7919) % n) / n);
    z[i] = (sif_real)(0.01 + 2.5 * ((i * 104729) % n) / n);
  }
  sif_field_t* f = sky_field(a, b, z, n);
  CHECK(sif_field_convert_sky_coordinates(f, &cosmo) == SIF_OK,
    "the conversion to positions failed");

  sif_catalogue_t* cat = sif_catalogue_alloc(n);
  CHECK(cat && cat->units == SIF_COORDINATES_CARTESIAN,
    "a new catalogue is not Cartesian");
  sif_real* x0 = malloc(n * sizeof(sif_real));
  sif_real* y0 = malloc(n * sizeof(sif_real));
  sif_real* z0 = malloc(n * sizeof(sif_real));
  for (uint64_t i = 0; i < n; i++) {
    (void)sif_catalogue_append(cat, f->x[i], f->y[i], f->z[i], 10.0f);
    x0[i] = f->x[i];
    y0[i] = f->y[i];
    z0[i] = f->z[i];
  }
  sif_field_free(f);

  CHECK(sif_catalogue_to_sky(cat, &cosmo) == SIF_OK &&
          cat->units == SIF_COORDINATES_SKY,
    "the conversion to the sky failed");
  double worst_angle = 0.0, worst_z = 0.0;
  for (uint64_t i = 0; i < n; i++) {
    double dra = fabs((double)cat->cx[i] - a[i]);
    dra = fmin(dra, 360.0 - dra) * cos((double)b[i] * 3.14159265358979 / 180);
    worst_angle = fmax(worst_angle, fmax(dra, fabs((double)cat->cy[i] - b[i])));
    worst_z = fmax(worst_z, fabs((double)cat->cz[i] - z[i]) / z[i]);
  }
  /* Single-precision positions some 1e3 Mpc/h out: about 1e-7 of each. */
  CHECK(
    worst_angle < 1e-4, "an angle came back off by %.2e degrees", worst_angle);
  CHECK(worst_z < 1e-5, "a redshift came back off by %.2e of itself", worst_z);
  CHECK(cat->radii[0] == 10.0f, "the radii were changed");

  /* Once on the sky, what moves or measures around centres refuses it, and
   * so does a second conversion. */
  const sif_real offset[3] = {1, 1, 1};
  CHECK(sif_catalogue_translate(cat, offset) == SIF_ERR_INVALID,
    "translate accepted a sky catalogue");
  CHECK(sif_catalogue_to_sky(cat, &cosmo) == SIF_ERR_INVALID,
    "converted a catalogue already on the sky");
  /* A real mesh, so that it is the catalogue being refused. */
  const sif_real px[] = {10, 50, 90}, py[] = {20, 50, 80}, pz[] = {30, 50, 70};
  sif_field_t* tracers = sif_field_alloc(3);
  CHECK(sif_field_assign_positions(tracers, px, py, pz) == SIF_OK,
    "positions not assigned");
  sif_chain_mesh_t* mesh =
    sif_chain_mesh_alloc(4, 100.0f, tracers, SIF_DEFAULT);
  sif_density_profiles_t* dens = NULL;
  CHECK(mesh && sif_profiles(cat, mesh, 2.0f, 10, SIF_DEFAULT, &dens, NULL) ==
                  SIF_ERR_INVALID,
    "profiles accepted a sky catalogue");
  sif_chain_mesh_free(mesh);
  sif_field_free(tracers);

  /* ASCII keeps the flag. */
  CHECK(sif_catalogue_write_ascii("test_cosmology_sky.txt", cat) == SIF_OK,
    "writing the sky catalogue failed");
  sif_catalogue_t* back = sif_catalogue_read_ascii("test_cosmology_sky.txt", NULL);
  CHECK(back && back->units == SIF_COORDINATES_SKY && back->n_voids == n &&
          back->cz[7] == cat->cz[7],
    "the sky catalogue did not read back on the sky");
  sif_catalogue_free(back);
  remove("test_cosmology_sky.txt");

  /* And back to positions: to_cartesian is to_sky's inverse, within single
   * precision some 1e3 Mpc/h out. */
  CHECK(sif_catalogue_to_cartesian(cat, &cosmo) == SIF_OK &&
          cat->units == SIF_COORDINATES_CARTESIAN,
    "the conversion back from the sky failed");
  double worst_pos = 0.0;
  for (uint64_t i = 0; i < n; i++) {
    const double dx = cat->cx[i] - x0[i], dy = cat->cy[i] - y0[i],
                 dz = cat->cz[i] - z0[i];
    const double d0 = sqrt(
      (double)x0[i] * x0[i] + (double)y0[i] * y0[i] + (double)z0[i] * z0[i]);
    worst_pos = fmax(worst_pos, sqrt(dx * dx + dy * dy + dz * dz) / d0);
  }
  CHECK(worst_pos < 1e-5, "a centre came back off by %.2e of its distance",
    worst_pos);
  CHECK(cat->radii[0] == 10.0f, "the radii were changed on the way back");
  CHECK(sif_catalogue_to_cartesian(cat, &cosmo) == SIF_ERR_INVALID,
    "converted a catalogue already Cartesian");
  sif_catalogue_free(cat);

  /* What it refuses, before anything changes. */
  cat = sif_catalogue_alloc(2);
  (void)sif_catalogue_append(cat, 10.0f, 20.0f, 0.5f, 1.0f);
  (void)sif_catalogue_append(cat, 10.0f, 95.0f, 0.5f, 1.0f);
  cat->units = SIF_COORDINATES_SKY;
  sif_error_clear();
  CHECK(sif_catalogue_to_cartesian(cat, &cosmo) == SIF_ERR_INVALID &&
          cat->units == SIF_COORDINATES_SKY && cat->cx[0] == 10.0f &&
          error_has("dec outside"),
    "a declination of 95 was not refused, or the refusal changed the "
    "catalogue");
  sif_catalogue_free(cat);

  /* The observer's own position, and refusals before anything changes. */
  cat = sif_catalogue_alloc(2);
  (void)sif_catalogue_append(cat, 0.0f, 0.0f, 0.0f, 1.0f);
  (void)sif_catalogue_append(cat, NAN, 0.0f, 0.0f, 1.0f);
  CHECK(sif_catalogue_to_sky(cat, &cosmo) == SIF_ERR_INVALID &&
          cat->units == SIF_COORDINATES_CARTESIAN && cat->cx[0] == 0.0f,
    "a NaN centre was not refused, or the refusal changed the catalogue");
  cat->cx[1] = 1e7f; /* past the horizon of any of these models */
  CHECK(sif_catalogue_to_sky(cat, &cosmo) == SIF_ERR_RANGE,
    "a centre past the horizon was not refused as out of range");
  cat->cx[1] = 100.0f;
  CHECK(sif_catalogue_to_sky(cat, &cosmo) == SIF_OK && cat->cz[0] == 0.0f &&
          cat->cx[1] == 0.0f && cat->cy[1] == 0.0f && cat->cz[1] > 0.0f,
    "the observer or a centre along +x did not land where expected");
  sif_catalogue_free(cat);

  free(a);
  free(b);
  free(z);
  free(x0);
  free(y0);
  free(z0);
}

/* --- refusals ----------------------------------------------------------- */

static void test_refusals(void) {
  printf("a sky field is refused where positions are lengths\n");

  const sif_real ra[] = {10.0f, 20.0f, 30.0f}, dec[] = {1.0f, 2.0f, 3.0f},
                 z[] = {0.1f, 0.2f, 0.3f};
  sif_field_t* f = sky_field(ra, dec, z, 3);
  const sif_real offset[3] = {1.0f, 1.0f, 1.0f};
  const sif_real radii[] = {5.0f};

  CHECK(
    sif_field_translate(f, offset) == SIF_ERR_INVALID, "translate accepted it");
  CHECK(sif_field_refresh_bounds(f) == SIF_ERR_INVALID,
    "refresh_bounds accepted it");
  CHECK(sif_field_require_bounds(f) == SIF_ERR_INVALID,
    "require_bounds accepted it");
  CHECK(sif_field_sort_morton(f) == SIF_ERR_INVALID, "sort_morton accepted it");
  CHECK(sif_field_require_morton(f) == SIF_ERR_INVALID,
    "require_morton accepted it");
  CHECK(sif_field_write("/dev/null", f, 100.0) == SIF_ERR_INVALID,
    "write accepted it");

  sif_grid_t* g = sif_grid_alloc(16, 100.0f);
  CHECK(sif_grid_assign_cic(g, f) == SIF_ERR_INVALID, "assign_cic accepted it");
  sif_grid_free(g);

  sif_chain_mesh_t* m = sif_chain_mesh_alloc(4, 100.0f, f, SIF_DEFAULT);
  CHECK(!m, "chain_mesh_alloc accepted it");
  sif_chain_mesh_free(m);
  m = sif_chain_mesh_alloc_consume(4, 100.0f, f, SIF_DEFAULT);
  CHECK(!m, "chain_mesh_alloc_consume accepted it");
  CHECK(f->n_particles == 3 && f->x && f->x[0] == 10.0f,
    "a refused consuming build emptied the field");
  sif_chain_mesh_free(m);

  CHECK(sif_field_require_morton(f) == SIF_ERR_INVALID,
    "require_morton accepted it");

  sif_real off[3], box;
  CHECK(sif_finder_exodus_survey_box(f, f, radii, 1, off, &box) ==
          SIF_ERR_INVALID,
    "survey_box accepted it");

  /* And, once converted, all of that works. */
  CHECK(sif_field_convert_sky_coordinates(f, SIF_COSMOLOGY_FLAT_LCDM(0.3)) ==
            SIF_OK &&
          sif_field_refresh_bounds(f) == SIF_OK,
    "a converted field is still refused");
  sif_field_free(f);
}

int main(void) {
  if (test_configure("warning", false) != 0)
    return 1;

  test_distances();
  test_epoch();
  test_functions();
  test_params();
  test_conversion();
  test_catalogue_to_sky();
  test_refusals();

  sif_system_finalise();
  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures != 0;
}
