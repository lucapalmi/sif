/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The power spectrum: the struct and its parameters, unit conversion, and the
 * text and HDF5 files -- every value, the metadata and the parameters (with
 * their order and kind) survive a round trip; other codes' tables are read
 * with a column format; and what a file cannot say is refused, not guessed.
 */
#include "sif/core/system.h"
#include "sif/io/hdf5_io.h"
#include "sif/io/power_spectrum_io.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/power_spectrum.h"
#include "sif/utils/logger.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "structures/power_spectrum_internal.h"
#include "test_util.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define N_K 40
#define N_Z 3

static const char* TXT = "test_power_spectrum.txt";
static const char* H5 = "test_power_spectrum.h5";
static const char* FOREIGN = "test_power_spectrum_foreign.dat";

static int file_exists(const char* p) {
  struct stat st;
  return stat(p, &st) == 0;
}

static void remove_all(void) {
  char p[256];
  remove(TXT);
  remove(H5);
  remove(FOREIGN);
  snprintf(p, sizeof p, "%s.power_spectrum.txt", H5);
  remove(p);
  snprintf(p, sizeof p, "%s.catalogue.txt", H5);
  remove(p);
}

/* Values that need most of the mantissa to survive, and parameters of every
 * kind, in an order that is not the alphabet. */
static sif_power_spectrum_t* make_ps(void) {
  sif_power_spectrum_t* ps = sif_power_spectrum_alloc(N_K, N_Z, SIF_PK_UNITS_H);
  if (!ps)
    return NULL;
  for (uint32_t i = 0; i < N_K; i++)
    ps->k[i] = (sif_real)(1.234567890123e-3 * pow(1.3, (double)i));
  for (uint32_t iz = 0; iz < N_Z; iz++) {
    ps->z[iz] = (sif_real)(0.5 * iz + 0.123456789);
    for (uint32_t i = 0; i < N_K; i++)
      ps->pk[iz * N_K + i] =
        (sif_real)(9876.54321 / (1.0 + iz) * ps->k[i] / (1.0 + ps->k[i]));
  }
  (void)sif_power_spectrum_set_origin(
    ps, "matter_linear", "cb", "camb", "1.5.8");
  (void)sif_power_spectrum_param_real_set(ps, "h", 0.6736);
  (void)sif_power_spectrum_param_real_set(ps, "frac_omega_b", 0.0493);
  (void)sif_power_spectrum_param_real_set(ps, "N_eff", 3.0); /* a whole real */
  (void)sif_power_spectrum_param_int_set(ps, "n_massive", 1);
  (void)sif_power_spectrum_param_string_set(ps, "y_he", "bbn");
  return ps;
}

static int same(const sif_power_spectrum_t* a, const sif_power_spectrum_t* b) {
  if (!a || !b || a->n_k != b->n_k || a->n_z != b->n_z || a->units != b->units)
    return 0;
  if (memcmp(a->k, b->k, a->n_k * sizeof(sif_real)) ||
      memcmp(a->z, b->z, a->n_z * sizeof(sif_real)) ||
      memcmp(a->pk, b->pk, (size_t)a->n_k * a->n_z * sizeof(sif_real)))
    return 0;
  const char* const sa[] = {a->kind, a->species, a->backend,
    a->backend_version};
  const char* const sb[] = {b->kind, b->species, b->backend,
    b->backend_version};
  for (int i = 0; i < 4; i++)
    if ((!sa[i]) != (!sb[i]) || (sa[i] && strcmp(sa[i], sb[i])))
      return 0;
  if (!a->n_modes != !b->n_modes || !a->shot_noise != !b->shot_noise ||
      (a->n_modes &&
        memcmp(a->n_modes, b->n_modes, a->n_k * sizeof(uint64_t))) ||
      (a->shot_noise &&
        memcmp(a->shot_noise, b->shot_noise, a->n_k * sizeof(sif_real))))
    return 0;
  if (sif_power_spectrum_param_count(a) != sif_power_spectrum_param_count(b))
    return 0;
  for (uint32_t m = 0; m < sif_power_spectrum_param_count(a); m++) {
    const char* name = sif_power_spectrum_param_name(a, m);
    if (strcmp(name, sif_power_spectrum_param_name(b, m)))
      return 0; /* the order too */
    const sif_meta_kind_t kind = sif_power_spectrum_param_kind(a, name);
    if (kind != sif_power_spectrum_param_kind(b, name))
      return 0;
    if (kind == SIF_META_STRING
          ? strcmp(sif_power_spectrum_param_string_get(a, name),
              sif_power_spectrum_param_string_get(b, name)) != 0
          : sif_power_spectrum_param_real_get(a, name) !=
              sif_power_spectrum_param_real_get(b, name))
      return 0;
  }
  return 1;
}

/* A measured spectrum: one redshift, with modes past what a float counts to. */
static sif_power_spectrum_t* make_measured(int with_noise) {
  sif_power_spectrum_t* ps = sif_power_spectrum_alloc(N_K, 1, SIF_PK_UNITS_H);
  if (!ps || sif__power_spectrum_reserve_n_modes(ps) != SIF_OK ||
      (with_noise && sif__power_spectrum_reserve_shot_noise(ps) != SIF_OK))
    return NULL;
  for (uint32_t i = 0; i < N_K; i++) {
    ps->k[i] = (sif_real)(0.01234567 * (i + 1));
    ps->pk[i] = (sif_real)(1234.5678 / (i + 1));
    ps->n_modes[i] = 6 + (UINT64_C(1) << 25) * i + i;
    if (with_noise)
      ps->shot_noise[i] = (sif_real)(12.345678 * (1.0 + 0.01 * i));
  }
  (void)sif_power_spectrum_set_origin(ps, "measured", NULL, "sif", "0.8.0");
  (void)sif_power_spectrum_param_real_set(ps, "h", 0.7);
  return ps;
}

static void test_measured(void) {
  printf("a measurement's modes and shot noise: copy, units, files, check\n");
  remove_all();

  for (int noise = 0; noise <= 1; noise++) {
    sif_power_spectrum_t* ps = make_measured(noise);
    CHECK(ps && sif_power_spectrum_check(ps) == SIF_OK,
      "a measured spectrum should pass the check");
    sif_power_spectrum_t* copy = sif_power_spectrum_copy(ps);
    CHECK(same(ps, copy), "a copy should carry them");
    CHECK(
      sif_power_spectrum_convert_units(copy, SIF_PK_UNITS_PHYSICAL) == SIF_OK &&
        copy->n_modes[3] == ps->n_modes[3] &&
        (!noise || fabs((double)copy->shot_noise[3] * (double)ps->pk[3] /
                          ((double)ps->shot_noise[3] * (double)copy->pk[3]) -
                        1.0) < 1e-6),
      "shot noise should convert as P, the modes not at all");
    sif_power_spectrum_free(copy);

    CHECK(sif_power_spectrum_write_ascii(TXT, ps) == SIF_OK, "not written");
    sif_power_spectrum_t* back =
      sif_power_spectrum_read_ascii(TXT, NULL, SIF_PK_UNITS_UNKNOWN, NULL, 0);
    CHECK(same(ps, back), "text should keep them: %s", sif_error_message());
    sif_power_spectrum_free(back);
    /* Read as another code's table, only what the format names. */
    const sif_real z = 0.0f;
    back = sif_power_spectrum_read_ascii(TXT, "k pk", SIF_PK_UNITS_H, &z, 1);
    CHECK(
      back && !back->n_modes && !back->shot_noise && back->pk[4] == ps->pk[4],
      "a format should read its own columns only");
    sif_power_spectrum_free(back);

#ifdef SIF_HAVE_HDF5
    CHECK(sif_power_spectrum_write_hdf5(H5, ps) == SIF_OK, "not written");
    back = sif_power_spectrum_read_hdf5(H5);
    CHECK(same(ps, back), "HDF5 should keep them: %s", sif_error_message());
    sif_power_spectrum_free(back);
#endif
    remove_all();

    ps->n_modes[2] = 0;
    sif_error_clear();
    CHECK(sif_power_spectrum_check(ps) == SIF_ERR_INVALID &&
            error_has("n_modes[2]"),
      "a bin without modes should be refused: %s", sif_error_message());
    ps->n_modes[2] = 1;
    if (noise) {
      ps->shot_noise[5] = -1.0f;
      sif_error_clear();
      CHECK(sif_power_spectrum_check(ps) == SIF_ERR_INVALID &&
              error_has("shot_noise[5]"),
        "a negative shot noise should be refused: %s", sif_error_message());
    }
    sif_power_spectrum_free(ps);
  }

  /* A measurement is of one redshift. */
  sif_power_spectrum_t* ps = make_ps();
  CHECK(sif__power_spectrum_reserve_n_modes(ps) == SIF_OK, "out of memory");
  sif_error_clear();
  CHECK(sif_power_spectrum_check(ps) == SIF_ERR_INVALID &&
          error_has("n_modes at 3 redshifts"),
    "modes at three redshifts should be refused: %s", sif_error_message());
  sif_power_spectrum_free(ps);

  /* A count that is none, and a row that stops short of it. */
  const char* const rows[] = {"0.1 5 7.5", "0.1 5 -3", "0.1 5"};
  for (int r = 0; r < 3; r++) {
    FILE* f = fopen(TXT, "w");
    fprintf(f,
      "# sif power spectrum\n#units=h\n#z=0\n#k pk n_modes\n"
      "0.05 4 2\n%s\n",
      rows[r]);
    fclose(f);
    sif_error_clear();
    CHECK(!sif_power_spectrum_read_ascii(
            TXT, NULL, SIF_PK_UNITS_UNKNOWN, NULL, 0) &&
            error_has(":6:"),
      "'%s' should be refused with its line: %s", rows[r], sif_error_message());
  }
  remove_all();
  printf("  ok\n");
}

/* Assigning copies good values, and refuses bad ones without a trace. */
static void test_assign(void) {
  sif_power_spectrum_t* ps = sif_power_spectrum_alloc(3, 2, SIF_PK_UNITS_H);
  CHECK(ps != NULL, "alloc failed");
  if (!ps)
    return;

  const sif_real k[] = {1, 2, 3}, z[] = {0, 1};
  const sif_real pk[] = {6, 5, 4, 3, 2, 1};
  CHECK(sif_power_spectrum_assign(ps, k, pk, z) == SIF_OK &&
          memcmp(ps->k, k, sizeof k) == 0 && memcmp(ps->z, z, sizeof z) == 0 &&
          memcmp(ps->pk, pk, sizeof pk) == 0,
    "the values should be copied");

  const sif_real unsorted[] = {1, 3, 2};
  CHECK(sif_power_spectrum_assign(ps, unsorted, pk, z) == SIF_ERR_INVALID &&
          memcmp(ps->k, k, sizeof k) == 0,
    "unsorted k should be refused, the spectrum unchanged");
  CHECK(sif_power_spectrum_assign(ps, k, NULL, z) == SIF_ERR_INVALID &&
          sif_power_spectrum_assign(NULL, k, pk, z) == SIF_ERR_INVALID,
    "NULL should be refused");
  sif_power_spectrum_free(ps);
}

static void test_struct(void) {
  printf("struct: allocation, parameters, check, copy, units\n");

  CHECK(!sif_power_spectrum_alloc(1, 1, SIF_PK_UNITS_H) &&
          !sif_power_spectrum_alloc(4, 0, SIF_PK_UNITS_H) &&
          !sif_power_spectrum_alloc(4, 1, SIF_PK_UNITS_UNKNOWN),
    "fewer than 2 k, no z or unknown units should be refused");

  sif_power_spectrum_t* ps = make_ps();
  CHECK(ps && sif_power_spectrum_check(ps) == SIF_OK,
    "the fixture should pass the check");

  /* Names are case-insensitive; a bare omega_* is ambiguous and refused. */
  CHECK(sif_power_spectrum_param_real_get(ps, "H") == 0.6736 &&
          sif_power_spectrum_param_kind(ps, "n_eff") == SIF_META_REAL,
    "names should be case-insensitive");
  sif_error_clear();
  CHECK(sif_power_spectrum_param_real_set(ps, "Omega_b", 0.05) ==
            SIF_ERR_INVALID &&
          error_has("frac_omega_*"),
    "a bare omega_* should be refused, saying what to use: %s",
    sif_error_message());
  CHECK(sif_power_spectrum_param_real_set(ps, "w0", NAN) == SIF_ERR_INVALID,
    "a non-finite parameter should be refused");

  /* The check names the first bad value. */
  const sif_real k1 = ps->k[1];
  ps->k[1] = ps->k[0];
  sif_error_clear();
  CHECK(sif_power_spectrum_check(ps) == SIF_ERR_INVALID &&
          error_has("k[1]") && error_has("ascending"),
    "a k that does not ascend should be refused: %s", sif_error_message());
  ps->k[1] = k1;

  sif_power_spectrum_t* copy = sif_power_spectrum_copy(ps);
  CHECK(same(ps, copy), "a copy should be the same spectrum");

  /* h units -> physical -> h units, within rounding. */
  CHECK(sif_power_spectrum_convert_units(copy, SIF_PK_UNITS_PHYSICAL) ==
            SIF_OK &&
          copy->units == SIF_PK_UNITS_PHYSICAL,
    "the conversion to physical units should succeed");
  const double h = 0.6736;
  CHECK(fabs(copy->k[5] - ps->k[5] * h) <= 1e-6 * ps->k[5] &&
          fabs(copy->pk[N_K + 5] - ps->pk[N_K + 5] / (h * h * h)) <=
            1e-6 * ps->pk[N_K + 5],
    "k should scale by h and P by 1/h^3");
  CHECK(sif_power_spectrum_convert_units(copy, SIF_PK_UNITS_H) == SIF_OK &&
          fabs(copy->pk[7] - ps->pk[7]) <= 1e-5 * ps->pk[7],
    "converting back should give the original");
  sif_power_spectrum_free(copy);

  sif_power_spectrum_t* no_h = sif_power_spectrum_alloc(4, 1, SIF_PK_UNITS_H);
  sif_error_clear();
  CHECK(sif_power_spectrum_convert_units(no_h, SIF_PK_UNITS_PHYSICAL) ==
            SIF_ERR_INVALID &&
          error_has("h"),
    "a conversion without h should be refused");
  sif_power_spectrum_free(no_h);

  sif_power_spectrum_free(ps);
  printf("  ok\n");
}

static void test_ascii(void) {
  printf("text: round trip, other codes' tables, refusals\n");
  remove_all();

  sif_power_spectrum_t* ps = make_ps();
  CHECK(sif_power_spectrum_write_ascii(TXT, ps) == SIF_OK,
    "the text writer should succeed");
  sif_power_spectrum_t* back =
    sif_power_spectrum_read_ascii(TXT, NULL, SIF_PK_UNITS_UNKNOWN, NULL, 0);
  CHECK(same(ps, back),
    "a text file should read back as the same spectrum, parameters in order");
  CHECK(back && sif_power_spectrum_param_kind(back, "n_eff") == SIF_META_REAL &&
          sif_power_spectrum_param_kind(back, "n_massive") == SIF_META_INT,
    "a whole real should stay a real, an integer an integer");
  sif_power_spectrum_free(back);

  sif_error_clear();
  CHECK(!sif_power_spectrum_read_ascii(
          TXT, NULL, SIF_PK_UNITS_PHYSICAL, NULL, 0) &&
          error_has("units"),
    "units that contradict the header should be refused");

  /* Another code's table: an index, k, and two P columns, with comments of
   * its own. */
  FILE* f = fopen(FOREIGN, "w");
  fprintf(f, "# k/h  P(z=0)  P(z=1)\n# units = Mpc/h\n");
  for (int i = 0; i < 10; i++)
    fprintf(f, "%d, %.9g, %.9g, %.9g\n", i, 0.01 * (i + 1), 100.0 + i,
      50.0 + i);
  fclose(f);

  const sif_real z[2] = {0.0f, 1.0f};
  sif_power_spectrum_t* other =
    sif_power_spectrum_read_ascii(FOREIGN, "* k pk pk", SIF_PK_UNITS_H, z, 2);
  CHECK(other && other->n_k == 10 && other->n_z == 2 &&
          other->pk[1 * 10 + 3] == (sif_real)53.0 &&
          other->k[9] == (sif_real)0.1 && !other->kind &&
          sif_power_spectrum_param_count(other) == 0,
    "a foreign table should be read with its format, its comments ignored");
  sif_power_spectrum_free(other);

  sif_error_clear();
  CHECK(!sif_power_spectrum_read_ascii(
          FOREIGN, "* k pk pk", SIF_PK_UNITS_UNKNOWN, z, 2) &&
          error_has("units required"),
    "a format without units should be refused: %s", sif_error_message());
  sif_error_clear();
  CHECK(!sif_power_spectrum_read_ascii(
          FOREIGN, "* k pk pk", SIF_PK_UNITS_H, z, 1) &&
          error_has("one z per pk"),
    "a format with the wrong number of z should be refused");
  sif_error_clear();
  CHECK(!sif_power_spectrum_read_ascii(
          FOREIGN, "* k q", SIF_PK_UNITS_H, z, 1) &&
          error_has("'q'"),
    "a format with an unknown column should be refused");
  sif_error_clear();
  CHECK(!sif_power_spectrum_read_ascii(
          FOREIGN, NULL, SIF_PK_UNITS_UNKNOWN, NULL, 0) &&
          error_has("no sif header"),
    "a foreign table without a format should be refused: %s",
    sif_error_message());

  sif_power_spectrum_free(ps);
  remove_all();
  printf("  ok\n");
}

#ifdef SIF_HAVE_HDF5

static void test_hdf5(void) {
  printf("HDF5: round trip, next to a catalogue, replaced in place\n");
  remove_all();

  sif_power_spectrum_t* ps = make_ps();
  sif_catalogue_t* cat = sif_catalogue_alloc(2);
  (void)sif_catalogue_append(cat, 1, 2, 3, 4);
  (void)sif_catalogue_append(cat, 5, 6, 7, 8);

  CHECK(sif_catalogue_write_hdf5(H5, cat) == SIF_OK &&
          sif_power_spectrum_write_hdf5(H5, ps) == SIF_OK,
    "a catalogue and a spectrum should share a file");
  sif_power_spectrum_t* back = sif_power_spectrum_read_hdf5(H5);
  CHECK(same(ps, back),
    "an HDF5 file should read back as the same spectrum, parameters in "
    "order");
  sif_catalogue_t* cat_back = sif_catalogue_read_hdf5(H5);
  CHECK(cat_back && cat_back->n_voids == 2,
    "the catalogue should still be there");
  sif_catalogue_free(cat_back);
  sif_power_spectrum_free(back);

  /* Writing again replaces the group: no parameter of the first is left. */
  sif_power_spectrum_t* other = sif_power_spectrum_alloc(4, 1, SIF_PK_UNITS_H);
  for (int i = 0; i < 4; i++) {
    other->k[i] = (sif_real)(i + 1);
    other->pk[i] = 1.0f;
  }
  CHECK(sif_power_spectrum_write_hdf5(H5, other) == SIF_OK,
    "a second write should succeed");
  back = sif_power_spectrum_read_hdf5(H5);
  CHECK(same(other, back), "a second write should replace the first");
  sif_power_spectrum_free(back);
  sif_power_spectrum_free(other);

  sif_power_spectrum_free(ps);
  sif_catalogue_free(cat);
  remove_all();
  printf("  ok\n");
}

#else

static void test_hdf5(void) {
  printf("no HDF5: the writer dumps text, the reader refuses\n");
  remove_all();

  sif_power_spectrum_t* ps = make_ps();
  CHECK(sif_power_spectrum_write_hdf5(H5, ps) == SIF_OK && !file_exists(H5),
    "the writer should fall back to text, beside the path");
  char p[256];
  snprintf(p, sizeof p, "%s.power_spectrum.txt", H5);
  sif_power_spectrum_t* back =
    sif_power_spectrum_read_ascii(p, NULL, SIF_PK_UNITS_UNKNOWN, NULL, 0);
  CHECK(same(ps, back), "the dump should read back as the spectrum");
  CHECK(!sif_power_spectrum_read_hdf5(H5), "the reader should refuse");
  sif_power_spectrum_free(back);
  sif_power_spectrum_free(ps);
  remove_all();
  printf("  ok\n");
}

#endif

int main(void) {
  if (test_configure("warning", false) != 0) {
    return 1;
  }

  test_struct();
  test_assign();
  test_measured();
  test_ascii();
  test_hdf5();

  (void)file_exists;
  sif_system_finalise();
  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures != 0;
}
