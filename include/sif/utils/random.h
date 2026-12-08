/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file random.h
 * @brief xoshiro256+ pseudo-random generator, one state per thread.
 */

#ifndef SIF_UTILS_RANDOM_H
#define SIF_UTILS_RANDOM_H

#include "sif/core/macros.h"

#include <math.h>
#include <stdint.h>

/** @brief Generator state: the four 64-bit words of xoshiro256+. */
typedef struct {
  uint64_t s[4];
} sif_prng_state_t;

/* --- internal --- */

/** @brief SplitMix64 step. Not part of the API. */
static inline uint64_t sif__splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

/** @brief 64-bit rotate left. Not part of the API. */
static inline uint64_t sif__rotl(uint64_t x, int k) {
  return (x << k) | (x >> (64 - k));
}

/* --- public --- */

/**
 * @brief Seed a generator state.
 *
 * @param state State to initialise.
 * @param seed Any 64-bit value.
 */
static inline void sif_prng_init(sif_prng_state_t* state, uint64_t seed) {
  state->s[0] = sif__splitmix64(&seed);
  state->s[1] = sif__splitmix64(&seed);
  state->s[2] = sif__splitmix64(&seed);
  state->s[3] = sif__splitmix64(&seed);
}

/** @brief Next 64-bit draw. */
static inline uint64_t sif_prng_next_u64(sif_prng_state_t* state) {
  uint64_t const result = state->s[0] + state->s[3];
  uint64_t const t = state->s[1] << 17;

  state->s[2] ^= state->s[0];
  state->s[3] ^= state->s[1];
  state->s[1] ^= state->s[2];
  state->s[0] ^= state->s[3];
  state->s[2] ^= t;
  state->s[3] = sif__rotl(state->s[3], 45);

  return result;
}

/** @brief Next draw as a sif_real in [0, 1). */
static inline sif_real sif_prng_next_real(sif_prng_state_t* state) {
#ifdef SIF_USE_DOUBLE
  /* 53 bits of precision for double */
  return (sif_real)(sif_prng_next_u64(state) >> 11) * (1.0 / (1ULL << 53));
#else
  /* 24 bits of precision for float */
  return (sif_real)(sif_prng_next_u64(state) >> 40) * (1.0f / (1ULL << 24));
#endif
}

/** @brief Next draw as a double in [0, 1), with 53 bits. */
static inline double sif_prng_next_double(sif_prng_state_t* state) {
  return (double)(sif_prng_next_u64(state) >> 11) * (1.0 / (1ULL << 53));
}

/**
 * @brief Two independent standard normal deviates (Box-Muller).
 *
 * @param state Generator state.
 * @param z0 Receives the first deviate.
 * @param z1 Receives the second deviate.
 */
static inline void sif_prng_next_gaussian_pair(
  sif_prng_state_t* state, double* z0, double* z1) {

  /* 1 - u, since next_double can return exactly zero and log(0) would poison
   * both deviates. */
  const double u1 = 1.0 - sif_prng_next_double(state);
  const double u2 = sif_prng_next_double(state);

  const double r = sqrt(-2.0 * log(u1));
  /* 2*pi spelled out rather than taken from SIF_PI, which is sif_real and so
   * would round the angle to float precision in a single-precision build --
   * defeating the point of computing the pair in double. */
  const double theta = 6.283185307179586476925286766559 * u2;

  *z0 = r * cos(theta);
  *z1 = r * sin(theta);
}

#endif /* SIF_UTILS_RANDOM_H */
