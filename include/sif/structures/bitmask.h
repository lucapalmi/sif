/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file bitmask.h
 * @brief Dense bit array, 64 bits per word.
 */

#ifndef SIF_STRUCTURES_BITMASK_H
#define SIF_STRUCTURES_BITMASK_H

#include "sif/core/macros.h"
#include <stdint.h>

/**
 * @brief Bit array. Plain set/unset are not thread-safe; use the _atomic
 * variants in parallel code.
 */
typedef struct {
  /** Storage; bits past #n_bits are zero. */
  uint64_t* words;
  /** Number of bits. */
  uint64_t n_bits;
  /** Number of words. */
  uint64_t n_words;
} sif_bitmask_t;

/**
 * @brief Allocates a cleared bit array.
 *
 * @param n_bits Number of bits, positive
 *
 * @return Bit array, released with sif_bitmask_free, or NULL on invalid input
 * or failure.
 */
SIF_NODISCARD sif_bitmask_t* sif_bitmask_alloc(uint64_t n_bits);

/**
 * @brief Releases a bit array. Accepts NULL.
 */
void sif_bitmask_free(sif_bitmask_t* mask);

/**
 * @brief Clears all bits.
 *
 * @param mask Bit array
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_bitmask_clear_all(sif_bitmask_t* mask);

/**
 * @brief Number of set bits.
 *
 * @param mask Bit array
 *
 * @return Count, or 0 on invalid input.
 */
SIF_NODISCARD uint64_t sif_bitmask_count_set(const sif_bitmask_t* mask);

/**
 * @brief Value of a bit.
 *
 * @param mask Bit array
 * @param ind Bit index, below n_bits
 *
 * @return 1 if set, 0 otherwise.
 */
static inline uint8_t sif_bitmask_get(const sif_bitmask_t* mask, uint64_t ind) {
  SIF_ASSERT(ind < mask->n_bits);
  return (mask->words[ind >> 6] & (1ULL << (ind & 63))) != 0;
}

/**
 * @brief Sets a bit. Not thread-safe.
 *
 * @param mask Bit array
 * @param ind Bit index, below n_bits
 */
static inline void sif_bitmask_set(sif_bitmask_t* mask, uint64_t ind) {
  SIF_ASSERT(ind < mask->n_bits);
  mask->words[ind >> 6] |= (1ULL << (ind & 63));
}

/**
 * @brief Clears a bit. Not thread-safe.
 *
 * @param mask Bit array
 * @param ind Bit index, below n_bits
 */
static inline void sif_bitmask_unset(sif_bitmask_t* mask, uint64_t ind) {
  SIF_ASSERT(ind < mask->n_bits);
  mask->words[ind >> 6] &= ~(1ULL << (ind & 63));
}

/**
 * @brief Sets a bit atomically.
 *
 * @param mask Bit array
 * @param ind Bit index, below n_bits
 */
static inline void sif_bitmask_set_atomic(sif_bitmask_t* mask, uint64_t ind) {
  SIF_ASSERT(ind < mask->n_bits);
  uint64_t word_idx = ind >> 6;
  uint64_t bit = 1ULL << (ind & 63);

#if SIF_HAS_ATOMIC_BUILTINS
  if (!(SIF_ATOMIC_LOAD_U64(&mask->words[word_idx]) & bit))
    SIF_ATOMIC_OR_U64(&mask->words[word_idx], bit);
#else
#  pragma omp atomic
  mask->words[word_idx] |= bit;
#endif
}

/**
 * @brief Clears a bit atomically.
 *
 * @param mask Bit array
 * @param ind Bit index, below n_bits
 */
static inline void sif_bitmask_unset_atomic(sif_bitmask_t* mask, uint64_t ind) {
  SIF_ASSERT(ind < mask->n_bits);
  uint64_t word_idx = ind >> 6;
  uint64_t bit = 1ULL << (ind & 63);

#if SIF_HAS_ATOMIC_BUILTINS
  if (SIF_ATOMIC_LOAD_U64(&mask->words[word_idx]) & bit)
    SIF_ATOMIC_AND_U64(&mask->words[word_idx], ~bit);
#else
#  pragma omp atomic
  mask->words[word_idx] &= ~bit;
#endif
}

#endif /* SIF_STRUCTURES_BITMASK_H */
