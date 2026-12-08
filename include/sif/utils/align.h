/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file align.h
 * @brief Cache-line aligned allocation; release with sif_free_aligned().
 */

#ifndef SIF_UTILS_ALIGN_H
#define SIF_UTILS_ALIGN_H

#include "sif/core/macros.h"
#include <stddef.h>

#if defined(__GNUC__) || defined(__clang__)
/** @brief Tell the compiler a pointer is cache-line aligned. */
#  define SIF_ASSUME_ALIGNED(ptr)                                              \
    __builtin_assume_aligned((ptr), SIF_CACHE_LINE)
/** @brief Mark a function as returning fresh, cache-line aligned memory. */
#  define SIF_ALIGNED_FN __attribute__((malloc, assume_aligned(SIF_CACHE_LINE)))
#else
#  define SIF_ASSUME_ALIGNED(ptr) (ptr)
#  define SIF_ALIGNED_FN
#endif

/**
 * @brief Allocate aligned, uninitialised memory.
 *
 * @param size Number of bytes.
 * @return Owned block, freed with sif_free_aligned(); NULL on failure or if
 * @p size is 0.
 */
SIF_NODISCARD SIF_ALIGNED_FN void* sif_malloc_aligned(size_t size);

/**
 * @brief Allocate aligned, zero-initialised memory.
 *
 * @param count Number of elements.
 * @param size Size of each element, in bytes.
 * @return Owned block, freed with sif_free_aligned(); NULL on failure.
 */
SIF_NODISCARD SIF_ALIGNED_FN void* sif_calloc_aligned(
  size_t count, size_t size);

/**
 * @brief Resize an aligned block, preserving its contents.
 *
 * @param ptr Block to resize, or NULL to allocate.
 * @param old_size Current size of @p ptr, in bytes.
 * @param new_size New size, in bytes; 0 frees the block.
 * @return The new block, owned by the caller; NULL on failure, with @p ptr
 * left valid.
 */
SIF_NODISCARD void* sif_realloc_aligned(
  void* ptr, size_t old_size, size_t new_size);

/**
 * @brief Free a block from the aligned allocators.
 * @param ptr Block to free, or NULL.
 */
void sif_free_aligned(void* ptr);

#endif /* SIF_UTILS_ALIGN_H */
