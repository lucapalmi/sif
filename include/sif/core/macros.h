/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file macros.h
 * @brief Option flags, the scalar type, status codes, compiler hints,
 * assertions, atomics and log levels.
 */

#ifndef SIF_CORE_MACROS_H
#define SIF_CORE_MACROS_H

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>

/* ------------------------------------------------------------------ */
/* 1. option flags                                                     */
/* ------------------------------------------------------------------ */

/**
 * @brief Option flags, combined with `|`; the zero member of each family is
 * its default.
 */
typedef uint32_t sif_option;

/** @brief Every option at its default. */
#define SIF_DEFAULT 0u

/**
 * @defgroup opt_pbc Boundary conditions
 * @brief Whether the box wraps at its faces.
 * @{
 */
#define SIF_PBC_PERIODIC (0u << 0)
#define SIF_PBC_OPEN     (1u << 0)
#define SIF__PBC_MASK    (1u << 0)
/** @} */

/**
 * @defgroup opt_finder Finder options
 * @brief Options of sif_finder_spherical() and the exodus finders.
 * @{
 */
/** Leave the grid smoothed at the last radius instead of restoring it. */
#define SIF_FINDER_CONSUME_GRID (1u << 15)

/* Search range of the exodus rescaling, as a multiple of the rung. Not part
 * of the API. */
#define SIF__FINDER_SEARCH_FACTOR 1.5f

/** Do not deconvolve the grid's assignment window. */
#define SIF_FINDER_KEEP_CIC_WINDOW (1u << 14)

/** Deconvolve the assignment window allowing for aliasing. */
#define SIF_FINDER_ALIASING_WINDOW (1u << 8)

/** Write no exodus checkpoint. */
#define SIF_FINDER_NO_CHECKPOINT (1u << 11)

/**
 * @name Exodus seeds
 * Which points are exodus void candidates, on the top-hat field.
 * @{
 */
/** Every cell below the threshold (default). */
#define SIF_FINDER_SEEDS_CELLS (0u << 9)
/** Local minima below the threshold; periodic boxes only. */
#define SIF_FINDER_SEEDS_MINIMA (1u << 9)
#define SIF__FINDER_SEEDS_MASK  (1u << 9)
/** @} */

/**
 * @name Exodus centre refinement
 * Where exodus candidates that are local minima of the top-hat field are
 * placed; periodic boxes only.
 * @{
 */
/** On their grid nodes (default). */
#define SIF_FINDER_REFINE_NONE (0u << 19)
/** One Newton step on the top-hat field. */
#define SIF_FINDER_REFINE_NEWTON (1u << 19)
/** Moved from the node to where the void's radius is largest. */
#define SIF_FINDER_REFINE_HILL (2u << 19)
#define SIF__FINDER_REFINE_MASK (3u << 19)
/** @} */

/**
 * @name Exodus overlap rule
 * What happens to a candidate that overlaps accepted voids too much.
 * @{
 */
/** Refuse the candidate (default). */
#define SIF_FINDER_OVERLAP_REFUSE (0u << 22)
/** Let a larger void displace smaller ones; periodic boxes only. */
#define SIF_FINDER_OVERLAP_DISPLACE (1u << 22)
/** Keep, per rung, the non-overlapping set of largest total R^3; needs
 * SIF_FINDER_SEEDS_MINIMA, zero overlap and a periodic box. */
#define SIF_FINDER_OVERLAP_MAX_VOLUME (2u << 22)
#define SIF__FINDER_OVERLAP_MASK  (3u << 22)
/** @} */

/** Test overlap on Lagrangian radii, R (1 + threshold)^(1/3). */
#define SIF_FINDER_LAGRANGIAN_OVERLAP (1u << 18)

/**
 * @name Exodus candidate ordering
 * Order in which the candidates of a rung are accepted.
 * @{
 */
/** By depth; equal depths as the quicksort leaves them, as in 0.5 and before
 * (default). */
#define SIF_FINDER_ORDER_LEGACY (0u << 24)
/** By depth; equal depths by grid position, with a parallel radix sort. */
#define SIF_FINDER_ORDER_FAST (1u << 24)
/** By measured radius, largest first, once every candidate is measured;
 * equal radii by depth. Periodic boxes, with SIF_FINDER_OVERLAP_REFUSE. */
#define SIF_FINDER_ORDER_RADIUS (2u << 24)
#define SIF__FINDER_ORDER_MASK  (3u << 24)
/** @} */
/** @} */

/**
 * @defgroup opt_mesh Chain mesh options
 * @brief Options of sif_chain_mesh_alloc().
 * @{
 */
/** Release sif_chain_mesh_t::original_indices after construction. */
#define SIF_MESH_DROP_INDICES (1u << 16)

/** Do not sort cells into a deterministic order. */
#define SIF_MESH_NO_CANONICAL (1u << 17)
#define SIF__MESH_MASK        (3u << 16)
/** @} */

/**
 * @defgroup opt_profiles Profile density bins
 * @brief Enclosed contrast within each bin's outer edge, or shell contrast.
 * @{
 */
#define SIF_PROFILES_CUMULATIVE   (0u << 8)
#define SIF_PROFILES_DIFFERENTIAL (1u << 8)
#define SIF__PROFILES_BIN_MASK    (1u << 8)
/** @} */

/**
 * @defgroup opt_profiles_vel Profile velocity averaging
 * @brief Mean radial velocity per tracer, or per unit weight.
 * @{
 */
#define SIF_PROFILES_VELOCITY_NUMBER   (0u << 9)
#define SIF_PROFILES_VELOCITY_WEIGHTED (1u << 9)
#define SIF__PROFILES_VELOCITY_MASK    (1u << 9)
/** @} */

/**
 * @defgroup opt_spherical Spherical-evolution mapping
 * @brief Linear to non-linear contrast mapping: Bernardeau (1994) fit,
 * Einstein-de Sitter, or exact in the background of a cosmology.
 * @{
 */
#define SIF_SPHERICAL_B94   (0u << 8)
#define SIF_SPHERICAL_EDS   (1u << 8)
#define SIF_SPHERICAL_EXACT (2u << 8)
#define SIF__SPHERICAL_MASK (3u << 8)
/** @} */

/**
 * @defgroup opt_ep_emu_output Emulated multiplicity output
 * @brief Evaluate at the radii, or averaged over the bins between them.
 * @{
 */
#define SIF_EP_EMU_AT_RADII     (0u << 8)
#define SIF_EP_EMU_BIN_CENTRES  (1u << 8)
#define SIF__EP_EMU_OUTPUT_MASK (1u << 8)
/** @} */

/**
 * @defgroup opt_vsf_bin Void size function binning
 * @brief Spacing of the radius bins.
 * @{
 */
#define SIF_VSF_BIN_LN     (0u << 10)
#define SIF_VSF_BIN_LINEAR (1u << 10)
#define SIF__VSF_BIN_MASK  (1u << 10)
/** @} */

/**
 * @defgroup opt_vsf_multiplicity Size function multiplicity source
 * @brief Where a model size function takes its multiplicity function from:
 * the model's default (analytic for SvdW and Vdn, emulator for EVM), the
 * analytic formula, the excursion-peak Monte Carlo or its emulator.
 * @{
 */
#define SIF_VSF_MULT_DEFAULT    (0u << 14)
#define SIF_VSF_MULT_ANALYTIC   (1u << 14)
#define SIF_VSF_MULT_MONTECARLO (2u << 14)
#define SIF_VSF_MULT_EMULATOR   (3u << 14)
#define SIF__VSF_MULT_MASK      (3u << 14)
/** @} */

/**
 * @defgroup opt_vsf_merge Void size function combination
 * @brief How several size functions are merged into one.
 * @{
 */
#define SIF_VSF_MERGE_MEAN   (0u << 12)
#define SIF_VSF_MERGE_MEDIAN (1u << 12)
#define SIF_VSF_MERGE_STITCH (2u << 12)
#define SIF__VSF_MERGE_MASK  (3u << 12)
/** @} */

/**
 * @defgroup opt_delta_shuffle Surrogate field
 * @brief None, randomised phases, or randomised phases and Rayleigh
 * amplitudes.
 * @{
 */
#define SIF_DELTA_SHUFFLE_NONE     (0u << 8)
#define SIF_DELTA_SHUFFLE_PHASES   (1u << 8)
#define SIF_DELTA_SHUFFLE_GAUSSIAN (2u << 8)
#define SIF__DELTA_SHUFFLE_MASK    (3u << 8)
/** @} */

/** @brief Do not deconvolve the grid's assignment window. */
#define SIF_DELTA_KEEP_CIC_WINDOW (1u << 10)

/** @brief Deconvolve the assignment window allowing for aliasing. */
#define SIF_DELTA_ALIASING_WINDOW (1u << 12)

/**
 * @defgroup opt_delta_filter Smoothing window
 * @brief Top-hat or Gaussian window for PDFs and spectral moments.
 * @{
 */
#define SIF_DELTA_FILTER_TOP_HAT  (0u << 11)
#define SIF_DELTA_FILTER_GAUSSIAN (1u << 11)
#define SIF__DELTA_FILTER_MASK    (1u << 11)
/** @} */

/**
 * @defgroup opt_bbks_g BBKS curvature integral
 * @brief Fitted or exact G(gamma, w).
 * @{
 */
#define SIF_BBKS_G_FITTED (0u << 8)
#define SIF_BBKS_G_EXACT  (1u << 8)
#define SIF__BBKS_G_MASK  (1u << 8)
/** @} */

/* ------------------------------------------------------------------ */
/* 2. scalar type                                                      */
/* ------------------------------------------------------------------ */

/** @brief Floating-point type: double with SIF_USE_DOUBLE, else float. */
#ifdef SIF_USE_DOUBLE

typedef double sif_real;
#  define SIF_REAL_MAX_VAL          DBL_MAX
#  define SIF_REAL_MIN_VAL          DBL_MIN
#  define SIF_REAL_ABS(x)           fabs(x)
#  define SIF_REAL_CEIL(x)          ceil(x)
#  define SIF_REAL_FLOOR(x)         floor(x)
#  define SIF_REAL_ROUND(x)         round(x)
#  define SIF_REAL_FMOD(x, y)       fmod(x, y)
#  define SIF_REAL_MIN(x, y)        fmin(x, y)
#  define SIF_REAL_MAX(x, y)        fmax(x, y)
#  define SIF_REAL_COS(x)           cos(x)
#  define SIF_REAL_SIN(x)           sin(x)
#  define SIF_REAL_TAN(x)           tan(x)
#  define SIF_REAL_ACOS(x)          acos(x)
#  define SIF_REAL_ASIN(x)          asin(x)
#  define SIF_REAL_ATAN(x)          atan(x)
#  define SIF_REAL_ATAN2(y, x)      atan2(y, x)
#  define SIF_REAL_SQRT(x)          sqrt(x)
#  define SIF_REAL_POW(x, y)        pow(x, y)
#  define SIF_REAL_EXP(x)           exp(x)
#  define SIF_REAL_LOG(x)           log(x)
#  define SIF_REAL_LOG10(x)         log10(x)
#  define SIF_REAL_COPYSIGN(x, y)   copysign(x, y)
#  define SIF_REAL_NEXT_AFTER(x, y) nextafter(x, y)

/** printf conversion that round-trips a sif_real. */
#  define SIF_PRI_REAL "%.17g"
/** scanf conversion for a sif_real. */
#  define SIF_SCN_REAL "%lf"

#else

typedef float sif_real;
#  define SIF_REAL_MAX_VAL          FLT_MAX
#  define SIF_REAL_MIN_VAL          FLT_MIN /* smallest positive normalised */
#  define SIF_REAL_ABS(x)           fabsf(x)
#  define SIF_REAL_CEIL(x)          ceilf(x)
#  define SIF_REAL_FLOOR(x)         floorf(x)
#  define SIF_REAL_ROUND(x)         roundf(x)
#  define SIF_REAL_FMOD(x, y)       fmodf(x, y)
#  define SIF_REAL_MIN(x, y)        fminf(x, y)
#  define SIF_REAL_MAX(x, y)        fmaxf(x, y)
#  define SIF_REAL_COS(x)           cosf(x)
#  define SIF_REAL_SIN(x)           sinf(x)
#  define SIF_REAL_TAN(x)           tanf(x)
#  define SIF_REAL_ACOS(x)          acosf(x)
#  define SIF_REAL_ASIN(x)          asinf(x)
#  define SIF_REAL_ATAN(x)          atanf(x)
#  define SIF_REAL_ATAN2(y, x)      atan2f(y, x)
#  define SIF_REAL_SQRT(x)          sqrtf(x)
#  define SIF_REAL_POW(x, y)        powf(x, y)
#  define SIF_REAL_EXP(x)           expf(x)
#  define SIF_REAL_LOG(x)           logf(x)
#  define SIF_REAL_LOG10(x)         log10f(x)
#  define SIF_REAL_COPYSIGN(x, y)   copysignf(x, y)
#  define SIF_REAL_NEXT_AFTER(x, y) nextafterf(x, y)

#  define SIF_PRI_REAL "%.9g"
#  define SIF_SCN_REAL "%f"

#endif

/** @brief Pi at sif_real precision. */
#define SIF_PI ((sif_real)3.14159265358979323846)

/** @brief Cache-line size in bytes, a power of two. */
#ifndef SIF_CACHE_LINE
#  define SIF_CACHE_LINE 64
#endif

/* The allocator rounds sizes with `(n + SIF_CACHE_LINE - 1) & ~(SIF_CACHE_LINE
 * - 1)`, and posix_memalign() demands a power-of-two multiple of sizeof(void*).
 * A value that is neither would not fail anywhere visible -- every allocation
 * in the library would just return NULL -- so it is rejected here instead. C99
 * has no _Static_assert, and a negative array bound is the portable way to fail
 * at compile time. */
#define SIF__CACHE_LINE_IS_VALID                                               \
  (SIF_CACHE_LINE >= (int)sizeof(void*) &&                                     \
    (SIF_CACHE_LINE & (SIF_CACHE_LINE - 1)) == 0)

typedef char sif__cache_line_check[SIF__CACHE_LINE_IS_VALID ? 1 : -1];

/* ------------------------------------------------------------------ */
/* 3. compiler hints                                                   */
/* ------------------------------------------------------------------ */

/** @brief Emits a _Pragma from a macro argument. */
#define SIF_PRAGMA_HELPER(x) _Pragma(#x)

#if defined(__GNUC__) || defined(__clang__)

/** @brief Warn if the return value is discarded. */
#  define SIF_NODISCARD __attribute__((warn_unused_result))
/** @brief No side effects; result depends only on the arguments and memory. */
#  define SIF_PURE_FUNCTION __attribute__((pure))
/** @brief Hint that a function sits on a hot path. */
#  define SIF_HOT_LOOP __attribute__((hot))
/** @brief Force inlining. */
#  define SIF_ALWAYS_INLINE inline __attribute__((always_inline))
/** @brief Align an object on a cache line. */
#  define SIF_ALIGN_T __attribute__((aligned(SIF_CACHE_LINE)))
/** @brief One instance of a static object per thread. */
#  define SIF_THREAD_LOCAL __thread
/** @brief printf format checking: format argument @p f, variadic ones
 * from @p a. */
#  define SIF_PRINTF_LIKE(f, a) __attribute__((format(printf, f, a)))
/** @brief Mark a function deprecated, with message @p msg. */
#  define SIF_DEPRECATED(msg) __attribute__((deprecated(msg)))

#else

#  define SIF_PRINTF_LIKE(f, a)
#  define SIF_DEPRECATED(msg)
#  define SIF_NODISCARD
#  define SIF_PURE_FUNCTION
#  define SIF_HOT_LOOP
#  define SIF_ALWAYS_INLINE inline
#  define SIF_ALIGN_T
/* C11 has the keyword; a C99 compiler that is neither GCC nor Clang gets one
 * object shared by every thread, which only matters to the error record. */
#  if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#    define SIF_THREAD_LOCAL _Thread_local
#  else
#    define SIF_THREAD_LOCAL
#  endif

#endif

/**
 * @defgroup bit_intrinsics Bit-counting intrinsics
 * @brief Population count and trailing-zero count.
 * @{
 */
#if defined(__GNUC__) || defined(__clang__)

#  define SIF_POPCOUNT_U64(x) ((uint32_t)__builtin_popcountll((uint64_t)(x)))
#  define SIF_CTZ_U32(x)      ((uint32_t)__builtin_ctz((uint32_t)(x)))
#  define SIF_CTZ_U64(x)      ((uint32_t)__builtin_ctzll((uint64_t)(x)))

#else

/** @brief Set bits in a 64-bit word. */
static inline uint32_t sif__popcount_u64(uint64_t x) {
  uint32_t n = 0;
  while (x) {
    x &= x - 1; /* clears the lowest set bit */
    n++;
  }
  return n;
}

/** @brief Trailing zeros in a 32-bit word; undefined for 0. */
static inline uint32_t sif__ctz_u32(uint32_t x) {
  uint32_t n = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    n++;
  }
  return n;
}

/** @brief Trailing zeros in a 64-bit word; undefined for 0. */
static inline uint32_t sif__ctz_u64(uint64_t x) {
  uint32_t n = 0;
  while ((x & 1u) == 0u) {
    x >>= 1;
    n++;
  }
  return n;
}

#  define SIF_POPCOUNT_U64(x) sif__popcount_u64((uint64_t)(x))
#  define SIF_CTZ_U32(x)      sif__ctz_u32((uint32_t)(x))
#  define SIF_CTZ_U64(x)      sif__ctz_u64((uint64_t)(x))

#endif
/** @} */

/* ------------------------------------------------------------------ */
/* 4. status codes                                                     */
/* ------------------------------------------------------------------ */

/**
 * @defgroup status Status codes
 * @brief SIF_OK, or a negative SIF_ERR_* code.
 * @{
 */
#define SIF_OK          0
#define SIF_ERR_ALLOC   (-1)
#define SIF_ERR_INVALID (-2)
#define SIF_ERR_RANGE   (-3)
/** File could not be opened, read, written or validated. */
#define SIF_ERR_IO (-4)
/** Feature not available in this build. */
#define SIF_ERR_UNSUPPORTED (-5)
/** No longer returned: everything starts on first use. Kept for existing
 * callers. */
#define SIF_ERR_UNINITIALISED (-6)
/** @} */

/* ------------------------------------------------------------------ */
/* 5. assertions                                                       */
/* ------------------------------------------------------------------ */

/** @brief Assertion, enabled only with SIF_DEBUG_CHECKS; @p cond must have
 * no side effects. */
#ifdef SIF_DEBUG_CHECKS
#  include <assert.h>
#  define SIF_ASSERT(cond) assert(cond)
#else
#  define SIF_ASSERT(cond) ((void)0)
#endif

/* ------------------------------------------------------------------ */
/* 6. atomics                                                          */
/* ------------------------------------------------------------------ */

/**
 * @defgroup atomics Relaxed atomics
 * @brief Relaxed atomic operations; SIF_HAS_ATOMIC_BUILTINS is 0 without them.
 * @{
 */
#if defined(__GNUC__) || defined(__clang__)
#  define SIF_ATOMIC_LOAD_U64(p)  __atomic_load_n((p), __ATOMIC_RELAXED)
#  define SIF_ATOMIC_OR_U64(p, v) __atomic_fetch_or((p), (v), __ATOMIC_RELAXED)
#  define SIF_ATOMIC_AND_U64(p, v)                                             \
    __atomic_fetch_and((p), (v), __ATOMIC_RELAXED)
/** @brief Add @p v to the int at @p p. */
#  define SIF_ATOMIC_ADD_INT(p, v)                                             \
    ((void)__atomic_fetch_add((p), (v), __ATOMIC_RELAXED))
#  define SIF_HAS_ATOMIC_BUILTINS 1
#else
#  define SIF_ATOMIC_ADD_INT(p, v) ((void)(*(p) += (v)))
#  define SIF_HAS_ATOMIC_BUILTINS  0
#endif
/** @} */

/* ------------------------------------------------------------------ */
/* 7. log levels                                                       */
/* ------------------------------------------------------------------ */

/**
 * @defgroup log_levels Log levels
 * @brief Message levels, as log sinks receive them; the threshold is the
 * `log_level` setting.
 * @{
 */
#define SIF_LOG_LEVEL_TRACE   0
#define SIF_LOG_LEVEL_DEBUG   1
#define SIF_LOG_LEVEL_INFO    2
#define SIF_LOG_LEVEL_WARNING 3
#define SIF_LOG_LEVEL_ERROR   4
#define SIF_LOG_LEVEL_NONE    5
/** @} */

#endif /* SIF_CORE_MACROS_H */
