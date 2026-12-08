/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file logger.h
 * @brief Levelled, tagged logging, log sinks and the per-thread error record.
 */

#ifndef SIF_UTILS_LOGGER_H
#define SIF_UTILS_LOGGER_H

#include <stdint.h>
#include <stdio.h>

#include "sif/core/macros.h"

/** @brief Compile-time minimum log level, a SIF_LOG_LEVEL_* constant. */
#ifndef SIF_LOG_LEVEL
#  define SIF_LOG_LEVEL SIF_LOG_LEVEL_TRACE
#endif

/** @brief Backs the SIF_LOG_* macros. Not part of the API. */
void sif__log_impl(uint8_t level, const char* tag, const char* fmt, ...);

/** @brief Backs SIF_LOG_FLUSH(). Not part of the API. */
void sif__log_flush(void);

/** @brief Runtime log level. Not part of the API. */
extern uint8_t sif__log_level;

/** @brief Number of active log captures. Not part of the API. */
extern int sif__log_captures;

/**
 * @defgroup log_level Runtime level
 * @brief Minimum level a message must reach to be logged. Not thread-safe.
 * @{
 */

/** @brief The runtime level; one of the SIF_LOG_LEVEL_* constants. */
uint8_t sif_log_level_get(void);

/** @brief Set the runtime level, a SIF_LOG_LEVEL_* constant. */
void sif_log_level_set(uint8_t level);

/** @} */

/**
 * @defgroup log_sink Sinks
 * @brief Where logged messages go. A sink must be safe to call from several
 * threads; setting one is not thread-safe.
 * @{
 */

/** @brief One message, as a sink receives it. Valid only during the call. */
typedef struct {
  /** A SIF_LOG_LEVEL_* constant. */
  uint8_t level;
  /** Subsystem tag. */
  const char* tag;
  /** Formatted message, without level, tag or newline. */
  const char* message;
  /** Length of message. */
  size_t length;
  /** OpenMP thread number of the caller. */
  int thread;
} sif_log_record_t;

/** @brief A log sink. */
typedef struct {
  /** Called for each message; required. */
  void (*write)(void* ctx, const sif_log_record_t* record);
  /** Called by SIF_LOG_FLUSH(); may be NULL. */
  void (*flush)(void* ctx);
  /** User context passed to both. */
  void* ctx;
} sif_log_sink_t;

/**
 * @brief Set the sink.
 *
 * @param sink Sink, copied; NULL restores the default.
 * @return SIF_OK, or SIF_ERR_INVALID if @p sink has no write function.
 */
SIF_NODISCARD int sif_log_sink_set(const sif_log_sink_t* sink);

/**
 * @brief Get the current sink.
 * @param out Receives the sink.
 */
void sif_log_sink_get(sif_log_sink_t* out);

/**
 * @brief Log to a stream.
 *
 * @param stream Open stream, owned by the caller.
 * @return SIF_OK, or SIF_ERR_INVALID if @p stream is NULL.
 */
SIF_NODISCARD int sif_log_sink_stream_set(FILE* stream);

/**
 * @brief Log to a file, appending, with a timestamp on each line.
 *
 * @param path File path.
 * @return SIF_OK, SIF_ERR_INVALID for a NULL @p path, or SIF_ERR_IO.
 */
SIF_NODISCARD int sif_log_sink_file_set(const char* path);

/** @} */

/**
 * @defgroup logging Logging macros
 * @brief Log a printf-style message under a subsystem tag (`area.domain`).
 *
 * @code
 * SIF_LOG_INFO("finder.exodus", "found %" PRIu64 " voids", n);
 * @endcode
 * @{
 */

#if SIF_LOG_LEVEL <= SIF_LOG_LEVEL_TRACE
#  define SIF_LOG_TRACE(tag, fmt, ...)                                         \
    (sif__log_level <= SIF_LOG_LEVEL_TRACE                                     \
        ? sif__log_impl(SIF_LOG_LEVEL_TRACE, tag, fmt, ##__VA_ARGS__)          \
        : (void)0)
#else
#  define SIF_LOG_TRACE(tag, fmt, ...) ((void)0)
#endif

#if SIF_LOG_LEVEL <= SIF_LOG_LEVEL_DEBUG
#  define SIF_LOG_DEBUG(tag, fmt, ...)                                         \
    (sif__log_level <= SIF_LOG_LEVEL_DEBUG                                     \
        ? sif__log_impl(SIF_LOG_LEVEL_DEBUG, tag, fmt, ##__VA_ARGS__)          \
        : (void)0)
#else
#  define SIF_LOG_DEBUG(tag, fmt, ...) ((void)0)
#endif

#if SIF_LOG_LEVEL <= SIF_LOG_LEVEL_INFO
#  define SIF_LOG_INFO(tag, fmt, ...)                                          \
    (sif__log_level <= SIF_LOG_LEVEL_INFO                                      \
        ? sif__log_impl(SIF_LOG_LEVEL_INFO, tag, fmt, ##__VA_ARGS__)           \
        : (void)0)
#else
#  define SIF_LOG_INFO(tag, fmt, ...) ((void)0)
#endif

#if SIF_LOG_LEVEL <= SIF_LOG_LEVEL_WARNING
#  define SIF_LOG_WARNING(tag, fmt, ...)                                       \
    (sif__log_level <= SIF_LOG_LEVEL_WARNING || sif__log_captures > 0          \
        ? sif__log_impl(SIF_LOG_LEVEL_WARNING, tag, fmt, ##__VA_ARGS__)        \
        : (void)0)
#else
#  define SIF_LOG_WARNING(tag, fmt, ...) ((void)0)
#endif

/* Not gated on the runtime level: an error is recorded for
 * sif_error_message() even when it is not logged. Compiled out, it is still
 * recorded: the record is how a caller finds out why something failed, and a
 * build that prints nothing must not also lose that. */
#if SIF_LOG_LEVEL <= SIF_LOG_LEVEL_ERROR
#  define SIF_LOG_ERROR(tag, fmt, ...)                                         \
    sif__log_impl(SIF_LOG_LEVEL_ERROR, tag, fmt, ##__VA_ARGS__)
#else
#  define SIF_LOG_ERROR(tag, fmt, ...) sif__error_record(fmt, ##__VA_ARGS__)
#endif

/** @brief Flush the sink: stdout and stderr for the default one. */
#define SIF_LOG_FLUSH() sif__log_flush()

/** @} */

/** @brief Backs a compiled-out SIF_LOG_ERROR(). Not part of the API. */
void sif__error_record(const char* fmt, ...);

/**
 * @defgroup error_record Error record
 * @brief The first error logged on this thread since sif_error_clear().
 *
 * @code
 * sif_error_clear();
 * if (sif_catalogue_read_hdf5(path) == NULL)
 *   fprintf(stderr, "%s\n", sif_error_message());
 * @endcode
 * @{
 */

/**
 * @brief Message of the recorded error, or "".
 * @return Library-owned buffer, valid until the next error or clear.
 */
const char* sif_error_message(void);

/** @brief errno behind the recorded error, or 0. */
int sif_error_errno(void);

/** @brief Status code of the recorded error, or SIF_OK if unknown. */
int sif_error_status(void);

/** @brief Forget the recorded error on this thread. */
void sif_error_clear(void);

/** @} */

#endif /* SIF_UTILS_LOGGER_H */
