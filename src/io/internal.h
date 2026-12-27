/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file internal.h
 * @brief Low-level file reading shared by the binary and ASCII loaders.
 * Private to the library.
 *
 * Private because it deals in raw file descriptors and POSIX types: keeping it
 * out of `include/` is what lets the public API stay free of `<unistd.h>` and
 * `off_t`.
 */

#ifndef SIF__IO_INTERNAL_H
#define SIF__IO_INTERNAL_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "sif/core/macros.h"
#include "sif/structures/grid.h"
#include "utils/meta.h"

/**
 * @brief Read a large block from a file descriptor using several threads.
 *
 * Splits the range into per-thread chunks and pread()s each one, which is what
 * keeps a multi-gigabyte field load from being bound by a single sequential
 * stream. Short reads are looped over, so a chunk is either filled completely
 * or reported as a failure.
 *
 * @param fd Open file descriptor, positioned anywhere: pread() does not use or
 * disturb the file offset.
 * @param dest Destination buffer, at least @p total_bytes long.
 * @param total_bytes Bytes to read. Zero succeeds and does nothing.
 * @param base_offset Byte offset in the file to start from.
 * @return SIF_OK, or SIF_ERR_IO if any chunk could not be filled.
 */
int sif__io_pread_parallel(
  int fd, void* dest, size_t total_bytes, off_t base_offset);

/**
 * @brief Count the lines in an ASCII file, after the header.
 *
 * Reads the file in large blocks and counts newlines, rather than parsing
 * lines, so the cost is a single streaming pass. Used to size a field before
 * the real parse runs.
 *
 * @param tag Log tag of the caller.
 * @param filepath Path to the file.
 * @param skip_header Header lines to exclude from the count.
 * @param[out] out_rows Lines after the header, at least 1 on success.
 * @return SIF_OK; SIF_ERR_IO, logged, if the file cannot be read, is empty,
 * or holds nothing past the header.
 *
 * @note This is an upper bound on the particle count, not the count itself:
 * blank and comment lines are counted here and dropped by the parser. Sizing a
 * field from it therefore over-allocates slightly, which is the intended
 * trade -- the alternative is parsing the file twice.
 */
SIF_NODISCARD int sif__io_ascii_row_count(const char* tag, const char* filepath,
  uint32_t skip_header, uint64_t* out_rows);

/**
 * @brief Log an operating-system failure as "<path>: <strerror>", or
 * "<path>: <what>: <strerror>", and record @p err with the error.
 *
 * @param what What was being done, or NULL when opening the file is all it
 * was.
 * @return SIF_ERR_IO, for `return sif__io_os_error(...)`.
 */
int sif__io_os_error(
  const char* tag, const char* path, const char* what, int err);

/**
 * @brief Check that @p path names something a reader can open: that it
 * exists, is not a directory, and is readable.
 *
 * Run before a library (HDF5, cfitsio) is handed the path, since what they
 * report for a missing file is their own failure, not the system's.
 *
 * @param[out] out_bytes The file's size, or NULL.
 * @return SIF_OK, or SIF_ERR_IO with the reason logged and its errno
 * recorded.
 */
SIF_NODISCARD int sif__io_check_readable(
  const char* tag, const char* path, uint64_t* out_bytes);

/** @brief strerror(), safe to call from several threads. */
const char* sif__io_strerror(int err);

/**
 * @brief Whether @p s is, whole, an integer an int64_t holds. One too large
 * for it is not: read as a real it would lose digits.
 *
 * @param[out] digits Whether it is an integer of any size.
 */
bool sif__io_parse_int(const char* s, int64_t* out, bool* digits);

/**
 * @brief A "key=value" comment, without its '#', into a store: a quoted value
 * is a string, one that is whole an integer or a real is that, and anything
 * else a string as written.
 *
 * @param text Changed.
 * @return Whether it was one; a key or a value the owner refuses is skipped
 * with a warning.
 */
bool sif__io_parse_meta(const char* tag, char* text, sif_meta_t* meta,
  const sif__meta_owner_t* owner, const char* path, uint64_t lineno);

/**
 * @brief Write a real so that it reads back as the same real: with the fewest
 * digits that do, and never as an integer, which "%g" makes of 3.0.
 */
void sif__io_put_real(FILE* f, double v);

/**
 * @defgroup replace Replacing files
 * @brief Writing over a file so that a failure leaves the old one. See
 * replace.c.
 * @{
 */

/** @brief A file being written. Set by sif__replace_begin(). */
typedef struct {
  const char* path; /* the caller's, not owned */
  char* target;     /* what tmp is renamed to */
  char* tmp;        /* NULL when written in place */
  bool created;     /* path did not exist */
} sif__replace_t;

/**
 * @brief Where to write what is to become @p path: a temporary file beside it,
 * empty, or a copy of what is there with @p keep_contents; or @p path itself
 * if there can be none.
 */
const char* sif__replace_begin(
  sif__replace_t* r, const char* path, bool keep_contents);

/**
 * @brief Put the written file in place, for a @p status of SIF_OK, or discard
 * it. The file has to be closed.
 *
 * @return @p status, or SIF_ERR_IO, logged, if it could not be put in place.
 */
SIF_NODISCARD int sif__replace_end(
  sif__replace_t* r, const char* tag, int status);

/** @brief Discard the written file, which has to be closed. */
void sif__replace_discard(sif__replace_t* r);

/** @brief sif__replace_begin() and fopen(); NULL having logged why. */
FILE* sif__replace_fopen(
  sif__replace_t* r, const char* tag, const char* path, const char* mode);

/** @brief fclose() and sif__replace_end(), with write errors logged. */
SIF_NODISCARD int sif__replace_fclose(
  sif__replace_t* r, const char* tag, FILE* f);

/** @} */

/* --- file checks --- */

/**
 * @brief How many problems a check logs one by one; past this it counts them,
 * and says how many more there were at the end.
 */
#define SIF__IO_PROBLEMS_SHOWN 10

/** @brief The problems a check has found so far. */
typedef struct {
  const char* tag;
  uint64_t n;
} sif__io_problems_t;

/**
 * @brief Log one problem a check found, as an ERROR, while fewer than
 * SIF__IO_PROBLEMS_SHOWN have been; count it either way.
 */
void sif__io_problem(sif__io_problems_t* p, const char* fmt, ...)
  SIF_PRINTF_LIKE(2, 3);

/**
 * @brief Close a check: log how many problems went unlisted, and write the
 * total to @p report.
 *
 * @return SIF_OK for none, SIF_ERR_IO otherwise.
 */
int sif__io_problems_end(const sif__io_problems_t* p, FILE* report);

/** @brief The range of a column of values, as a deep check reports it. */
typedef struct {
  uint64_t n;
  uint64_t n_nonfinite;
  double min, max;
} sif__io_stats_t;

static inline void sif__io_stats_add(sif__io_stats_t* s, double v) {
  s->n++;
  if (!isfinite(v)) {
    s->n_nonfinite++;
    return;
  }
  if (s->n == s->n_nonfinite + 1 || v < s->min)
    s->min = v;
  if (s->n == s->n_nonfinite + 1 || v > s->max)
    s->max = v;
}

/** @brief The header line for a table of sif__io_stats_print() rows. */
void sif__io_stats_header(FILE* report, int name_width);

/** @brief One row of the table: the column's name, min, max and how many
 * values were not finite. */
void sif__io_stats_print(
  FILE* report, const char* name, int name_width, const sif__io_stats_t* s);

/**
 * @brief Reverse the bytes of a 32- or 64-bit word: the conversion between
 * little- and big-endian, for the readers of files from other machines.
 */
static inline uint32_t sif__io_bswap32(uint32_t v) {
  return (v >> 24) | ((v >> 8) & 0xff00u) | ((v << 8) & 0xff0000u) | (v << 24);
}

/** @copydoc sif__io_bswap32 */
static inline uint64_t sif__io_bswap64(uint64_t v) {
  return ((uint64_t)sif__io_bswap32((uint32_t)v) << 32) |
         sif__io_bswap32((uint32_t)(v >> 32));
}

/** @brief Whether this machine stores the least significant byte first. */
static inline int sif__io_host_is_little(void) {
  const uint16_t one = 1;
  unsigned char first;
  memcpy(&first, &one, 1);
  return first == 1;
}

/**
 * @defgroup scratch Scratch files
 * @brief Data a run moves out of memory and reads back, in the
 * scratch_directory setting. See scratch.c.
 * @{
 */

/** @brief An open scratch file. `fd` is -1 when there is none. */
typedef struct sif__scratch_s {
  int fd;
  int unlinked; /* already gone from the directory */
  char path[1024];
} sif__scratch_t;

/**
 * @brief A 64-bit id no other process is likely to draw: the clock, the pid
 * and the kernel's entropy. For names in shared directories.
 */
uint64_t sif__unique_id(void);

/**
 * @brief Create a scratch file for @p bytes of data, under a name no other
 * process holds, and unlink it at once: the space is returned when it is
 * closed or the process ends, however it ends.
 *
 * @param what What it holds, for the log: "the density grid".
 * @return SIF_OK; SIF_ERR_IO, having logged, if the directory has less than
 * @p bytes free or the file cannot be created; the scratch_directory
 * setting's own failures (sif__setting_directory()). `out->fd` is -1 on
 * failure.
 */
SIF_NODISCARD int sif__scratch_create(
  const char* what, uint64_t bytes, sif__scratch_t* out);

/** @brief pwrite() all of @p bytes, or SIF_ERR_IO having logged. Thread-safe
 * for disjoint ranges. */
SIF_NODISCARD int sif__scratch_write(
  const sif__scratch_t* s, const void* src, uint64_t bytes, uint64_t offset);

/** @brief pread() all of @p bytes, or SIF_ERR_IO having logged. Thread-safe. */
SIF_NODISCARD int sif__scratch_read(
  const sif__scratch_t* s, void* dst, uint64_t bytes, uint64_t offset);

/** @brief Flush what was written to disk and drop it from the page cache. */
SIF_NODISCARD int sif__scratch_settle(const sif__scratch_t* s);

/** @brief Close, removing the file if the unlink at creation failed. */
void sif__scratch_close(sif__scratch_t* s);

/** @} */

#endif /* SIF__IO_INTERNAL_H */
