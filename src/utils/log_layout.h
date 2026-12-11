/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file log_layout.h
 * @brief Blocks of labelled values: a heading, then one entry a line.
 * Private to the library.
 *
 * A block is one message, so a sink's stamp or prefix appears once, on the
 * heading.
 */

#ifndef SIF_UTILS_LOG_LAYOUT_H
#define SIF_UTILS_LOG_LAYOUT_H

#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

#include "sif/utils/logger.h"

/** A block being put together; what does not fit is cut. Room for a path of
 * any length the library handles, and some more. */
typedef struct {
  size_t length;
  char text[8192];
} sif_log_block_t;

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
static inline void sif__log_block_add(
  sif_log_block_t* block, const char* fmt, ...) {

  const size_t room = sizeof(block->text) - block->length;
  va_list args;
  va_start(args, fmt);
  const int n = vsnprintf(block->text + block->length, room, fmt, args);
  va_end(args);
  if (n > 0)
    block->length += (size_t)n < room ? (size_t)n : room - 1;
}

/** Starts a block with its heading. */
#define SIF__LOG_HEADING(block, ...)                                           \
  ((block)->length = 0, sif__log_block_add(block, __VA_ARGS__))

/** Adds an entry: the label, then the value, formatted by fmt. */
#define SIF__LOG_ENTRY(block, label, fmt, ...)                                 \
  sif__log_block_add(block, "\n    %-16s " fmt, label, ##__VA_ARGS__)

/** Logs the block at a level: INFO, DEBUG or TRACE. */
#define SIF__LOG_BLOCK(level, tag, block)                                      \
  SIF_LOG_##level(tag, "%s", (block)->text)

#endif /* SIF_UTILS_LOG_LAYOUT_H */
