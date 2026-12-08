/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file crc32.h
 * @brief CRC32 checksums, one-shot or running.
 */

#ifndef SIF_UTILS_CRC32_H
#define SIF_UTILS_CRC32_H

#include "sif/core/macros.h"

#include <stddef.h>
#include <stdint.h>

/**
 * @brief CRC32 (IEEE 802.3) of a buffer.
 *
 * @param data Buffer.
 * @param length Size of the buffer, in bytes.
 * @return The checksum.
 */
SIF_NODISCARD uint32_t sif_crc32(const void* data, size_t length);

/** @brief Starting value for a running checksum. */
#define SIF_CRC32_INIT 0xFFFFFFFFu

/**
 * @brief Fold a buffer into a running checksum.
 *
 * @param crc Running value, starting from #SIF_CRC32_INIT.
 * @param data Buffer.
 * @param length Size of the buffer, in bytes.
 * @return The updated running value; finish with sif_crc32_final().
 */
SIF_NODISCARD uint32_t sif_crc32_update(
  uint32_t crc, const void* data, size_t length);

/**
 * @brief Finish a running checksum.
 * @param crc Running value from sif_crc32_update().
 * @return The checksum.
 */
SIF_NODISCARD uint32_t sif_crc32_final(uint32_t crc);

#endif /* SIF_UTILS_CRC32_H */
