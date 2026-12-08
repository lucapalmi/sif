/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file gadget_io.h
 * @brief GADGET snapshots, SnapFormat 1, 2 and 3 (HDF5, needs
 * SIF_HDF5_SUPPORT), single or multi-file.
 */

#ifndef SIF_IO_GADGET_IO_H
#define SIF_IO_GADGET_IO_H

#include "sif/core/macros.h"
#include "sif/structures/field.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

/** @brief Most particle types a header can describe. */
#define SIF_GADGET_MAX_TYPES 16

/** @brief Most block names a header records. */
#define SIF_GADGET_MAX_BLOCKS 32

/**
 * @defgroup gadget_args Reader arguments
 * @brief Arguments of sif_field_read_gadget, one enumeration each.
 * @{
 */

/** @brief Snapshot format; AUTO detects it. */
typedef enum {
  SIF_GADGET_FORMAT_AUTO = 0x100,
  /** SnapFormat 1. */
  SIF_GADGET_FORMAT_1,
  /** SnapFormat 2. */
  SIF_GADGET_FORMAT_2,
  /** HDF5, SnapFormat 3. */
  SIF_GADGET_FORMAT_HDF5
} sif_gadget_format_t;

/** @brief Particle type. */
typedef enum {
  SIF_GADGET_PTYPE_0 = 0x200,
  SIF_GADGET_PTYPE_1,
  SIF_GADGET_PTYPE_2,
  SIF_GADGET_PTYPE_3,
  SIF_GADGET_PTYPE_4,
  SIF_GADGET_PTYPE_5
} sif_gadget_ptype_t;

/**
 * @brief Velocities: skipped, as stored (RAW, v / sqrt(a)) or peculiar.
 */
typedef enum {
  SIF_GADGET_VELOCITY_SKIP = 0x300,
  SIF_GADGET_VELOCITY_RAW,
  SIF_GADGET_VELOCITY_PECULIAR
} sif_gadget_velocity_t;

/**
 * @brief Masses: skipped, or read into the weights (left NULL for a type of
 * constant mass).
 */
typedef enum {
  SIF_GADGET_MASS_SKIP = 0x400,
  SIF_GADGET_MASS_READ
} sif_gadget_mass_t;

/**
 * @brief Length unit of the snapshot: kpc/h, Mpc/h, or read from an HDF5
 * file. The field is always in Mpc/h.
 */
typedef enum {
  SIF_GADGET_LENGTH_KPC = 0x500,
  SIF_GADGET_LENGTH_MPC,
  SIF_GADGET_LENGTH_AUTO
} sif_gadget_length_t;

/** @} */

/**
 * @brief Header of one snapshot file.
 */
typedef struct {
  /** Format; never SIF_GADGET_FORMAT_AUTO. */
  sif_gadget_format_t format;
  /** Binary only: 1 if byte-swapped. */
  int is_swapped;
  /** Binary only: 1 for a GADGET-2/3 header, 0 for GADGET-4. */
  int is_legacy_header;
  /** Bytes per position component, 4 or 8; 0 if unknown. */
  uint32_t precision;

  /** Number of particle types. */
  uint32_t n_types;
  uint64_t n_part_file[SIF_GADGET_MAX_TYPES];
  uint64_t n_part_total[SIF_GADGET_MAX_TYPES];
  /** Particle mass per type, or 0 if per particle. */
  double mass_table[SIF_GADGET_MAX_TYPES];

  /** Scale factor for a cosmological run, time otherwise. */
  double time;
  double redshift;
  /** Box size, in the file's length unit. */
  double box_size;
  uint32_t n_files;

  /** 1 if the cosmology below is present. */
  int has_cosmology;
  double omega0;
  double omega_lambda;
  double hubble_param;

  /** UnitLength_in_cm, or 0 if not recorded. */
  double unit_length_in_cm;

  /** Block labels or HDF5 datasets in the file. */
  uint32_t n_blocks;
  char blocks[SIF_GADGET_MAX_BLOCKS][32];
} sif_gadget_header_t;

/**
 * @brief Reads the header of a snapshot file.
 *
 * @param path Snapshot file, or base name of a multi-file snapshot
 * @param format Format; SIF_GADGET_FORMAT_AUTO to detect it
 * @param[out] out Header; zeroed on failure
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_IO on a read
 * error, SIF_ERR_UNSUPPORTED for HDF5 without HDF5 support.
 */
SIF_NODISCARD int sif_gadget_read_header(
  const char* path, sif_gadget_format_t format, sif_gadget_header_t* out);

/**
 * @brief Prints a header.
 *
 * @param header Header
 * @param stream Output stream
 */
void sif_gadget_print_header(const sif_gadget_header_t* header, FILE* stream);

/**
 * @brief Reads a snapshot header and prints it to stdout.
 *
 * @param path Snapshot file, or base name of a multi-file snapshot
 *
 * @return As sif_gadget_read_header.
 */
int sif_gadget_inspect(const char* path);

/**
 * @brief Whether a path is a GADGET snapshot, from its first bytes.
 *
 * @param path Snapshot file, or base name of a multi-file snapshot
 */
bool sif_gadget_is_snapshot(const char* path);

/**
 * @brief Reads one particle type of a GADGET snapshot.
 *
 * @param path Snapshot file, or base name of a multi-file snapshot
 * @param format Format; SIF_GADGET_FORMAT_AUTO to detect it
 * @param ptype Particle type
 * @param velocity Velocity option
 * @param mass Mass option
 * @param length Length unit of the snapshot
 * @param fraction Fraction of the particles to keep, in (0, 1]
 * @param seed Seed of the subsample; unused if fraction is 1
 * @param[out] out_box_length Box size in Mpc/h; NULL to skip
 *
 * @return Field in Mpc/h, released with sif_field_free, or NULL on failure.
 */
SIF_NODISCARD sif_field_t* sif_field_read_gadget(const char* path,
  sif_gadget_format_t format, sif_gadget_ptype_t ptype,
  sif_gadget_velocity_t velocity, sif_gadget_mass_t mass,
  sif_gadget_length_t length, double fraction, uint64_t seed,
  double* out_box_length);

#endif /* SIF_IO_GADGET_IO_H */
