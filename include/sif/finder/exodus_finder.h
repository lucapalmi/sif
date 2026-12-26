/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file exodus_finder.h
 * @brief The exodus void finder, for periodic boxes and surveys.
 */

#ifndef SIF_FINDER_EXODUS_FINDER_H
#define SIF_FINDER_EXODUS_FINDER_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

/**
 * @brief Optional settings of an exodus run. Zeroed, or NULL, for none.
 */
typedef struct {
  /** Checkpoint file, resumed if it exists; NULL for an automatic name. */
  const char* checkpoint;

  /** Voids to start from, in the caller's frame; NULL for none. */
  const sif_catalogue_t* prior;

  /** Non-zero to keep the checkpoint after a successful run. */
  int keep_checkpoint;

  /** Non-zero to keep the grid in a scratch file, halving the memory. */
  int save_memory;

  /** Non-zero for a catalogue without radii_errors, see sif_radii_errors() and
   * sif_radii_errors_survey(). */
  int skip_radii_errors;
} sif_finder_exodus_extras_t;

/**
 * @brief Variants of the exodus finder.
 */
typedef enum {
  /** Excursion-set voids: no overlap of the measured radii (default). */
  SIF_EXODUS_EXCURSION_SET = 0,
  /** Excursion-set voids with no overlap of the Lagrangian radii. */
  SIF_EXODUS_LAGRANGIAN_EXCURSION_SET,
  SIF__EXODUS_N_VARIANTS
} sif_exodus_variant_t;

/**
 * @brief Settings of a variant, for sif_finder_exodus_raw.
 *
 * @param variant Variant
 * @param[out] overlap_fraction Overlap fraction
 * @param[out] opt Finder options
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_finder_exodus_preset(
  sif_exodus_variant_t variant, sif_real* overlap_fraction, sif_option* opt);

/**
 * @brief Name of a variant: "excursion-set" or "lagrangian-excursion-set".
 *
 * @param variant Variant
 *
 * @return The name, or NULL on invalid input.
 */
const char* sif_finder_exodus_variant_name(sif_exodus_variant_t variant);

/**
 * @brief Variant of a name.
 *
 * @param name Name, as sif_finder_exodus_variant_name
 * @param[out] variant Variant
 *
 * @return SIF_OK, or SIF_ERR_INVALID for an unknown name.
 */
SIF_NODISCARD int sif_finder_exodus_variant_from_name(
  const char* name, sif_exodus_variant_t* variant);

/**
 * @brief Exodus void finder on a periodic box.
 *
 * @param grid Density contrast grid; smoothed in place and restored
 * (grid->values may move)
 * @param mesh Chain mesh of the tracers, over the same box
 * @param radii Radius ladder, positive
 * @param n_radii Number of radii
 * @param threshold Density contrast threshold, in (-1, 0)
 * @param variant Variant
 * @param extras Optional settings; NULL for none
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_exodus(sif_grid_t* grid,
  const sif_chain_mesh_t* mesh, const sif_real* radii, uint32_t n_radii,
  sif_real threshold, sif_exodus_variant_t variant,
  const sif_finder_exodus_extras_t* extras);

/**
 * @brief Exodus void finder on a periodic box, with every setting explicit.
 *
 * @param grid Density contrast grid; smoothed in place and restored
 * (grid->values may move)
 * @param mesh Chain mesh of the tracers, over the same box
 * @param radii Radius ladder, positive
 * @param n_radii Number of radii
 * @param threshold Density contrast threshold, in (-1, 0)
 * @param overlap_fraction Allowed overlap, as a fraction of the smaller
 * radius, in [0, 1]
 * @param opt SIF_FINDER_* options
 * @param extras Optional settings; NULL for none
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_exodus_raw(sif_grid_t* grid,
  const sif_chain_mesh_t* mesh, const sif_real* radii, uint32_t n_radii,
  sif_real threshold, sif_real overlap_fraction, sif_option opt,
  const sif_finder_exodus_extras_t* extras);

/**
 * @brief Exodus void finder on a survey.
 *
 * @param data_grid Density grid of the data (not a contrast); smoothed in
 * place and restored (values may move)
 * @param random_grid Density grid of the randoms, on the same cells
 * @param data_mesh Chain mesh of the data, over the same box
 * @param random_mesh Chain mesh of the randoms, over the same box
 * @param offset Offset from sif_finder_exodus_survey_box; NULL for none
 * @param radii Radius ladder, positive
 * @param n_radii Number of radii
 * @param threshold Density contrast threshold, in (-1, 0)
 * @param variant Variant
 * @param extras Optional settings; NULL for none
 *
 * @return Catalogue with footprint columns, in the caller's frame, released
 * with sif_catalogue_free, or NULL on invalid input or failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_exodus_survey(sif_grid_t* data_grid,
  sif_grid_t* random_grid, const sif_chain_mesh_t* data_mesh,
  const sif_chain_mesh_t* random_mesh, const sif_real offset[3],
  const sif_real* radii, uint32_t n_radii, sif_real threshold,
  sif_exodus_variant_t variant, const sif_finder_exodus_extras_t* extras);

/**
 * @brief Exodus void finder on a survey, with every setting explicit.
 *
 * @param data_grid Density grid of the data (not a contrast); smoothed in
 * place and restored (values may move)
 * @param random_grid Density grid of the randoms, on the same cells
 * @param data_mesh Chain mesh of the data, over the same box
 * @param random_mesh Chain mesh of the randoms, over the same box
 * @param offset Offset from sif_finder_exodus_survey_box; NULL for none
 * @param radii Radius ladder, positive
 * @param n_radii Number of radii
 * @param threshold Density contrast threshold, in (-1, 0)
 * @param overlap_fraction Allowed overlap, as a fraction of the smaller
 * radius, in [0, 1]
 * @param opt SIF_FINDER_* options
 * @param extras Optional settings; NULL for none
 *
 * @return Catalogue with footprint columns, in the caller's frame, released
 * with sif_catalogue_free, or NULL on invalid input or failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_exodus_survey_raw(
  sif_grid_t* data_grid, sif_grid_t* random_grid,
  const sif_chain_mesh_t* data_mesh, const sif_chain_mesh_t* random_mesh,
  const sif_real offset[3], const sif_real* radii, uint32_t n_radii,
  sif_real threshold, sif_real overlap_fraction, sif_option opt,
  const sif_finder_exodus_extras_t* extras);

/** @brief Magic number of an exodus checkpoint. */
#define SIF_FINDER_CHECKPOINT_MAGIC "XCKP"
/** @brief Checkpoint format version. */
#define SIF_FINDER_CHECKPOINT_VERSION 5

/**
 * @brief Header of an exodus checkpoint, 192 bytes.
 */
typedef struct {
  /** #SIF_FINDER_CHECKPOINT_MAGIC. */
  char magic[4];
  /** #SIF_FINDER_CHECKPOINT_VERSION. */
  uint32_t version;
  /** 0x01020304 in the writer's byte order. */
  uint32_t byte_order;
  /** 1 if written with a 64-bit sif_real. */
  uint32_t is_double;
  /** 1 for sif_finder_exodus_survey_raw(), 0 for a periodic box. */
  uint32_t is_survey;
  /** 1 if the (data) mesh carries weights. */
  uint32_t is_weighted;
  /** Finder options of the run. */
  uint32_t options;
  /** Rungs on the ladder. */
  uint32_t n_radii;
  /** Rungs done. */
  uint32_t next_rung;
  /** Grid cells per side. */
  uint32_t grid_n_cells;
  /** Box side length. */
  double box_length;
  double threshold;
  double overlap_fraction;
  /** Tracers in the (data) mesh. */
  uint64_t n_particles;
  /** Total weight of the (data) mesh. */
  double total_weight;
  /** Tracers in the random mesh; 0 for a box. */
  uint64_t random_n_particles;
  /** Total weight of the random mesh; 0 for a box. */
  double random_total_weight;
  /** Survey offset; zero for a box. */
  double offset[3];
  /** Number of prior voids. */
  uint64_t n_prior;
  /** CRC32 of the prior catalogue; 0 without one. */
  uint32_t prior_crc32;
  /** CRC32 of the file, with this field zero. */
  uint32_t crc32;
  /** Voids saved. */
  uint64_t n_voids;
  /** Voids larger than twice the rung that found them. */
  uint64_t n_mismatched;
  /** Assignment scheme (low byte) and interlacing flag (next byte). */
  uint32_t assignment;
  /** Reserved, zero. */
  char reserved[36];
} sif_finder_exodus_checkpoint_t;

/** Internal: converts an older checkpoint header to the current options. */
static inline void sif__finder_checkpoint_upgrade(
  sif_finder_exodus_checkpoint_t* h) {

  /* Version 1 predates the assignment schemes: CIC, not interlaced. */
  if (h->version < 2)
    h->assignment = SIF_ASSIGNMENT_CIC;
  /* Version 5 dropped the search-factor bits 12-13 and the extended-reach
   * bit 21: one factor, and the reach always extended in a box. */
  if (h->version < 5)
    h->options &= ~((3u << 12) | (1u << 21));
}

/**
 * @brief Reads an exodus checkpoint.
 *
 * @param filepath Checkpoint file
 * @param[out] header Header; NULL to skip
 *
 * @return Voids found so far, in the caller's frame, released with
 * sif_catalogue_free, or NULL on failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_exodus_checkpoint_read(
  const char* filepath, sif_finder_exodus_checkpoint_t* header);

/**
 * @brief Box and offset for the survey finder.
 *
 * @param data Data, in Cartesian coordinates; not modified
 * @param randoms Randoms, in the same frame; not modified
 * @param radii Radius ladder of the run, positive
 * @param n_radii Number of radii
 * @param[out] offset Offset to add to every position
 * @param[out] box_length Side length of the box
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_finder_exodus_survey_box(const sif_field_t* data,
  const sif_field_t* randoms, const sif_real* radii, uint32_t n_radii,
  sif_real offset[3], sif_real* box_length);

/** @brief Tracers per mesh cell of sif_finder_suggest_mesh_cells. */
#define SIF_FINDER_MESH_PARTICLES_PER_CELL 30.0

/** @brief Largest mesh resolution sif_finder_suggest_mesh_cells returns. */
#define SIF_FINDER_MESH_MAX_CELLS 1024u

/**
 * @brief Chain-mesh resolution for the exodus finder.
 *
 * @param n_particles Number of tracers
 * @param box_length Side length of the box
 * @param max_radius Largest radius of the ladder; 0 to ignore
 * @param volume Volume the tracers occupy; 0 for the whole box
 *
 * @return Cells per side, or 0 on invalid input.
 */
static inline uint32_t sif_finder_suggest_mesh_cells(uint64_t n_particles,
  sif_real box_length, sif_real max_radius, sif_real volume) {

  if (n_particles == 0 || !(box_length > 0.0f) || !isfinite(box_length) ||
      !(volume >= 0.0f) || !isfinite(volume))
    return 0;

  /* The count the whole box would hold at the tracers' own density. */
  const double box = (double)box_length;
  const double filled = volume > 0.0f
                          ? (double)n_particles * box * box * box / volume
                          : (double)n_particles;
  double n = cbrt(filled / SIF_FINDER_MESH_PARTICLES_PER_CELL);

  /* The traversal wraps a cell index with a single step, so the stencil for the
   * widest search sphere has to fit inside the mesh. That is a floor on the
   * resolution, not a ceiling: it is the coarse meshes that fail. */
  if (max_radius > 0.0f) {
    const double r_search = 2.0 * (double)max_radius;

    if (r_search >= box)
      return 0;

    const double floor_cells = box / (box - r_search) + 1.0;
    if (n < floor_cells)
      n = floor_cells;
  }

  if (n < 8.0)
    n = 8.0;
  if (n > (double)SIF_FINDER_MESH_MAX_CELLS)
    n = (double)SIF_FINDER_MESH_MAX_CELLS;

  return (uint32_t)n;
}

/** @brief Unit of a length. */
typedef enum {
  /** Box units. */
  SIF_FINDER_UNITS_PHYSICAL = 0,
  /** Mean tracer separation, (volume / n_particles)^(1/3). */
  SIF_FINDER_UNITS_MPS
} sif_finder_units_t;

/**
 * @brief Smallest grid size at least n that FFTW transforms fast.
 *
 * Even, with no prime factor above 7 but for at most one 11 or 13.
 *
 * @param n Cells per side wanted, positive
 *
 * @return Cells per side, or 0 on invalid input or past UINT32_MAX.
 */
SIF_NODISCARD uint32_t sif_finder_fft_cells(uint32_t n);

/**
 * @brief Grid resolution for a given cell size: the smallest
 * sif_finder_fft_cells() size whose cells are no larger than cell_size.
 *
 * @param n_particles Number of tracers; read only for SIF_FINDER_UNITS_MPS
 * @param box_length Side length of the box
 * @param cell_size Cell size, in units, positive
 * @param units SIF_FINDER_UNITS_PHYSICAL or SIF_FINDER_UNITS_MPS
 * @param volume Volume the tracers occupy, 0 for the whole box; read only for
 * SIF_FINDER_UNITS_MPS
 *
 * @return Cells per side, or 0 on invalid input.
 */
SIF_NODISCARD uint32_t sif_finder_grid_cells_from_size(uint64_t n_particles,
  sif_real box_length, sif_real cell_size, sif_finder_units_t units,
  sif_real volume);

#endif /* SIF_FINDER_EXODUS_FINDER_H */