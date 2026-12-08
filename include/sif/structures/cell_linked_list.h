/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file cell_linked_list.h
 * @brief Cell linked list: items binned into cubic cells, inserted one at a
 * time.
 */

#ifndef SIF_STRUCTURES_CELL_LINKED_LIST_H
#define SIF_STRUCTURES_CELL_LINKED_LIST_H

#include "sif/core/macros.h"
#include <stdint.h>

/**
 * @brief Cell linked list. Walk cell c with
 * `for (int32_t i = head[c]; i >= 0; i = next[i])`.
 */
typedef struct {
  /** Cells per side. */
  uint32_t n_cells;
  /** Total number of cells. */
  uint64_t total_cells;
  /** Box side length. */
  sif_real box_length;
  /** n_cells / box_length. */
  sif_real inv_cell_length;

  /** First item of each cell; -1 if empty. */
  int32_t* head;
  /** Next item of the same cell, by item; -1 at the end. */
  int32_t* next;
  /** Item capacity. */
  uint64_t capacity;

  /** Non-zero if periodic. */
  uint8_t periodic;
} sif_cell_linked_list_t;

/**
 * @brief Allocates an empty cell linked list.
 *
 * @param n_cells Cells per side, positive
 * @param box_length Box side length, positive
 * @param initial_capacity Item capacity, 1 to INT32_MAX
 * @param opt SIF_PBC_PERIODIC (default) or SIF_PBC_OPEN
 *
 * @return List, released with sif_cell_linked_list_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_cell_linked_list_t* sif_cell_linked_list_alloc(
  uint32_t n_cells, sif_real box_length, uint64_t initial_capacity,
  sif_option opt);

/**
 * @brief Releases a cell linked list. Accepts NULL.
 */
void sif_cell_linked_list_free(sif_cell_linked_list_t* cll);

/**
 * @brief Grows the item capacity.
 *
 * @param cll List
 * @param required_capacity Minimum capacity, at most INT32_MAX
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE above
 * INT32_MAX, SIF_ERR_ALLOC on a failed allocation.
 */
int sif_cell_linked_list_ensure_capacity(
  sif_cell_linked_list_t* cll, uint64_t required_capacity);

/**
 * @brief Inserts an item in the cell of a point. Not thread-safe.
 *
 * @param cll List
 * @param item_idx Item index, below the capacity
 * @param cx Point, x
 * @param cy Point, y
 * @param cz Point, z
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE for an
 * index past the capacity.
 */
int sif_cell_linked_list_insert(sif_cell_linked_list_t* cll, uint64_t item_idx,
  sif_real cx, sif_real cy, sif_real cz);

/**
 * @brief Removes an item from the cell of a point. Not thread-safe.
 *
 * @param cll List
 * @param item_idx Item index, below the capacity
 * @param cx Point it was inserted at, x
 * @param cy Point, y
 * @param cz Point, z
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if the item
 * is not in that cell.
 */
int sif_cell_linked_list_remove(sif_cell_linked_list_t* cll, uint64_t item_idx,
  sif_real cx, sif_real cy, sif_real cz);

#endif /* SIF_STRUCTURES_CELL_LINKED_LIST_H */
