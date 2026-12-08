/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * SIF_FINDER_OVERLAP_MAX_VOLUME: of the candidates of a rung that collide, the
 * set that holds the most volume.
 *
 * The candidates are the nodes of a graph, an edge joins two that collide, and
 * each weighs its R^3: the set wanted is a maximum-weight independent set.
 * That is hard in general, but the graph falls apart into clusters that do not
 * touch, each solved on its own, and on minima at an overlap fraction of 0 a
 * cluster is a handful of neighbouring basins.
 *
 * A cluster up to SIF__EXODUS_VOLUME_EXACT_MAX is solved exactly, by a search
 * that takes the candidates in the depth order and tries each in before out.
 * The first set it completes is the one the depth order alone would keep, and
 * a later one replaces it only by holding strictly more: of sets of the same
 * volume it keeps the earliest in that order, the depth order's own wherever
 * it is as good as any.
 *
 * A larger cluster starts from the depth order's choice and improves it by
 * swaps: a kept sphere goes when the spheres it alone blocks hold more than
 * it, best subset of them chosen as above. Each swap strictly gains, so the
 * swaps end. It finds the chain's answer, and any answer one exchange away;
 * not those that need two kept spheres to go at once.
 *
 * SIF_FINDER_ORDER_RADIUS takes the same measured candidates largest first
 * instead; the driver then accepts each that fits, see
 * sif__exodus_radius_order().
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "sif/core/macros.h"
#include "sif/structures/cell_linked_list.h"
#include "sif/utils/logger.h"

#include "exodus_internal.h"

#define TAG "finder.exodus"

/* Cells per side at most, for the collision search. */
#define VOLUME_CLL_MAX 128u

typedef struct {
  uint64_t* items;
  uint64_t count, capacity;
} u64_list_t;

static int list_push(u64_list_t* l, uint64_t v) {
  if (l->count == l->capacity) {
    const uint64_t cap = l->capacity ? 2 * l->capacity : 256;
    uint64_t* grown = realloc(l->items, cap * sizeof(*grown));
    if (!grown)
      return SIF_ERR_ALLOC;
    l->items = grown;
    l->capacity = cap;
  }
  l->items[l->count++] = v;
  return SIF_OK;
}

static uint64_t find_root(uint64_t* parent, uint64_t i) {
  while (parent[i] != i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

/* --- exact search --- */

typedef struct {
  uint32_t m;
  const uint32_t* adj; /* each node's neighbours, as a bit set */
  const double* w;
  uint32_t best_set;
  double best;
} exact_t;

static void exact_search(exact_t* e, uint32_t i, uint32_t chosen,
  uint32_t blocked, double weight) {

  /* What the nodes still open could add, at most. A branch that cannot hold
   * strictly more than the best so far is left: a tie keeps the earlier set. */
  double open = 0.0;
  for (uint32_t j = i; j < e->m; j++)
    if (!((blocked >> j) & 1u))
      open += e->w[j];
  if (e->best >= 0.0 && weight + open <= e->best)
    return;

  if (i == e->m) {
    e->best = weight;
    e->best_set = chosen;
    return;
  }

  if (!((blocked >> i) & 1u))
    exact_search(e, i + 1, chosen | (1u << i),
      blocked | e->adj[i] | (1u << i), weight + e->w[i]);
  exact_search(e, i + 1, chosen, blocked, weight);
}

/* The heaviest independent set of the m <= SIF__EXODUS_VOLUME_EXACT_MAX nodes
 * of `adj`, earliest of the heaviest, as a bit set. */
static uint32_t exact_best(uint32_t m, const uint32_t* adj, const double* w) {
  exact_t e = {.m = m, .adj = adj, .w = w, .best_set = 0, .best = -1.0};
  exact_search(&e, 0, 0, 0, 0.0);
  return e.best_set;
}

/* --- one cluster --- */

typedef struct {
  const uint64_t* start; /* CSR over all spheres */
  const uint64_t* nbr;
  const double* w;
  uint8_t* keep;
  uint32_t* n_kept_nbr;
} graph_t;

/* Whether a and b, both spheres, collide: b among a's neighbours. */
static int adjacent(const graph_t* g, uint64_t a, uint64_t b) {
  for (uint64_t e = g->start[a]; e < g->start[a + 1]; e++)
    if (g->nbr[e] == b)
      return 1;
  return 0;
}

/* The heaviest independent subset of the nodes `set[0..m)`, in their order,
 * written as 1 into `pick`: exact up to the cap, the depth order past it. */
static double best_subset(
  const graph_t* g, const uint64_t* set, uint32_t m, uint8_t* pick) {

  if (m <= SIF__EXODUS_VOLUME_EXACT_MAX) {
    uint32_t adj[SIF__EXODUS_VOLUME_EXACT_MAX];
    double w[SIF__EXODUS_VOLUME_EXACT_MAX];
    for (uint32_t a = 0; a < m; a++) {
      adj[a] = 0;
      w[a] = g->w[set[a]];
      for (uint32_t b = 0; b < m; b++)
        if (b != a && adjacent(g, set[a], set[b]))
          adj[a] |= 1u << b;
    }
    const uint32_t chosen = exact_best(m, adj, w);
    double total = 0.0;
    for (uint32_t a = 0; a < m; a++) {
      pick[a] = (chosen >> a) & 1u;
      total += pick[a] ? w[a] : 0.0;
    }
    return total;
  }

  double total = 0.0;
  for (uint32_t a = 0; a < m; a++) {
    pick[a] = 1;
    for (uint32_t b = 0; b < a && pick[a]; b++)
      if (pick[b] && adjacent(g, set[a], set[b]))
        pick[a] = 0;
    total += pick[a] ? g->w[set[a]] : 0.0;
  }
  return total;
}

/* A cluster past the cap: the depth order's choice, then swaps. */
static int improve_by_swaps(graph_t* g, const uint64_t* members, uint64_t m,
  uint64_t* n_swaps) {

  for (uint64_t a = 0; a < m; a++) {
    const uint64_t i = members[a];
    g->keep[i] = 1;
    for (uint64_t e = g->start[i]; e < g->start[i + 1] && g->keep[i]; e++)
      if (g->nbr[e] < i && g->keep[g->nbr[e]])
        g->keep[i] = 0;
  }
  for (uint64_t a = 0; a < m; a++) {
    const uint64_t i = members[a];
    g->n_kept_nbr[i] = 0;
    for (uint64_t e = g->start[i]; e < g->start[i + 1]; e++)
      g->n_kept_nbr[i] += g->keep[g->nbr[e]];
  }

  u64_list_t blocked = {0};
  uint8_t* pick = NULL;
  uint64_t pick_capacity = 0;
  int status = SIF_OK;

  for (int improved = 1; improved && status == SIF_OK;) {
    improved = 0;
    for (uint64_t a = 0; a < m && status == SIF_OK; a++) {
      const uint64_t v = members[a];
      if (!g->keep[v])
        continue;

      /* Those v alone keeps out, in the depth order. */
      blocked.count = 0;
      for (uint64_t e = g->start[v]; e < g->start[v + 1]; e++) {
        const uint64_t u = g->nbr[e];
        if (!g->keep[u] && g->n_kept_nbr[u] == 1)
          status = list_push(&blocked, u);
      }
      if (status != SIF_OK || blocked.count == 0)
        continue;
      /* The neighbour list is in no particular order. */
      for (uint64_t x = 1; x < blocked.count; x++)
        for (uint64_t y = x; y > 0 && blocked.items[y - 1] > blocked.items[y];
          y--) {
          const uint64_t t = blocked.items[y];
          blocked.items[y] = blocked.items[y - 1];
          blocked.items[y - 1] = t;
        }

      if (blocked.count > pick_capacity) {
        uint8_t* grown = realloc(pick, blocked.count);
        if (!grown) {
          status = SIF_ERR_ALLOC;
          break;
        }
        pick = grown;
        pick_capacity = blocked.count;
      }
      const double gain = best_subset(
        g, blocked.items, (uint32_t)blocked.count, pick);
      if (!(gain > g->w[v]))
        continue;

      g->keep[v] = 0;
      for (uint64_t e = g->start[v]; e < g->start[v + 1]; e++)
        g->n_kept_nbr[g->nbr[e]]--;
      for (uint64_t x = 0; x < blocked.count; x++) {
        if (!pick[x])
          continue;
        const uint64_t u = blocked.items[x];
        g->keep[u] = 1;
        for (uint64_t e = g->start[u]; e < g->start[u + 1]; e++)
          g->n_kept_nbr[g->nbr[e]]++;
      }
      (*n_swaps)++;
      improved = 1;
    }
  }

  free(blocked.items);
  free(pick);
  return status;
}

/* --- the selection --- */

int sif__exodus_volume_select(const sif_real* cx, const sif_real* cy,
  const sif_real* cz, const sif_real* r, uint64_t n, sif_real box,
  sif_real scale, uint8_t* keep, sif__exodus_volume_stats_t* stats) {

  memset(stats, 0, sizeof(*stats));
  if (n == 0)
    return SIF_OK;
  if (n > (uint64_t)INT32_MAX) {
    SIF_LOG_ERROR(TAG, "volume: %" PRIu64 " candidates (expected at most %d)",
      n, INT32_MAX);
    return SIF_ERR_INVALID;
  }

  sif_real r_max = 0.0f;
  for (uint64_t i = 0; i < n; i++)
    r_max = r[i] > r_max ? r[i] : r_max;

  /* Cells at least as wide as the furthest two spheres can collide from, so
   * that a sphere's collisions are all in the 27 cells around its own. */
  uint32_t n_cells = (uint32_t)(box / (2.0f * scale * r_max));
  if (n_cells > VOLUME_CLL_MAX)
    n_cells = VOLUME_CLL_MAX;
  if (n_cells < 1)
    n_cells = 1;

  int status = SIF_OK;
  sif_cell_linked_list_t* cll =
    sif_cell_linked_list_alloc(n_cells, box, n, SIF_PBC_PERIODIC);
  uint64_t* parent = malloc(n * sizeof(*parent));
  uint64_t* degree = calloc(n + 1, sizeof(*degree));
  double* w = malloc(n * sizeof(*w));
  uint32_t* n_kept_nbr = malloc(n * sizeof(*n_kept_nbr));
  u64_list_t edges = {0};
  uint64_t* nbr = NULL;
  uint64_t* order = NULL;
  if (!cll || !parent || !degree || !w || !n_kept_nbr) {
    status = SIF_ERR_ALLOC;
    goto done;
  }

  for (uint64_t i = 0; i < n && status == SIF_OK; i++) {
    status = sif_cell_linked_list_insert(cll, i, cx[i], cy[i], cz[i]);
    parent[i] = i;
    w[i] = (double)r[i] * (double)r[i] * (double)r[i];
  }

  /* Every collision, once, as i < j; the cells of a list under three wide are
   * each visited once. */
  const sif_real half = 0.5f * box;
  const int32_t nc = (int32_t)n_cells;
  const int32_t span = nc >= 3 ? 1 : 0;
  for (uint64_t i = 0; i < n && status == SIF_OK; i++) {
    const int32_t c[3] = {
      (int32_t)(cx[i] * cll->inv_cell_length) % nc,
      (int32_t)(cy[i] * cll->inv_cell_length) % nc,
      (int32_t)(cz[i] * cll->inv_cell_length) % nc};
    const int32_t lo = span ? -1 : 0;
    const int32_t hi = span ? 1 : nc - 1;
    for (int32_t a = lo; a <= hi && status == SIF_OK; a++)
      for (int32_t b = lo; b <= hi && status == SIF_OK; b++)
        for (int32_t d = lo; d <= hi && status == SIF_OK; d++) {
          const int32_t ca = span ? ((c[0] + a) % nc + nc) % nc : a;
          const int32_t cb = span ? ((c[1] + b) % nc + nc) % nc : b;
          const int32_t cd = span ? ((c[2] + d) % nc + nc) % nc : d;
          const uint64_t cell = ((uint64_t)ca * nc + cb) * nc + cd;
          for (int32_t j = cll->head[cell]; j != -1 && status == SIF_OK;
            j = cll->next[j]) {
            if ((uint64_t)j <= i)
              continue;
            sif_real dx = SIF_REAL_ABS(cx[i] - cx[j]);
            sif_real dy = SIF_REAL_ABS(cy[i] - cy[j]);
            sif_real dz = SIF_REAL_ABS(cz[i] - cz[j]);
            dx = dx > half ? box - dx : dx;
            dy = dy > half ? box - dy : dy;
            dz = dz > half ? box - dz : dz;
            const sif_real tot = scale * (r[i] + r[j]);
            if (dx * dx + dy * dy + dz * dz >= tot * tot)
              continue;
            status = list_push(&edges, i);
            if (status == SIF_OK)
              status = list_push(&edges, (uint64_t)j);
            degree[i + 1]++;
            degree[(uint64_t)j + 1]++;
            const uint64_t ri = find_root(parent, i);
            const uint64_t rj = find_root(parent, (uint64_t)j);
            if (ri != rj)
              parent[ri > rj ? ri : rj] = ri < rj ? ri : rj;
          }
        }
  }
  if (status != SIF_OK)
    goto done;

  /* Neighbours as compressed rows: degree becomes each row's start. */
  for (uint64_t i = 0; i < n; i++)
    degree[i + 1] += degree[i];
  const uint64_t n_edges = edges.count / 2;
  nbr = malloc((2 * n_edges + 1) * sizeof(*nbr));
  uint64_t* fill = malloc(n * sizeof(*fill));
  if (!nbr || !fill) {
    free(fill);
    status = SIF_ERR_ALLOC;
    goto done;
  }
  memcpy(fill, degree, n * sizeof(*fill));
  for (uint64_t e = 0; e < n_edges; e++) {
    const uint64_t a = edges.items[2 * e], b = edges.items[2 * e + 1];
    nbr[fill[a]++] = b;
    nbr[fill[b]++] = a;
  }
  free(fill);

  /* The clusters, each as its members in the depth order: spheres sorted by
   * root, then index, by counting on the root. */
  order = malloc(n * sizeof(*order));
  uint64_t* first = calloc(n + 1, sizeof(*first));
  if (!order || !first) {
    free(first);
    status = SIF_ERR_ALLOC;
    goto done;
  }
  for (uint64_t i = 0; i < n; i++)
    first[find_root(parent, i) + 1]++;
  for (uint64_t i = 0; i < n; i++)
    first[i + 1] += first[i];
  {
    uint64_t* at = malloc(n * sizeof(*at));
    if (!at) {
      free(first);
      status = SIF_ERR_ALLOC;
      goto done;
    }
    memcpy(at, first, n * sizeof(*at));
    for (uint64_t i = 0; i < n; i++)
      order[at[find_root(parent, i)]++] = i;
    free(at);
  }

  graph_t g = {.start = degree,
    .nbr = nbr,
    .w = w,
    .keep = keep,
    .n_kept_nbr = n_kept_nbr};

  for (uint64_t root = 0; root < n && status == SIF_OK; root++) {
    const uint64_t* members = order + first[root];
    const uint64_t m = first[root + 1] - first[root];
    if (m == 0)
      continue;
    if (m == 1) {
      keep[members[0]] = 1;
      stats->volume_greedy += w[members[0]];
      stats->volume_kept += w[members[0]];
      continue;
    }

    stats->n_clusters++;
    if (m > stats->largest)
      stats->largest = m;

    /* What the depth order alone keeps, for the report. */
    double greedy = 0.0;
    for (uint64_t a = 0; a < m; a++) {
      const uint64_t i = members[a];
      int free_of_kept = 1;
      for (uint64_t e = degree[i]; e < degree[i + 1] && free_of_kept; e++)
        if (nbr[e] < i && keep[nbr[e]])
          free_of_kept = 0;
      keep[i] = (uint8_t)free_of_kept;
      greedy += free_of_kept ? w[i] : 0.0;
    }
    stats->volume_greedy += greedy;

    if (m <= SIF__EXODUS_VOLUME_EXACT_MAX) {
      uint8_t pick[SIF__EXODUS_VOLUME_EXACT_MAX];
      (void)best_subset(&g, members, (uint32_t)m, pick);
      for (uint64_t a = 0; a < m; a++)
        keep[members[a]] = pick[a];
    } else {
      stats->n_over_cap++;
      status = improve_by_swaps(&g, members, m, &stats->n_swaps);
    }
    for (uint64_t a = 0; a < m; a++)
      stats->volume_kept += keep[members[a]] ? w[members[a]] : 0.0;
  }
  free(first);

done:
  if (status == SIF_ERR_ALLOC)
    SIF_LOG_ERROR(TAG, "out of memory: volume selection of %" PRIu64
                       " candidates", n);
  sif_cell_linked_list_free(cll);
  free(parent);
  free(degree);
  free(w);
  free(n_kept_nbr);
  free(edges.items);
  free(nbr);
  free(order);
  return status;
}

/* --- SIF_FINDER_ORDER_RADIUS --- */

typedef struct {
  sif_real r;
  uint64_t i;
} radius_key_t;

static int by_radius_desc(const void* a, const void* b) {
  const radius_key_t* x = a;
  const radius_key_t* y = b;
  if (x->r != y->r)
    return x->r > y->r ? -1 : 1;
  return (x->i > y->i) - (x->i < y->i);
}

int sif__exodus_radius_order(const sif_real* r, uint64_t n, uint64_t* order) {
  radius_key_t* keys = malloc((n ? n : 1) * sizeof(*keys));
  if (!keys) {
    SIF_LOG_ERROR(TAG, "out of memory: radius order of %" PRIu64
                       " candidates", n);
    return SIF_ERR_ALLOC;
  }
  for (uint64_t i = 0; i < n; i++)
    keys[i] = (radius_key_t){r[i], i};
  qsort(keys, n, sizeof(*keys), by_radius_desc);
  for (uint64_t i = 0; i < n; i++)
    order[i] = keys[i].i;
  free(keys);
  return SIF_OK;
}
