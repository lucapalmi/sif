/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The HDF5 half of the I/O layer, compiled when SIF_HDF5_SUPPORT found a
 * usable HDF5. hdf5_off.c stands in for it otherwise, implementing the same
 * entry points as refusals (readers) and plain-text dumps (writers), so the
 * rest of the library never asks which one it got. The file layout is
 * documented once, in sif/io/hdf5_io.h.
 *
 * Every entry point opens the file, does its one thing and closes it: there
 * is no handle for a caller to hold, and nothing is left open between calls.
 * HDF5 is not thread-safe as commonly built, and none of this is meant to be
 * called from more than one thread at a time.
 */

#include "sif/io/hdf5_io.h"

#include "io/file_check_internal.h"
#include "io/file_info_internal.h"
#include "io/hdf5_internal.h"
#include "io/hdf5_util.h"
#include "io/internal.h"
#include "io/text_fallback.h"
#include "measure/profiles_internal.h"
#include "sif/utils/logger.h"
#include "sif/utils/random.h"
#include "structures/catalogue_internal.h"
#include "structures/power_spectrum_internal.h"
#include "structures/results_internal.h"
#include "utils/logger_internal.h"

#include <hdf5.h>

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define TAG "io.hdf5"

/* What the root of every sif file says about itself. The version is of the
 * layout, not of the library: it moves when a reader of this version could no
 * longer make sense of what a newer writer puts in the file. */
#define SIF_H5_FORMAT         "sif"
#define SIF_H5_FORMAT_VERSION 1u

#define G_CATALOGUE  "catalogue"
#define G_DENSITY  "density_profiles"
#define G_VELOCITY "velocity_profiles"
#define G_VSF      "size_function"
#define G_VSF_SET    "size_function_set"
#define G_PK       "power_spectrum"

int sif__hdf5_describe(char* buf, size_t len) {
  unsigned major = 0, minor = 0, release = 0;

  /* The library at run time, not H5_VERS_*: a shared HDF5 can be upgraded
   * under a build, and the one in use is the one worth reporting. */
  if (H5get_libversion(&major, &minor, &release) < 0)
    snprintf(buf, len, "HDF5 (version unknown)");
  else
    snprintf(buf, len, "HDF5 %u.%u.%u", major, minor, release);

  return 1;
}

/* ------------------------------------------------------------------------ */
/* plumbing                                                                  */
/* ------------------------------------------------------------------------ */

/* Closes any HDF5 identifier, or nothing for an invalid one, so cleanup paths
 * can close everything they might have opened without tracking what. */
static void close_id(hid_t id) {
  if (id < 0)
    return;

  switch (H5Iget_type(id)) {
  case H5I_FILE:
    H5Fclose(id);
    break;
  case H5I_GROUP:
    H5Gclose(id);
    break;
  case H5I_DATASET:
    H5Dclose(id);
    break;
  case H5I_DATASPACE:
    H5Sclose(id);
    break;
  case H5I_DATATYPE:
    H5Tclose(id);
    break;
  case H5I_ATTR:
    H5Aclose(id);
    break;
  default:
    break;
  }
}

/* sif_real in memory, and on disk. Little-endian on disk whatever the
 * machine, so a file means the same thing wherever it is read. */
static hid_t real_mem_type(void) {
  return sizeof(sif_real) == 8 ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
}

static hid_t real_file_type(void) {
  return sizeof(sif_real) == 8 ? H5T_IEEE_F64LE : H5T_IEEE_F32LE;
}

static int link_exists(hid_t loc, const char* name) {
  return H5Lexists(loc, name, H5P_DEFAULT) > 0;
}

/* --- attributes --- */

static int attr_write(hid_t obj, const char* name, hid_t file_type,
  hid_t mem_type, const void* value) {

  if (H5Aexists(obj, name) > 0 && H5Adelete(obj, name) < 0)
    return sif__h5_keep();

  hid_t space = H5Screate(H5S_SCALAR);
  hid_t attr =
    H5Acreate2(obj, name, file_type, space, H5P_DEFAULT, H5P_DEFAULT);
  const int ok = attr >= 0 && H5Awrite(attr, mem_type, value) >= 0;
  const int status = ok ? SIF_OK : sif__h5_keep();

  close_id(attr);
  close_id(space);
  return status;
}

static int attr_write_u64(hid_t obj, const char* name, uint64_t v) {
  return attr_write(obj, name, H5T_STD_U64LE, H5T_NATIVE_UINT64, &v);
}

static int attr_write_u32(hid_t obj, const char* name, uint32_t v) {
  return attr_write(obj, name, H5T_STD_U32LE, H5T_NATIVE_UINT32, &v);
}

/* Scalar metadata is kept in double whatever sif_real is: a float survives
 * the round trip through it exactly, and a reader never has to ask. */
static int attr_write_f64(hid_t obj, const char* name, double v) {
  return attr_write(obj, name, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &v);
}

/* A variable-length UTF-8 string, which h5py hands back as a str rather than
 * as bytes. */
static int attr_write_str(hid_t obj, const char* name, const char* v) {
  hid_t type = H5Tcopy(H5T_C_S1);
  if (type < 0)
    return sif__h5_keep();

  int status;
  if (H5Tset_size(type, H5T_VARIABLE) >= 0 &&
      H5Tset_cset(type, H5T_CSET_UTF8) >= 0)
    status = attr_write(obj, name, type, type, &v);
  else
    status = sif__h5_keep();

  close_id(type);
  return status;
}

/* A numeric attribute, converted by HDF5 to `mem_type` on the way in. */
static int attr_read(hid_t obj, const char* name, hid_t mem_type, void* out) {
  if (H5Aexists(obj, name) <= 0)
    return SIF_ERR_IO;

  hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
  const int ok = attr >= 0 && H5Aread(attr, mem_type, out) >= 0;
  close_id(attr);
  return ok ? SIF_OK : SIF_ERR_IO;
}

/* A string attribute, fixed- or variable-length -- a file written by h5py may
 * hold either -- into `buf`. SIF_ERR_RANGE if it had to be truncated to fit,
 * with as much of it in `buf` as did. */
static int attr_read_str(hid_t obj, const char* name, char* buf, size_t len) {
  if (len == 0 || H5Aexists(obj, name) <= 0)
    return SIF_ERR_IO;

  int status = SIF_ERR_IO;
  hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
  hid_t ftype = attr >= 0 ? H5Aget_type(attr) : H5I_INVALID_HID;
  hid_t mtype = H5I_INVALID_HID;

  if (ftype < 0 || H5Tget_class(ftype) != H5T_STRING)
    goto done;

  mtype = H5Tcopy(H5T_C_S1);
  if (mtype < 0)
    goto done;

  if (H5Tis_variable_str(ftype) > 0) {
    char* s = NULL;
    if (H5Tset_size(mtype, H5T_VARIABLE) < 0 ||
        H5Tset_cset(mtype, H5Tget_cset(ftype)) < 0 ||
        H5Aread(attr, mtype, &s) < 0 || !s)
      goto done;
    const size_t need = strlen(s);
    snprintf(buf, len, "%s", s);
    H5free_memory(s);
    if (need >= len) {
      status = SIF_ERR_RANGE;
      goto done;
    }
  } else {
    const size_t n = H5Tget_size(ftype);
    char* tmp = calloc(n + 1, 1);
    if (!tmp || H5Tset_size(mtype, n + 1) < 0 ||
        H5Tset_strpad(mtype, H5T_STR_NULLTERM) < 0 ||
        H5Aread(attr, mtype, tmp) < 0) {
      free(tmp);
      goto done;
    }
    const size_t need = strlen(tmp);
    snprintf(buf, len, "%s", tmp);
    free(tmp);
    if (need >= len) {
      status = SIF_ERR_RANGE;
      goto done;
    }
  }
  status = SIF_OK;

done:
  close_id(mtype);
  close_id(ftype);
  close_id(attr);
  return status;
}

/* The whole of a string attribute, to be freed; NULL if it does not read. */
static char* attr_dup_str(hid_t obj, const char* name) {
  for (size_t len = 4096;; len *= 4) {
    char* buf = malloc(len);
    const int status = buf ? attr_read_str(obj, name, buf, len) : SIF_ERR_ALLOC;
    if (status == SIF_OK)
      return buf;
    free(buf);
    if (status != SIF_ERR_RANGE)
      return NULL;
  }
}

/* --- datasets --- */

/* A whole array, written in one go. A dataset with a zero dimension is still
 * created -- an empty catalogue is a catalogue -- but nothing is written to
 * it. */
static int dataset_write(hid_t loc, const char* name, int rank,
  const hsize_t* dims, hid_t file_type, hid_t mem_type, const void* data) {

  hsize_t total = 1;
  for (int i = 0; i < rank; i++)
    total *= dims[i];

  hid_t space = H5Screate_simple(rank, dims, NULL);
  hid_t dset = space >= 0 ? H5Dcreate2(loc, name, file_type, space, H5P_DEFAULT,
                              H5P_DEFAULT, H5P_DEFAULT)
                          : H5I_INVALID_HID;

  int ok = dset >= 0;
  if (ok && total > 0)
    ok = H5Dwrite(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, data) >= 0;
  const int status = ok ? SIF_OK : sif__h5_keep();

  close_id(dset);
  close_id(space);
  return status;
}

/* "/group/name", or "/name" in the root, for messages. */
static const char* obj_path(const char* group, const char* name) {
  static SIF_THREAD_LOCAL char buf[256];
  snprintf(
    buf, sizeof(buf), "/%s%s%s", group ? group : "", group ? "/" : "", name);
  return buf;
}

/* A numeric attribute the file has to have, logged as "<path>: /group/name:
 * <reason>" if it is missing or cannot be read. */
static int attr_need(hid_t obj, const char* path, const char* group,
  const char* name, hid_t mem_type, void* out) {
  if (H5Aexists(obj, name) <= 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: missing", path, obj_path(group, name));
    return SIF_ERR_IO;
  }
  hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
  const int ok = attr >= 0 && H5Aread(attr, mem_type, out) >= 0;
  if (!ok)
    SIF_LOG_ERROR(
      TAG, "%s: %s: %s", path, obj_path(group, name), sif__h5_cause());
  close_id(attr);
  return ok ? SIF_OK : SIF_ERR_IO;
}

/* "(a)" or "(a, b)". */
static const char* shape_text(
  int rank, const hsize_t* dims, char* buf, size_t len) {
  if (rank == 1)
    snprintf(buf, len, "(%llu)", (unsigned long long)dims[0]);
  else
    snprintf(buf, len, "(%llu, %llu)", (unsigned long long)dims[0],
      (unsigned long long)dims[1]);
  return buf;
}

/*
 * A whole array, read into `out` -- but only if its shape is exactly the one
 * expected. The metadata that says how large to make `out` came from the
 * attributes, and a dataset that disagrees with them is a malformed file, not
 * something to read part of.
 */
static int dataset_read(hid_t loc, const char* path, const char* group,
  const char* name, int rank, const hsize_t* expect, hid_t mem_type,
  void* out) {

  const char* where = obj_path(group, name);
  if (!link_exists(loc, name)) {
    SIF_LOG_ERROR(TAG, "%s: %s: missing", path, where);
    return SIF_ERR_IO;
  }

  int status = SIF_ERR_IO;
  hid_t dset = H5Dopen2(loc, name, H5P_DEFAULT);
  hid_t space = dset >= 0 ? H5Dget_space(dset) : H5I_INVALID_HID;
  if (space < 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: %s", path, where, sif__h5_cause());
    goto done;
  }

  const int got_rank = H5Sget_simple_extent_ndims(space);
  if (got_rank != rank) {
    SIF_LOG_ERROR(
      TAG, "%s: %s: rank %d, expected %d", path, where, got_rank, rank);
    goto done;
  }

  hsize_t dims[2] = {0, 0};
  H5Sget_simple_extent_dims(space, dims, NULL);

  hsize_t total = 1;
  bool same = true;
  for (int i = 0; i < rank; i++) {
    same = same && dims[i] == expect[i];
    total *= dims[i];
  }
  if (!same) {
    char a[64], b[64];
    SIF_LOG_ERROR(TAG, "%s: %s: shape %s, expected %s", path, where,
      shape_text(rank, dims, a, sizeof a),
      shape_text(rank, expect, b, sizeof b));
    goto done;
  }

  if (total == 0 ||
      H5Dread(dset, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out) >= 0)
    status = SIF_OK;
  else
    SIF_LOG_ERROR(TAG, "%s: %s: %s", path, where, sif__h5_cause());

done:
  close_id(space);
  close_id(dset);
  return status;
}

/*
 * The (N, 3) centres, one column at a time from the catalogue's own x, y and
 * z arrays, so neither direction needs an interleaved copy of the catalogue.
 */
static int centres_io(
  hid_t dset, sif_real* const cols[3], uint64_t n, int writing) {

  if (n == 0)
    return SIF_OK;

  const hsize_t count[2] = {n, 1};
  const hsize_t mdim[1] = {n};
  int ok = 1;

  for (hsize_t k = 0; k < 3 && ok; k++) {
    const hsize_t start[2] = {0, k};
    hid_t fspace = H5Dget_space(dset);
    hid_t mspace = H5Screate_simple(1, mdim, NULL);

    ok = fspace >= 0 && mspace >= 0 &&
         H5Sselect_hyperslab(
           fspace, H5S_SELECT_SET, start, NULL, count, NULL) >= 0;
    if (ok) {
      ok = writing ? H5Dwrite(dset, real_mem_type(), mspace, fspace,
                       H5P_DEFAULT, cols[k]) >= 0
                   : H5Dread(dset, real_mem_type(), mspace, fspace, H5P_DEFAULT,
                       cols[k]) >= 0;
    }
    if (!ok)
      (void)sif__h5_keep();

    close_id(mspace);
    close_id(fspace);
  }

  return ok ? SIF_OK : SIF_ERR_IO;
}

/* --- files --- */

/*
 * sif's mark, "sif_format" and its version, is on the root of the files it
 * creates and on every group it writes. The one on the group is what tells
 * sif's /catalogue from somebody else's in a file sif did not create; in a
 * file it did, every group is taken as its own, marked or not -- files from
 * before the groups were marked have only the root's.
 */
static int is_marked(hid_t obj) { return H5Aexists(obj, "sif_format") > 0; }

/* Whether a marked object -- the root, for a NULL group -- is one this build
 * can read: a layout newer than it knows is refused, not guessed at. */
static int check_mark(hid_t obj, const char* path, const char* group) {
  char format[16] = {0};
  uint32_t version = 0;

  if (attr_read_str(obj, "sif_format", format, sizeof(format)) != SIF_OK ||
      strcmp(format, SIF_H5_FORMAT) != 0) {
    SIF_LOG_ERROR(TAG, "%s: %s is '%s', expected '%s'", path,
      obj_path(group, "sif_format"), format, SIF_H5_FORMAT);
    return SIF_ERR_IO;
  }

  if (attr_need(obj, path, group, "sif_format_version", H5T_NATIVE_UINT32,
        &version) != SIF_OK)
    return SIF_ERR_IO;
  if (version > SIF_H5_FORMAT_VERSION) {
    SIF_LOG_ERROR(TAG, "%s: sif format version %u, this build reads up to %u",
      path, version, SIF_H5_FORMAT_VERSION);
    return SIF_ERR_IO;
  }

  return SIF_OK;
}

/* For a product the file cannot take: see open_for_write(). */
static const sif__fallback_t FALLBACK = {TAG, "HDF5", NULL};

static int mark(hid_t obj) {
  if (attr_write_str(obj, "sif_format", SIF_H5_FORMAT) != SIF_OK ||
      attr_write_u32(obj, "sif_format_version", SIF_H5_FORMAT_VERSION) !=
        SIF_OK)
    return SIF_ERR_IO;
  return SIF_OK;
}

static int stamp_root(hid_t file) {
  if (mark(file) != SIF_OK ||
      attr_write_str(file, "sif_version", SIF_VERSION_STRING) != SIF_OK)
    return SIF_ERR_IO;
  return SIF_OK;
}

/* Whether sif wrote a group that exists, from its own mark or from that of the
 * product it is inside ("power_spectrum/parameters"). */
static int group_is_marked(hid_t file, const char* group) {
  char top[64];
  snprintf(top, sizeof top, "%.*s", (int)strcspn(group, "/"), group);
  if (!link_exists(file, top))
    return 0;
  hid_t g = H5Gopen2(file, top, H5P_DEFAULT);
  const int marked = g >= 0 && is_marked(g);
  close_id(g);
  return marked;
}

/* Refuses a group that exists and is not sif's, or is of a newer layout. */
static int check_group_owner(hid_t file, const char* path, const char* group) {
  if (is_marked(file))
    return SIF_OK; /* checked when it was opened */
  if (!group_is_marked(file, group)) {
    SIF_LOG_ERROR(TAG, "%s: /%s: not written by sif (no sif_format)", path,
      group);
    return SIF_ERR_IO;
  }
  char top[64];
  snprintf(top, sizeof top, "%.*s", (int)strcspn(group, "/"), group);
  hid_t g = H5Gopen2(file, top, H5P_DEFAULT);
  const int status = check_mark(g, path, top);
  close_id(g);
  return status;
}

/* The products a file sif did not create may hold. */
static const char* const PRODUCTS[] = {
  G_CATALOGUE, G_DENSITY, G_VELOCITY, G_VSF, G_VSF_SET, G_PK};

/*
 * The file a writer adds its groups to: created and marked if it does not
 * exist, opened otherwise, whoever wrote it. What is not HDF5 is refused, and
 * so is a file holding one of the groups (up to two, NULL for none) that sif
 * did not write: that is somebody's data. Both before anything is changed, and
 * both set *refused, for the writer to save its product as text instead; a path
 * that cannot be written at all does not.
 *
 * With @p out, what is opened is the file that will replace @p path, and it is
 * closed with finish_write(); without, @p path itself.
 */
static hid_t open_for_write(const char* path, const char* group_1,
  const char* group_2, bool* refused, sif__replace_t* out) {
  struct stat st;
  *refused = false;

  if (stat(path, &st) != 0) {
    if (errno != ENOENT) {
      (void)sif__io_os_error(TAG, path, NULL, errno);
      return H5I_INVALID_HID;
    }
    const char* target = out ? sif__replace_begin(out, path, true) : path;
    hid_t file = H5Fcreate(target,
      target == path ? H5F_ACC_EXCL : H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    if (file < 0)
      SIF_LOG_ERROR(TAG, "%s: create: %s", path, sif__h5_cause());
    else if (stamp_root(file) != SIF_OK)
      SIF_LOG_ERROR(TAG, "%s: root attributes: %s", path, sif__h5_kept());
    else
      return file;
    close_id(file);
    if (out)
      sif__replace_discard(out);
    return H5I_INVALID_HID;
  }

  if (S_ISDIR(st.st_mode)) {
    (void)sif__io_os_error(TAG, path, NULL, EISDIR);
    return H5I_INVALID_HID;
  }

  if (access(path, R_OK | W_OK) != 0) {
    (void)sif__io_os_error(TAG, path, NULL, errno);
    return H5I_INVALID_HID;
  }

  hid_t file = H5Fopen(path, H5F_ACC_RDWR, H5P_DEFAULT);
  if (file < 0) {
    *refused = true;
    SIF_LOG_ERROR(
      TAG, "%s: %s; existing file left untouched", path, sif__h5_cause());
    return H5I_INVALID_HID;
  }

  int status = is_marked(file) ? check_mark(file, path, NULL) : SIF_OK;
  const char* const groups[2] = {group_1, group_2};
  for (int i = 0; i < 2 && status == SIF_OK; i++)
    if (groups[i] && link_exists(file, groups[i]))
      status = check_group_owner(file, path, groups[i]);
  if (status != SIF_OK) {
    *refused = true;
    close_id(file);
    return H5I_INVALID_HID;
  }
  if (!out)
    return file;

  /* Closed before it is copied: what HDF5 would still have to write. */
  close_id(file);
  file =
    H5Fopen(sif__replace_begin(out, path, true), H5F_ACC_RDWR, H5P_DEFAULT);
  if (file < 0) {
    SIF_LOG_ERROR(TAG, "%s: %s", path, sif__h5_cause());
    sif__replace_discard(out);
  }
  return file;
}

/* Closes what open_for_write() opened for replacement, everything in it closed
 * already, and puts it in place if the write succeeded and all of it reached
 * the disk, which HDF5 may only find out here. */
static int finish_write(hid_t file, sif__replace_t* out, int status) {
  if (status == SIF_OK && H5Fflush(file, H5F_SCOPE_GLOBAL) < 0) {
    SIF_LOG_ERROR(TAG, "%s: write: %s", out->path, sif__h5_cause());
    status = SIF_ERR_IO;
  }
  if (H5Fclose(file) < 0 && status == SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: close: %s", out->path, sif__h5_cause());
    status = SIF_ERR_IO;
  }
  return sif__replace_end(out, TAG, status);
}

/* A file sif created, or one it added something to. */
static hid_t open_for_read(const char* path) {
  hid_t file = sif__h5_open_read(TAG, path);
  if (file < 0)
    return H5I_INVALID_HID;

  int status = SIF_OK;
  if (is_marked(file)) {
    status = check_mark(file, path, NULL);
  } else {
    int any = 0;
    for (size_t i = 0; i < sizeof(PRODUCTS) / sizeof(PRODUCTS[0]); i++)
      any |= group_is_marked(file, PRODUCTS[i]);
    if (!any) {
      SIF_LOG_ERROR(TAG, "%s: not a sif file (no /sif_format)%s", path,
        link_exists(file, "Header") ? "; a GADGET snapshot?" : "");
      status = SIF_ERR_IO;
    }
  }
  if (status != SIF_OK) {
    close_id(file);
    return H5I_INVALID_HID;
  }

  return file;
}

/* Whether the file holds the product, and it is sif's. */
static int has_product(hid_t file, const char* name) {
  return link_exists(file, name) &&
         (is_marked(file) || group_is_marked(file, name));
}

/* A fresh group, empty but for sif's mark, in place of whatever was there
 * under that name -- open_for_write() has checked it may go. */
static hid_t group_replace(hid_t file, const char* name) {
  if (link_exists(file, name) && H5Ldelete(file, name, H5P_DEFAULT) < 0) {
    (void)sif__h5_keep();
    return H5I_INVALID_HID;
  }
  const hid_t g = H5Gcreate2(file, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  if (g < 0) {
    (void)sif__h5_keep();
    return H5I_INVALID_HID;
  }
  if (mark(g) != SIF_OK) {
    close_id(g);
    return H5I_INVALID_HID;
  }
  return g;
}

static hid_t group_open(hid_t file, const char* name, const char* path) {
  if (!link_exists(file, name)) {
    SIF_LOG_ERROR(TAG, "%s: /%s: missing", path, name);
    return H5I_INVALID_HID;
  }
  if (check_group_owner(file, path, name) != SIF_OK)
    return H5I_INVALID_HID;
  const hid_t g = H5Gopen2(file, name, H5P_DEFAULT);
  if (g < 0)
    SIF_LOG_ERROR(TAG, "%s: /%s: %s", path, name, sif__h5_cause());
  return g;
}

/*
 * The void count a group in the file declares, or 0 if it has none. Only for
 * the row-count warnings: the products and the catalogue are the caller's to
 * keep in step, and a mismatch is worth a line in the log, not a refusal.
 */
static uint64_t group_n_voids(hid_t file, const char* name) {
  uint64_t n = 0;
  if (!has_product(file, name))
    return 0;

  hid_t g = H5Gopen2(file, name, H5P_DEFAULT);
  if (g >= 0 && attr_read(g, "n_voids", H5T_NATIVE_UINT64, &n) != SIF_OK)
    n = 0;
  close_id(g);
  return n;
}

static void warn_rows(hid_t file, const char* path, const char* group,
  uint64_t n_voids, const char* written) {

  const uint64_t other = group_n_voids(file, group);
  if (other != 0 && other != n_voids) {
    SIF_LOG_WARNING(TAG,
      "%s: /%s has %" PRIu64 " voids, /%s %" PRIu64 " (not the same voids)",
      path, written, n_voids, group, other);
  }
}

/* ------------------------------------------------------------------------ */
/* catalogue                                                                 */
/* ------------------------------------------------------------------------ */

static sif_hdf5_attr_kind_t attr_kind_of(hid_t attr);

/* Named values, as attributes of a group. */
static int meta_write(hid_t group, const sif_meta_t* meta) {
  for (uint32_t m = 0; m < sif__meta_count(meta); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(meta, m);
    int status = SIF_OK;
    switch (e->kind) {
    case SIF_META_INT:
      status = attr_write(group, e->key, H5T_STD_I64LE, H5T_NATIVE_INT64, &e->i);
      break;
    case SIF_META_REAL:
      status = attr_write_f64(group, e->key, e->d);
      break;
    case SIF_META_STRING:
      status = attr_write_str(group, e->key, e->text);
      break;
    case SIF_META_MISSING:
      break;
    }
    if (status != SIF_OK)
      return status;
  }
  return SIF_OK;
}

static herr_t count_attr(
  hid_t loc, const char* name, const H5A_info_t* info, void* data) {
  (void)loc;
  (void)name;
  (void)info;
  (*(uint32_t*)data)++;
  return 0;
}

/* Every attribute of the group its owner does not use itself, as named
 * values -- what sif wrote, and what anyone added with
 * sif_hdf5_set_attr_string() and its kin. One whose name is no key the owner
 * accepts, or whose value is not a scalar, is left in the file and not read. */
static int meta_read(
  hid_t group, sif_meta_t* meta, const sif__meta_owner_t* owner) {
  /* Counted by iterating, as in sif_hdf5_attr_count(): H5Oget_info3 and
   * H5O_info2_t only exist from HDF5 1.12. */
  /* In the order they were written where the group tracks it, by name
   * otherwise. */
  H5_index_t order = H5_INDEX_NAME;
  hid_t gcpl = H5Gget_create_plist(group);
  unsigned flags = 0;
  if (gcpl >= 0 && H5Pget_attr_creation_order(gcpl, &flags) >= 0 &&
      (flags & H5P_CRT_ORDER_INDEXED))
    order = H5_INDEX_CRT_ORDER;
  if (gcpl >= 0)
    H5Pclose(gcpl);

  uint32_t n_attrs = 0;
  hsize_t idx = 0;
  if (H5Aiterate2(group, order, H5_ITER_INC, &idx, count_attr, &n_attrs) < 0)
    return sif__h5_keep();

  for (hsize_t i = 0; i < n_attrs; i++) {
    hid_t attr = H5Aopen_by_idx(
      group, ".", order, H5_ITER_INC, i, H5P_DEFAULT, H5P_DEFAULT);
    if (attr < 0)
      return sif__h5_keep();
    char name[128];
    const ssize_t len = H5Aget_name(attr, sizeof name, name);
    char lower[128] = "";
    for (ssize_t c = 0; c <= len && c < (ssize_t)sizeof lower; c++)
      lower[c] = (char)tolower((unsigned char)name[c]);
    lower[sizeof lower - 1] = '\0';

    if (len > 0 && len < (ssize_t)sizeof name &&
        sif__meta_key_ok(owner, name)) {
      int64_t iv;
      double dv;
      char* text;
      switch (attr_kind_of(attr)) {
      case SIF_HDF5_ATTR_INT:
        if (H5Aread(attr, H5T_NATIVE_INT64, &iv) >= 0)
          (void)sif__meta_int_set(meta, owner, name, iv);
        break;
      case SIF_HDF5_ATTR_REAL:
        if (H5Aread(attr, H5T_NATIVE_DOUBLE, &dv) >= 0 && isfinite(dv))
          (void)sif__meta_real_set(meta, owner, name, dv);
        break;
      case SIF_HDF5_ATTR_STRING:
        text = attr_dup_str(group, name);
        if (text && !strpbrk(text, "\n\r\""))
          (void)sif__meta_string_set(meta, owner, name, text);
        free(text);
        break;
      default:
        break;
      }
    }
    close_id(attr);
  }
  return SIF_OK;
}

int sif_catalogue_write_hdf5(const char* filepath, const sif_catalogue_t* catalogue) {
  if (!filepath || !catalogue) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_write_hdf5: NULL argument");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  int status = SIF_ERR_IO;
  bool refused = false;
  sif__replace_t out;
  hid_t file = open_for_write(filepath, G_CATALOGUE, NULL, &refused, &out);
  hid_t group = H5I_INVALID_HID, dset = H5I_INVALID_HID,
        space = H5I_INVALID_HID;
  if (file < 0)
    goto done;

  group = group_replace(file, G_CATALOGUE);
  if (group < 0)
    goto fail;

  const uint64_t n = catalogue->n_voids;
  const hsize_t dims_c[2] = {n, 3};
  const hsize_t dims_1[1] = {n};

  space = H5Screate_simple(2, dims_c, NULL);
  dset = space >= 0 ? H5Dcreate2(group, "centres", real_file_type(), space,
                        H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
                    : H5I_INVALID_HID;
  if (dset < 0)
    (void)sif__h5_keep();
  sif_real* const cols[3] = {catalogue->cx, catalogue->cy, catalogue->cz};

  /* The three columns of centres are otherwise unnamed: say which is
   * which, as the other formats do in their headers. */
  if (dset < 0 || centres_io(dset, cols, n, 1) != SIF_OK ||
      attr_write_str(dset, "columns",
        catalogue->units == SIF_COORDINATES_SKY ? "ra dec z" : "cx cy cz") !=
        SIF_OK ||
      dataset_write(group, "radii", 1, dims_1, real_file_type(),
        real_mem_type(), catalogue->radii) != SIF_OK ||
      attr_write_u64(group, "n_voids", n) != SIF_OK ||
      attr_write_str(group, "coordinates",
        catalogue->units == SIF_COORDINATES_SKY ? "sky" : "cartesian") !=
        SIF_OK ||
      meta_write(group, &catalogue->_meta) != SIF_OK)
    goto fail;

  if (catalogue->footprint &&
      (dataset_write(group, "footprint", 1, dims_1, real_file_type(),
         real_mem_type(), catalogue->footprint) != SIF_OK ||
        dataset_write(group, "footprint_shell", 1, dims_1, real_file_type(),
          real_mem_type(), catalogue->footprint_shell) != SIF_OK))
    goto fail;
  if (catalogue->radii_errors &&
      dataset_write(group, "radii_errors", 1, dims_1, real_file_type(),
        real_mem_type(), catalogue->radii_errors) != SIF_OK)
    goto fail;

  warn_rows(file, filepath, G_DENSITY, n, G_CATALOGUE);
  warn_rows(file, filepath, G_VELOCITY, n, G_CATALOGUE);

  status = SIF_OK;
  goto done;

fail:
  SIF_LOG_ERROR(
    TAG, "%s: write /%s: %s", filepath, G_CATALOGUE, sif__h5_kept());

done:
  close_id(dset);
  close_id(space);
  close_id(group);
  if (file >= 0)
    status = finish_write(file, &out, status);
  sif__h5_quiet_end(&quiet);
  if (status == SIF_OK)
    SIF_LOG_INFO(
      TAG, "%s: %" PRIu64 " voids saved", filepath, catalogue->n_voids);
  if (refused)
    return sif__text_fallback_catalogue(&FALLBACK, filepath, catalogue);
  return status;
}

sif_catalogue_t* sif_catalogue_read_hdf5(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_read_hdf5: NULL path");
    return NULL;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  sif_catalogue_t* cat = NULL;
  hid_t file = open_for_read(filepath);
  hid_t group =
    file >= 0 ? group_open(file, G_CATALOGUE, filepath) : H5I_INVALID_HID;
  hid_t dset = H5I_INVALID_HID;
  uint64_t n = 0;

  if (group < 0 || attr_need(group, filepath, G_CATALOGUE, "n_voids",
                     H5T_NATIVE_UINT64, &n) != SIF_OK)
    goto fail;

  cat = sif_catalogue_alloc(n);
  if (!cat) {
    SIF_LOG_ERROR(TAG, "%s: %" PRIu64 " voids: out of memory", filepath, n);
    goto fail;
  }

  const hsize_t dims_c[2] = {n, 3};
  const hsize_t dims_1[1] = {n};
  sif_real* const cols[3] = {cat->cx, cat->cy, cat->cz};

  /* The centres are read by column, so their shape is checked here rather
   * than by dataset_read(). */
  const char* centres = obj_path(G_CATALOGUE, "centres");
  if (!link_exists(group, "centres")) {
    SIF_LOG_ERROR(TAG, "%s: %s: missing", filepath, centres);
    goto fail;
  }
  dset = H5Dopen2(group, "centres", H5P_DEFAULT);
  {
    hid_t space = dset >= 0 ? H5Dget_space(dset) : H5I_INVALID_HID;
    hsize_t dims[2] = {0, 0};
    const int rank = space >= 0 ? H5Sget_simple_extent_ndims(space) : -1;
    if (rank == 1 || rank == 2)
      H5Sget_simple_extent_dims(space, dims, NULL);
    close_id(space);
    if (rank != 2 || dims[0] != dims_c[0] || dims[1] != dims_c[1]) {
      char a[64], b[64];
      if (rank == 1 || rank == 2)
        SIF_LOG_ERROR(TAG, "%s: %s: shape %s, expected %s", filepath,
          obj_path(G_CATALOGUE, "centres"), shape_text(rank, dims, a, sizeof a),
          shape_text(2, dims_c, b, sizeof b));
      else
        SIF_LOG_ERROR(TAG, "%s: %s: rank %d, expected 2", filepath,
          obj_path(G_CATALOGUE, "centres"), rank);
      goto fail;
    }
  }

  if (centres_io(dset, cols, n, 0) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: %s: %s", filepath, obj_path(G_CATALOGUE, "centres"),
      sif__h5_kept());
    goto fail;
  }
  if (dataset_read(group, filepath, G_CATALOGUE, "radii", 1, dims_1,
        real_mem_type(), cat->radii) != SIF_OK)
    goto fail;

  /* Filled in directly rather than through sif_catalogue_append(). */
  cat->n_voids = n;

  /* A file written before the attribute existed holds Cartesian centres,
   * which is all a catalogue could then hold. */
  char coords[16];
  if (attr_read_str(group, "coordinates", coords, sizeof coords) == SIF_OK) {
    if (strcmp(coords, "sky") == 0) {
      cat->units = SIF_COORDINATES_SKY;
    } else if (strcmp(coords, "cartesian") != 0) {
      SIF_LOG_ERROR(TAG,
        "%s: /%s/coordinates is '%s', expected 'cartesian' or 'sky'", filepath,
        G_CATALOGUE, coords);
      goto fail;
    }
  }

  if (meta_read(group, &cat->_meta, sif__catalogue_meta_owner()) != SIF_OK) {
    SIF_LOG_ERROR(
      TAG, "%s: /%s attributes: %s", filepath, G_CATALOGUE, sif__h5_kept());
    goto fail;
  }

  if (link_exists(group, "footprint")) {
    if (sif_catalogue_reserve_footprint(cat) != SIF_OK) {
      SIF_LOG_ERROR(TAG, "%s: footprint: out of memory", filepath);
      goto fail;
    }
    if (dataset_read(group, filepath, G_CATALOGUE, "footprint", 1, dims_1,
          real_mem_type(), cat->footprint) != SIF_OK ||
        dataset_read(group, filepath, G_CATALOGUE, "footprint_shell", 1, dims_1,
          real_mem_type(), cat->footprint_shell) != SIF_OK)
      goto fail;
  }
  if (link_exists(group, "radii_errors")) {
    if (sif_catalogue_reserve_radii_errors(cat) != SIF_OK) {
      SIF_LOG_ERROR(TAG, "%s: radii_errors: out of memory", filepath);
      goto fail;
    }
    if (dataset_read(group, filepath, G_CATALOGUE, "radii_errors", 1, dims_1,
          real_mem_type(), cat->radii_errors) != SIF_OK)
      goto fail;
  }

  close_id(dset);
  close_id(group);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  SIF_LOG_INFO(TAG, "%s: %" PRIu64 " voids loaded", filepath, n);
  return cat;

fail:
  sif_catalogue_free(cat);
  close_id(dset);
  close_id(group);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return NULL;
}

/* ------------------------------------------------------------------------ */
/* profiles                                                                  */
/* ------------------------------------------------------------------------ */

/* One profile set's group: its shape as attributes, then the edges and the
 * (n_voids, n_bins) rows. */
static int profiles_group_write(hid_t file, const char* name, uint64_t n_voids,
  uint32_t n_bins, sif_real ext, const sif_real* r_edges, const char* rows_name,
  const sif_real* rows, int differential) {

  hid_t g = group_replace(file, name);
  if (g < 0)
    return SIF_ERR_IO;

  const hsize_t dims_e[1] = {(hsize_t)n_bins + 1};
  const hsize_t dims_r[2] = {n_voids, n_bins};

  int ok = attr_write_u64(g, "n_voids", n_voids) == SIF_OK &&
           attr_write_u32(g, "n_bins", n_bins) == SIF_OK &&
           attr_write_f64(g, "ext", (double)ext) == SIF_OK &&
           dataset_write(g, "r_edges", 1, dims_e, real_file_type(),
             real_mem_type(), r_edges) == SIF_OK &&
           dataset_write(g, rows_name, 2, dims_r, real_file_type(),
             real_mem_type(), rows) == SIF_OK;

  /* Stored as a small integer rather than an HDF5 enum: h5py reads it back
   * as a plain number, and 0 and 1 are all it needs to say. */
  if (ok && differential >= 0) {
    const uint8_t d = (uint8_t)differential;
    ok = attr_write(g, "differential", H5T_STD_U8LE, H5T_NATIVE_UINT8, &d) ==
         SIF_OK;
  }

  close_id(g);
  return ok ? SIF_OK : SIF_ERR_IO;
}

int sif_profiles_write_hdf5(const char* filepath,
  const sif_density_profiles_t* dens, const sif_velocity_profiles_t* vel) {

  if (!filepath || (!dens && !vel)) {
    SIF_LOG_ERROR(
      TAG, "sif_profiles_write_hdf5: needs a path and a profile set");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  int status = SIF_ERR_IO;
  bool refused = false;
  sif__replace_t out;
  hid_t file = open_for_write(
    filepath, dens ? G_DENSITY : NULL, vel ? G_VELOCITY : NULL, &refused, &out);
  if (file < 0)
    goto done;

  if (dens) {
    if (profiles_group_write(file, G_DENSITY, dens->n_voids, dens->n_bins,
          dens->ext, dens->r_edges, "profiles", dens->profiles,
          dens->differential ? 1 : 0) != SIF_OK) {
      SIF_LOG_ERROR(
        TAG, "%s: write /%s: %s", filepath, G_DENSITY, sif__h5_kept());
      goto done;
    }
    warn_rows(file, filepath, G_CATALOGUE, dens->n_voids, G_DENSITY);
  }

  if (vel) {
    if (profiles_group_write(file, G_VELOCITY, vel->n_voids, vel->n_bins,
          vel->ext, vel->r_edges, "v_rad", vel->v_rad, -1) != SIF_OK) {
      SIF_LOG_ERROR(
        TAG, "%s: write /%s: %s", filepath, G_VELOCITY, sif__h5_kept());
      goto done;
    }
    warn_rows(file, filepath, G_CATALOGUE, vel->n_voids, G_VELOCITY);
  }

  status = SIF_OK;

done:
  if (file >= 0)
    status = finish_write(file, &out, status);
  sif__h5_quiet_end(&quiet);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: profiles saved", filepath);
  if (refused)
    return sif__text_fallback_profiles(&FALLBACK, filepath, dens, vel);
  return status;
}

int sif_profiles_read_header_hdf5(
  const char* filepath, int* out_has_density, int* out_has_velocity) {

  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_profiles_read_header_hdf5: NULL path");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = open_for_read(filepath);
  if (file >= 0) {
    if (out_has_density)
      *out_has_density = has_product(file, G_DENSITY);
    if (out_has_velocity)
      *out_has_velocity = has_product(file, G_VELOCITY);
  }

  close_id(file);
  sif__h5_quiet_end(&quiet);
  return file >= 0 ? SIF_OK : SIF_ERR_IO;
}

/* One profile set's shape, from its group's attributes. */
static int profiles_shape(hid_t g, const char* path, const char* group,
  uint64_t* n_voids, uint32_t* n_bins, sif_real* ext, uint8_t* differential) {

  double e = 0.0;
  if (attr_need(g, path, group, "n_voids", H5T_NATIVE_UINT64, n_voids) !=
        SIF_OK ||
      attr_need(g, path, group, "n_bins", H5T_NATIVE_UINT32, n_bins) !=
        SIF_OK ||
      attr_need(g, path, group, "ext", H5T_NATIVE_DOUBLE, &e) != SIF_OK)
    return SIF_ERR_IO;
  *ext = (sif_real)e;

  if (differential && attr_need(g, path, group, "differential",
                        H5T_NATIVE_UINT8, differential) != SIF_OK)
    return SIF_ERR_IO;

  return SIF_OK;
}

int sif_profiles_read_hdf5(const char* filepath,
  sif_density_profiles_t** out_dens, sif_velocity_profiles_t** out_vel) {

  if (out_dens)
    *out_dens = NULL;
  if (out_vel)
    *out_vel = NULL;

  if (!filepath || (!out_dens && !out_vel)) {
    SIF_LOG_ERROR(TAG, "sif_profiles_read_hdf5: needs a path and an output");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  int status = SIF_ERR_IO;
  sif_density_profiles_t* dens = NULL;
  sif_velocity_profiles_t* vel = NULL;
  hid_t g = H5I_INVALID_HID;

  hid_t file = open_for_read(filepath);
  if (file < 0)
    goto done;

  /* A set the caller asked for and the file does not hold is a request that
   * cannot be met -- different from a file that is broken. */
  if ((out_dens && !link_exists(file, G_DENSITY)) ||
      (out_vel && !link_exists(file, G_VELOCITY))) {
    SIF_LOG_ERROR(TAG, "%s: /%s: missing", filepath,
      (out_dens && !link_exists(file, G_DENSITY)) ? G_DENSITY : G_VELOCITY);
    status = SIF_ERR_INVALID;
    goto done;
  }

  if (out_dens) {
    uint64_t n;
    uint32_t b;
    sif_real ext;
    uint8_t differential;

    g = group_open(file, G_DENSITY, filepath);
    if (g < 0 || profiles_shape(g, filepath, G_DENSITY, &n, &b, &ext,
                   &differential) != SIF_OK)
      goto done;

    dens = sif__density_profiles_alloc(n, b, ext, differential != 0);
    if (!dens) {
      SIF_LOG_ERROR(TAG, "%s: /%s: out of memory", filepath, G_DENSITY);
      status = SIF_ERR_ALLOC;
      goto done;
    }

    const hsize_t dims_e[1] = {(hsize_t)b + 1};
    const hsize_t dims_r[2] = {n, b};
    if (dataset_read(g, filepath, G_DENSITY, "r_edges", 1, dims_e,
          real_mem_type(), dens->r_edges) != SIF_OK ||
        dataset_read(g, filepath, G_DENSITY, "profiles", 2, dims_r,
          real_mem_type(), dens->profiles) != SIF_OK)
      goto done;

    close_id(g);
    g = H5I_INVALID_HID;
  }

  if (out_vel) {
    uint64_t n;
    uint32_t b;
    sif_real ext;

    g = group_open(file, G_VELOCITY, filepath);
    if (g < 0 ||
        profiles_shape(g, filepath, G_VELOCITY, &n, &b, &ext, NULL) != SIF_OK)
      goto done;

    vel = sif__velocity_profiles_alloc(n, b, ext);
    if (!vel) {
      SIF_LOG_ERROR(TAG, "%s: /%s: out of memory", filepath, G_VELOCITY);
      status = SIF_ERR_ALLOC;
      goto done;
    }

    const hsize_t dims_e[1] = {(hsize_t)b + 1};
    const hsize_t dims_r[2] = {n, b};
    if (dataset_read(g, filepath, G_VELOCITY, "r_edges", 1, dims_e,
          real_mem_type(), vel->r_edges) != SIF_OK ||
        dataset_read(g, filepath, G_VELOCITY, "v_rad", 2, dims_r,
          real_mem_type(), vel->v_rad) != SIF_OK)
      goto done;
  }

  status = SIF_OK;

done:
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);

  if (status != SIF_OK) {
    sif_density_profiles_free(dens);
    sif_velocity_profiles_free(vel);
    return status;
  }

  if (out_dens)
    *out_dens = dens;
  if (out_vel)
    *out_vel = vel;
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* size function                                                             */
/* ------------------------------------------------------------------------ */

/*
 * /size_function and /size_function_set have one layout. A set is its size
 * functions end to end -- n_vsfs and a dataset n_bins say where each one
 * starts -- with the covariance of all of them; r_edges has the edges of each
 * in turn, one more than its bins. What a size function does not have (counts
 * in a model, a covariance) is not in the file.
 */

/* A name, if there is one: the enums' "none" and "unknown" have none. */
static int attr_write_name(hid_t g, const char* name, const char* value) {
  return value ? attr_write_str(g, name, value) : SIF_OK;
}

static int vsf_group_write(hid_t g, const sif_size_function_t* vsf,
  const uint32_t* n_bins, uint32_t n_vsfs) {

  const hsize_t b = vsf->n_bins;
  const hsize_t dims_v[1] = {n_vsfs}, dims_e[1] = {b + n_vsfs};
  const hsize_t dims_b[1] = {b}, dims_c[2] = {b, b};
  const hsize_t dims_r[2] = {vsf->n_regions, b};
  const hid_t file_real = real_file_type(), mem_real = real_mem_type();

  bool ok = n_bins ? attr_write_u32(g, "n_vsfs", n_vsfs) == SIF_OK &&
                       dataset_write(g, "n_bins", 1, dims_v, H5T_STD_U32LE,
                         H5T_NATIVE_UINT32, n_bins) == SIF_OK
                   : attr_write_u32(g, "n_bins", vsf->n_bins) == SIF_OK;

  ok =
    ok &&
    attr_write_name(g, "units", sif__vsf_units_name(vsf->units)) == SIF_OK &&
    attr_write_name(g, "source", sif__vsf_source_name(vsf->source)) == SIF_OK &&
    attr_write_name(g, "join", sif__vsf_join_name(vsf->join)) == SIF_OK &&
    attr_write_u32(g, "n_boxes", vsf->n_boxes) == SIF_OK &&
    attr_write_f64(g, "volume", vsf->volume) == SIF_OK &&
    dataset_write(g, "r_edges", 1, dims_e, file_real, mem_real, vsf->r_edges) ==
      SIF_OK &&
    dataset_write(g, "r_centres", 1, dims_b, file_real, mem_real,
      vsf->r_centres) == SIF_OK &&
    dataset_write(g, "values", 1, dims_b, file_real, mem_real, vsf->values) ==
      SIF_OK;

  if (vsf->counts)
    ok = ok && dataset_write(g, "counts", 1, dims_b, H5T_STD_U64LE,
                 H5T_NATIVE_UINT64, vsf->counts) == SIF_OK;
  if (vsf->poisson_error)
    ok = ok && dataset_write(g, "poisson_error", 1, dims_b, file_real, mem_real,
                 vsf->poisson_error) == SIF_OK;
  if (vsf->effective_volume)
    ok = ok && dataset_write(g, "effective_volume", 1, dims_b, file_real,
                 mem_real, vsf->effective_volume) == SIF_OK;

  if (vsf->covariance)
    ok =
      ok &&
      attr_write_name(g, "method", sif__vsf_method_name(vsf->method)) ==
        SIF_OK &&
      attr_write_u32(g, "regions_per_side", vsf->regions_per_side) == SIF_OK &&
      attr_write_u32(g, "n_regions", vsf->n_regions) == SIF_OK &&
      dataset_write(g, "region_counts", 2, dims_r, H5T_STD_U64LE,
        H5T_NATIVE_UINT64, vsf->region_counts) == SIF_OK &&
      dataset_write(g, "covariance", 2, dims_c, H5T_IEEE_F64LE,
        H5T_NATIVE_DOUBLE, vsf->covariance) == SIF_OK;

  if (vsf->domain) {
    const sif_emu_domain_t* d = vsf->domain;
    ok =
      ok &&
      attr_write_u32(g, "emulator_in_domain", d->in_domain ? 1 : 0) == SIF_OK &&
      attr_write_u32(g, "emulator_n_bins_outside", d->n_bins_outside) ==
        SIF_OK &&
      attr_write_f64(g, "emulator_nu_origin", (double)d->nu_origin) == SIF_OK &&
      attr_write_f64(
        g, "emulator_first_step_mass", (double)d->first_step_mass) == SIF_OK &&
      attr_write_f64(g, "emulator_expected_error", (double)d->expected_error) ==
        SIF_OK &&
      (!d->emulator_version ||
        attr_write_u32(g, "emulator_version", d->emulator_version) == SIF_OK);
  }
  return ok ? meta_write(g, &vsf->_meta) : SIF_ERR_IO;
}

/* Writes @p vsf to the group; *refused as open_for_write() sets it. */
static int vsf_write(const char* filepath, const char* group,
  const sif_size_function_t* vsf, const uint32_t* n_bins, uint32_t n_vsfs,
  bool* refused) {

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  int status = SIF_ERR_IO;
  sif__replace_t out;
  hid_t file = open_for_write(filepath, group, NULL, refused, &out);
  hid_t g = file >= 0 ? group_replace(file, group) : H5I_INVALID_HID;
  if (g >= 0)
    status = vsf_group_write(g, vsf, n_bins, n_vsfs);

  if (status != SIF_OK && file >= 0)
    SIF_LOG_ERROR(TAG, "%s: write /%s: %s", filepath, group, sif__h5_kept());

  close_id(g);
  if (file >= 0)
    status = finish_write(file, &out, status);
  sif__h5_quiet_end(&quiet);
  return status;
}

/* An attribute naming one of an enum's values, @p absent if it is not there. */
static int attr_read_enum(hid_t g, const char* path, const char* group,
  const char* name, int (*parse)(const char*), int absent, int* out) {
  char text[32] = {0};
  *out = absent;
  if (H5Aexists(g, name) <= 0)
    return SIF_OK;
  if (attr_read_str(g, name, text, sizeof(text)) != SIF_OK ||
      (*out = parse(text)) < 0) {
    SIF_LOG_ERROR(
      TAG, "%s: %s: unknown value '%s'", path, obj_path(group, name), text);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* What v0.7 and earlier wrote: `vsf`, `err` and the options, with zeros for
 * what a model does not have. It does not say whether a measurement was made
 * in a box or a survey, nor its volume. */
static sif_size_function_t* vsf_group_read_v07(
  hid_t g, const char* path, const char* group) {

  uint32_t b = 0, options = 0;
  if (attr_need(g, path, group, "n_bins", H5T_NATIVE_UINT32, &b) != SIF_OK ||
      attr_need(g, path, group, "options", H5T_NATIVE_UINT32, &options) !=
        SIF_OK)
    return NULL;
  sif_size_function_t* vsf = sif__size_function_alloc(b, true);
  if (!vsf)
    return NULL;

  const hsize_t dims_e[1] = {(hsize_t)b + 1}, dims_b[1] = {b};
  const hid_t mem_real = real_mem_type();
  if (dataset_read(g, path, group, "r_edges", 1, dims_e, mem_real,
        vsf->r_edges) != SIF_OK ||
      dataset_read(g, path, group, "r_centres", 1, dims_b, mem_real,
        vsf->r_centres) != SIF_OK ||
      dataset_read(g, path, group, "counts", 1, dims_b, H5T_NATIVE_UINT64,
        vsf->counts) != SIF_OK ||
      dataset_read(g, path, group, "vsf", 1, dims_b, mem_real, vsf->values) !=
        SIF_OK ||
      dataset_read(g, path, group, "err", 1, dims_b, mem_real,
        vsf->poisson_error) != SIF_OK) {
    sif_size_function_free(vsf);
    return NULL;
  }
  sif__size_function_from_v07(vsf, options);
  return vsf;
}

/* The group's bins, end to end if it is a set. */
static sif_size_function_t* vsf_group_read(hid_t g, const char* path,
  const char* group, uint32_t n_total, uint32_t n_vsfs) {

  uint32_t n_regions = 0;
  const bool has_covariance = link_exists(g, "covariance");
  if (has_covariance) {
    if (attr_need(g, path, group, "n_regions", H5T_NATIVE_UINT32, &n_regions) !=
        SIF_OK)
      return NULL;
    if (n_regions == 0) {
      SIF_LOG_ERROR(TAG, "%s: %s: 0 (expected at least 1)", path,
        obj_path(group, "n_regions"));
      return NULL;
    }
  }

  const bool measured = link_exists(g, "counts");
  sif_size_function_t* vsf =
    has_covariance ? sif__size_function_joined_alloc(n_total, n_vsfs, n_regions)
                   : sif__size_function_alloc(n_total, measured);
  if (!vsf)
    return NULL;

  const hsize_t b = n_total;
  const hsize_t dims_e[1] = {b + n_vsfs}, dims_b[1] = {b}, dims_c[2] = {b, b};
  const hsize_t dims_r[2] = {n_regions, b};
  const hid_t mem_real = real_mem_type();
  int units = 0, source = 0, join = 0, method = 0;

  if (attr_read_enum(
        g, path, group, "units", sif__vsf_units_parse, 0, &units) != SIF_OK ||
      attr_read_enum(g, path, group, "source", sif__vsf_source_parse,
        SIF_VSF_SOURCE_UNKNOWN, &source) != SIF_OK ||
      attr_read_enum(g, path, group, "join", sif__vsf_join_parse,
        SIF_VSF_JOIN_NONE, &join) != SIF_OK ||
      attr_read_enum(g, path, group, "method", sif__vsf_method_parse,
        SIF_VSF_METHOD_NONE, &method) != SIF_OK ||
      attr_need(g, path, group, "n_boxes", H5T_NATIVE_UINT32, &vsf->n_boxes) !=
        SIF_OK ||
      attr_need(g, path, group, "volume", H5T_NATIVE_DOUBLE, &vsf->volume) !=
        SIF_OK ||
      dataset_read(g, path, group, "r_edges", 1, dims_e, mem_real,
        vsf->r_edges) != SIF_OK ||
      dataset_read(g, path, group, "r_centres", 1, dims_b, mem_real,
        vsf->r_centres) != SIF_OK ||
      dataset_read(
        g, path, group, "values", 1, dims_b, mem_real, vsf->values) != SIF_OK)
    goto fail;
  vsf->units = (sif_vsf_units_t)units;
  vsf->source = (sif_vsf_source_t)source;
  vsf->join = (sif_vsf_join_t)join;
  vsf->method = (sif_vsf_method_t)method;

  if (vsf->counts && (dataset_read(g, path, group, "counts", 1, dims_b,
                        H5T_NATIVE_UINT64, vsf->counts) != SIF_OK ||
                       dataset_read(g, path, group, "poisson_error", 1, dims_b,
                         mem_real, vsf->poisson_error) != SIF_OK))
    goto fail;

  if (link_exists(g, "effective_volume") &&
      (sif__size_function_reserve_effective_volume(vsf) != SIF_OK ||
        dataset_read(g, path, group, "effective_volume", 1, dims_b, mem_real,
          vsf->effective_volume) != SIF_OK))
    goto fail;

  if (has_covariance &&
      (attr_need(g, path, group, "regions_per_side", H5T_NATIVE_UINT32,
         &vsf->regions_per_side) != SIF_OK ||
        dataset_read(g, path, group, "region_counts", 2, dims_r,
          H5T_NATIVE_UINT64, vsf->region_counts) != SIF_OK ||
        dataset_read(g, path, group, "covariance", 2, dims_c, H5T_NATIVE_DOUBLE,
          vsf->covariance) != SIF_OK))
    goto fail;

  if (H5Aexists(g, "emulator_in_domain") > 0) {
    uint32_t in_domain = 0, n_outside = 0, version = 0;
    double nu = 0.0, mass = 0.0, error = 0.0;
    if (attr_need(g, path, group, "emulator_in_domain", H5T_NATIVE_UINT32,
          &in_domain) != SIF_OK ||
        attr_need(g, path, group, "emulator_n_bins_outside", H5T_NATIVE_UINT32,
          &n_outside) != SIF_OK ||
        attr_need(g, path, group, "emulator_nu_origin", H5T_NATIVE_DOUBLE,
          &nu) != SIF_OK ||
        attr_need(g, path, group, "emulator_first_step_mass", H5T_NATIVE_DOUBLE,
          &mass) != SIF_OK ||
        attr_need(g, path, group, "emulator_expected_error", H5T_NATIVE_DOUBLE,
          &error) != SIF_OK ||
        (H5Aexists(g, "emulator_version") > 0 &&
          attr_need(g, path, group, "emulator_version", H5T_NATIVE_UINT32,
            &version) != SIF_OK))
      goto fail;
    const sif_emu_domain_t domain = {
      (int)in_domain, n_outside, (sif_real)nu, (sif_real)mass, (sif_real)error,
      version};
    if (sif__size_function_domain_set(vsf, &domain) != SIF_OK)
      goto fail;
  }
  if (meta_read(g, &vsf->_meta, sif__size_function_meta_owner()) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: /%s: %s", path, group, sif__h5_kept());
    goto fail;
  }
  return vsf;

fail:
  sif_size_function_free(vsf);
  return NULL;
}

int sif_size_function_write_hdf5(
  const char* filepath, const sif_size_function_t* vsf) {

  if (!filepath || !vsf) {
    SIF_LOG_ERROR(TAG, "sif_size_function_write_hdf5: NULL argument");
    return SIF_ERR_INVALID;
  }

  bool refused = false;
  const int status = vsf_write(filepath, G_VSF, vsf, NULL, 1, &refused);
  if (refused)
    return sif__text_fallback_size_function(&FALLBACK, filepath, vsf);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: size function saved", filepath);
  return status;
}

sif_size_function_t* sif_size_function_read_hdf5(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_read_hdf5: NULL path");
    return NULL;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  sif_size_function_t* vsf = NULL;
  hid_t file = open_for_read(filepath);
  hid_t g = file >= 0 ? group_open(file, G_VSF, filepath) : H5I_INVALID_HID;
  uint32_t b = 0;

  if (g >= 0 && link_exists(g, "vsf"))
    vsf = vsf_group_read_v07(g, filepath, G_VSF);
  else if (g >= 0 && attr_need(g, filepath, G_VSF, "n_bins", H5T_NATIVE_UINT32,
                       &b) == SIF_OK)
    vsf = vsf_group_read(g, filepath, G_VSF, b, 1);

  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return vsf;
}

int sif_size_function_set_write_hdf5(
  const char* filepath, const sif_size_function_set_t* set) {

  if (!filepath || !set) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_write_hdf5: NULL argument");
    return SIF_ERR_INVALID;
  }
  uint32_t* n_bins = NULL;
  sif_size_function_t* joined =
    sif__size_function_set_joined(TAG, set, &n_bins);
  if (!joined)
    return SIF_ERR_INVALID;

  bool refused = false;
  int status =
    vsf_write(filepath, G_VSF_SET, joined, n_bins, set->n_vsfs, &refused);
  sif_size_function_free(joined);
  free(n_bins);
  if (refused)
    return sif__text_fallback_size_function_set(&FALLBACK, filepath, set);
  if (status == SIF_OK)
    SIF_LOG_INFO(
      TAG, "%s: set of %u size functions saved", filepath, set->n_vsfs);
  return status;
}

/* The bins of each size function of a set; NULL, logged. */
static uint32_t* vsf_set_bins_read(
  hid_t g, const char* path, uint32_t* n_vsfs, uint32_t* n_total) {

  if (attr_need(g, path, G_VSF_SET, "n_vsfs", H5T_NATIVE_UINT32, n_vsfs) !=
      SIF_OK)
    return NULL;
  if (*n_vsfs == 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: 0 (expected at least 1)", path,
      obj_path(G_VSF_SET, "n_vsfs"));
    return NULL;
  }
  uint32_t* n_bins = calloc(*n_vsfs, sizeof(uint32_t));
  if (!n_bins) {
    SIF_LOG_ERROR(TAG, "%s: /%s: out of memory", path, G_VSF_SET);
    return NULL;
  }
  const hsize_t dims[1] = {*n_vsfs};
  if (dataset_read(g, path, G_VSF_SET, "n_bins", 1, dims, H5T_NATIVE_UINT32,
        n_bins) != SIF_OK) {
    free(n_bins);
    return NULL;
  }
  uint64_t total = 0;
  for (uint32_t v = 0; v < *n_vsfs; v++)
    total += n_bins[v];
  if (total == 0 || total > UINT32_MAX) {
    SIF_LOG_ERROR(TAG, "%s: %s: %" PRIu64 " bins in all", path,
      obj_path(G_VSF_SET, "n_bins"), total);
    free(n_bins);
    return NULL;
  }
  *n_total = (uint32_t)total;
  return n_bins;
}

sif_size_function_set_t* sif_size_function_set_read_hdf5(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_read_hdf5: NULL path");
    return NULL;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  sif_size_function_set_t* set = NULL;
  sif_size_function_t* joined = NULL;
  hid_t file = open_for_read(filepath);
  hid_t g = file >= 0 ? group_open(file, G_VSF_SET, filepath) : H5I_INVALID_HID;
  uint32_t n_vsfs = 0, n_total = 0;
  uint32_t* n_bins =
    g >= 0 ? vsf_set_bins_read(g, filepath, &n_vsfs, &n_total) : NULL;

  if (n_bins && !link_exists(g, "covariance"))
    SIF_LOG_ERROR(
      TAG, "%s: %s: missing", filepath, obj_path(G_VSF_SET, "covariance"));
  else if (n_bins)
    joined = vsf_group_read(g, filepath, G_VSF_SET, n_total, n_vsfs);
  if (joined)
    set = sif__size_function_set_split(joined, n_bins, n_vsfs);

  sif_size_function_free(joined);
  free(n_bins);
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return set;
}

/* ------------------------------------------------------------------------ */
/* power spectrum                                                            */
/* ------------------------------------------------------------------------ */

#define G_PK_PARAMS "parameters"

int sif_power_spectrum_write_hdf5(
  const char* filepath, const sif_power_spectrum_t* ps) {

  if (!filepath || !ps) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_write_hdf5: NULL argument");
    return SIF_ERR_INVALID;
  }
  if (sif_power_spectrum_check(ps) != SIF_OK)
    return SIF_ERR_INVALID;

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  int status = SIF_ERR_IO;
  bool refused = false;
  sif__replace_t out;
  hid_t file = open_for_write(filepath, G_PK, NULL, &refused, &out);
  hid_t g = file >= 0 ? group_replace(file, G_PK) : H5I_INVALID_HID;
  /* The parameters keep the order they were set in: h before the densities
   * reads better than the alphabet. */
  hid_t gcpl = H5Pcreate(H5P_GROUP_CREATE);
  if (gcpl >= 0)
    (void)H5Pset_attr_creation_order(
      gcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
  hid_t gp = g >= 0 && gcpl >= 0
               ? H5Gcreate2(g, G_PK_PARAMS, H5P_DEFAULT, gcpl, H5P_DEFAULT)
               : H5I_INVALID_HID;
  if (gcpl >= 0)
    H5Pclose(gcpl);
  if (g >= 0 && gp < 0)
    (void)sif__h5_keep();

  if (gp >= 0) {
    const hsize_t dims_k[1] = {ps->n_k};
    const hsize_t dims_z[1] = {ps->n_z};
    const hsize_t dims_p[2] = {ps->n_z, ps->n_k};

    /* What is unknown is left out rather than written empty: a reader tells
     * "not known" from "known to be empty" by the attribute being there. */
    int ok = attr_write_u32(g, "n_k", ps->n_k) == SIF_OK &&
             attr_write_u32(g, "n_z", ps->n_z) == SIF_OK &&
             attr_write_str(g, "units", sif__pk_units_name(ps->units)) ==
               SIF_OK &&
             dataset_write(g, "k", 1, dims_k, real_file_type(),
               real_mem_type(), ps->k) == SIF_OK &&
             dataset_write(g, "z", 1, dims_z, real_file_type(),
               real_mem_type(), ps->z) == SIF_OK &&
             dataset_write(g, "pk", 2, dims_p, real_file_type(),
               real_mem_type(), ps->pk) == SIF_OK &&
             (!ps->n_modes ||
               dataset_write(g, "n_modes", 1, dims_k, H5T_STD_U64LE,
                 H5T_NATIVE_UINT64, ps->n_modes) == SIF_OK) &&
             (!ps->shot_noise ||
               dataset_write(g, "shot_noise", 1, dims_k, real_file_type(),
                 real_mem_type(), ps->shot_noise) == SIF_OK) &&
             meta_write(gp, &ps->_params) == SIF_OK;
    const char* const names[] = {"kind", "species", "backend",
      "backend_version"};
    const char* const values[] = {ps->kind, ps->species, ps->backend,
      ps->backend_version};
    for (int i = 0; ok && i < 4; i++)
      if (values[i])
        ok = attr_write_str(g, names[i], values[i]) == SIF_OK;

    if (ok)
      status = SIF_OK;
  }

  if (status != SIF_OK && file >= 0)
    SIF_LOG_ERROR(TAG, "%s: write /%s: %s", filepath, G_PK, sif__h5_kept());

  close_id(gp);
  close_id(g);
  if (file >= 0)
    status = finish_write(file, &out, status);
  sif__h5_quiet_end(&quiet);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: power spectrum saved", filepath);
  if (refused)
    return sif__text_fallback_power_spectrum(&FALLBACK, filepath, ps);
  return status;
}

/* An optional string attribute of the group, into *out; absent stays NULL. */
static int pk_origin_read(hid_t g, const char* path, const char* name,
  char** out) {
  if (H5Aexists(g, name) <= 0)
    return SIF_OK;
  char text[1024];
  if (attr_read_str(g, name, text, sizeof text) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: /%s/%s: not a string", path, G_PK, name);
    return SIF_ERR_IO;
  }
  *out = strdup(text);
  if (!*out) {
    SIF_LOG_ERROR(TAG, "%s: /%s/%s: out of memory", path, G_PK, name);
    return SIF_ERR_ALLOC;
  }
  return SIF_OK;
}

sif_power_spectrum_t* sif_power_spectrum_read_hdf5(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_read_hdf5: NULL path");
    return NULL;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  sif_power_spectrum_t* ps = NULL;
  hid_t gp = H5I_INVALID_HID;
  hid_t file = open_for_read(filepath);
  hid_t g = file >= 0 ? group_open(file, G_PK, filepath) : H5I_INVALID_HID;

  uint32_t n_k = 0, n_z = 0;
  char units_name[32] = "";
  if (g < 0 ||
      attr_need(g, filepath, G_PK, "n_k", H5T_NATIVE_UINT32, &n_k) != SIF_OK ||
      attr_need(g, filepath, G_PK, "n_z", H5T_NATIVE_UINT32, &n_z) != SIF_OK)
    goto fail;
  if (attr_read_str(g, "units", units_name, sizeof units_name) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: /%s/units: missing", filepath, G_PK);
    goto fail;
  }
  const sif_pk_units_t units = sif__pk_units_parse(units_name);
  if (units == SIF_PK_UNITS_UNKNOWN) {
    SIF_LOG_ERROR(TAG, "%s: /%s/units: \"%s\" (expected h or physical)",
      filepath, G_PK, units_name);
    goto fail;
  }

  ps = sif_power_spectrum_alloc(n_k, n_z, units);
  if (!ps)
    goto fail;

  const hsize_t dims_k[1] = {n_k};
  const hsize_t dims_z[1] = {n_z};
  const hsize_t dims_p[2] = {n_z, n_k};
  if (dataset_read(g, filepath, G_PK, "k", 1, dims_k, real_mem_type(),
        ps->k) != SIF_OK ||
      dataset_read(g, filepath, G_PK, "z", 1, dims_z, real_mem_type(),
        ps->z) != SIF_OK ||
      dataset_read(g, filepath, G_PK, "pk", 2, dims_p, real_mem_type(),
        ps->pk) != SIF_OK ||
      pk_origin_read(g, filepath, "kind", &ps->kind) != SIF_OK ||
      pk_origin_read(g, filepath, "species", &ps->species) != SIF_OK ||
      pk_origin_read(g, filepath, "backend", &ps->backend) != SIF_OK ||
      pk_origin_read(g, filepath, "backend_version", &ps->backend_version) !=
        SIF_OK)
    goto fail;

  /* A measurement's, absent from a computed spectrum. */
  if (link_exists(g, "n_modes") &&
      (sif__power_spectrum_reserve_n_modes(ps) != SIF_OK ||
        dataset_read(g, filepath, G_PK, "n_modes", 1, dims_k, H5T_NATIVE_UINT64,
          ps->n_modes) != SIF_OK))
    goto fail;
  if (link_exists(g, "shot_noise") &&
      (sif__power_spectrum_reserve_shot_noise(ps) != SIF_OK ||
        dataset_read(g, filepath, G_PK, "shot_noise", 1, dims_k,
          real_mem_type(), ps->shot_noise) != SIF_OK))
    goto fail;

  if (link_exists(g, G_PK_PARAMS)) {
    gp = H5Gopen2(g, G_PK_PARAMS, H5P_DEFAULT);
    if (gp < 0 ||
        meta_read(gp, &ps->_params, sif__power_spectrum_param_owner()) !=
          SIF_OK) {
      SIF_LOG_ERROR(TAG, "%s: /%s/%s: %s", filepath, G_PK, G_PK_PARAMS,
        sif__h5_kept());
      goto fail;
    }
  }

  if (sif_power_spectrum_check(ps) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: /%s: invalid values", filepath, G_PK);
    goto fail;
  }

  close_id(gp);
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  SIF_LOG_INFO(TAG, "%s: power spectrum loaded (%u k, %u z)", filepath, n_k,
    n_z);
  return ps;

fail:
  sif_power_spectrum_free(ps);
  close_id(gp);
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return NULL;
}

/* ------------------------------------------------------------------------ */
/* particles from any HDF5 file                                              */
/* ------------------------------------------------------------------------ */

/* Rows per read, as in the other streaming readers. */
#define ROWS_CHUNK ((hsize_t)1 << 18)

enum { P_X, P_Y, P_Z, P_VX, P_VY, P_VZ, P_W, P_N };

/* One part of the field: a dataset, and the column of it for a 2D one. */
typedef struct {
  const char* spec; /* as the caller wrote it, for messages */
  char path[512];
  int column; /* -1 for a 1D dataset */
  hid_t dset;
  double* buf;
} h5_source_t;

/* "Group/Dataset" or "Group/Dataset[k]": the path, and the column. */
static int source_parse(const char* spec, h5_source_t* s) {
  s->spec = spec;
  s->column = -1;
  const char* open = strrchr(spec, '[');
  size_t len = strlen(spec);
  if (open && spec[len - 1] == ']') {
    char* end;
    const long k = strtol(open + 1, &end, 10);
    if (end == open + 1 || *end != ']' || k < 0) {
      SIF_LOG_ERROR(
        TAG, "column spec '%s': [] must hold a column number", spec);
      return SIF_ERR_INVALID;
    }
    s->column = (int)k;
    len = (size_t)(open - spec);
  }
  if (len == 0 || len >= sizeof s->path) {
    SIF_LOG_ERROR(TAG, "column spec '%s': no dataset path", spec);
    return SIF_ERR_INVALID;
  }
  memcpy(s->path, spec, len);
  s->path[len] = '\0';
  return SIF_OK;
}

/* Opens a source's dataset in one file and says how many rows it has. */
static int source_open(hid_t file, const char* filepath, const char* what,
  h5_source_t* s, hsize_t* rows) {
  s->dset = H5I_INVALID_HID;
  if (H5Lexists(file, s->path, H5P_DEFAULT) <= 0) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): missing", filepath, s->path, what);
    return SIF_ERR_INVALID;
  }
  s->dset = H5Dopen2(file, s->path, H5P_DEFAULT);
  if (s->dset < 0) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): not a dataset", filepath, s->path, what);
    return SIF_ERR_INVALID;
  }

  hid_t type = H5Dget_type(s->dset);
  const H5T_class_t cls = type >= 0 ? H5Tget_class(type) : H5T_NO_CLASS;
  close_id(type);
  hid_t space = H5Dget_space(s->dset);
  const int rank = space >= 0 ? H5Sget_simple_extent_ndims(space) : -1;
  hsize_t dims[2] = {0, 0};
  if (rank == 1 || rank == 2)
    H5Sget_simple_extent_dims(space, dims, NULL);
  close_id(space);

  if (cls != H5T_INTEGER && cls != H5T_FLOAT) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): not numeric", filepath, s->path, what);
    return SIF_ERR_INVALID;
  }
  if (rank == 1 && s->column >= 0) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): 1-D, but '%s' names a column", filepath,
      s->path, what, s->spec);
    return SIF_ERR_INVALID;
  }
  if (rank == 2 && s->column < 0) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): %llu columns; name one, as %s[0]",
      filepath, s->path, what, (unsigned long long)dims[1], s->path);
    return SIF_ERR_INVALID;
  }
  if (rank == 2 && (hsize_t)s->column >= dims[1]) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): column %d, dataset has %llu", filepath,
      s->path, what, s->column, (unsigned long long)dims[1]);
    return SIF_ERR_INVALID;
  }
  if (rank != 1 && rank != 2) {
    SIF_LOG_ERROR(TAG, "%s: %s (%s): rank %d, expected 1 or 2", filepath,
      s->path, what, rank);
    return SIF_ERR_INVALID;
  }
  *rows = dims[0];
  return SIF_OK;
}

/* Rows [first, first + n) of a source, as doubles, converted by HDF5. */
static int source_read(h5_source_t* s, hsize_t first, hsize_t n) {
  hid_t fspace = H5Dget_space(s->dset);
  hsize_t start[2] = {first, s->column < 0 ? 0 : (hsize_t)s->column};
  hsize_t count[2] = {n, 1};
  hid_t mspace = H5Screate_simple(1, &n, NULL);
  const int ok = fspace >= 0 && mspace >= 0 &&
                 H5Sselect_hyperslab(
                   fspace, H5S_SELECT_SET, start, NULL, count, NULL) >= 0 &&
                 H5Dread(s->dset, H5T_NATIVE_DOUBLE, mspace, fspace,
                   H5P_DEFAULT, s->buf) >= 0;
  const int status = ok ? SIF_OK : sif__h5_keep();
  close_id(mspace);
  close_id(fspace);
  return status;
}

static void sources_close(h5_source_t* src) {
  for (int r = 0; r < P_N; r++) {
    if (src[r].spec)
      close_id(src[r].dset);
    src[r].dset = H5I_INVALID_HID;
  }
}

/* Opens one file and every source in it; the rows they share. */
static int file_open(const char* path, h5_source_t* src,
  const char* const* names, hid_t* out_file, hsize_t* out_rows) {
  *out_file = sif__h5_open_read(TAG, path);
  if (*out_file < 0)
    return SIF_ERR_IO;
  hsize_t rows = 0;
  bool first = true;
  for (int r = 0; r < P_N; r++) {
    if (!src[r].spec)
      continue;
    hsize_t n = 0;
    const int status = source_open(*out_file, path, names[r], &src[r], &n);
    if (status != SIF_OK) {
      sources_close(src);
      close_id(*out_file);
      return status;
    }
    if (!first && n != rows) {
      SIF_LOG_ERROR(TAG, "%s: %s (%s): %llu rows, preceding columns %llu", path,
        src[r].path, names[r], (unsigned long long)n, (unsigned long long)rows);
      sources_close(src);
      close_id(*out_file);
      return SIF_ERR_INVALID;
    }
    rows = n;
    first = false;
  }
  *out_rows = rows;
  return SIF_OK;
}

sif_field_t* sif_field_read_hdf5(const char* const* paths, uint32_t n_paths,
  const sif_field_columns_t* columns, double length_scale, double fraction,
  uint64_t seed) {

  if (!paths || n_paths == 0 || !columns) {
    SIF_LOG_ERROR(TAG, "sif_field_read_hdf5: needs a path and the columns");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  for (uint32_t i = 0; i < n_paths; i++) {
    if (!paths[i] || !*paths[i]) {
      SIF_LOG_ERROR(TAG, "path %u of %u: empty", i + 1, n_paths);
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
  }
  const bool xy = columns->x || columns->y;
  const bool sky = columns->ra || columns->dec;
  if (xy && sky) {
    SIF_LOG_ERROR(TAG, "columns: both x y and ra dec given");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (sky ? !(columns->ra && columns->dec && columns->z)
          : !(columns->x && columns->y && columns->z)) {
    SIF_LOG_ERROR(TAG, "columns: %s required", sky ? "ra, dec, z" : "x, y, z");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  const int n_vel = !!columns->vx + !!columns->vy + !!columns->vz;
  if (n_vel != 0 && n_vel != 3) {
    SIF_LOG_ERROR(TAG, "columns: vx, vy, vz go together (%d given)", n_vel);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(fraction > 0 && fraction <= 1)) {
    SIF_LOG_ERROR(TAG, "fraction: %g, expected (0, 1]", fraction);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(length_scale > 0) || !isfinite(length_scale) ||
      (sky && length_scale != 1.0)) {
    SIF_LOG_ERROR(TAG, "length_scale: %g, expected > 0 (1 for sky coordinates)",
      length_scale);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  static const char* const NAMES[P_N] = {"x", "y", "z", "vx", "vy", "vz", "w"};
  static const char* const NAMES_SKY[P_N] = {
    "ra", "dec", "z", "vx", "vy", "vz", "w"};
  const char* const* names = sky ? NAMES_SKY : NAMES;
  const char* specs[P_N] = {sky ? columns->ra : columns->x,
    sky ? columns->dec : columns->y, columns->z, columns->vx, columns->vy,
    columns->vz, columns->w};

  h5_source_t src[P_N];
  memset(src, 0, sizeof src);
  for (int r = 0; r < P_N; r++) {
    src[r].dset = H5I_INVALID_HID;
    if (specs[r] && source_parse(specs[r], &src[r]) != SIF_OK) {
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
    src[r].spec = specs[r];
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  sif_field_t* field = NULL;
  hsize_t* rows_of = calloc(n_paths, sizeof(hsize_t));
  int status = rows_of ? SIF_OK : SIF_ERR_ALLOC;
  if (!rows_of)
    SIF_LOG_ERROR(TAG, "out of memory");
  hid_t file = H5I_INVALID_HID;

  /* --- pass 0: every file, checked before anything is read --- */

  uint64_t n_rows = 0;
  for (uint32_t i = 0; status == SIF_OK && i < n_paths; i++) {
    status = file_open(paths[i], src, names, &file, &rows_of[i]);
    if (status == SIF_OK) {
      n_rows += rows_of[i];
      sources_close(src);
      close_id(file);
    }
  }
  if (status == SIF_OK && n_rows == 0) {
    SIF_LOG_ERROR(TAG, "%s%s: no rows", paths[0],
      n_paths > 1 ? " (and the other files)" : "");
    status = SIF_ERR_INVALID;
  }

  const uint64_t n_keep = status != SIF_OK ? 0
                          : fraction < 1
                            ? (uint64_t)llround(fraction * (double)n_rows)
                            : n_rows;
  if (status == SIF_OK && n_keep == 0) {
    SIF_LOG_ERROR(
      TAG, "fraction %g keeps none of %" PRIu64 " rows", fraction, n_rows);
    status = SIF_ERR_INVALID;
  }

  if (status == SIF_OK) {
    field = sif_field_alloc(n_keep);
    status = field ? sif_field_reserve_positions(field) : SIF_ERR_ALLOC;
    if (status == SIF_OK && specs[P_VX])
      status = sif_field_reserve_velocities(field);
    if (status == SIF_OK && specs[P_W])
      status = sif_field_reserve_weights(field);
  }
  for (int r = 0; status == SIF_OK && r < P_N; r++)
    if (specs[r] && !(src[r].buf = malloc(ROWS_CHUNK * sizeof(double))))
      status = SIF_ERR_ALLOC;
  if (status == SIF_ERR_ALLOC && rows_of)
    SIF_LOG_ERROR(TAG, "%s: %" PRIu64 " rows: out of memory", paths[0], n_keep);

  /* --- pass 1: the rows, subsampled over every file together --- */

  sif_prng_state_t prng;
  sif_prng_init(&prng, seed);
  const bool subsample = n_keep < n_rows;
  uint64_t seen = 0, kept = 0, n_bad = 0;
  const char* bad_path = NULL;
  hsize_t bad_row = 0;
  int bad_role = 0;

  for (uint32_t i = 0; status == SIF_OK && i < n_paths; i++) {
    hsize_t rows;
    status = file_open(paths[i], src, names, &file, &rows);
    for (hsize_t first = 0; status == SIF_OK && first < rows;
      first += ROWS_CHUNK) {
      const hsize_t n = rows - first < ROWS_CHUNK ? rows - first : ROWS_CHUNK;
      for (int r = 0; status == SIF_OK && r < P_N; r++)
        if (specs[r] && source_read(&src[r], first, n) != SIF_OK) {
          SIF_LOG_ERROR(TAG, "%s: %s (%s): rows %llu-%llu: %s", paths[i],
            src[r].path, names[r], (unsigned long long)first,
            (unsigned long long)(first + n - 1), sif__h5_kept());
          status = SIF_ERR_IO;
        }
      for (hsize_t j = 0; status == SIF_OK && j < n; j++) {
        /* Checked on every row, before the subsample draws, so whether a
         * file reads does not depend on the seed. */
        bool row_ok = true;
        for (int r = 0; r < P_N; r++) {
          if (specs[r] && !isfinite(src[r].buf[j])) {
            if (n_bad == 0) {
              bad_path = paths[i];
              bad_row = first + j;
              bad_role = r;
            }
            row_ok = false;
          }
        }
        if (!row_ok) {
          n_bad++;
          continue;
        }
        if (n_bad)
          continue;
        if (subsample) {
          const double u = sif_prng_next_double(&prng);
          const bool keep =
            (double)(n_rows - seen) * u < (double)(n_keep - kept);
          seen++;
          if (!keep)
            continue;
        }
        const uint64_t k = kept++;
        const double pos_scale = sky ? 1.0 : length_scale;
        field->x[k] = (sif_real)(src[P_X].buf[j] * pos_scale);
        field->y[k] = (sif_real)(src[P_Y].buf[j] * pos_scale);
        field->z[k] = (sif_real)(src[P_Z].buf[j] * pos_scale);
        if (specs[P_VX]) {
          field->vx[k] = (sif_real)src[P_VX].buf[j];
          field->vy[k] = (sif_real)src[P_VY].buf[j];
          field->vz[k] = (sif_real)src[P_VZ].buf[j];
        }
        if (specs[P_W])
          field->weights[k] = (sif_real)src[P_W].buf[j];
      }
    }
    if (file >= 0) {
      sources_close(src);
      close_id(file);
      file = H5I_INVALID_HID;
    }
  }

  if (status == SIF_OK && n_bad) {
    SIF_LOG_ERROR(TAG,
      "%s: %s (%s): row %llu: not finite (%" PRIu64 " such rows in all)",
      bad_path, specs[bad_role], names[bad_role], (unsigned long long)bad_row,
      n_bad);
    status = SIF_ERR_INVALID;
  }
  if (status == SIF_OK && kept != n_keep) {
    SIF_LOG_ERROR(TAG, "%s: read %" PRIu64 " rows, expected %" PRIu64, paths[0],
      kept, n_keep);
    status = SIF_ERR_IO;
  }

  for (int r = 0; r < P_N; r++)
    free(src[r].buf);
  free(rows_of);
  sif__h5_quiet_end(&quiet);

  if (status != SIF_OK) {
    sif__error_status_set(status);
    sif_field_free(field);
    return NULL;
  }
  if (sky)
    field->units = SIF_COORDINATES_SKY;
  SIF_LOG_INFO(TAG, "%s%s: %" PRIu64 " of %" PRIu64 " rows loaded", paths[0],
    n_paths > 1 ? " and the rest" : "", n_keep, n_rows);
  return field;
}

#undef ROWS_CHUNK

/* ------------------------------------------------------------------------ */
/* free-form metadata                                                        */
/* ------------------------------------------------------------------------ */

/*
 * The object a metadata call acts on -- the file itself for the root, a
 * product's group otherwise -- and the file it lives in. For writing, the
 * root of a missing file is created, as the product writers would; a product
 * group has to be there already, since there is nothing yet to describe.
 */
static int attr_target_open(const char* path, const char* group, int writing,
  hid_t* file_out, hid_t* obj_out) {

  *file_out = *obj_out = H5I_INVALID_HID;

  struct stat st;
  if (writing && group && stat(path, &st) != 0) {
    SIF_LOG_ERROR(
      TAG, "%s: does not exist (write /%s before its attributes)", path, group);
    return SIF_ERR_INVALID;
  }

  bool refused;
  hid_t file = writing ? open_for_write(path, NULL, NULL, &refused, NULL)
                       : open_for_read(path);
  if (file < 0)
    return SIF_ERR_IO;

  if (!group) {
    /* The root of a file sif did not create is its owner's. */
    if (writing && !is_marked(file)) {
      SIF_LOG_ERROR(TAG, "%s: not a sif file (no /sif_format)", path);
      close_id(file);
      return SIF_ERR_IO;
    }
    *file_out = *obj_out = file;
    return SIF_OK;
  }

  if (!link_exists(file, group)) {
    SIF_LOG_ERROR(TAG, "%s: /%s: missing", path, group);
    close_id(file);
    return SIF_ERR_INVALID;
  }

  if (check_group_owner(file, path, group) != SIF_OK) {
    close_id(file);
    return SIF_ERR_IO;
  }

  hid_t obj = H5Gopen2(file, group, H5P_DEFAULT);
  if (obj < 0) {
    SIF_LOG_ERROR(TAG, "%s: /%s: not a group", path, group);
    close_id(file);
    return SIF_ERR_INVALID;
  }

  *file_out = file;
  *obj_out = obj;
  return SIF_OK;
}

static void attr_target_close(hid_t file, hid_t obj) {
  if (obj != file)
    close_id(obj);
  close_id(file);
}

/* The one kind of value these setters write. */
typedef enum { META_INT, META_REAL, META_STRING } meta_kind_t;

static int meta_set(const char* path, const char* group, const char* key,
  meta_kind_t kind, int64_t i, double d, const char* str) {

  if (!path || !key || !*key || (kind == META_STRING && !str)) {
    SIF_LOG_ERROR(TAG, "metadata: NULL path or key");
    return SIF_ERR_INVALID;
  }

  const char* g = sif__hdf5_group(group);
  if (sif__hdf5_key_reserved(g, key)) {
    SIF_LOG_ERROR(TAG, "%s: %s: reserved by sif", path, obj_path(g, key));
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  int status = attr_target_open(path, g, 1, &file, &obj);
  if (status == SIF_OK) {
    switch (kind) {
    case META_INT:
      status = attr_write(obj, key, H5T_STD_I64LE, H5T_NATIVE_INT64, &i);
      break;
    case META_REAL:
      status = attr_write_f64(obj, key, d);
      break;
    case META_STRING:
      status = attr_write_str(obj, key, str);
      break;
    }
    if (status != SIF_OK)
      SIF_LOG_ERROR(TAG, "%s: %s: %s", path, obj_path(g, key), sif__h5_kept());
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_set_attr_int(
  const char* filepath, const char* group, const char* key, int64_t value) {
  return meta_set(filepath, group, key, META_INT, value, 0.0, NULL);
}

int sif_hdf5_set_attr_real(
  const char* filepath, const char* group, const char* key, double value) {
  return meta_set(filepath, group, key, META_REAL, 0, value, NULL);
}

int sif_hdf5_set_attr_string(
  const char* filepath, const char* group, const char* key, const char* value) {
  return meta_set(filepath, group, key, META_STRING, 0, 0.0, value);
}

/* The kind of an open attribute. One value only: a scalar, or an array of
 * one, which is what numpy hands h5py for a single number; and one the getters
 * can return. */
static sif_hdf5_attr_kind_t attr_kind_of(hid_t attr) {
  hid_t type = H5Aget_type(attr);
  hid_t space = H5Aget_space(attr);
  sif_hdf5_attr_kind_t kind = SIF_HDF5_ATTR_OTHER;

  if (type >= 0 && space >= 0 && H5Sget_simple_extent_npoints(space) == 1) {
    switch (H5Tget_class(type)) {
    case H5T_INTEGER: {
      /* HDF5 would clamp what an int64_t does not hold. */
      uint64_t u = 0;
      const bool wide =
        H5Tget_sign(type) == H5T_SGN_NONE && H5Tget_size(type) >= sizeof u &&
        (H5Aread(attr, H5T_NATIVE_UINT64, &u) < 0 || u > (uint64_t)INT64_MAX);
      kind = wide ? SIF_HDF5_ATTR_OTHER : SIF_HDF5_ATTR_INT;
      break;
    }
    case H5T_FLOAT:
      kind = SIF_HDF5_ATTR_REAL;
      break;
    case H5T_STRING:
      kind = SIF_HDF5_ATTR_STRING;
      break;
    default:
      break;
    }
  }

  close_id(space);
  close_id(type);
  return kind;
}

/*
 * Opens a metadata entry for reading and says what kind it is. Every getter
 * goes through here, so a missing entry and a missing group are reported the
 * same way whichever is asked for.
 */
static int meta_open(const char* path, const char* group, const char* key,
  hid_t* file, hid_t* obj, sif_hdf5_attr_kind_t* kind) {

  *file = *obj = H5I_INVALID_HID;
  if (!path || !key) {
    SIF_LOG_ERROR(TAG, "metadata: NULL path or key");
    return SIF_ERR_INVALID;
  }

  const char* g = sif__hdf5_group(group);
  int status = attr_target_open(path, g, 0, file, obj);
  if (status != SIF_OK)
    return status;

  if (H5Aexists(*obj, key) <= 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: missing", path, obj_path(g, key));
    return SIF_ERR_INVALID;
  }

  hid_t attr = H5Aopen(*obj, key, H5P_DEFAULT);
  if (attr < 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: %s", path, obj_path(g, key), sif__h5_cause());
    return SIF_ERR_IO;
  }
  *kind = attr_kind_of(attr);
  close_id(attr);
  return SIF_OK;
}

static int null_output(void) {
  SIF_LOG_ERROR(TAG, "metadata: NULL output");
  return SIF_ERR_INVALID;
}

static int kind_mismatch(const char* path, const char* group, const char* key,
  sif_hdf5_attr_kind_t kind, const char* want) {
  static const char* const KIND[] = {"an integer", "a number", "a string"};
  const char* got = (kind == SIF_HDF5_ATTR_INT)      ? KIND[0]
                    : (kind == SIF_HDF5_ATTR_REAL)   ? KIND[1]
                    : (kind == SIF_HDF5_ATTR_STRING) ? KIND[2]
                                                     : "not a scalar, or "
                                                       "too large an integer";
  SIF_LOG_ERROR(TAG, "%s: %s: %s, expected %s", path,
    obj_path(sif__hdf5_group(group), key), got, want);
  return SIF_ERR_INVALID;
}

/* A getter's read, once the kind is known to fit. */
static int meta_read_value(hid_t obj, const char* path, const char* group,
  const char* key, hid_t mem_type, void* out) {
  const int status = attr_read(obj, key, mem_type, out);
  if (status != SIF_OK)
    SIF_LOG_ERROR(TAG, "%s: %s: %s", path,
      obj_path(sif__hdf5_group(group), key), sif__h5_cause());
  return status;
}

int sif_hdf5_get_attr_int(
  const char* filepath, const char* group, const char* key, int64_t* out) {

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  sif_hdf5_attr_kind_t kind;
  int status =
    out ? meta_open(filepath, group, key, &file, &obj, &kind) : null_output();
  if (status == SIF_OK) {
    status =
      kind == SIF_HDF5_ATTR_INT
        ? meta_read_value(obj, filepath, group, key, H5T_NATIVE_INT64, out)
        : kind_mismatch(filepath, group, key, kind, "an integer");
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_get_attr_real(
  const char* filepath, const char* group, const char* key, double* out) {

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  sif_hdf5_attr_kind_t kind;
  int status =
    out ? meta_open(filepath, group, key, &file, &obj, &kind) : null_output();
  if (status == SIF_OK) {
    /* An integer is a number too; HDF5 converts it on the way in. */
    status =
      (kind == SIF_HDF5_ATTR_REAL || kind == SIF_HDF5_ATTR_INT)
        ? meta_read_value(obj, filepath, group, key, H5T_NATIVE_DOUBLE, out)
        : kind_mismatch(filepath, group, key, kind, "a number");
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_get_attr_string(const char* filepath, const char* group,
  const char* key, char* buf, size_t len) {

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  sif_hdf5_attr_kind_t kind;
  int status = (buf && len)
                 ? meta_open(filepath, group, key, &file, &obj, &kind)
                 : null_output();
  if (status == SIF_OK) {
    if (kind != SIF_HDF5_ATTR_STRING) {
      status = kind_mismatch(filepath, group, key, kind, "a string");
    } else {
      status = attr_read_str(obj, key, buf, len);
      if (status == SIF_ERR_IO)
        SIF_LOG_ERROR(TAG, "%s: %s: unreadable string", filepath,
          obj_path(sif__hdf5_group(group), key));
    }
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_attr_kind(const char* filepath, const char* group, const char* key,
  sif_hdf5_attr_kind_t* out) {

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  sif_hdf5_attr_kind_t kind = SIF_HDF5_ATTR_OTHER;
  const int status =
    out ? meta_open(filepath, group, key, &file, &obj, &kind) : null_output();
  if (status == SIF_OK)
    *out = kind;

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_attr_count(
  const char* filepath, const char* group, uint32_t* out) {

  if (!filepath || !out) {
    SIF_LOG_ERROR(TAG, "sif_hdf5_attr_count: NULL argument");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  int status =
    attr_target_open(filepath, sif__hdf5_group(group), 0, &file, &obj);
  if (status == SIF_OK) {
    /* Counted by iterating rather than asked of H5Oget_info, whose signature
     * has changed twice across the HDF5 versions sif builds against. */
    uint32_t n = 0;
    hsize_t idx = 0;
    if (H5Aiterate2(obj, H5_INDEX_NAME, H5_ITER_INC, &idx, count_attr, &n) <
        0) {
      SIF_LOG_ERROR(TAG, "%s: /%s: %s", filepath,
        sif__hdf5_group(group) ? sif__hdf5_group(group) : "", sif__h5_cause());
      status = SIF_ERR_IO;
    } else {
      *out = n;
    }
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

int sif_hdf5_attr_name(const char* filepath, const char* group, uint32_t index,
  char* buf, size_t len) {

  if (!filepath || !buf || len == 0) {
    SIF_LOG_ERROR(TAG, "sif_hdf5_attr_name: NULL argument");
    return SIF_ERR_INVALID;
  }

  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = H5I_INVALID_HID, obj = H5I_INVALID_HID;
  int status =
    attr_target_open(filepath, sif__hdf5_group(group), 0, &file, &obj);
  if (status == SIF_OK) {
    const ssize_t n = H5Aget_name_by_idx(obj, ".", H5_INDEX_NAME, H5_ITER_INC,
      (hsize_t)index, buf, len, H5P_DEFAULT);
    if (n < 0) {
      buf[0] = '\0';
      SIF_LOG_ERROR(TAG, "%s: /%s: no attribute at index %u", filepath,
        sif__hdf5_group(group) ? sif__hdf5_group(group) : "", index);
      status = SIF_ERR_INVALID;
    } else if ((size_t)n >= len) {
      status = SIF_ERR_RANGE;
    }
  }

  attr_target_close(file, obj);
  sif__h5_quiet_end(&quiet);
  return status;
}

/* --- the description --- */

/* "float32", "uint64", "string", ... */
static const char* type_text(hid_t type, char* buf, size_t len) {
  const size_t bits = 8 * H5Tget_size(type);
  switch (H5Tget_class(type)) {
  case H5T_INTEGER:
    snprintf(
      buf, len, "%sint%zu", H5Tget_sign(type) == H5T_SGN_NONE ? "u" : "", bits);
    break;
  case H5T_FLOAT:
    snprintf(buf, len, "float%zu", bits);
    break;
  case H5T_STRING:
    snprintf(buf, len, "string");
    break;
  case H5T_COMPOUND:
    snprintf(buf, len, "compound");
    break;
  default:
    snprintf(buf, len, "other");
    break;
  }
  return buf;
}

/* How deep a tree is described, and how many values of an attribute are
 * written out before it is only counted. */
#define DESCRIBE_DEPTH  32
#define DESCRIBE_VALUES 8

typedef struct {
  sif_file_info_t* info;
  sif_file_info_owner_t owner;
  uint32_t index;
  /* Put before each key: the group's path, for a group whose attributes go
   * to the file. */
  const char* prefix;
} attr_target_t;

/* One attribute as metadata: a number, a string, or a short list of numbers
 * written out as text. */
static herr_t describe_attr(
  hid_t loc, const char* name, const H5A_info_t* ainfo, void* data) {
  (void)ainfo;
  const attr_target_t* at = data;

  char key[512];
  snprintf(key, sizeof(key), "%s%s", at->prefix, name);

  hid_t attr = H5Aopen(loc, name, H5P_DEFAULT);
  hid_t type = attr >= 0 ? H5Aget_type(attr) : H5I_INVALID_HID;
  hid_t space = attr >= 0 ? H5Aget_space(attr) : H5I_INVALID_HID;
  const hssize_t n = space >= 0 ? H5Sget_simple_extent_npoints(space) : -1;
  const H5T_class_t cls = type >= 0 ? H5Tget_class(type) : H5T_NO_CLASS;

  char text[512];
  if (n == 1 && cls == H5T_INTEGER) {
    int64_t v = 0;
    if (H5Aread(attr, H5T_NATIVE_INT64, &v) >= 0)
      sif__file_info_meta_int(at->info, at->owner, at->index, key, v);
  } else if (n == 1 && cls == H5T_FLOAT) {
    double v = 0.0;
    if (H5Aread(attr, H5T_NATIVE_DOUBLE, &v) >= 0)
      sif__file_info_meta_real(at->info, at->owner, at->index, key, v);
  } else if (n == 1 && cls == H5T_STRING) {
    if (attr_read_str(loc, name, text, sizeof(text)) != SIF_ERR_IO)
      sif__file_info_meta_string(at->info, at->owner, at->index, key, text);
  } else if (n > 1 && n <= DESCRIBE_VALUES &&
             (cls == H5T_INTEGER || cls == H5T_FLOAT)) {
    double v[DESCRIBE_VALUES];
    if (H5Aread(attr, H5T_NATIVE_DOUBLE, v) >= 0) {
      size_t used = 0;
      for (hssize_t i = 0; i < n && used < sizeof(text); i++)
        used += (size_t)snprintf(
          text + used, sizeof(text) - used, "%s%.15g", i ? ", " : "", v[i]);
      sif__file_info_meta_string(at->info, at->owner, at->index, key, text);
    }
  } else {
    char t[32];
    snprintf(text, sizeof(text), "(%lld %s values)", (long long)n,
      type >= 0 ? type_text(type, t, sizeof(t)) : "?");
    sif__file_info_meta_string(at->info, at->owner, at->index, key, text);
  }

  close_id(space);
  close_id(type);
  close_id(attr);
  return 0;
}

static void attrs_add(hid_t obj, const attr_target_t* at) {
  hsize_t idx = 0;
  (void)H5Aiterate2(
    obj, H5_INDEX_NAME, H5_ITER_INC, &idx, describe_attr, (void*)at);
}

/* A dataset, as far as the description needs it. */
typedef struct {
  char name[256];
  char type[32];
  int rank;
  hsize_t dims[H5S_MAX_RANK];
  char unit[64];
} dataset_shape_t;

static bool dataset_shape(hid_t group, const char* name, dataset_shape_t* d) {
  memset(d, 0, sizeof(*d));
  snprintf(d->name, sizeof(d->name), "%s", name);
  hid_t ds = H5Dopen2(group, name, H5P_DEFAULT);
  hid_t type = ds >= 0 ? H5Dget_type(ds) : H5I_INVALID_HID;
  hid_t space = ds >= 0 ? H5Dget_space(ds) : H5I_INVALID_HID;
  d->rank = space >= 0 ? H5Sget_simple_extent_ndims(space) : -1;
  const bool ok = type >= 0 && d->rank >= 0 &&
                  H5Sget_simple_extent_dims(space, d->dims, NULL) >= 0;
  if (ok) {
    type_text(type, d->type, sizeof(d->type));
    /* A unit, where the writer left one. */
    if (attr_read_str(ds, "units", d->unit, sizeof(d->unit)) == SIF_ERR_IO &&
        attr_read_str(ds, "unit", d->unit, sizeof(d->unit)) == SIF_ERR_IO)
      d->unit[0] = '\0';
  }
  close_id(space);
  close_id(type);
  close_id(ds);
  return ok;
}

/* Values per row of a dataset that is a column: the product of all but its
 * first dimension. */
static uint64_t row_width(const dataset_shape_t* d) {
  uint64_t w = 1;
  for (int k = 1; k < d->rank; k++)
    w *= d->dims[k];
  return w;
}

typedef struct {
  sif_file_info_t* info;
  uint32_t n_unreadable;
} describe_walk_t;

/*
 * One group: its datasets of rank 1 or 2 that share the most common length
 * make its table, named by the group's path; the rest -- scalars, grids,
 * datasets of another length -- are arrays. The group's attributes are the
 * table's metadata, or the file's under the group's path when it has no
 * table; the root's are always the file's.
 */
static void describe_group(
  describe_walk_t* w, hid_t group, const char* at, int depth) {
  H5G_info_t ginfo;
  if (H5Gget_info(group, &ginfo) < 0) {
    w->n_unreadable++;
    return;
  }

  dataset_shape_t* sets =
    ginfo.nlinks ? calloc((size_t)ginfo.nlinks, sizeof(*sets)) : NULL;
  /* Not an ERROR: the description goes on, and counts the group among the
   * unreadable, which is what it says about it. */
  if (ginfo.nlinks && !sets) {
    SIF_LOG_WARNING(TAG, "%s: out of memory; group not described", at);
    w->n_unreadable++;
    return;
  }
  size_t n_sets = 0;
  const bool root = strcmp(at, "/") == 0;

  /* The datasets first, the subgroups after, depth first. */
  for (int pass = 0; pass < 2; pass++) {
    for (hsize_t i = 0; i < ginfo.nlinks; i++) {
      char name[256];
      if (H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, name,
            sizeof(name), H5P_DEFAULT) < 0) {
        w->n_unreadable += pass == 0;
        continue;
      }
      /* H5Iget_type of the open object, not H5Oget_info3: that only exists
       * from HDF5 1.12. */
      hid_t obj = H5Oopen(group, name, H5P_DEFAULT);
      const H5I_type_t kind = obj >= 0 ? H5Iget_type(obj) : H5I_BADID;
      if (obj >= 0)
        H5Oclose(obj);
      if (obj < 0) {
        w->n_unreadable += pass == 0;
        continue;
      }
      if (pass == 0 && kind == H5I_DATASET) {
        if (dataset_shape(group, name, &sets[n_sets]))
          n_sets++;
        else
          w->n_unreadable++;
      } else if (pass == 1 && kind == H5I_GROUP) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", root ? "" : at, name);
        hid_t sub = H5Gopen2(group, name, H5P_DEFAULT);
        if (sub < 0) {
          w->n_unreadable++;
        } else if (depth + 1 < DESCRIBE_DEPTH) {
          describe_group(w, sub, path, depth + 1);
        }
        close_id(sub);
      }
    }

    if (pass == 1)
      break;

    /* The length most datasets of rank 1 or 2 share, ties to the first. */
    hsize_t length = 0;
    size_t best = 0;
    for (size_t i = 0; i < n_sets; i++) {
      if (sets[i].rank < 1 || sets[i].rank > 2)
        continue;
      size_t count = 0;
      for (size_t j = 0; j < n_sets; j++)
        count += (sets[j].rank == 1 || sets[j].rank == 2) &&
                 sets[j].dims[0] == sets[i].dims[0];
      if (count > best) {
        best = count;
        length = sets[i].dims[0];
      }
    }

    /* Named as the group is, without the root's slash: "catalogue", and ""
     * for the root's own table. */
    uint32_t t = UINT32_MAX;
    if (best > 0) {
      t = sif__file_info_table(w->info, at + 1, (uint64_t)length);
      for (size_t i = 0; i < n_sets; i++) {
        if ((sets[i].rank == 1 || sets[i].rank == 2) &&
            sets[i].dims[0] == length)
          sif__file_info_column(w->info, t, sets[i].name, sets[i].type,
            row_width(&sets[i]), sets[i].unit);
      }
    }
    for (size_t i = 0; i < n_sets; i++) {
      if (t != UINT32_MAX && (sets[i].rank == 1 || sets[i].rank == 2) &&
          sets[i].dims[0] == length)
        continue;
      char path[1024];
      snprintf(
        path, sizeof(path), "%s%s%s", at + 1, root ? "" : "/", sets[i].name);
      uint64_t dims[SIF_FILE_ARRAY_MAX_RANK];
      const int rank = sets[i].rank < SIF_FILE_ARRAY_MAX_RANK
                         ? sets[i].rank
                         : SIF_FILE_ARRAY_MAX_RANK;
      for (int k = 0; k < rank; k++)
        dims[k] = sets[i].dims[k];
      const uint32_t a =
        sif__file_info_array(w->info, path, sets[i].type, (uint32_t)rank, dims);
      hid_t ds = H5Dopen2(group, sets[i].name, H5P_DEFAULT);
      if (ds >= 0) {
        const attr_target_t target = {w->info, SIF__FILE_INFO_ARRAY, a, ""};
        attrs_add(ds, &target);
      }
      close_id(ds);
    }

    char prefix[1024];
    snprintf(prefix, sizeof(prefix), "%s/", at + 1);
    const attr_target_t target =
      (t != UINT32_MAX && !root)
        ? (attr_target_t){w->info, SIF__FILE_INFO_TABLE, t, ""}
        : (attr_target_t){w->info, SIF__FILE_INFO_FILE, 0, root ? "" : prefix};
    attrs_add(group, &target);
  }
  free(sets);
}

int sif__file_info_hdf5(sif_file_info_t* info) {
  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = sif__h5_open_read(TAG, info->path);
  if (file < 0) {
    sif__h5_quiet_end(&quiet);
    return SIF_ERR_IO;
  }

  if (H5Aexists(file, "sif_format") > 0)
    sif__file_info_detail(info, "a sif file");
  else if (link_exists(file, "Header"))
    sif__file_info_detail(info, "a GADGET snapshot");

  describe_walk_t w = {info, 0};
  describe_group(&w, file, "/", 0);
  if (w.n_unreadable)
    SIF_LOG_WARNING(TAG, "%s: %u object%s could not be read, and are left out",
      info->path, w.n_unreadable, w.n_unreadable == 1 ? "" : "s");

  H5Fclose(file);
  sif__h5_quiet_end(&quiet);
  return SIF_OK;
}

uint32_t sif__file_info_hdf5_columns(
  sif_file_info_t* info, uint32_t table, const char* path, const char* group) {
  uint32_t n = 0;
  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = sif__h5_open_read(TAG, path);
  hid_t g = file >= 0 && link_exists(file, group)
              ? H5Gopen2(file, group, H5P_DEFAULT)
              : H5I_INVALID_HID;
  H5G_info_t ginfo;
  if (g >= 0 && H5Gget_info(g, &ginfo) >= 0) {
    for (hsize_t i = 0; i < ginfo.nlinks; i++) {
      char name[256];
      if (H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, name,
            sizeof(name), H5P_DEFAULT) < 0)
        continue;
      hid_t obj = H5Oopen(g, name, H5P_DEFAULT);
      const bool is_dataset = obj >= 0 && H5Iget_type(obj) == H5I_DATASET;
      if (obj >= 0)
        H5Oclose(obj);
      dataset_shape_t d;
      if (is_dataset && dataset_shape(g, name, &d) && d.rank >= 1) {
        sif__file_info_column(
          info, table, d.name, d.type, row_width(&d), d.unit);
        n++;
      }
    }
  }
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return n;
}

#undef DESCRIBE_DEPTH
#undef DESCRIBE_VALUES

/* --- the check --- */

#define FILE_CHECK_VALUES ((hsize_t)1 << 20)
#define FILE_CHECK_DEPTH  32

typedef struct {
  sif_file_check_t* check;
  const char* path;
  int status; /* SIF_ERR_ALLOC stops the walk */
} file_check_walk_t;

/* The statistics of the dataset at @p obj ("catalogue/radii", no leading
 * slash): the column of a table or an array of the description, or NULL for
 * one it did not list. */
static sif_file_stats_t* stats_of(sif_file_check_t* c, const char* obj) {
  const sif_file_info_t* info = c->info;
  for (uint32_t t = 0; t < info->n_tables; t++) {
    const char* g = info->tables[t].name;
    const size_t len = strlen(g);
    const char* rest = obj;
    if (len) {
      if (strncmp(obj, g, len) != 0 || obj[len] != '/')
        continue;
      rest = obj + len + 1;
    } else if (strchr(obj, '/')) {
      continue;
    }
    const uint32_t k = sif__file_check_column_index(c, t, rest);
    if (k != UINT32_MAX)
      return sif__file_check_column(c, t, k);
  }
  for (uint32_t a = 0; a < info->n_arrays; a++)
    if (strcmp(info->arrays[a].name, obj) == 0)
      return sif__file_check_array(c, a);
  return NULL;
}

/* Every value of a dataset, a block of its leading dimension at a time: a
 * number as a double, into @p st; anything else of a fixed size in its own
 * type, to show it reads. A variable-length type is left alone. */
static int check_dataset(
  file_check_walk_t* w, hid_t ds, const char* obj, sif_file_stats_t* st) {
  hid_t type = H5Dget_type(ds);
  hid_t space = H5Dget_space(ds);
  const int rank = space >= 0 ? H5Sget_simple_extent_ndims(space) : -1;
  hsize_t dims[H5S_MAX_RANK] = {0};
  if (type < 0 || rank < 0 ||
      H5Sget_simple_extent_dims(space, dims, NULL) < 0) {
    SIF_LOG_ERROR(TAG, "%s: /%s: %s", w->path, obj, sif__h5_cause());
    close_id(space);
    close_id(type);
    return SIF_OK;
  }

  const H5T_class_t cls = H5Tget_class(type);
  const bool numeric = cls == H5T_INTEGER || cls == H5T_FLOAT;
  hid_t mem = numeric ? H5Tcopy(H5T_NATIVE_DOUBLE)
                      : H5Tget_native_type(type, H5T_DIR_ASCEND);
  if (mem < 0 || H5Tis_variable_str(type) > 0 ||
      H5Tdetect_class(type, H5T_VLEN) > 0) {
    close_id(mem);
    close_id(space);
    close_id(type);
    return SIF_OK;
  }
  const size_t elem = H5Tget_size(mem);

  hsize_t inner = 1;
  for (int k = 1; k < rank; k++)
    inner *= dims[k];
  const hsize_t lead = rank == 0 ? 1 : dims[0];
  hsize_t rows = inner > 0 ? FILE_CHECK_VALUES / inner : lead;
  if (rows < 1)
    rows = 1;

  unsigned char* buf = malloc((size_t)(rows * (inner ? inner : 1)) * elem);
  if (!buf) {
    close_id(mem);
    close_id(space);
    close_id(type);
    SIF_LOG_ERROR(TAG, "out of memory: read buffer for /%s", obj);
    return SIF_ERR_ALLOC;
  }

  for (hsize_t r = 0; r < lead && inner > 0; r += rows) {
    const hsize_t take = lead - r < rows ? lead - r : rows;
    hsize_t start[H5S_MAX_RANK] = {0}, count[H5S_MAX_RANK];
    for (int k = 0; k < rank; k++)
      count[k] = dims[k];
    hid_t mspace = H5I_INVALID_HID;
    herr_t e = 0;
    if (rank > 0) {
      start[0] = r;
      count[0] = take;
      e = H5Sselect_hyperslab(space, H5S_SELECT_SET, start, NULL, count, NULL);
      mspace = H5Screate_simple(rank, count, NULL);
    } else {
      mspace = H5Screate(H5S_SCALAR);
    }
    if (e < 0 || mspace < 0 ||
        H5Dread(ds, mem, mspace, space, H5P_DEFAULT, buf) < 0) {
      SIF_LOG_ERROR(TAG, "%s: /%s: rows %llu-%llu: %s", w->path, obj,
        (unsigned long long)r, (unsigned long long)(r + take - 1),
        sif__h5_cause());
      close_id(mspace);
      break;
    }
    close_id(mspace);
    const hsize_t n = take * inner;
    for (hsize_t i = 0; st && i < n; i++) {
      if (numeric)
        sif__file_stats_add(st, ((const double*)buf)[i]);
      else
        st->n++;
    }
  }
  free(buf);
  close_id(mem);
  close_id(space);
  close_id(type);
  return SIF_OK;
}

static void check_group(
  file_check_walk_t* w, hid_t group, const char* at, int depth) {
  H5G_info_t ginfo;
  if (H5Gget_info(group, &ginfo) < 0) {
    SIF_LOG_ERROR(TAG, "%s: /%s: %s", w->path, at, sif__h5_cause());
    return;
  }
  for (hsize_t i = 0; i < ginfo.nlinks && w->status == SIF_OK; i++) {
    char name[256];
    if (H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, name,
          sizeof(name), H5P_DEFAULT) < 0) {
      SIF_LOG_ERROR(TAG, "%s: /%s: link %llu: %s", w->path, at,
        (unsigned long long)i, sif__h5_cause());
      continue;
    }
    char obj[1024];
    snprintf(obj, sizeof(obj), "%s%s%s", at, at[0] ? "/" : "", name);

    hid_t id = H5Oopen(group, name, H5P_DEFAULT);
    if (id < 0) {
      SIF_LOG_ERROR(TAG, "%s: /%s: %s", w->path, obj, sif__h5_cause());
      continue;
    }
    const H5I_type_t kind = H5Iget_type(id);
    if (kind == H5I_GROUP) {
      if (depth + 1 < FILE_CHECK_DEPTH)
        check_group(w, id, obj, depth + 1);
      else
        SIF_LOG_ERROR(TAG, "%s: /%s: nested deeper than %d groups", w->path,
          obj, FILE_CHECK_DEPTH);
    } else if (kind == H5I_DATASET) {
      w->status = check_dataset(w, id, obj, stats_of(w->check, obj));
    }
    H5Oclose(id);
  }
}

/*
 * Every object opens, every dataset reads through; a sif file is one this
 * build reads. A file cut short is found where HDF5 first misses a byte,
 * which is opening it or reading the dataset at the end.
 */
int sif__file_check_hdf5(sif_file_check_t* c) {
  const char* path = c->info->path;
  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);

  hid_t file = sif__h5_open_read(TAG, path);
  if (file < 0) {
    sif__h5_quiet_end(&quiet);
    return SIF_OK;
  }
  if (H5Aexists(file, "sif_format") > 0) {
    sif__file_check_content(c, "sif file");
    (void)check_mark(file, path, NULL);
  }

  file_check_walk_t w = {c, path, SIF_OK};
  check_group(&w, file, "", 0);

  H5Fclose(file);
  sif__h5_quiet_end(&quiet);
  return w.status;
}

int sif__file_check_hdf5_group(sif_file_check_t* c, uint32_t table,
  const char* path, const char* group, const char* const* skip) {
  sif__h5_quiet_t quiet;
  sif__h5_quiet_begin(&quiet);
  hid_t file = sif__h5_open_read(TAG, path);
  hid_t g = file >= 0 && link_exists(file, group)
              ? H5Gopen2(file, group, H5P_DEFAULT)
              : H5I_INVALID_HID;
  file_check_walk_t w = {c, path, SIF_OK};
  H5G_info_t ginfo;
  if (g >= 0 && H5Gget_info(g, &ginfo) >= 0) {
    for (hsize_t i = 0; i < ginfo.nlinks && w.status == SIF_OK; i++) {
      char name[256];
      if (H5Lget_name_by_idx(g, ".", H5_INDEX_NAME, H5_ITER_INC, i, name,
            sizeof(name), H5P_DEFAULT) < 0)
        continue;
      bool skipped = false;
      for (int k = 0; skip && skip[k] && !skipped; k++)
        skipped = strcmp(skip[k], name) == 0;
      if (skipped)
        continue;
      hid_t ds = H5Oopen(g, name, H5P_DEFAULT);
      if (ds >= 0 && H5Iget_type(ds) == H5I_DATASET) {
        char obj[512];
        snprintf(obj, sizeof(obj), "%s/%s", group, name);
        const uint32_t col = sif__file_check_column_index(c, table, name);
        w.status = check_dataset(&w, ds, obj,
          col == UINT32_MAX ? NULL : sif__file_check_column(c, table, col));
      }
      if (ds >= 0)
        H5Oclose(ds);
    }
  }
  close_id(g);
  close_id(file);
  sif__h5_quiet_end(&quiet);
  return w.status;
}

#undef FILE_CHECK_VALUES
#undef FILE_CHECK_DEPTH
