/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Writing over a file without risking it. The writers work on a temporary
 * file beside the target, renamed onto it once every byte is written, so a
 * save that fails leaves the old file as it was, and one that never existed
 * does not appear half written.
 *
 * Where that is not possible -- a device, a directory that takes no new file,
 * a file of another owner, or one too large to copy for the sake of one
 * product -- the file is written in place, as open() would.
 */

#include "internal.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

/* The largest file copied to add a product to it. A snapshot sif only appends
 * a catalogue to can be far larger than the catalogue. */
#define COPY_MAX ((off_t)4 << 30)

#define COPY_BUFFER_BYTES ((size_t)1 << 20)

static int copy_contents(const char* from, int out) {
  const int in = open(from, O_RDONLY);
  if (in < 0)
    return -1;
  char* buf = malloc(COPY_BUFFER_BYTES);
  int status = buf ? 0 : -1;
  while (status == 0) {
    const ssize_t got = read(in, buf, COPY_BUFFER_BYTES);
    if (got < 0 && errno == EINTR)
      continue;
    if (got <= 0) {
      status = got < 0 ? -1 : 0;
      break;
    }
    for (ssize_t done = 0; done < got && status == 0;) {
      const ssize_t put = write(out, buf + done, (size_t)(got - done));
      if (put > 0)
        done += put;
      else if (put == 0 || errno != EINTR)
        status = -1;
    }
  }
  free(buf);
  close(in);
  return status;
}

static void forget(sif__replace_t* r) {
  free(r->target);
  free(r->tmp);
  r->target = r->tmp = NULL;
}

const char* sif__replace_begin(
  sif__replace_t* r, const char* path, bool keep_contents) {
  *r = (sif__replace_t){.path = path};

  struct stat st;
  const bool exists = stat(path, &st) == 0;
  if (!exists && (errno != ENOENT || lstat(path, &st) == 0))
    return path; /* unreachable, or a link to nothing: open() says why */
  r->created = !exists;
  if (exists && (!S_ISREG(st.st_mode) || access(path, W_OK) != 0 ||
                  (keep_contents && st.st_size > COPY_MAX)))
    return path;

  /* The file a link points to is replaced, not the link. */
  r->target = exists ? realpath(path, NULL) : strdup(path);
  const size_t len = r->target ? strlen(r->target) + 32 : 0;
  r->tmp = r->target ? malloc(len) : NULL;
  if (!r->tmp) {
    forget(r);
    return path;
  }
  snprintf(r->tmp, len, "%s.tmp.%016" PRIx64, r->target, sif__unique_id());

  const int fd = open(r->tmp, O_WRONLY | O_CREAT | O_EXCL, 0666);
  if (fd < 0) {
    forget(r);
    return path;
  }
  bool ok = true;
  if (exists)
    ok = fchown(fd, st.st_uid, st.st_gid) == 0 &&
         fchmod(fd, st.st_mode & 07777) == 0 &&
         (!keep_contents || copy_contents(path, fd) == 0);
  if (close(fd) != 0 || !ok) {
    unlink(r->tmp);
    forget(r);
    return path;
  }
  return r->tmp;
}

void sif__replace_discard(sif__replace_t* r) {
  if (r->tmp)
    unlink(r->tmp);
  else if (r->created)
    unlink(r->path);
  forget(r);
}

int sif__replace_end(sif__replace_t* r, const char* tag, int status) {
  if (status == SIF_OK && r->tmp && rename(r->tmp, r->target) != 0)
    status = sif__io_os_error(tag, r->path, "replace", errno);
  if (status == SIF_OK)
    forget(r);
  else
    sif__replace_discard(r);
  return status;
}

FILE* sif__replace_fopen(
  sif__replace_t* r, const char* tag, const char* path, const char* mode) {
  FILE* f = fopen(sif__replace_begin(r, path, false), mode);
  if (!f) {
    (void)sif__io_os_error(tag, path, NULL, errno);
    sif__replace_discard(r);
  }
  return f;
}

int sif__replace_fclose(sif__replace_t* r, const char* tag, FILE* f) {
  /* fprintf() reports nothing useful per call, so the stream's error flag and
   * the flush inside fclose() are what say whether the file actually reached
   * the disk. Without this a full quota reads back as a short file. */
  const bool ok = ferror(f) == 0;
  const int status = fclose(f) != 0 || !ok
                       ? sif__io_os_error(tag, r->path, "write", errno)
                       : SIF_OK;
  return sif__replace_end(r, tag, status);
}

#undef COPY_MAX
#undef COPY_BUFFER_BYTES
