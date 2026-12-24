# Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
#
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import os
import zlib

from cpython.bytes cimport PyBytes_FromStringAndSize
from cpython.unicode cimport PyUnicode_DecodeUTF8
from libc.stdint cimport uint32_t, uint64_t, uint8_t
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memset

cdef extern from "renpy_rust.h":
    ctypedef struct RenpyRustBytes:
        uint8_t *ptr
        size_t len
        size_t cap

    ctypedef struct RenpyRustWalkResult:
        uint8_t *rel_data
        size_t rel_len
        size_t rel_cap
        uint8_t *nfc_data
        size_t nfc_len
        size_t nfc_cap
        uint32_t *rel_offsets
        size_t rel_offsets_cap
        uint32_t *nfc_offsets
        size_t nfc_offsets_cap
        size_t count

    ctypedef struct RenpyRustRpycItem:
        int status
        int slot
        uint8_t digest[16]
        RenpyRustBytes data

    void renpy_rust_free_bytes(RenpyRustBytes buf) nogil
    void renpy_rust_free_walk_result(RenpyRustWalkResult *res) nogil
    void renpy_rust_free_rpyc_items(RenpyRustRpycItem *items, size_t count) nogil
    int renpy_rust_has_avx2() nogil

    int renpy_rust_walkdir(
        const uint8_t *root_utf8,
        size_t root_len,
        RenpyRustWalkResult *out
    ) nogil

    int renpy_rust_zlib_decompress(
        const uint8_t *src,
        size_t src_len,
        RenpyRustBytes *out
    ) nogil

    int renpy_rust_decompress_rpa_indices(
        const uint8_t *const *paths,
        const size_t *path_lens,
        const uint64_t *offsets,
        size_t count,
        RenpyRustBytes *out_bufs,
        int *out_status
    ) nogil

    void renpy_rust_prefetch_disk_rpyc_batch(
        const uint8_t *const *dirs,
        const size_t *dir_lens,
        const uint8_t *const *fns,
        const size_t *fn_lens,
        const uint8_t *const *compiled_exts,
        const size_t *compiled_ext_lens,
        size_t count,
        const uint8_t *magic_bytes,
        size_t magic_len,
        int force_compile,
        RenpyRustRpycItem *out_items
    ) nogil

    void renpy_rust_prefetch_archive_rpyc_batch(
        const uint8_t *archive_path,
        size_t path_len,
        const uint64_t *offsets,
        const uint64_t *lengths,
        size_t count,
        RenpyRustRpycItem *out_items
    ) nogil


cdef bint _feature_enabled(str env_name):
    if os.environ.get("RENPY_RUST_DISABLE") == "1":
        return False
    return os.environ.get(env_name, "1") != "0"


cdef dict _FEATURE_ENV = {
    "bounding_rect": "RENPY_RUST_BOUNDING_RECT",
    "cpu_premultiply": "RENPY_RUST_CPU_PREMULTIPLY",
    "core": "RENPY_RUST_CORE",
    "loader": "RENPY_RUST_LOADER",
    "rpyc_prefetch": "RENPY_RUST_RPYC_PREFETCH",
}


def is_enabled(str feature) -> bool:
    """Returns whether the given Rust optimization feature is enabled."""
    env_name = _FEATURE_ENV.get(feature)
    if env_name is None:
        return False
    return _feature_enabled(env_name)


def has_avx2() -> bool:
    """Returns True if the runtime CPU supports AVX2."""
    return renpy_rust_has_avx2() != 0


def walkdir_with_nfc(str root):
    """
    Walks `root` in parallel using Rust and returns a list of
    (relative_path, nfc_lowercased_relative_path) tuples.
    Returns None if Rust cannot process the path (e.g. non-UTF-8 bytes).
    """
    cdef bytes root_b
    try:
        root_b = root.encode("utf-8")
    except UnicodeEncodeError:
        return None

    cdef const uint8_t *root_ptr = <const uint8_t *> root_b
    cdef size_t root_len = len(root_b)
    cdef RenpyRustWalkResult res
    memset(&res, 0, sizeof(RenpyRustWalkResult))

    cdef int rc
    with nogil:
        rc = renpy_rust_walkdir(root_ptr, root_len, &res)

    if rc != 0:
        renpy_rust_free_walk_result(&res)
        return None

    cdef list out = []
    cdef size_t i
    cdef uint32_t r0, r1, n0, n1
    try:
        for i in range(res.count):
            r0 = res.rel_offsets[i]
            r1 = res.rel_offsets[i + 1]
            n0 = res.nfc_offsets[i]
            n1 = res.nfc_offsets[i + 1]
            rel_s = PyUnicode_DecodeUTF8(<const char *> (res.rel_data + r0), r1 - r0, NULL)
            nfc_s = PyUnicode_DecodeUTF8(<const char *> (res.nfc_data + n0), n1 - n0, NULL)
            out.append((rel_s, nfc_s))
    finally:
        renpy_rust_free_walk_result(&res)

    return out


def walkdir(str root):
    """Returns a list of relative file paths under `root`, or None on fallback."""
    pairs = walkdir_with_nfc(root)
    if pairs is None:
        return None
    return [rel for rel, _nfc in pairs]


def decompress_zlib(bytes data) -> bytes:
    """Decompresses zlib bytes using Rust's zlib-rs SIMD backend."""
    cdef const uint8_t *src = <const uint8_t *> data
    cdef size_t src_len = len(data)
    cdef RenpyRustBytes out
    out.ptr = NULL
    out.len = 0
    out.cap = 0

    cdef int rc
    with nogil:
        rc = renpy_rust_zlib_decompress(src, src_len, &out)

    if rc != 0:
        renpy_rust_free_bytes(out)
        raise zlib.error("rust zlib-rs decompression failed")

    try:
        return PyBytes_FromStringAndSize(<const char *> out.ptr, out.len)
    finally:
        renpy_rust_free_bytes(out)


def decompress_rpa_indices(list items) -> list:
    """
    Given a list of (archive_path, offset) tuples, reads each file from `offset`
    to EOF and decompresses with zlib-rs in parallel. Returns a list of bytes or None.
    """
    cdef size_t count = len(items)
    if count == 0:
        return []

    cdef list encoded_paths = []
    cdef const uint8_t **paths = <const uint8_t **> calloc(count, sizeof(const uint8_t *))
    cdef size_t *path_lens = <size_t *> calloc(count, sizeof(size_t))
    cdef uint64_t *offsets = <uint64_t *> calloc(count, sizeof(uint64_t))
    cdef RenpyRustBytes *out_bufs = <RenpyRustBytes *> calloc(count, sizeof(RenpyRustBytes))
    cdef int *out_status = <int *> calloc(count, sizeof(int))

    if not paths or not path_lens or not offsets or not out_bufs or not out_status:
        free(paths)
        free(path_lens)
        free(offsets)
        free(out_bufs)
        free(out_status)
        raise MemoryError()

    cdef size_t i
    cdef bytes pb
    cdef int rc
    cdef list rv = [None] * <Py_ssize_t> count
    try:
        for i in range(count):
            p, off = items[i]
            try:
                pb = (<str> p).encode("utf-8")
            except UnicodeEncodeError:
                pb = b""
                paths[i] = NULL
                path_lens[i] = 0
                offsets[i] = 0
                encoded_paths.append(pb)
                continue
            encoded_paths.append(pb)
            paths[i] = <const uint8_t *> pb
            path_lens[i] = len(pb)
            offsets[i] = <uint64_t> off

        with nogil:
            rc = renpy_rust_decompress_rpa_indices(paths, path_lens, offsets, count, out_bufs, out_status)

        if rc == 0:
            for i in range(count):
                if out_status[i] == 0 and out_bufs[i].ptr != NULL:
                    rv[i] = PyBytes_FromStringAndSize(<const char *> out_bufs[i].ptr, out_bufs[i].len)
    finally:
        for i in range(count):
            renpy_rust_free_bytes(out_bufs[i])
        free(paths)
        free(path_lens)
        free(offsets)
        free(out_bufs)
        free(out_status)

    return rv


def prefetch_disk_rpyc_batch(list items, bytes magic, bint force_compile) -> dict:
    """
    Given a list of (dir, fn, compiled_ext) tuples, verifies MD5 and decompresses
    up-to-date .rpyc/.rpymc files in parallel.
    Returns dict mapping (fn, dir) -> (slot, decompressed_bytes, digest16).
    """
    cdef size_t count = len(items)
    if count == 0 or force_compile:
        return {}

    cdef list enc_dirs = []
    cdef list enc_fns = []
    cdef list enc_exts = []

    cdef const uint8_t **dirs = <const uint8_t **> calloc(count, sizeof(const uint8_t *))
    cdef size_t *dir_lens = <size_t *> calloc(count, sizeof(size_t))
    cdef const uint8_t **fns = <const uint8_t **> calloc(count, sizeof(const uint8_t *))
    cdef size_t *fn_lens = <size_t *> calloc(count, sizeof(size_t))
    cdef const uint8_t **exts = <const uint8_t **> calloc(count, sizeof(const uint8_t *))
    cdef size_t *ext_lens = <size_t *> calloc(count, sizeof(size_t))
    cdef RenpyRustRpycItem *out_items = <RenpyRustRpycItem *> calloc(count, sizeof(RenpyRustRpycItem))

    if not dirs or not dir_lens or not fns or not fn_lens or not exts or not ext_lens or not out_items:
        free(dirs)
        free(dir_lens)
        free(fns)
        free(fn_lens)
        free(exts)
        free(ext_lens)
        free(out_items)
        raise MemoryError()

    cdef const uint8_t *magic_ptr = <const uint8_t *> magic
    cdef size_t magic_len = len(magic)
    cdef int fc = 1 if force_compile else 0
    cdef size_t i
    cdef bytes db, fb, eb
    cdef dict rv = {}

    try:
        for i in range(count):
            d, f, e = items[i]
            try:
                db = (<str> d).encode("utf-8")
                fb = (<str> f).encode("utf-8")
                eb = (<str> e).encode("utf-8")
            except UnicodeEncodeError:
                enc_dirs.append(b"")
                enc_fns.append(b"")
                enc_exts.append(b"")
                dirs[i] = NULL
                fns[i] = NULL
                exts[i] = NULL
                continue
            enc_dirs.append(db)
            enc_fns.append(fb)
            enc_exts.append(eb)
            dirs[i] = <const uint8_t *> db
            dir_lens[i] = len(db)
            fns[i] = <const uint8_t *> fb
            fn_lens[i] = len(fb)
            exts[i] = <const uint8_t *> eb
            ext_lens[i] = len(eb)

        with nogil:
            renpy_rust_prefetch_disk_rpyc_batch(
                dirs, dir_lens, fns, fn_lens, exts, ext_lens,
                count, magic_ptr, magic_len, fc, out_items
            )

        for i in range(count):
            if out_items[i].status == 0 and out_items[i].data.ptr != NULL:
                d, f, _e = items[i]
                data_b = PyBytes_FromStringAndSize(<const char *> out_items[i].data.ptr, out_items[i].data.len)
                digest_b = PyBytes_FromStringAndSize(<const char *> out_items[i].digest, 16)
                rv[(f, d)] = (out_items[i].slot, data_b, digest_b)
    finally:
        renpy_rust_free_rpyc_items(out_items, count)
        free(dirs)
        free(dir_lens)
        free(fns)
        free(fn_lens)
        free(exts)
        free(ext_lens)
        free(out_items)

    return rv


def prefetch_archive_rpyc_batch(str archive_path, list items) -> dict:
    """
    Given `archive_path` and a list of (fn, offset, length) tuples, performs
    parallel positional reads and zlib-rs decompression.
    Returns dict mapping (fn, None) -> (slot, decompressed_bytes, digest16).
    """
    cdef size_t count = len(items)
    if count == 0:
        return {}

    cdef bytes path_b
    try:
        path_b = archive_path.encode("utf-8")
    except UnicodeEncodeError:
        return {}

    cdef uint64_t *offsets = <uint64_t *> calloc(count, sizeof(uint64_t))
    cdef uint64_t *lengths = <uint64_t *> calloc(count, sizeof(uint64_t))
    cdef RenpyRustRpycItem *out_items = <RenpyRustRpycItem *> calloc(count, sizeof(RenpyRustRpycItem))

    if not offsets or not lengths or not out_items:
        free(offsets)
        free(lengths)
        free(out_items)
        raise MemoryError()

    cdef const uint8_t *path_ptr = <const uint8_t *> path_b
    cdef size_t path_len = len(path_b)
    cdef size_t i
    cdef dict rv = {}

    try:
        for i in range(count):
            _fn, off, length = items[i]
            offsets[i] = <uint64_t> off
            lengths[i] = <uint64_t> length

        with nogil:
            renpy_rust_prefetch_archive_rpyc_batch(path_ptr, path_len, offsets, lengths, count, out_items)

        for i in range(count):
            if out_items[i].status == 0 and out_items[i].data.ptr != NULL:
                fn, _off, _len = items[i]
                data_b = PyBytes_FromStringAndSize(<const char *> out_items[i].data.ptr, out_items[i].data.len)
                digest_b = PyBytes_FromStringAndSize(<const char *> out_items[i].digest, 16)
                rv[(fn, None)] = (out_items[i].slot, data_b, digest_b)
    finally:
        renpy_rust_free_rpyc_items(out_items, count)
        free(offsets)
        free(lengths)
        free(out_items)

    return rv
