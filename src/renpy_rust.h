#ifndef RENPY_RUST_H
#define RENPY_RUST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RenpyRustBytes {
    uint8_t *ptr;
    size_t len;
    size_t cap;
} RenpyRustBytes;

/*
 * Packed directory-walk result.
 * rel_offsets and nfc_offsets each contain (count + 1) entries so string i
 * occupies [offsets[i], offsets[i + 1]).
 */
typedef struct RenpyRustWalkResult {
    uint8_t *rel_data;
    size_t rel_len;
    size_t rel_cap;
    uint8_t *nfc_data;
    size_t nfc_len;
    size_t nfc_cap;
    uint32_t *rel_offsets;
    size_t rel_offsets_cap;
    uint32_t *nfc_offsets;
    size_t nfc_offsets_cap;
    size_t count;
} RenpyRustWalkResult;

/*
 * Prefetch result for one .rpyc/.rpymc script entry.
 * status: 0 = OK (slot, digest, data populated), 1 = fallback to Python, -1 = error.
 */
typedef struct RenpyRustRpycItem {
    int status;
    int slot;
    uint8_t digest[16];
    RenpyRustBytes data;
} RenpyRustRpycItem;

void renpy_rust_free_bytes(RenpyRustBytes buf);
void renpy_rust_free_walk_result(RenpyRustWalkResult *res);
void renpy_rust_free_rpyc_items(RenpyRustRpycItem *items, size_t count);

int renpy_rust_has_avx2(void);

/* image.rs */
int renpy_rust_bounding_rect_u32(
    const uint8_t *pixels,
    int pitch,
    int width,
    int height,
    uint32_t amask,
    uint32_t amin,
    int *out_x,
    int *out_y,
    int *out_w,
    int *out_h
);

void renpy_rust_premultiply_alpha_u32(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    int round_mode
);

/* core_pixels.rs */
void renpy_rust_blend32(
    const uint8_t *srca,
    int srca_pitch,
    const uint8_t *srcb,
    int srcb_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    int alpha
);

void renpy_rust_imageblend32(
    const uint8_t *srca,
    int srca_pitch,
    const uint8_t *srcb,
    int srcb_pitch,
    uint8_t *dst,
    int dst_pitch,
    const uint8_t *img,
    int img_pitch,
    int width,
    int height,
    int alpha_off,
    const char *amap
);

void renpy_rust_colormatrix32(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    const float *c20
);

void renpy_rust_linmap32(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    int rmul,
    int gmul,
    int bmul,
    int amul
);

void renpy_rust_map32(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    const char *rmap,
    const char *gmap,
    const char *bmap,
    const char *amap
);

void renpy_rust_staticgray(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    int rmul,
    int gmul,
    int bmul,
    int amul,
    int shift,
    const char *vmap
);

void renpy_rust_alphamunge(
    const uint8_t *src,
    int src_pitch,
    uint8_t *dst,
    int dst_pitch,
    int width,
    int height,
    int src_bypp,
    int src_aoff,
    int dst_aoff,
    const char *amap
);

/* loader.rs */
int renpy_rust_walkdir(
    const uint8_t *root_utf8,
    size_t root_len,
    RenpyRustWalkResult *out
);

int renpy_rust_zlib_decompress(
    const uint8_t *src,
    size_t src_len,
    RenpyRustBytes *out
);

int renpy_rust_decompress_rpa_indices(
    const uint8_t *const *paths,
    const size_t *path_lens,
    const uint64_t *offsets,
    size_t count,
    RenpyRustBytes *out_bufs,
    int *out_status
);

/* rpyc.rs */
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
);

void renpy_rust_prefetch_archive_rpyc_batch(
    const uint8_t *archive_path,
    size_t path_len,
    const uint64_t *offsets,
    const uint64_t *lengths,
    size_t count,
    RenpyRustRpycItem *out_items
);

#ifdef __cplusplus
}
#endif

#endif /* RENPY_RUST_H */
