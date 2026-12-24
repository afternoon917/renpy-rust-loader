// Copyright 2004-2026 Tom Rothamel <pytom@bishoujo.us>
//
// Permission is hereby granted, free of charge, to any person
// obtaining a copy of this software and associated documentation files
// (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge,
// publish, distribute, sublicense, and/or sell copies of the Software,
// and to permit persons to whom the Software is furnished to do so,
// subject to the following conditions:
//
// The above copyright notice and this permission notice shall be
// included in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
// EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
// MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
// NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
// LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
// OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
// WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

#[inline]
fn is_std_byte_mask(amask: u32, amin: u32) -> bool {
    matches!(amask, 0x0000_00FF | 0x0000_FF00 | 0x00FF_0000 | 0xFF00_0000) && (amin & !amask) == 0
}

#[inline]
fn row_has_hit_scalar(row: *const u32, w: usize, amask: u32, amin: u32) -> bool {
    for x in 0..w {
        let px = unsafe { *row.add(x) };
        if (px & amask) >= amin {
            return true;
        }
    }
    false
}

#[inline]
fn row_first_hit_scalar(row: *const u32, start: usize, limit: usize, amask: u32, amin: u32) -> Option<usize> {
    for x in start..limit {
        let px = unsafe { *row.add(x) };
        if (px & amask) >= amin {
            return Some(x);
        }
    }
    None
}

#[inline]
fn row_last_hit_scalar(row: *const u32, start: usize, limit: usize, amask: u32, amin: u32) -> Option<usize> {
    let mut x = limit;
    while x > start {
        x -= 1;
        let px = unsafe { *row.add(x) };
        if (px & amask) >= amin {
            return Some(x);
        }
    }
    None
}

fn bbox_scalar(pixels: *const u8, pitch: usize, w: usize, h: usize, amask: u32, amin: u32) -> (i32, i32, i32, i32) {
    let mut miny = None;
    let mut minx = 0usize;
    let mut maxx = 0usize;

    for y in 0..h {
        let row = unsafe { pixels.add(y * pitch) as *const u32 };
        if let Some(fx) = row_first_hit_scalar(row, 0, w, amask, amin) {
            miny = Some(y);
            minx = fx;
            maxx = row_last_hit_scalar(row, fx, w, amask, amin).unwrap_or(fx);
            break;
        }
    }

    let Some(miny) = miny else {
        return (0, 0, 0, 0);
    };

    let mut maxy = miny;
    for y in (miny + 1..h).rev() {
        let row = unsafe { pixels.add(y * pitch) as *const u32 };
        if let Some(fx) = row_first_hit_scalar(row, 0, w, amask, amin) {
            maxy = y;
            if fx < minx {
                minx = fx;
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_scalar(row, maxx + 1, w, amask, amin) {
                    maxx = lx;
                }
            }
            break;
        }
    }

    if minx > 0 || maxx + 1 < w {
        for y in (miny + 1)..maxy {
            let row = unsafe { pixels.add(y * pitch) as *const u32 };
            if minx > 0 {
                if let Some(fx) = row_first_hit_scalar(row, 0, minx, amask, amin) {
                    minx = fx;
                }
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_scalar(row, maxx + 1, w, amask, amin) {
                    maxx = lx;
                }
            }
            if minx == 0 && maxx + 1 == w {
                break;
            }
        }
    }

    (
        minx as i32,
        miny as i32,
        (maxx - minx + 1) as i32,
        (maxy - miny + 1) as i32,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn row_has_hit_sse2(row: *const u32, w: usize, amask: u32, amin: u32, only_nonzero: bool) -> bool {
    use std::arch::x86_64::*;

    let v_amask = _mm_set1_epi32(amask as i32);
    let mut x = 0usize;

    if only_nonzero {
        let zero = _mm_setzero_si128();
        let mut acc = zero;
        while x + 16 <= w {
            let v0 = _mm_loadu_si128(row.add(x) as *const __m128i);
            let v1 = _mm_loadu_si128(row.add(x + 4) as *const __m128i);
            let v2 = _mm_loadu_si128(row.add(x + 8) as *const __m128i);
            let v3 = _mm_loadu_si128(row.add(x + 12) as *const __m128i);
            let o0 = _mm_or_si128(v0, v1);
            let o1 = _mm_or_si128(v2, v3);
            acc = _mm_or_si128(acc, _mm_or_si128(o0, o1));
            let masked = _mm_and_si128(acc, v_amask);
            if _mm_movemask_epi8(_mm_cmpeq_epi32(masked, zero)) != 0xFFFF {
                return true;
            }
            x += 16;
        }
        while x + 4 <= w {
            let v = _mm_loadu_si128(row.add(x) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            if _mm_movemask_epi8(_mm_cmpeq_epi32(masked, zero)) != 0xFFFF {
                return true;
            }
            x += 4;
        }
    } else {
        let v_amin = _mm_set1_epi32(amin as i32);
        while x + 4 <= w {
            let v = _mm_loadu_si128(row.add(x) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            let cmp = _mm_cmpeq_epi32(_mm_min_epu8(masked, v_amin), v_amin);
            if _mm_movemask_ps(_mm_castsi128_ps(cmp)) != 0 {
                return true;
            }
            x += 4;
        }
    }

    row_first_hit_scalar(row, x, w, amask, amin).is_some()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn row_first_hit_sse2(
    row: *const u32,
    start: usize,
    limit: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let v_amask = _mm_set1_epi32(amask as i32);
    let mut x = start;

    if only_nonzero {
        let zero = _mm_setzero_si128();
        while x + 4 <= limit {
            let v = _mm_loadu_si128(row.add(x) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            let cmp = _mm_cmpeq_epi32(masked, zero);
            let hit = (!_mm_movemask_ps(_mm_castsi128_ps(cmp))) & 0xF;
            if hit != 0 {
                return Some(x + hit.trailing_zeros() as usize);
            }
            x += 4;
        }
    } else {
        let v_amin = _mm_set1_epi32(amin as i32);
        while x + 4 <= limit {
            let v = _mm_loadu_si128(row.add(x) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            let cmp = _mm_cmpeq_epi32(_mm_min_epu8(masked, v_amin), v_amin);
            let hit = _mm_movemask_ps(_mm_castsi128_ps(cmp)) & 0xF;
            if hit != 0 {
                return Some(x + hit.trailing_zeros() as usize);
            }
            x += 4;
        }
    }

    row_first_hit_scalar(row, x, limit, amask, amin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn row_last_hit_sse2(
    row: *const u32,
    start: usize,
    limit: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let v_amask = _mm_set1_epi32(amask as i32);
    let mut end = limit;

    if only_nonzero {
        let zero = _mm_setzero_si128();
        while end >= start + 4 {
            let base = end - 4;
            let v = _mm_loadu_si128(row.add(base) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            let cmp = _mm_cmpeq_epi32(masked, zero);
            let hit = ((!_mm_movemask_ps(_mm_castsi128_ps(cmp))) & 0xF) as u8;
            if hit != 0 {
                return Some(base + (7 - hit.leading_zeros() as usize));
            }
            end = base;
        }
    } else {
        let v_amin = _mm_set1_epi32(amin as i32);
        while end >= start + 4 {
            let base = end - 4;
            let v = _mm_loadu_si128(row.add(base) as *const __m128i);
            let masked = _mm_and_si128(v, v_amask);
            let cmp = _mm_cmpeq_epi32(_mm_min_epu8(masked, v_amin), v_amin);
            let hit = (_mm_movemask_ps(_mm_castsi128_ps(cmp)) & 0xF) as u8;
            if hit != 0 {
                return Some(base + (7 - hit.leading_zeros() as usize));
            }
            end = base;
        }
    }

    row_last_hit_scalar(row, start, end, amask, amin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn bbox_sse2(
    pixels: *const u8,
    pitch: usize,
    w: usize,
    h: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> (i32, i32, i32, i32) {
    let mut miny = None;
    let mut minx = 0usize;
    let mut maxx = 0usize;

    for y in 0..h {
        let row = pixels.add(y * pitch) as *const u32;
        if row_has_hit_sse2(row, w, amask, amin, only_nonzero) {
            miny = Some(y);
            let fx = row_first_hit_sse2(row, 0, w, amask, amin, only_nonzero).unwrap_or(0);
            minx = fx;
            maxx = row_last_hit_sse2(row, fx, w, amask, amin, only_nonzero).unwrap_or(fx);
            break;
        }
    }

    let Some(miny) = miny else {
        return (0, 0, 0, 0);
    };

    let mut maxy = miny;
    for y in (miny + 1..h).rev() {
        let row = pixels.add(y * pitch) as *const u32;
        if row_has_hit_sse2(row, w, amask, amin, only_nonzero) {
            maxy = y;
            if let Some(fx) = row_first_hit_sse2(row, 0, minx, amask, amin, only_nonzero) {
                minx = fx;
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_sse2(row, maxx + 1, w, amask, amin, only_nonzero) {
                    maxx = lx;
                }
            }
            break;
        }
    }

    if minx > 0 || maxx + 1 < w {
        for y in (miny + 1)..maxy {
            let row = pixels.add(y * pitch) as *const u32;
            if minx > 0 {
                if let Some(fx) = row_first_hit_sse2(row, 0, minx, amask, amin, only_nonzero) {
                    minx = fx;
                }
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_sse2(row, maxx + 1, w, amask, amin, only_nonzero) {
                    maxx = lx;
                }
            }
            if minx == 0 && maxx + 1 == w {
                break;
            }
        }
    }

    (
        minx as i32,
        miny as i32,
        (maxx - minx + 1) as i32,
        (maxy - miny + 1) as i32,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_has_hit_avx2(row: *const u32, w: usize, amask: u32, amin: u32, only_nonzero: bool) -> bool {
    use std::arch::x86_64::*;

    let v_amask = _mm256_set1_epi32(amask as i32);
    let mut x = 0usize;

    if only_nonzero {
        let mut acc = _mm256_setzero_si256();
        while x + 32 <= w {
            let v0 = _mm256_loadu_si256(row.add(x) as *const __m256i);
            let v1 = _mm256_loadu_si256(row.add(x + 8) as *const __m256i);
            let v2 = _mm256_loadu_si256(row.add(x + 16) as *const __m256i);
            let v3 = _mm256_loadu_si256(row.add(x + 24) as *const __m256i);
            acc = _mm256_or_si256(acc, _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3)));
            if _mm256_testz_si256(acc, v_amask) == 0 {
                return true;
            }
            x += 32;
        }
        while x + 8 <= w {
            let v = _mm256_loadu_si256(row.add(x) as *const __m256i);
            if _mm256_testz_si256(v, v_amask) == 0 {
                return true;
            }
            x += 8;
        }
    } else {
        let v_amin = _mm256_set1_epi32(amin as i32);
        while x + 8 <= w {
            let v = _mm256_loadu_si256(row.add(x) as *const __m256i);
            let masked = _mm256_and_si256(v, v_amask);
            let cmp = _mm256_cmpeq_epi32(_mm256_min_epu8(masked, v_amin), v_amin);
            if _mm256_testz_si256(cmp, cmp) == 0 {
                return true;
            }
            x += 8;
        }
    }

    row_has_hit_scalar(row.add(x), w - x, amask, amin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_first_hit_avx2(
    row: *const u32,
    start: usize,
    limit: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let v_amask = _mm256_set1_epi32(amask as i32);
    let mut x = start;

    if only_nonzero {
        let zero = _mm256_setzero_si256();
        while x + 8 <= limit {
            let v = _mm256_loadu_si256(row.add(x) as *const __m256i);
            let masked = _mm256_and_si256(v, v_amask);
            let cmp = _mm256_cmpeq_epi32(masked, zero);
            let hit = (!_mm256_movemask_ps(_mm256_castsi256_ps(cmp))) & 0xFF;
            if hit != 0 {
                return Some(x + hit.trailing_zeros() as usize);
            }
            x += 8;
        }
    } else {
        let v_amin = _mm256_set1_epi32(amin as i32);
        while x + 8 <= limit {
            let v = _mm256_loadu_si256(row.add(x) as *const __m256i);
            let masked = _mm256_and_si256(v, v_amask);
            let cmp = _mm256_cmpeq_epi32(_mm256_min_epu8(masked, v_amin), v_amin);
            let hit = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) & 0xFF;
            if hit != 0 {
                return Some(x + hit.trailing_zeros() as usize);
            }
            x += 8;
        }
    }

    row_first_hit_scalar(row, x, limit, amask, amin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_last_hit_avx2(
    row: *const u32,
    start: usize,
    limit: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> Option<usize> {
    use std::arch::x86_64::*;

    let v_amask = _mm256_set1_epi32(amask as i32);
    let mut end = limit;

    if only_nonzero {
        let zero = _mm256_setzero_si256();
        while end >= start + 8 {
            let base = end - 8;
            let v = _mm256_loadu_si256(row.add(base) as *const __m256i);
            let masked = _mm256_and_si256(v, v_amask);
            let cmp = _mm256_cmpeq_epi32(masked, zero);
            let hit = ((!_mm256_movemask_ps(_mm256_castsi256_ps(cmp))) & 0xFF) as u8;
            if hit != 0 {
                return Some(base + (7 - hit.leading_zeros() as usize));
            }
            end = base;
        }
    } else {
        let v_amin = _mm256_set1_epi32(amin as i32);
        while end >= start + 8 {
            let base = end - 8;
            let v = _mm256_loadu_si256(row.add(base) as *const __m256i);
            let masked = _mm256_and_si256(v, v_amask);
            let cmp = _mm256_cmpeq_epi32(_mm256_min_epu8(masked, v_amin), v_amin);
            let hit = (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) & 0xFF) as u8;
            if hit != 0 {
                return Some(base + (7 - hit.leading_zeros() as usize));
            }
            end = base;
        }
    }

    row_last_hit_scalar(row, start, end, amask, amin)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bbox_avx2(
    pixels: *const u8,
    pitch: usize,
    w: usize,
    h: usize,
    amask: u32,
    amin: u32,
    only_nonzero: bool,
) -> (i32, i32, i32, i32) {
    let mut miny = None;
    let mut minx = 0usize;
    let mut maxx = 0usize;

    for y in 0..h {
        let row = pixels.add(y * pitch) as *const u32;
        if row_has_hit_avx2(row, w, amask, amin, only_nonzero) {
            miny = Some(y);
            let fx = row_first_hit_avx2(row, 0, w, amask, amin, only_nonzero).unwrap_or(0);
            minx = fx;
            maxx = row_last_hit_avx2(row, fx, w, amask, amin, only_nonzero).unwrap_or(fx);
            break;
        }
    }

    let Some(miny) = miny else {
        return (0, 0, 0, 0);
    };

    let mut maxy = miny;
    for y in (miny + 1..h).rev() {
        let row = pixels.add(y * pitch) as *const u32;
        if row_has_hit_avx2(row, w, amask, amin, only_nonzero) {
            maxy = y;
            if let Some(fx) = row_first_hit_avx2(row, 0, minx, amask, amin, only_nonzero) {
                minx = fx;
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_avx2(row, maxx + 1, w, amask, amin, only_nonzero) {
                    maxx = lx;
                }
            }
            break;
        }
    }

    if minx > 0 || maxx + 1 < w {
        for y in (miny + 1)..maxy {
            let row = pixels.add(y * pitch) as *const u32;
            if minx > 0 {
                if let Some(fx) = row_first_hit_avx2(row, 0, minx, amask, amin, only_nonzero) {
                    minx = fx;
                }
            }
            if maxx + 1 < w {
                if let Some(lx) = row_last_hit_avx2(row, maxx + 1, w, amask, amin, only_nonzero) {
                    maxx = lx;
                }
            }
            if minx == 0 && maxx + 1 == w {
                break;
            }
        }
    }

    (
        minx as i32,
        miny as i32,
        (maxx - minx + 1) as i32,
        (maxy - miny + 1) as i32,
    )
}

#[no_mangle]
pub extern "C" fn renpy_rust_bounding_rect_u32(
    pixels: *const u8,
    pitch: i32,
    width: i32,
    height: i32,
    amask: u32,
    amin: u32,
    out_x: *mut i32,
    out_y: *mut i32,
    out_w: *mut i32,
    out_h: *mut i32,
) -> i32 {
    if out_x.is_null() || out_y.is_null() || out_w.is_null() || out_h.is_null() {
        return -1;
    }

    if width <= 0 || height <= 0 || amask == 0 || amin == 0 {
        unsafe {
            *out_x = 0;
            *out_y = 0;
            *out_w = width.max(0);
            *out_h = height.max(0);
        }
        return 0;
    }

    let w = width as usize;
    let h = height as usize;
    if pixels.is_null() || pitch <= 0 || (pitch as usize) < w * 4 {
        return -1;
    }
    let p = pitch as usize;

    let (topleft, botright) = unsafe {
        let tl = *(pixels as *const u32);
        let br = *((pixels.add(p * (h - 1)) as *const u32).add(w - 1));
        (tl, br)
    };

    let (rx, ry, rw, rh) = if (topleft & amask) >= amin && (botright & amask) >= amin {
        (0, 0, width, height)
    } else {
        let std_mask = is_std_byte_mask(amask, amin);
        let only_nonzero = amin == (0x0101_0101 & amask);
        #[cfg(target_arch = "x86_64")]
        {
            if std_mask && is_x86_feature_detected!("avx2") {
                unsafe { bbox_avx2(pixels, p, w, h, amask, amin, only_nonzero) }
            } else if std_mask {
                unsafe { bbox_sse2(pixels, p, w, h, amask, amin, only_nonzero) }
            } else {
                bbox_scalar(pixels, p, w, h, amask, amin)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (std_mask, only_nonzero);
            bbox_scalar(pixels, p, w, h, amask, amin)
        }
    };

    unsafe {
        *out_x = rx;
        *out_y = ry;
        *out_w = rw;
        *out_h = rh;
    }
    0
}

#[inline]
fn premul_channel(c: u16, a: u16, bias: u16) -> u8 {
    let t = c * a + bias;
    ((t + (t >> 8)) >> 8) as u8
}

fn premul_scalar(src: *const u8, src_pitch: usize, dst: *mut u8, dst_pitch: usize, w: usize, h: usize, round_mode: i32) {
    let bias: u16 = if round_mode == 0 { 1 } else { 128 };
    for y in 0..h {
        let srow = unsafe { src.add(y * src_pitch) };
        let drow = unsafe { dst.add(y * dst_pitch) };
        for x in 0..w {
            let off = x * 4;
            let (r, g, b, a) = unsafe { (*srow.add(off), *srow.add(off + 1), *srow.add(off + 2), *srow.add(off + 3)) };
            if a == 255 {
                unsafe {
                    *drow.add(off) = r;
                    *drow.add(off + 1) = g;
                    *drow.add(off + 2) = b;
                    *drow.add(off + 3) = 255;
                }
            } else if a == 0 {
                unsafe {
                    *(drow.add(off) as *mut u32) = 0;
                }
            } else {
                let au = a as u16;
                unsafe {
                    *drow.add(off) = premul_channel(r as u16, au, bias);
                    *drow.add(off + 1) = premul_channel(g as u16, au, bias);
                    *drow.add(off + 2) = premul_channel(b as u16, au, bias);
                    *drow.add(off + 3) = a;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn premul_sse2(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    round_mode: i32,
) {
    use std::arch::x86_64::*;

    let bias_val: i16 = if round_mode == 0 { 1 } else { 128 };
    let v_bias = _mm_set1_epi16(bias_val);
    let v_zero = _mm_setzero_si128();
    let v_amask = _mm_set1_epi32(0xFF00_0000u32 as i32);

    for y in 0..h {
        let srow = src.add(y * src_pitch);
        let drow = dst.add(y * dst_pitch);
        let mut x = 0usize;

        while x + 4 <= w {
            let off = x * 4;
            let v = _mm_loadu_si128(srow.add(off) as *const __m128i);
            let alpha_bytes = _mm_and_si128(v, v_amask);

            if _mm_movemask_epi8(_mm_cmpeq_epi32(alpha_bytes, v_amask)) == 0xFFFF {
                _mm_storeu_si128(drow.add(off) as *mut __m128i, v);
            } else if _mm_movemask_epi8(_mm_cmpeq_epi32(alpha_bytes, v_zero)) == 0xFFFF {
                _mm_storeu_si128(drow.add(off) as *mut __m128i, v_zero);
            } else {
                let lo = _mm_unpacklo_epi8(v, v_zero);
                let hi = _mm_unpackhi_epi8(v, v_zero);

                let a_lo = _mm_shufflehi_epi16(_mm_shufflelo_epi16(lo, 0xFF), 0xFF);
                let a_hi = _mm_shufflehi_epi16(_mm_shufflelo_epi16(hi, 0xFF), 0xFF);

                let t_lo = _mm_add_epi16(_mm_mullo_epi16(lo, a_lo), v_bias);
                let r_lo = _mm_srli_epi16(_mm_add_epi16(t_lo, _mm_srli_epi16(t_lo, 8)), 8);

                let t_hi = _mm_add_epi16(_mm_mullo_epi16(hi, a_hi), v_bias);
                let r_hi = _mm_srli_epi16(_mm_add_epi16(t_hi, _mm_srli_epi16(t_hi, 8)), 8);

                let packed = _mm_packus_epi16(r_lo, r_hi);
                let out = _mm_or_si128(_mm_andnot_si128(v_amask, packed), alpha_bytes);
                _mm_storeu_si128(drow.add(off) as *mut __m128i, out);
            }

            x += 4;
        }

        if x < w {
            premul_scalar(srow.add(x * 4), 0, drow.add(x * 4), 0, w - x, 1, round_mode);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn premul_avx2(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    round_mode: i32,
) {
    use std::arch::x86_64::*;

    let bias_val: i16 = if round_mode == 0 { 1 } else { 128 };
    let v_bias = _mm256_set1_epi16(bias_val);
    let v_zero = _mm256_setzero_si256();
    let v_amask = _mm256_set1_epi32(0xFF00_0000u32 as i32);

    for y in 0..h {
        let srow = src.add(y * src_pitch);
        let drow = dst.add(y * dst_pitch);
        let mut x = 0usize;

        while x + 8 <= w {
            let off = x * 4;
            let v = _mm256_loadu_si256(srow.add(off) as *const __m256i);
            let alpha_bytes = _mm256_and_si256(v, v_amask);

            if _mm256_testc_si256(alpha_bytes, v_amask) != 0 {
                _mm256_storeu_si256(drow.add(off) as *mut __m256i, v);
            } else if _mm256_testz_si256(alpha_bytes, alpha_bytes) != 0 {
                _mm256_storeu_si256(drow.add(off) as *mut __m256i, v_zero);
            } else {
                let lo = _mm256_unpacklo_epi8(v, v_zero);
                let hi = _mm256_unpackhi_epi8(v, v_zero);

                let a_lo = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(lo, 0xFF), 0xFF);
                let a_hi = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(hi, 0xFF), 0xFF);

                let t_lo = _mm256_add_epi16(_mm256_mullo_epi16(lo, a_lo), v_bias);
                let r_lo = _mm256_srli_epi16(_mm256_add_epi16(t_lo, _mm256_srli_epi16(t_lo, 8)), 8);

                let t_hi = _mm256_add_epi16(_mm256_mullo_epi16(hi, a_hi), v_bias);
                let r_hi = _mm256_srli_epi16(_mm256_add_epi16(t_hi, _mm256_srli_epi16(t_hi, 8)), 8);

                let packed = _mm256_packus_epi16(r_lo, r_hi);
                let out = _mm256_or_si256(_mm256_andnot_si256(v_amask, packed), alpha_bytes);
                _mm256_storeu_si256(drow.add(off) as *mut __m256i, out);
            }

            x += 8;
        }

        if x < w {
            premul_scalar(srow.add(x * 4), 0, drow.add(x * 4), 0, w - x, 1, round_mode);
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_premultiply_alpha_u32(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    round_mode: i32,
) {
    if src.is_null() || dst.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_pitch <= 0 || dst_pitch <= 0 || (src_pitch as usize) < w * 4 || (dst_pitch as usize) < w * 4 {
        return;
    }

    let sp = src_pitch as usize;
    let dp = dst_pitch as usize;

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe { premul_avx2(src, sp, dst, dp, w, h, round_mode) };
        } else {
            unsafe { premul_sse2(src, sp, dst, dp, w, h, round_mode) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        premul_scalar(src, sp, dst, dp, w, h, round_mode);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_premultiply_exhaustive_all_pairs() {
        let mut src = vec![0u8; 65536 * 4];
        for c in 0..256usize {
            for a in 0..256usize {
                let idx = (c * 256 + a) * 4;
                src[idx] = c as u8;
                src[idx + 1] = c as u8;
                src[idx + 2] = c as u8;
                src[idx + 3] = a as u8;
            }
        }

        for round_mode in [0, 1] {
            let mut dst_scalar = vec![0u8; src.len()];
            premul_scalar(src.as_ptr(), 65536 * 4, dst_scalar.as_mut_ptr(), 65536 * 4, 65536, 1, round_mode);

            for c in 0..256usize {
                for a in 0..256usize {
                    let idx = (c * 256 + a) * 4;
                    let expected = if round_mode == 0 {
                        ((c * a) / 255) as u8
                    } else {
                        ((c as f64 * a as f64) / 255.0).round() as u8
                    };
                    assert_eq!(dst_scalar[idx], expected, "mode={round_mode} c={c} a={a}");
                    assert_eq!(dst_scalar[idx + 1], expected);
                    assert_eq!(dst_scalar[idx + 2], expected);
                    assert_eq!(dst_scalar[idx + 3], a as u8);
                }
            }

            #[cfg(target_arch = "x86_64")]
            {
                let mut dst_sse2 = vec![0u8; src.len()];
                unsafe {
                    premul_sse2(src.as_ptr(), 65536 * 4, dst_sse2.as_mut_ptr(), 65536 * 4, 65536, 1, round_mode);
                }
                assert_eq!(dst_sse2, dst_scalar, "sse2 mismatch mode={round_mode}");

                if is_x86_feature_detected!("avx2") {
                    let mut dst_avx2 = vec![0u8; src.len()];
                    unsafe {
                        premul_avx2(src.as_ptr(), 65536 * 4, dst_avx2.as_mut_ptr(), 65536 * 4, 65536, 1, round_mode);
                    }
                    assert_eq!(dst_avx2, dst_scalar, "avx2 mismatch mode={round_mode}");
                }
            }
        }
    }

    #[test]
    fn test_premultiply_in_place_and_pitched() {
        let w = 13usize;
        let h = 5usize;
        let pitch = (w + 3) * 4;
        let mut buf = vec![0xABu8; pitch * h];
        for y in 0..h {
            for x in 0..w {
                let off = y * pitch + x * 4;
                buf[off] = (x * 19) as u8;
                buf[off + 1] = (y * 47) as u8;
                buf[off + 2] = ((x + y) * 13) as u8;
                buf[off + 3] = ((x * 23 + y * 5) % 256) as u8;
            }
        }
        let mut ref_buf = vec![0u8; pitch * h];
        premul_scalar(buf.as_ptr(), pitch, ref_buf.as_mut_ptr(), pitch, w, h, 1);

        let mut in_place = buf.clone();
        renpy_rust_premultiply_alpha_u32(
            in_place.as_ptr(),
            pitch as i32,
            in_place.as_mut_ptr(),
            pitch as i32,
            w as i32,
            h as i32,
            1,
        );
        for y in 0..h {
            let s = y * pitch;
            assert_eq!(&in_place[s..s + w * 4], &ref_buf[s..s + w * 4]);
        }
    }

    #[test]
    fn test_bounding_rect_matches_scalar_all_masks() {
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state & 0xFF) as u8
        };

        let masks = [0x0000_00FFu32, 0x0000_FF00, 0x00FF_0000, 0xFF00_0000];
        let min_alphas = [0u32, 1, 2, 128, 255];

        for w in [1usize, 2, 3, 4, 7, 8, 9, 15, 16, 31, 33, 64, 129] {
            let h = 11usize;
            let pitch = (w + 2) * 4;
            let mut buf = vec![0u8; pitch * h];
            for y in 0..h {
                for x in 0..w {
                    if y >= 2 && y <= 8 && x >= (w / 4) && x < w.saturating_sub(w / 5) {
                        let off = y * pitch + x * 4;
                        buf[off] = next_u8();
                        buf[off + 1] = next_u8();
                        buf[off + 2] = next_u8();
                        buf[off + 3] = next_u8();
                    }
                }
            }

            for &amask in &masks {
                for &ma in &min_alphas {
                    let amin = (0x0101_0101u32.wrapping_mul(ma)) & amask;
                    let expected = if amin == 0 {
                        (0, 0, w as i32, h as i32)
                    } else {
                        bbox_scalar(buf.as_ptr(), pitch, w, h, amask, amin)
                    };
                    let (mut ox, mut oy, mut ow, mut oh) = (-1, -1, -1, -1);
                    let rc = renpy_rust_bounding_rect_u32(
                        buf.as_ptr(),
                        pitch as i32,
                        w as i32,
                        h as i32,
                        amask,
                        amin,
                        &mut ox,
                        &mut oy,
                        &mut ow,
                        &mut oh,
                    );
                    assert_eq!(rc, 0);
                    assert_eq!((ox, oy, ow, oh), expected, "w={w} amask={amask:#x} ma={ma}");

                    #[cfg(target_arch = "x86_64")]
                    if amin != 0 {
                        let only_nz = amin == (0x0101_0101 & amask);
                        let sse = unsafe { bbox_sse2(buf.as_ptr(), pitch, w, h, amask, amin, only_nz) };
                        assert_eq!(sse, expected, "sse2 w={w} amask={amask:#x} ma={ma}");
                        if is_x86_feature_detected!("avx2") {
                            let avx = unsafe { bbox_avx2(buf.as_ptr(), pitch, w, h, amask, amin, only_nz) };
                            assert_eq!(avx, expected, "avx2 w={w} amask={amask:#x} ma={ma}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_bounding_rect_empty_and_single_pixel() {
        let w = 19usize;
        let h = 13usize;
        let pitch = w * 4;
        let mut buf = vec![0u8; pitch * h];
        let (mut ox, mut oy, mut ow, mut oh) = (0, 0, 0, 0);
        renpy_rust_bounding_rect_u32(
            buf.as_ptr(),
            pitch as i32,
            w as i32,
            h as i32,
            0xFF00_0000,
            0x0100_0000,
            &mut ox,
            &mut oy,
            &mut ow,
            &mut oh,
        );
        assert_eq!((ox, oy, ow, oh), (0, 0, 0, 0));

        // Single pixel at (17, 9).
        buf[9 * pitch + 17 * 4 + 3] = 42;
        renpy_rust_bounding_rect_u32(
            buf.as_ptr(),
            pitch as i32,
            w as i32,
            h as i32,
            0xFF00_0000,
            0x0100_0000,
            &mut ox,
            &mut oy,
            &mut ow,
            &mut oh,
        );
        assert_eq!((ox, oy, ow, oh), (17, 9, 1, 1));
    }
}
