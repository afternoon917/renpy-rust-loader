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
fn blend_lane_scalar(a: u32, b: u32, mul: u32) -> u32 {
    ((b.wrapping_sub(a)).wrapping_mul(mul) >> 8).wrapping_add(a) & 0x00FF_00FF
}

#[inline]
fn blend_pixel_scalar(sa: u32, sb: u32, alpha: u32) -> u32 {
    let sal = sa & 0x00FF_00FF;
    let sbl = sb & 0x00FF_00FF;
    let sah = (sa >> 8) & 0x00FF_00FF;
    let sbh = (sb >> 8) & 0x00FF_00FF;
    blend_lane_scalar(sal, sbl, alpha) | (blend_lane_scalar(sah, sbh, alpha) << 8)
}

fn blend32_scalar(
    srca: *const u8,
    srca_pitch: usize,
    srcb: *const u8,
    srcb_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    alpha: u32,
) {
    for y in 0..h {
        let sap = unsafe { srca.add(y * srca_pitch) as *const u32 };
        let sbp = unsafe { srcb.add(y * srcb_pitch) as *const u32 };
        let dp = unsafe { dst.add(y * dst_pitch) as *mut u32 };
        for x in 0..w {
            unsafe {
                *dp.add(x) = blend_pixel_scalar(*sap.add(x), *sbp.add(x), alpha);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2,sse4.1")]
unsafe fn blend32_sse41(
    srca: *const u8,
    srca_pitch: usize,
    srcb: *const u8,
    srcb_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    alpha: u32,
) {
    use std::arch::x86_64::*;

    let mask = _mm_set1_epi32(0x00FF_00FF);
    let v_alpha = _mm_set1_epi32(alpha as i32);

    for y in 0..h {
        let sap = srca.add(y * srca_pitch) as *const u32;
        let sbp = srcb.add(y * srcb_pitch) as *const u32;
        let dp = dst.add(y * dst_pitch) as *mut u32;
        let mut x = 0usize;

        while x + 4 <= w {
            let sa = _mm_loadu_si128(sap.add(x) as *const __m128i);
            let sb = _mm_loadu_si128(sbp.add(x) as *const __m128i);

            let sal = _mm_and_si128(sa, mask);
            let sbl = _mm_and_si128(sb, mask);
            let sah = _mm_and_si128(_mm_srli_epi32(sa, 8), mask);
            let sbh = _mm_and_si128(_mm_srli_epi32(sb, 8), mask);

            let dl = _mm_and_si128(
                _mm_add_epi32(_mm_srli_epi32(_mm_mullo_epi32(_mm_sub_epi32(sbl, sal), v_alpha), 8), sal),
                mask,
            );
            let dh = _mm_and_si128(
                _mm_add_epi32(_mm_srli_epi32(_mm_mullo_epi32(_mm_sub_epi32(sbh, sah), v_alpha), 8), sah),
                mask,
            );

            _mm_storeu_si128(dp.add(x) as *mut __m128i, _mm_or_si128(dl, _mm_slli_epi32(dh, 8)));
            x += 4;
        }

        for i in x..w {
            *dp.add(i) = blend_pixel_scalar(*sap.add(i), *sbp.add(i), alpha);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn blend32_avx2(
    srca: *const u8,
    srca_pitch: usize,
    srcb: *const u8,
    srcb_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    alpha: u32,
) {
    use std::arch::x86_64::*;

    let mask = _mm256_set1_epi32(0x00FF_00FF);
    let v_alpha = _mm256_set1_epi32(alpha as i32);

    for y in 0..h {
        let sap = srca.add(y * srca_pitch) as *const u32;
        let sbp = srcb.add(y * srcb_pitch) as *const u32;
        let dp = dst.add(y * dst_pitch) as *mut u32;
        let mut x = 0usize;

        while x + 8 <= w {
            let sa = _mm256_loadu_si256(sap.add(x) as *const __m256i);
            let sb = _mm256_loadu_si256(sbp.add(x) as *const __m256i);

            let sal = _mm256_and_si256(sa, mask);
            let sbl = _mm256_and_si256(sb, mask);
            let sah = _mm256_and_si256(_mm256_srli_epi32(sa, 8), mask);
            let sbh = _mm256_and_si256(_mm256_srli_epi32(sb, 8), mask);

            let dl = _mm256_and_si256(
                _mm256_add_epi32(
                    _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(sbl, sal), v_alpha), 8),
                    sal,
                ),
                mask,
            );
            let dh = _mm256_and_si256(
                _mm256_add_epi32(
                    _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(sbh, sah), v_alpha), 8),
                    sah,
                ),
                mask,
            );

            _mm256_storeu_si256(
                dp.add(x) as *mut __m256i,
                _mm256_or_si256(dl, _mm256_slli_epi32(dh, 8)),
            );
            x += 8;
        }

        for i in x..w {
            *dp.add(i) = blend_pixel_scalar(*sap.add(i), *sbp.add(i), alpha);
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_blend32(
    srca: *const u8,
    srca_pitch: i32,
    srcb: *const u8,
    srcb_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    alpha: i32,
) {
    if srca.is_null() || srcb.is_null() || dst.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if srca_pitch <= 0
        || srcb_pitch <= 0
        || dst_pitch <= 0
        || (srca_pitch as usize) < w * 4
        || (srcb_pitch as usize) < w * 4
        || (dst_pitch as usize) < w * 4
    {
        return;
    }

    let a = alpha as u32;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                blend32_avx2(
                    srca,
                    srca_pitch as usize,
                    srcb,
                    srcb_pitch as usize,
                    dst,
                    dst_pitch as usize,
                    w,
                    h,
                    a,
                );
            }
            return;
        }
        if is_x86_feature_detected!("sse4.1") {
            unsafe {
                blend32_sse41(
                    srca,
                    srca_pitch as usize,
                    srcb,
                    srcb_pitch as usize,
                    dst,
                    dst_pitch as usize,
                    w,
                    h,
                    a,
                );
            }
            return;
        }
    }
    blend32_scalar(
        srca,
        srca_pitch as usize,
        srcb,
        srcb_pitch as usize,
        dst,
        dst_pitch as usize,
        w,
        h,
        a,
    );
}

#[no_mangle]
pub extern "C" fn renpy_rust_imageblend32(
    srca: *const u8,
    srca_pitch: i32,
    srcb: *const u8,
    srcb_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    img: *const u8,
    img_pitch: i32,
    width: i32,
    height: i32,
    alpha_off: i32,
    amap: *const i8,
) {
    if srca.is_null() || srcb.is_null() || dst.is_null() || img.is_null() || amap.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if !(0..4).contains(&alpha_off) {
        return;
    }
    if srca_pitch <= 0
        || srcb_pitch <= 0
        || dst_pitch <= 0
        || img_pitch <= 0
        || (srca_pitch as usize) < w * 4
        || (srcb_pitch as usize) < w * 4
        || (dst_pitch as usize) < w * 4
        || (img_pitch as usize) < w * 4
    {
        return;
    }

    let sap_base = srca_pitch as usize;
    let sbp_base = srcb_pitch as usize;
    let dp_base = dst_pitch as usize;
    let ip_base = img_pitch as usize;
    let aoff = alpha_off as usize;
    let lut = unsafe { std::slice::from_raw_parts(amap as *const u8, 256) };

    for y in 0..h {
        let sap = unsafe { srca.add(y * sap_base) as *const u32 };
        let sbp = unsafe { srcb.add(y * sbp_base) as *const u32 };
        let dp = unsafe { dst.add(y * dp_base) as *mut u32 };
        let ip = unsafe { img.add(y * ip_base + aoff) };
        for x in 0..w {
            let alpha = lut[unsafe { *ip.add(x * 4) } as usize] as u32;
            unsafe {
                *dp.add(x) = blend_pixel_scalar(*sap.add(x), *sbp.add(x), alpha);
            }
        }
    }
}

fn colormatrix32_scalar(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    c: &[f32; 20],
) {
    let o0 = (c[4] * 255.0) as i32;
    let o1 = (c[9] * 255.0) as i32;
    let o2 = (c[14] * 255.0) as i32;
    let o3 = (c[19] * 255.0) as i32;

    for y in 0..h {
        let sp = unsafe { src.add(y * src_pitch) };
        let dp = unsafe { dst.add(y * dst_pitch) };
        for x in 0..w {
            let off = x * 4;
            let (s0, s1, s2, s3) = unsafe {
                (
                    *sp.add(off) as f32,
                    *sp.add(off + 1) as f32,
                    *sp.add(off + 2) as f32,
                    *sp.add(off + 3) as f32,
                )
            };
            let r0 = (o0 + (((c[0] * s0 + c[1] * s1) + c[2] * s2) + c[3] * s3) as i32).clamp(0, 255) as u8;
            let r1 = (o1 + (((c[5] * s0 + c[6] * s1) + c[7] * s2) + c[8] * s3) as i32).clamp(0, 255) as u8;
            let r2 = (o2 + (((c[10] * s0 + c[11] * s1) + c[12] * s2) + c[13] * s3) as i32).clamp(0, 255) as u8;
            let r3 = (o3 + (((c[15] * s0 + c[16] * s1) + c[17] * s2) + c[18] * s3) as i32).clamp(0, 255) as u8;
            unsafe {
                *dp.add(off) = r0;
                *dp.add(off + 1) = r1;
                *dp.add(off + 2) = r2;
                *dp.add(off + 3) = r3;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn colormatrix32_avx2(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    c: &[f32; 20],
) {
    use std::arch::x86_64::*;

    let m00 = _mm256_set1_ps(c[0]);
    let m01 = _mm256_set1_ps(c[1]);
    let m02 = _mm256_set1_ps(c[2]);
    let m03 = _mm256_set1_ps(c[3]);
    let vo0 = _mm256_set1_epi32((c[4] * 255.0) as i32);

    let m10 = _mm256_set1_ps(c[5]);
    let m11 = _mm256_set1_ps(c[6]);
    let m12 = _mm256_set1_ps(c[7]);
    let m13 = _mm256_set1_ps(c[8]);
    let vo1 = _mm256_set1_epi32((c[9] * 255.0) as i32);

    let m20 = _mm256_set1_ps(c[10]);
    let m21 = _mm256_set1_ps(c[11]);
    let m22 = _mm256_set1_ps(c[12]);
    let m23 = _mm256_set1_ps(c[13]);
    let vo2 = _mm256_set1_epi32((c[14] * 255.0) as i32);

    let m30 = _mm256_set1_ps(c[15]);
    let m31 = _mm256_set1_ps(c[16]);
    let m32 = _mm256_set1_ps(c[17]);
    let m33 = _mm256_set1_ps(c[18]);
    let vo3 = _mm256_set1_epi32((c[19] * 255.0) as i32);

    let byte_mask = _mm256_set1_epi32(0xFF);
    let zero_i = _mm256_setzero_si256();
    let max_i = _mm256_set1_epi32(255);

    for y in 0..h {
        let sp = src.add(y * src_pitch);
        let dp = dst.add(y * dst_pitch);
        let mut x = 0usize;

        while x + 8 <= w {
            let off = x * 4;
            let px = _mm256_loadu_si256(sp.add(off) as *const __m256i);

            let s0 = _mm256_cvtepi32_ps(_mm256_and_si256(px, byte_mask));
            let s1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 8), byte_mask));
            let s2 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(px, 16), byte_mask));
            let s3 = _mm256_cvtepi32_ps(_mm256_srli_epi32(px, 24));

            let f0 = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m00, s0), _mm256_mul_ps(m01, s1)), _mm256_mul_ps(m02, s2)),
                _mm256_mul_ps(m03, s3),
            );
            let f1 = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m10, s0), _mm256_mul_ps(m11, s1)), _mm256_mul_ps(m12, s2)),
                _mm256_mul_ps(m13, s3),
            );
            let f2 = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m20, s0), _mm256_mul_ps(m21, s1)), _mm256_mul_ps(m22, s2)),
                _mm256_mul_ps(m23, s3),
            );
            let f3 = _mm256_add_ps(
                _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(m30, s0), _mm256_mul_ps(m31, s1)), _mm256_mul_ps(m32, s2)),
                _mm256_mul_ps(m33, s3),
            );

            let r0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vo0, _mm256_cvttps_epi32(f0)), zero_i), max_i);
            let r1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vo1, _mm256_cvttps_epi32(f1)), zero_i), max_i);
            let r2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vo2, _mm256_cvttps_epi32(f2)), zero_i), max_i);
            let r3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vo3, _mm256_cvttps_epi32(f3)), zero_i), max_i);

            let out = _mm256_or_si256(
                _mm256_or_si256(r0, _mm256_slli_epi32(r1, 8)),
                _mm256_or_si256(_mm256_slli_epi32(r2, 16), _mm256_slli_epi32(r3, 24)),
            );
            _mm256_storeu_si256(dp.add(off) as *mut __m256i, out);
            x += 8;
        }

        if x < w {
            colormatrix32_scalar(sp.add(x * 4), 0, dp.add(x * 4), 0, w - x, 1, c);
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_colormatrix32(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    c20: *const f32,
) {
    if src.is_null() || dst.is_null() || c20.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_pitch <= 0 || dst_pitch <= 0 || (src_pitch as usize) < w * 4 || (dst_pitch as usize) < w * 4 {
        return;
    }
    let c: &[f32; 20] = unsafe { &*(c20 as *const [f32; 20]) };

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                colormatrix32_avx2(src, src_pitch as usize, dst, dst_pitch as usize, w, h, c);
            }
            return;
        }
    }
    colormatrix32_scalar(src, src_pitch as usize, dst, dst_pitch as usize, w, h, c);
}

fn linmap32_scalar(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    rmul: i32,
    gmul: i32,
    bmul: i32,
    amul: i32,
) {
    for y in 0..h {
        let sp = unsafe { src.add(y * src_pitch) };
        let dp = unsafe { dst.add(y * dst_pitch) };
        for x in 0..w {
            let off = x * 4;
            unsafe {
                *dp.add(off) = ((*sp.add(off) as i32 * rmul) >> 8) as u8;
                *dp.add(off + 1) = ((*sp.add(off + 1) as i32 * gmul) >> 8) as u8;
                *dp.add(off + 2) = ((*sp.add(off + 2) as i32 * bmul) >> 8) as u8;
                *dp.add(off + 3) = ((*sp.add(off + 3) as i32 * amul) >> 8) as u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn linmap32_avx2(
    src: *const u8,
    src_pitch: usize,
    dst: *mut u8,
    dst_pitch: usize,
    w: usize,
    h: usize,
    rmul: i32,
    gmul: i32,
    bmul: i32,
    amul: i32,
) {
    use std::arch::x86_64::*;

    let v_r = _mm256_set1_epi32(rmul);
    let v_g = _mm256_set1_epi32(gmul);
    let v_b = _mm256_set1_epi32(bmul);
    let v_a = _mm256_set1_epi32(amul);
    let byte_mask = _mm256_set1_epi32(0xFF);

    for y in 0..h {
        let sp = src.add(y * src_pitch);
        let dp = dst.add(y * dst_pitch);
        let mut x = 0usize;

        while x + 8 <= w {
            let off = x * 4;
            let px = _mm256_loadu_si256(sp.add(off) as *const __m256i);

            let r = _mm256_and_si256(_mm256_srai_epi32(_mm256_mullo_epi32(_mm256_and_si256(px, byte_mask), v_r), 8), byte_mask);
            let g = _mm256_and_si256(
                _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(px, 8), byte_mask), v_g), 8),
                byte_mask,
            );
            let b = _mm256_and_si256(
                _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(px, 16), byte_mask), v_b), 8),
                byte_mask,
            );
            let a = _mm256_and_si256(
                _mm256_srai_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(px, 24), v_a), 8),
                byte_mask,
            );

            let out = _mm256_or_si256(
                _mm256_or_si256(r, _mm256_slli_epi32(g, 8)),
                _mm256_or_si256(_mm256_slli_epi32(b, 16), _mm256_slli_epi32(a, 24)),
            );
            _mm256_storeu_si256(dp.add(off) as *mut __m256i, out);
            x += 8;
        }

        if x < w {
            linmap32_scalar(sp.add(x * 4), 0, dp.add(x * 4), 0, w - x, 1, rmul, gmul, bmul, amul);
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_linmap32(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    rmul: i32,
    gmul: i32,
    bmul: i32,
    amul: i32,
) {
    if src.is_null() || dst.is_null() || width <= 0 || height <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_pitch <= 0 || dst_pitch <= 0 || (src_pitch as usize) < w * 4 || (dst_pitch as usize) < w * 4 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            unsafe {
                linmap32_avx2(src, src_pitch as usize, dst, dst_pitch as usize, w, h, rmul, gmul, bmul, amul);
            }
            return;
        }
    }
    linmap32_scalar(src, src_pitch as usize, dst, dst_pitch as usize, w, h, rmul, gmul, bmul, amul);
}

#[no_mangle]
pub extern "C" fn renpy_rust_map32(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    rmap: *const i8,
    gmap: *const i8,
    bmap: *const i8,
    amap: *const i8,
) {
    if src.is_null()
        || dst.is_null()
        || rmap.is_null()
        || gmap.is_null()
        || bmap.is_null()
        || amap.is_null()
        || width <= 0
        || height <= 0
    {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_pitch <= 0 || dst_pitch <= 0 || (src_pitch as usize) < w * 4 || (dst_pitch as usize) < w * 4 {
        return;
    }

    let r = unsafe { std::slice::from_raw_parts(rmap as *const u8, 256) };
    let g = unsafe { std::slice::from_raw_parts(gmap as *const u8, 256) };
    let b = unsafe { std::slice::from_raw_parts(bmap as *const u8, 256) };
    let a = unsafe { std::slice::from_raw_parts(amap as *const u8, 256) };
    let sp_base = src_pitch as usize;
    let dp_base = dst_pitch as usize;

    for y in 0..h {
        let sp = unsafe { src.add(y * sp_base) };
        let dp = unsafe { dst.add(y * dp_base) };
        for x in 0..w {
            let off = x * 4;
            unsafe {
                *dp.add(off) = r[*sp.add(off) as usize];
                *dp.add(off + 1) = g[*sp.add(off + 1) as usize];
                *dp.add(off + 2) = b[*sp.add(off + 2) as usize];
                *dp.add(off + 3) = a[*sp.add(off + 3) as usize];
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_staticgray(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    rmul: i32,
    gmul: i32,
    bmul: i32,
    amul: i32,
    shift: i32,
    vmap: *const i8,
) {
    if src.is_null() || dst.is_null() || vmap.is_null() || width <= 0 || height <= 0 || !(0..32).contains(&shift) {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    if src_pitch <= 0 || dst_pitch <= 0 || (src_pitch as usize) < w * 4 || (dst_pitch as usize) < w {
        return;
    }

    let sp_base = src_pitch as usize;
    let dp_base = dst_pitch as usize;
    for y in 0..h {
        let sp = unsafe { src.add(y * sp_base) };
        let dp = unsafe { dst.add(y * dp_base) };
        for x in 0..w {
            let off = x * 4;
            unsafe {
                let sum = (*sp.add(off) as i32)
                    .wrapping_mul(rmul)
                    .wrapping_add((*sp.add(off + 1) as i32).wrapping_mul(gmul))
                    .wrapping_add((*sp.add(off + 2) as i32).wrapping_mul(bmul))
                    .wrapping_add((*sp.add(off + 3) as i32).wrapping_mul(amul));
                *dp.add(x) = *vmap.offset((sum >> shift) as isize) as u8;
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_alphamunge(
    src: *const u8,
    src_pitch: i32,
    dst: *mut u8,
    dst_pitch: i32,
    width: i32,
    height: i32,
    src_bypp: i32,
    src_aoff: i32,
    dst_aoff: i32,
    amap: *const i8,
) {
    if src.is_null() || dst.is_null() || amap.is_null() || width <= 0 || height <= 0 || src_bypp <= 0 {
        return;
    }
    let w = width as usize;
    let h = height as usize;
    let bypp = src_bypp as usize;
    if src_aoff < 0 || dst_aoff < 0 {
        return;
    }
    let saoff = src_aoff as usize;
    let daoff = dst_aoff as usize;
    if src_pitch <= 0 || dst_pitch <= 0 {
        return;
    }
    let sp_base = src_pitch as usize;
    let dp_base = dst_pitch as usize;
    let min_src = (w - 1) * bypp + saoff + 1;
    let min_dst = (w - 1) * 4 + daoff + 1;
    if sp_base < min_src || dp_base < min_dst {
        return;
    }

    let lut = unsafe { std::slice::from_raw_parts(amap as *const u8, 256) };
    for y in 0..h {
        let sp = unsafe { src.add(y * sp_base + saoff) };
        let dp = unsafe { dst.add(y * dp_base + daoff) };
        for x in 0..w {
            unsafe {
                *dp.add(x * 4) = lut[*sp.add(x * bypp) as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blend32_parity() {
        let w = 19usize;
        let h = 5usize;
        let pitch = (w + 2) * 4;
        let mut a = vec![0u8; pitch * h];
        let mut b = vec![0u8; pitch * h];
        for i in 0..a.len() {
            a[i] = ((i * 37) % 256) as u8;
            b[i] = ((i * 91 + 17) % 256) as u8;
        }
        for alpha in [0, 1, 64, 128, 200, 255] {
            let mut ref_out = vec![0u8; pitch * h];
            blend32_scalar(a.as_ptr(), pitch, b.as_ptr(), pitch, ref_out.as_mut_ptr(), pitch, w, h, alpha as u32);
            let mut out = vec![0u8; pitch * h];
            renpy_rust_blend32(
                a.as_ptr(),
                pitch as i32,
                b.as_ptr(),
                pitch as i32,
                out.as_mut_ptr(),
                pitch as i32,
                w as i32,
                h as i32,
                alpha,
            );
            assert_eq!(out, ref_out, "alpha={alpha}");
        }
    }

    #[test]
    fn test_colormatrix32_parity() {
        let w = 17usize;
        let h = 4usize;
        let pitch = w * 4;
        let mut src = vec![0u8; pitch * h];
        for i in 0..src.len() {
            src[i] = ((i * 53 + 11) % 256) as u8;
        }
        let c: [f32; 20] = [
            0.393, 0.769, 0.189, 0.0, 0.05,
            0.349, 0.686, 0.168, 0.0, -0.02,
            0.272, 0.534, 0.131, 0.0, 0.1,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let mut ref_out = vec![0u8; pitch * h];
        colormatrix32_scalar(src.as_ptr(), pitch, ref_out.as_mut_ptr(), pitch, w, h, &c);
        let mut out = vec![0u8; pitch * h];
        renpy_rust_colormatrix32(
            src.as_ptr(),
            pitch as i32,
            out.as_mut_ptr(),
            pitch as i32,
            w as i32,
            h as i32,
            c.as_ptr(),
        );
        assert_eq!(out, ref_out);
    }

    #[test]
    fn test_linmap32_parity() {
        let w = 17usize;
        let h = 4usize;
        let pitch = w * 4;
        let mut src = vec![0u8; pitch * h];
        for i in 0..src.len() {
            src[i] = ((i * 29 + 3) % 256) as u8;
        }
        let mut ref_out = vec![0u8; pitch * h];
        linmap32_scalar(src.as_ptr(), pitch, ref_out.as_mut_ptr(), pitch, w, h, 200, 128, 300, 256);
        let mut out = vec![0u8; pitch * h];
        renpy_rust_linmap32(
            src.as_ptr(),
            pitch as i32,
            out.as_mut_ptr(),
            pitch as i32,
            w as i32,
            h as i32,
            200,
            128,
            300,
            256,
        );
        assert_eq!(out, ref_out);
    }
}
