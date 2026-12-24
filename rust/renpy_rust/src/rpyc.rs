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

use std::fs::{self, File};
use std::path::PathBuf;
use std::slice;
use std::str;

use md5::{Digest, Md5};
use rayon::prelude::*;

use crate::loader::zlib_decompress_slice;
use crate::{RenpyRustBytes, RenpyRustRpycItem};

const RPYC2_HEADER: &[u8] = b"RENPY RPC2";

fn read_exact_at_pos(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), ()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, offset).map_err(|_| ())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut pos = 0usize;
        while pos < buf.len() {
            let n = file.seek_read(&mut buf[pos..], offset + pos as u64).map_err(|_| ())?;
            if n == 0 {
                return Err(());
            }
            pos += n;
        }
        Ok(())
    }
}

fn parse_and_decompress_rpyc(raw: &[u8]) -> Result<(i32, [u8; 16], Vec<u8>), ()> {
    if raw.len() < 16 {
        return Err(());
    }
    let mut digest = [0u8; 16];
    digest.copy_from_slice(&raw[raw.len() - 16..]);

    if raw.starts_with(RPYC2_HEADER) {
        // Prefer slot 2, fall back to slot 1.
        for target_slot in [2u32, 1u32] {
            let mut pos = RPYC2_HEADER.len();
            while pos + 12 <= raw.len() && pos + 12 <= 1024 {
                let header_slot = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]);
                let start = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
                let length = u32::from_le_bytes([raw[pos + 8], raw[pos + 9], raw[pos + 10], raw[pos + 11]]) as usize;
                if header_slot == target_slot {
                    if let Some(end) = start.checked_add(length) {
                        if end <= raw.len() {
                            if let Ok(dec) = zlib_decompress_slice(&raw[start..end]) {
                                return Ok((target_slot as i32, digest, dec));
                            }
                        }
                    }
                    break;
                }
                if header_slot == 0 {
                    break;
                }
                pos += 12;
            }
        }
        Err(())
    } else {
        // Legacy RPYC1 (zlib-compressed whole file, slot 1).
        let dec = zlib_decompress_slice(raw)?;
        Ok((1, digest, dec))
    }
}

fn prefetch_one_disk(
    dir: &str,
    fn_stem: &str,
    compiled_ext: &str,
    magic: &[u8],
    force_compile: bool,
) -> Option<(i32, [u8; 16], Vec<u8>)> {
    if force_compile {
        return None;
    }

    let base_prefix = format!("{}/{}", dir, fn_stem);
    let ren_py_path = PathBuf::from(format!("{}_ren.py", base_prefix));
    let rpy_path = PathBuf::from(format!("{}.rpy", base_prefix));
    let rpyc_path = PathBuf::from(format!("{}{}", base_prefix, compiled_ext));

    let has_ren = ren_py_path.exists();
    let has_rpy = rpy_path.exists();

    // Let Python raise the conflict error if both exist.
    if has_ren && has_rpy {
        return None;
    }

    if !rpyc_path.exists() {
        return None;
    }

    let rpyc_bytes = fs::read(&rpyc_path).ok()?;
    if rpyc_bytes.len() < 16 {
        return None;
    }

    if has_ren || has_rpy {
        let src_path = if has_ren { &ren_py_path } else { &rpy_path };
        let src_bytes = fs::read(src_path).ok()?;
        let mut hasher = Md5::new();
        hasher.update(&src_bytes);
        hasher.update(magic);
        let rpy_digest: [u8; 16] = hasher.finalize().into();
        let rpyc_digest = &rpyc_bytes[rpyc_bytes.len() - 16..];
        if rpy_digest != rpyc_digest {
            return None;
        }
    }

    parse_and_decompress_rpyc(&rpyc_bytes).ok()
}

fn write_rpyc_result(slot_ptr: *mut RenpyRustRpycItem, res: Option<(i32, [u8; 16], Vec<u8>)>) {
    unsafe {
        *slot_ptr = match res {
            Some((slot, digest, dec)) => RenpyRustRpycItem {
                status: 0,
                slot,
                digest,
                data: RenpyRustBytes::from_vec(dec),
            },
            None => RenpyRustRpycItem::default(),
        };
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_prefetch_disk_rpyc_batch(
    dirs: *const *const u8,
    dir_lens: *const usize,
    fns: *const *const u8,
    fn_lens: *const usize,
    compiled_exts: *const *const u8,
    compiled_ext_lens: *const usize,
    count: usize,
    magic_bytes: *const u8,
    magic_len: usize,
    force_compile: i32,
    out_items: *mut RenpyRustRpycItem,
) {
    if count == 0 || out_items.is_null() {
        return;
    }
    if dirs.is_null()
        || dir_lens.is_null()
        || fns.is_null()
        || fn_lens.is_null()
        || compiled_exts.is_null()
        || compiled_ext_lens.is_null()
        || (magic_len > 0 && magic_bytes.is_null())
    {
        for i in 0..count {
            unsafe { *out_items.add(i) = RenpyRustRpycItem::default() };
        }
        return;
    }

    let magic = if magic_len > 0 {
        unsafe { slice::from_raw_parts(magic_bytes, magic_len) }.to_vec()
    } else {
        Vec::new()
    };

    let mut specs: Vec<Option<(String, String, String)>> = Vec::with_capacity(count);
    for i in 0..count {
        unsafe {
            let dp = *dirs.add(i);
            let dl = *dir_lens.add(i);
            let fp = *fns.add(i);
            let fl = *fn_lens.add(i);
            let ep = *compiled_exts.add(i);
            let el = *compiled_ext_lens.add(i);
            if dp.is_null() || fp.is_null() || ep.is_null() {
                specs.push(None);
                continue;
            }
            let ds = str::from_utf8(slice::from_raw_parts(dp, dl));
            let fs = str::from_utf8(slice::from_raw_parts(fp, fl));
            let es = str::from_utf8(slice::from_raw_parts(ep, el));
            match (ds, fs, es) {
                (Ok(d), Ok(f), Ok(e)) => specs.push(Some((d.to_owned(), f.to_owned(), e.to_owned()))),
                _ => specs.push(None),
            }
        }
    }

    let fc = force_compile != 0;
    let results: Vec<Option<(i32, [u8; 16], Vec<u8>)>> = specs
        .par_iter()
        .map(|spec| match spec {
            Some((d, f, e)) => prefetch_one_disk(d, f, e, &magic, fc),
            None => None,
        })
        .collect();

    for (i, item) in results.into_iter().enumerate() {
        write_rpyc_result(unsafe { out_items.add(i) }, item);
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_prefetch_archive_rpyc_batch(
    archive_path: *const u8,
    path_len: usize,
    offsets: *const u64,
    lengths: *const u64,
    count: usize,
    out_items: *mut RenpyRustRpycItem,
) {
    if count == 0 || out_items.is_null() {
        return;
    }
    if archive_path.is_null() || offsets.is_null() || lengths.is_null() {
        for i in 0..count {
            unsafe { *out_items.add(i) = RenpyRustRpycItem::default() };
        }
        return;
    }

    let path_bytes = unsafe { slice::from_raw_parts(archive_path, path_len) };
    let Ok(path_str) = str::from_utf8(path_bytes) else {
        for i in 0..count {
            unsafe { *out_items.add(i) = RenpyRustRpycItem::default() };
        }
        return;
    };

    let Ok(file) = File::open(path_str) else {
        for i in 0..count {
            unsafe { *out_items.add(i) = RenpyRustRpycItem::default() };
        }
        return;
    };

    let ranges: Vec<(u64, u64)> = (0..count)
        .map(|i| unsafe { (*offsets.add(i), *lengths.add(i)) })
        .collect();

    let results: Vec<Option<(i32, [u8; 16], Vec<u8>)>> = ranges
        .par_iter()
        .map(|&(offset, length)| {
            if length < 16 || length > (256 * 1024 * 1024) {
                return None;
            }
            let mut raw = vec![0u8; length as usize];
            read_exact_at_pos(&file, offset, &mut raw).ok()?;
            parse_and_decompress_rpyc(&raw).ok()
        })
        .collect();

    for (i, item) in results.into_iter().enumerate() {
        write_rpyc_result(unsafe { out_items.add(i) }, item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renpy_rust_free_rpyc_items;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_rpyc2(slot1: &[u8], slot2: &[u8], md5: [u8; 16]) -> Vec<u8> {
        let mut z1 = ZlibEncoder::new(Vec::new(), Compression::new(3));
        z1.write_all(slot1).unwrap();
        let c1 = z1.finish().unwrap();

        let mut z2 = ZlibEncoder::new(Vec::new(), Compression::new(3));
        z2.write_all(slot2).unwrap();
        let c2 = z2.finish().unwrap();

        let mut out = Vec::new();
        out.extend_from_slice(RPYC2_HEADER);
        let s1_start = (RPYC2_HEADER.len() + 36) as u32;
        let s2_start = s1_start + c1.len() as u32;
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&s1_start.to_le_bytes());
        out.extend_from_slice(&(c1.len() as u32).to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&s2_start.to_le_bytes());
        out.extend_from_slice(&(c2.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&c1);
        out.extend_from_slice(&c2);
        out.extend_from_slice(&md5);
        out
    }

    #[test]
    fn test_prefetch_disk_and_archive() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("renpy_rust_rpyc_{nanos}"));
        fs::create_dir_all(&dir).unwrap();

        let magic = b"TESTMAGIC";
        let src_fresh = b"label start:\n    pass\n";
        let mut h = Md5::new();
        h.update(src_fresh);
        h.update(magic);
        let d_fresh: [u8; 16] = h.finalize().into();

        // fresh.rpy + matching fresh.rpyc
        fs::write(dir.join("fresh.rpy"), src_fresh).unwrap();
        let rpyc_fresh = make_rpyc2(b"slot1-fresh", b"slot2-fresh", d_fresh);
        fs::write(dir.join("fresh.rpyc"), &rpyc_fresh).unwrap();

        // stale.rpy + mismatched stale.rpyc
        fs::write(dir.join("stale.rpy"), b"label changed:\n").unwrap();
        fs::write(dir.join("stale.rpyc"), &rpyc_fresh).unwrap();

        // conflict.rpy + conflict_ren.py + conflict.rpyc
        fs::write(dir.join("conflict.rpy"), src_fresh).unwrap();
        fs::write(dir.join("conflict_ren.py"), src_fresh).unwrap();
        fs::write(dir.join("conflict.rpyc"), &rpyc_fresh).unwrap();

        // legacy RPYC1 (no .rpy source)
        let mut zl = ZlibEncoder::new(Vec::new(), Compression::new(3));
        zl.write_all(b"legacy-slot1").unwrap();
        let mut legacy = zl.finish().unwrap();
        legacy.extend_from_slice(&[7u8; 16]);
        fs::write(dir.join("legacy.rpyc"), &legacy).unwrap();

        let ds = dir.to_str().unwrap();
        let names = ["fresh", "stale", "conflict", "legacy"];
        let dir_ptrs: Vec<*const u8> = vec![ds.as_ptr(); names.len()];
        let dir_lens: Vec<usize> = vec![ds.len(); names.len()];
        let fn_ptrs: Vec<*const u8> = names.iter().map(|s| s.as_ptr()).collect();
        let fn_lens: Vec<usize> = names.iter().map(|s| s.len()).collect();
        let ext = ".rpyc";
        let ext_ptrs: Vec<*const u8> = vec![ext.as_ptr(); names.len()];
        let ext_lens: Vec<usize> = vec![ext.len(); names.len()];
        let mut out = vec![RenpyRustRpycItem::default(); names.len()];

        renpy_rust_prefetch_disk_rpyc_batch(
            dir_ptrs.as_ptr(),
            dir_lens.as_ptr(),
            fn_ptrs.as_ptr(),
            fn_lens.as_ptr(),
            ext_ptrs.as_ptr(),
            ext_lens.as_ptr(),
            names.len(),
            magic.as_ptr(),
            magic.len(),
            0,
            out.as_mut_ptr(),
        );

        assert_eq!(out[0].status, 0);
        assert_eq!(out[0].slot, 2);
        assert_eq!(out[0].digest, d_fresh);
        let b0 = unsafe { slice::from_raw_parts(out[0].data.ptr, out[0].data.len) };
        assert_eq!(b0, b"slot2-fresh");

        assert_eq!(out[1].status, 1);
        assert_eq!(out[2].status, 1);

        assert_eq!(out[3].status, 0);
        assert_eq!(out[3].slot, 1);
        let b3 = unsafe { slice::from_raw_parts(out[3].data.ptr, out[3].data.len) };
        assert_eq!(b3, b"legacy-slot1");

        renpy_rust_free_rpyc_items(out.as_mut_ptr(), out.len());

        // Archive positional-read test.
        let arc_path = dir.join("test.rpa");
        let mut arc = Vec::new();
        arc.extend_from_slice(b"PAD!");
        let off1 = arc.len() as u64;
        arc.extend_from_slice(&rpyc_fresh);
        let off2 = arc.len() as u64;
        arc.extend_from_slice(&legacy);
        fs::write(&arc_path, &arc).unwrap();

        let ap = arc_path.to_str().unwrap();
        let offs = [off1, off2];
        let lens = [rpyc_fresh.len() as u64, legacy.len() as u64];
        let mut aout = vec![RenpyRustRpycItem::default(); 2];
        renpy_rust_prefetch_archive_rpyc_batch(ap.as_ptr(), ap.len(), offs.as_ptr(), lens.as_ptr(), 2, aout.as_mut_ptr());
        assert_eq!(aout[0].status, 0);
        assert_eq!(aout[0].slot, 2);
        assert_eq!(unsafe { slice::from_raw_parts(aout[0].data.ptr, aout[0].data.len) }, b"slot2-fresh");
        assert_eq!(aout[1].status, 0);
        assert_eq!(aout[1].slot, 1);
        assert_eq!(unsafe { slice::from_raw_parts(aout[1].data.ptr, aout[1].data.len) }, b"legacy-slot1");
        renpy_rust_free_rpyc_items(aout.as_mut_ptr(), aout.len());

        let _ = fs::remove_dir_all(&dir);
    }
}
