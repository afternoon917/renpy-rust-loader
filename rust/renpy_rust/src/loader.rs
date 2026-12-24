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
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::slice;
use std::str;

use flate2::read::ZlibDecoder;
use rayon::prelude::*;
use unicode_normalization::UnicodeNormalization;

use crate::{RenpyRustBytes, RenpyRustWalkResult};

#[inline]
pub(crate) fn nfc_lower(s: &str) -> String {
    if s.is_ascii() {
        s.to_ascii_lowercase()
    } else {
        s.to_lowercase().nfc().collect()
    }
}

pub(crate) fn zlib_decompress_slice(src: &[u8]) -> Result<Vec<u8>, ()> {
    let mut decoder = ZlibDecoder::new(src);
    let mut out = Vec::with_capacity(src.len().saturating_mul(3).max(64));
    decoder.read_to_end(&mut out).map_err(|_| ())?;
    Ok(out)
}

fn walk_dir_parallel(root: &Path, dir: &Path) -> Result<Vec<(String, String)>, ()> {
    let read_dir = fs::read_dir(dir).map_err(|_| ())?;
    let mut subdirs: Vec<PathBuf> = Vec::new();
    let mut files: Vec<(String, String)> = Vec::new();

    for entry in read_dir {
        let entry = entry.map_err(|_| ())?;
        let name_os = entry.file_name();
        let name = name_os.to_str().ok_or(())?;
        if name.starts_with('.') || name.is_empty() {
            continue;
        }
        let path = entry.path();
        // Match os.scandir's de.is_dir() (follows symlinks).
        let is_dir = entry
            .file_type()
            .map(|ft| {
                if ft.is_symlink() {
                    fs::metadata(&path).map(|m| m.is_dir()).unwrap_or(false)
                } else {
                    ft.is_dir()
                }
            })
            .unwrap_or(false);

        if is_dir {
            subdirs.push(path);
        } else {
            let rel_path = path.strip_prefix(root).map_err(|_| ())?;
            let rel_str = rel_path.to_str().ok_or(())?;
            let normalized = if rel_str.contains('\\') {
                rel_str.replace('\\', "/")
            } else {
                rel_str.to_owned()
            };
            let nfc = nfc_lower(&normalized);
            files.push((normalized, nfc));
        }
    }

    if !subdirs.is_empty() {
        let nested: Result<Vec<Vec<(String, String)>>, ()> = if subdirs.len() >= 2 {
            subdirs.par_iter().map(|sd| walk_dir_parallel(root, sd)).collect()
        } else {
            subdirs.iter().map(|sd| walk_dir_parallel(root, sd)).collect()
        };
        for chunk in nested? {
            files.extend(chunk);
        }
    }

    Ok(files)
}

#[no_mangle]
pub extern "C" fn renpy_rust_walkdir(
    root_utf8: *const u8,
    root_len: usize,
    out: *mut RenpyRustWalkResult,
) -> i32 {
    if root_utf8.is_null() || out.is_null() {
        return -1;
    }
    let root_bytes = unsafe { slice::from_raw_parts(root_utf8, root_len) };
    let Ok(root_str) = str::from_utf8(root_bytes) else {
        return -1;
    };
    let root_path = Path::new(root_str);
    if !root_path.is_dir() {
        unsafe { *out = RenpyRustWalkResult::default() };
        return 0;
    }

    let Ok(entries) = walk_dir_parallel(root_path, root_path) else {
        return -1;
    };

    let count = entries.len();
    let mut rel_data = Vec::with_capacity(count.saturating_mul(32));
    let mut nfc_data = Vec::with_capacity(count.saturating_mul(32));
    let mut rel_offsets = Vec::with_capacity(count + 1);
    let mut nfc_offsets = Vec::with_capacity(count + 1);
    rel_offsets.push(0u32);
    nfc_offsets.push(0u32);

    for (rel, nfc) in &entries {
        if rel_data.len().saturating_add(rel.len()) > u32::MAX as usize
            || nfc_data.len().saturating_add(nfc.len()) > u32::MAX as usize
        {
            return -1;
        }
        rel_data.extend_from_slice(rel.as_bytes());
        nfc_data.extend_from_slice(nfc.as_bytes());
        rel_offsets.push(rel_data.len() as u32);
        nfc_offsets.push(nfc_data.len() as u32);
    }

    let mut result = RenpyRustWalkResult {
        rel_data: if rel_data.capacity() > 0 { rel_data.as_mut_ptr() } else { std::ptr::null_mut() },
        rel_len: rel_data.len(),
        rel_cap: rel_data.capacity(),
        nfc_data: if nfc_data.capacity() > 0 { nfc_data.as_mut_ptr() } else { std::ptr::null_mut() },
        nfc_len: nfc_data.len(),
        nfc_cap: nfc_data.capacity(),
        rel_offsets: rel_offsets.as_mut_ptr(),
        rel_offsets_cap: rel_offsets.capacity(),
        nfc_offsets: nfc_offsets.as_mut_ptr(),
        nfc_offsets_cap: nfc_offsets.capacity(),
        count,
    };

    std::mem::forget(rel_data);
    std::mem::forget(nfc_data);
    std::mem::forget(rel_offsets);
    std::mem::forget(nfc_offsets);

    // Ensure non-null when empty if needed; cap is preserved properly.
    if count == 0 {
        result.rel_len = 0;
        result.nfc_len = 0;
    }

    unsafe {
        *out = result;
    }
    0
}

#[no_mangle]
pub extern "C" fn renpy_rust_zlib_decompress(
    src: *const u8,
    src_len: usize,
    out: *mut RenpyRustBytes,
) -> i32 {
    if src.is_null() || out.is_null() {
        return -1;
    }
    let slice = unsafe { slice::from_raw_parts(src, src_len) };
    match zlib_decompress_slice(slice) {
        Ok(vec) => {
            unsafe { *out = RenpyRustBytes::from_vec(vec) };
            0
        }
        Err(()) => {
            unsafe { *out = RenpyRustBytes::empty() };
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_decompress_rpa_indices(
    paths: *const *const u8,
    path_lens: *const usize,
    offsets: *const u64,
    count: usize,
    out_bufs: *mut RenpyRustBytes,
    out_status: *mut i32,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if paths.is_null() || path_lens.is_null() || offsets.is_null() || out_bufs.is_null() || out_status.is_null() {
        return -1;
    }

    let mut specs: Vec<Option<(PathBuf, u64)>> = Vec::with_capacity(count);
    for i in 0..count {
        let p = unsafe { *paths.add(i) };
        let plen = unsafe { *path_lens.add(i) };
        let off = unsafe { *offsets.add(i) };
        if p.is_null() {
            specs.push(None);
            continue;
        }
        let bytes = unsafe { slice::from_raw_parts(p, plen) };
        match str::from_utf8(bytes) {
            Ok(s) => specs.push(Some((PathBuf::from(s), off))),
            Err(_) => specs.push(None),
        }
    }

    let results: Vec<Option<Vec<u8>>> = specs
        .par_iter()
        .map(|spec| {
            let (path, offset) = spec.as_ref()?;
            let mut f = File::open(path).ok()?;
            f.seek(SeekFrom::Start(*offset)).ok()?;
            let mut compressed = Vec::new();
            f.read_to_end(&mut compressed).ok()?;
            zlib_decompress_slice(&compressed).ok()
        })
        .collect();

    for (i, res) in results.into_iter().enumerate() {
        unsafe {
            match res {
                Some(dec) => {
                    *out_status.add(i) = 0;
                    *out_bufs.add(i) = RenpyRustBytes::from_vec(dec);
                }
                None => {
                    *out_status.add(i) = -1;
                    *out_bufs.add(i) = RenpyRustBytes::empty();
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renpy_rust_free_walk_result;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("renpy_rust_test_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_walkdir_dotfiles_and_korean_nfc() {
        let root = make_temp_dir("walk");
        fs::create_dir_all(root.join("images/sub")).unwrap();
        fs::create_dir_all(root.join(".hidden_dir")).unwrap();
        fs::write(root.join("script.rpy"), b"").unwrap();
        fs::write(root.join(".hidden"), b"").unwrap();
        fs::write(root.join(".hidden_dir/inside.png"), b"").unwrap();

        // NFD Hangul "한글" -> U+1112 U+1161 U+11AB U+1100 U+1173 U+11AF
        let nfd_name = "\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF}_TEST.png";
        fs::write(root.join("images/sub").join(nfd_name), b"").unwrap();

        let root_str = root.to_str().unwrap();
        let mut res = RenpyRustWalkResult::default();
        let rc = renpy_rust_walkdir(root_str.as_ptr(), root_str.len(), &mut res);
        assert_eq!(rc, 0);

        let mut pairs = Vec::new();
        unsafe {
            let rel_data = slice::from_raw_parts(res.rel_data, res.rel_len);
            let nfc_data = slice::from_raw_parts(res.nfc_data, res.nfc_len);
            let rel_off = slice::from_raw_parts(res.rel_offsets, res.count + 1);
            let nfc_off = slice::from_raw_parts(res.nfc_offsets, res.count + 1);
            for i in 0..res.count {
                let rel = str::from_utf8(&rel_data[rel_off[i] as usize..rel_off[i + 1] as usize]).unwrap().to_owned();
                let nfc = str::from_utf8(&nfc_data[nfc_off[i] as usize..nfc_off[i + 1] as usize]).unwrap().to_owned();
                pairs.push((rel, nfc));
            }
        }
        renpy_rust_free_walk_result(&mut res);
        let _ = fs::remove_dir_all(&root);

        pairs.sort();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], (format!("images/sub/{nfd_name}"), "images/sub/\u{D55C}\u{AE00}_test.png".to_owned()));
        assert_eq!(pairs[1], ("script.rpy".to_owned(), "script.rpy".to_owned()));
    }

    #[test]
    fn test_zlib_decompress() {
        let payload = b"hello renpy zlib-rs! ".repeat(500);
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(3));
        enc.write_all(&payload).unwrap();
        let compressed = enc.finish().unwrap();
        let dec = zlib_decompress_slice(&compressed).unwrap();
        assert_eq!(dec, payload);
    }
}
