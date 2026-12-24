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

use std::ptr;

pub mod core_pixels;
pub mod image;
pub mod loader;
pub mod rpyc;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RenpyRustBytes {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl RenpyRustBytes {
    pub fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    pub fn from_vec(mut v: Vec<u8>) -> Self {
        let len = v.len();
        let cap = v.capacity();
        if cap == 0 {
            return Self::empty();
        }
        let ptr = v.as_mut_ptr();
        std::mem::forget(v);
        Self { ptr, len, cap }
    }
}

#[repr(C)]
pub struct RenpyRustWalkResult {
    pub rel_data: *mut u8,
    pub rel_len: usize,
    pub rel_cap: usize,
    pub nfc_data: *mut u8,
    pub nfc_len: usize,
    pub nfc_cap: usize,
    pub rel_offsets: *mut u32,
    pub rel_offsets_cap: usize,
    pub nfc_offsets: *mut u32,
    pub nfc_offsets_cap: usize,
    pub count: usize,
}

impl Default for RenpyRustWalkResult {
    fn default() -> Self {
        Self {
            rel_data: ptr::null_mut(),
            rel_len: 0,
            rel_cap: 0,
            nfc_data: ptr::null_mut(),
            nfc_len: 0,
            nfc_cap: 0,
            rel_offsets: ptr::null_mut(),
            rel_offsets_cap: 0,
            nfc_offsets: ptr::null_mut(),
            nfc_offsets_cap: 0,
            count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct RenpyRustRpycItem {
    pub status: i32,
    pub slot: i32,
    pub digest: [u8; 16],
    pub data: RenpyRustBytes,
}

impl Default for RenpyRustRpycItem {
    fn default() -> Self {
        Self {
            status: 1,
            slot: 0,
            digest: [0u8; 16],
            data: RenpyRustBytes::empty(),
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_free_bytes(buf: RenpyRustBytes) {
    if !buf.ptr.is_null() && buf.cap > 0 {
        unsafe {
            drop(Vec::from_raw_parts(buf.ptr, buf.len, buf.cap));
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_free_walk_result(res: *mut RenpyRustWalkResult) {
    if res.is_null() {
        return;
    }
    unsafe {
        let r = &mut *res;
        if !r.rel_data.is_null() && r.rel_cap > 0 {
            drop(Vec::from_raw_parts(r.rel_data, r.rel_len, r.rel_cap));
        }
        if !r.nfc_data.is_null() && r.nfc_cap > 0 {
            drop(Vec::from_raw_parts(r.nfc_data, r.nfc_len, r.nfc_cap));
        }
        if !r.rel_offsets.is_null() && r.rel_offsets_cap > 0 {
            drop(Vec::from_raw_parts(
                r.rel_offsets,
                r.count.saturating_add(1),
                r.rel_offsets_cap,
            ));
        }
        if !r.nfc_offsets.is_null() && r.nfc_offsets_cap > 0 {
            drop(Vec::from_raw_parts(
                r.nfc_offsets,
                r.count.saturating_add(1),
                r.nfc_offsets_cap,
            ));
        }
        *r = RenpyRustWalkResult::default();
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_free_rpyc_items(items: *mut RenpyRustRpycItem, count: usize) {
    if items.is_null() {
        return;
    }
    for i in 0..count {
        unsafe {
            let item = &mut *items.add(i);
            renpy_rust_free_bytes(item.data);
            item.data = RenpyRustBytes::empty();
        }
    }
}

#[no_mangle]
pub extern "C" fn renpy_rust_has_avx2() -> i32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") {
            return 1;
        }
    }
    0
}
