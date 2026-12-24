# Ren'Py 8.6.2 Rust Loading Optimizations (Windows & Linux)

This fork of **Ren'Py 8.6.2** (`8.6.2.26112614`) adds a pure-Rust static library (`rust/renpy_rust`) linked into four hot extensions (`_renpy`, `renpy.pygame.surface`, `renpy.gl2.gl2texture`, and `renpy._rust_loader`) to reduce real-world loading and image-processing bottlenecks without introducing extra `.dll` dependencies on Windows.

## Optimizations Included

1. **Image Bounding Box & CPU SIMD Alpha Premultiplication (`renpy.pygame.surface`, `renpy.gl2.gl2texture`)**
   - `Surface.get_bounding_rect()` uses an AVX2/SSE2 4-edge alpha scanner (`renpy_rust_bounding_rect_u32`) with GIL released.
   - `GLTexture.from_surface()` premultiplies straight-alpha RGBA32 surfaces on the CPU via AVX2/SSE2 (`renpy_rust_premultiply_alpha_u32`) into a private buffer, avoiding the main-thread GPU FBO + `glCopyTexImage2D` stall on Windows ANGLE while leaving the source surface and `properties` dict untouched.
2. **32-bit Pixel Kernels (`src/core.c` → `_renpy`)**
   - Runtime-dispatched Rust AVX2/SSE4.1/scalar kernels for `premultiply_alpha`, `blend32`, `imageblend32`, `colormatrix32`, `linmap32`, `map32`, `staticgray`, and `alphamunge` with the original C fallback preserved.
3. **Parallel Filesystem Scanning & RPA Index Decompression (`renpy/loader.py`)**
   - Parallel directory walking via `rayon`, ASCII fast-path NFC lowercasing, `zlib-rs` SIMD decompression, and parallel `.rpa` index reading/decompression.
4. **Parallel `.rpyc` Startup Prefetching (`renpy/script.py`)**
   - Chunked (64-file) parallel disk/archive `.rpyc` prefetching with MD5 validation, slot-2 preference, and `zlib-rs` decompression. Autoreload tracking (`add_auto`), validation, and error handling remain unchanged.

## Environment Variable Toggles

All optimizations are enabled by default and fall back cleanly to the original C/Python code when disabled:

| Variable | Effect |
| :--- | :--- |
| `RENPY_RUST_DISABLE=1` | Disables all Rust optimizations (useful for A/B comparison or troubleshooting). |
| `RENPY_RUST_BOUNDING_RECT=0` | Disables Rust `Surface.get_bounding_rect()`. |
| `RENPY_RUST_CPU_PREMULTIPLY=0` | Disables CPU SIMD alpha premultiplication in `GLTexture.from_surface()`. |
| `RENPY_RUST_CORE=0` | Disables Rust pixel kernels in `_renpy` (`src/core.c`). |
| `RENPY_RUST_LOADER=0` | Disables Rust directory walking, NFC fast-path, `zlib-rs`, and parallel RPA index loading. |
| `RENPY_RUST_RPYC_PREFETCH=0` | Disables parallel `.rpyc` prefetching in `renpy/script.py`. |

## Running on Windows

### Option A: Use the GitHub Actions Artifact (Quickest)

1. Clone this repository on branch `work/rust-loading-opt`:
   ```powershell
   git clone -b work/rust-loading-opt https://github.com/afternoon917/renpy-rust-loader.git
   cd renpy-rust-loader
   uv sync
   ```
2. Download `renpy-8.6.2-rust-loader-win64` from the latest passing **Windows Rust Build & Benchmark** GitHub Actions run.
3. Extract `renpy-8.6.2-rust-loader-win64.zip` into the repository root (it contains the complete consistent `.pyd` set, updated `.py` files, and `lib\py3-windows-x86_64\dev\*.dll` including `librenpyall.dll` and `libwinpthread-1.dll`, so only Python 3.12 via `uv sync` is required).
4. Launch a game:
   ```powershell
   uv run python -X utf8 renpy.py C:\path\to\your\game
   ```

> **Note:** Always extract the full `.pyd` set from the artifact because `GLTexture` adds private Cython fields in `renpy/gl2/gl2texture.pxd`.

### Option B: Build from Source on Windows

1. Install **llvm-mingw** (`llvm-mingw-*-ucrt-x86_64.zip`) from [mstorsjo/llvm-mingw releases](https://github.com/mstorsjo/llvm-mingw/releases) and add its `bin` folder to `PATH`.
2. Download `renpy-8.6.2-windev.zip` from the [Ren'Py `8.6.2.26112614` release](https://github.com/renpy/renpy/releases/tag/8.6.2.26112614) and extract it into the repository root so `lib\py3-windows-x86_64\dev` exists.
3. Because `renpy/__init__.py` restricts DLL lookup with `SetDefaultDllDirectories(0x1000)`, copy `libwinpthread-1.dll` (and `libc++.dll`, `libunwind.dll` if present) from `<llvm-mingw>\x86_64-w64-mingw32\bin` (or `<llvm-mingw>\bin`) into `lib\py3-windows-x86_64\dev\`.
4. Install Rust (`rustup`) and add the matching ABI target:
   ```powershell
   rustup target add x86_64-pc-windows-gnullvm
   ```
5. Sync Python dependencies and build:
   ```powershell
   uv sync
   .\run.ps1 --build
   .\run.ps1 C:\path\to\your\game
   ```

## Benchmarks

Run the self-contained A/B benchmark (spawns fresh subprocesses for `RENPY_RUST_DISABLE=1` vs `0`):

```powershell
uv run python scripts/bench_loading.py
```

### Linux Results (`AVX2=True`, Ren'Py 8.6.2)

| Benchmark | Baseline (C/Python) | Rust Enabled | Speedup |
| :--- | ---: | ---: | ---: |
| `bbox_4k_sprite_ms` | 9.08 ms | 2.06 ms | **4.42x** |
| `bbox_4k_empty_ms` | 7.67 ms | 2.50 ms | **3.07x** |
| `bbox_4k_opaque_ms` | 0.00 ms | 0.00 ms | **1.01x** |
| `bbox_1080p_sprite_ms` | 2.23 ms | 0.33 ms | **6.68x** |
| `premul_4k_core_ms` | 28.57 ms | 6.36 ms | **4.49x** |
| `premul_1080p_core_ms` | 7.06 ms | 0.99 ms | **7.17x** |
| `blend_1080p_ms` | 2.86 ms | 1.47 ms | **1.95x** |
| `colormatrix_1080p_ms` | 10.39 ms | 3.27 ms | **3.18x** |
| `walkdir_5000_files_nfc_ms` | 8.22 ms | 4.13 ms | **1.99x** |
| `rpyc_disk_200_full_ms` | 39.10 ms | 12.80 ms | **3.05x** |
| `rpyc_archive_200_full_ms` | 14.69 ms | 10.98 ms | **1.34x** |
| `gltex_from_surface_4k_premul_ms` | N/A (GPU path) | 6.26 ms | skips GPU FBO pass |

*(See the GitHub Actions **Windows Rust Build & Benchmark** job summary for live Windows numbers on `windows-latest`.)*
