#!/usr/bin/env python3
"""
A/B loading bottleneck benchmark for Ren'Py 8.6.2 (Baseline C/Python vs Rust SIMD/parallel).

Runs each mode in a fresh subprocess so C-level static init flags (e.g. core_init)
reflect RENPY_RUST_DISABLE cleanly.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run_worker() -> None:
    sys.path.insert(0, str(ROOT))

    import renpy

    renpy.import_all()

    import _renpy
    import renpy.display.pgrender as pgrender
    import renpy.loader as loader
    import renpy.pygame as pygame
    import renpy.script as rscript

    # Initialize pygame display under dummy driver if requested and set RGBA masks.
    if os.environ.get("RENPY_BENCH_INIT_DISPLAY") == "1":
        pygame.display.init()
    pgrender.set_rgba_masks()

    rust_active = os.environ.get("RENPY_RUST_DISABLE") != "1"
    avx2 = False
    try:
        import renpy._rust_loader as rl

        avx2 = rl.has_avx2()
    except Exception:
        pass

    results: dict[str, float] = {}

    def bench(name: str, fn, warmup: int = 2, iters: int = 10) -> None:
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        results[name] = times[len(times) // 2]

    def make_rgba(w: int, h: int, fill_rect: tuple[int, int, int, int] | None, alpha: int = 180):
        s = pygame.Surface((w, h), pygame.SRCALPHA, 32)
        s.fill((0, 0, 0, 0))
        if fill_rect is not None:
            s.fill((200, 120, 80, alpha), fill_rect)
        return s

    # 1. Surface.get_bounding_rect benchmarks
    s4k_sprite = make_rgba(3840, 2160, (1200, 300, 1400, 1700), 200)
    s4k_empty = make_rgba(3840, 2160, None)
    s1080_sprite = make_rgba(1920, 1080, (500, 120, 900, 900), 200)
    s4k_opaque = make_rgba(3840, 2160, (0, 0, 3840, 2160), 255)

    bench("bbox_4k_sprite_ms", lambda: s4k_sprite.get_bounding_rect(1), warmup=3, iters=20)
    bench("bbox_4k_empty_ms", lambda: s4k_empty.get_bounding_rect(1), warmup=3, iters=20)
    bench("bbox_4k_opaque_ms", lambda: s4k_opaque.get_bounding_rect(1), warmup=3, iters=20)
    bench("bbox_1080p_sprite_ms", lambda: s1080_sprite.get_bounding_rect(1), warmup=3, iters=30)

    # 2. Premultiply & core.c pixel kernels
    dst4k = pygame.Surface((3840, 2160), pygame.SRCALPHA, 32)
    s1080_b = make_rgba(1920, 1080, (0, 0, 1920, 1080), 120)
    dst1080 = pygame.Surface((1920, 1080), pygame.SRCALPHA, 32)

    bench("premul_4k_core_ms", lambda: _renpy.premultiply_alpha(s4k_sprite, dst4k), warmup=2, iters=15)
    bench("premul_1080p_core_ms", lambda: _renpy.premultiply_alpha(s1080_sprite, dst1080), warmup=2, iters=20)
    bench("blend_1080p_ms", lambda: _renpy.blend(s1080_sprite, s1080_b, dst1080, 128), warmup=2, iters=20)
    bench(
        "colormatrix_1080p_ms",
        lambda: _renpy.colormatrix(
            s1080_sprite,
            dst1080,
            0.393, 0.769, 0.189, 0.0, 0.0,
            0.349, 0.686, 0.168, 0.0, 0.0,
            0.272, 0.534, 0.131, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0,
        ),
        warmup=2,
        iters=20,
    )

    # 3. Direct GLTexture CPU premultiply benchmark (no GL context required)
    if rust_active:
        from renpy.gl2.gl2draw import GL2Draw
        from renpy.gl2.gl2texture import Texture, TextureLoader

        tl = TextureLoader(GL2Draw.__new__(GL2Draw))
        tl.max_anisotropy = 1.0

        def run_from_surface_4k():
            t = Texture((3840, 2160), tl)
            t.from_surface(s4k_sprite, {"mipmap": False})
            return t

        bench("gltex_from_surface_4k_premul_ms", run_from_surface_4k, warmup=2, iters=15)

    with tempfile.TemporaryDirectory(prefix="renpy_bench_") as tmpdir:
        tmp = Path(tmpdir)

        # 4. 5,000-file directory walk + NFC lower indexing
        walk_root = tmp / "game_tree"
        for d in range(25):
            sub = walk_root / f"chapter_{d:02d}" / "images"
            sub.mkdir(parents=True, exist_ok=True)
            for f in range(200):
                if f % 10 == 0:
                    name = f"캐릭터_{d:02d}_{f:03d}.png"
                else:
                    name = f"BG_Scene_{d:02d}_{f:03d}.png"
                (sub / name).write_bytes(b"")

        def run_walk_and_nfc():
            if rust_active:
                import renpy._rust_loader as rl

                pairs = rl.walkdir_with_nfc(str(walk_root))
                return len(pairs) if pairs is not None else 0
            files = list(loader.walkdir(str(walk_root)))
            nfc = [__import__("unicodedata").normalize("NFC", p.lower()) for p in files]
            return len(nfc)

        bench("walkdir_5000_files_nfc_ms", run_walk_and_nfc, warmup=1, iters=7)

        # 5. 200-file .rpyc startup load (loose disk + RPA archive)
        magic = rscript.RPYC_MAGIC
        disk_dir = tmp / "scripts"
        disk_dir.mkdir()
        script_files = []
        rpa_entries = {}
        rpa_blob = bytearray(b"RPA-3.0 0000000000000000 00000000\n")
        rpa_key = 0x12345678

        payload_template = {
            "version": rscript.script_version,
            "key": "unlocked",
            "deferred_parse_errors": {},
            "expressions": [],
        }

        def make_rpyc_bytes(idx: int, digest: bytes) -> bytes:
            stmts = [{"id": idx, "text": f"Dialogue line {j} for scene {idx}. " * 4} for j in range(120)]
            raw = pickle.dumps((payload_template, stmts), protocol=pickle.HIGHEST_PROTOCOL)
            comp = zlib.compress(raw, 3)
            hdr = bytearray(rscript.RPYC2_HEADER)
            s2_start = len(hdr) + 36
            hdr += struct.pack("III", 2, s2_start, len(comp))
            hdr += struct.pack("III", 0, 0, 0)
            hdr += struct.pack("III", 0, 0, 0)
            return bytes(hdr) + comp + digest

        for i in range(200):
            fn = f"scene_{i:03d}"
            src_bytes = (f"label {fn}:\n    'Hello {i}'\n" * 80).encode("utf-8")
            dig = hashlib.md5(src_bytes + magic).digest()
            rpyc_bytes = make_rpyc_bytes(i, dig)
            (disk_dir / f"{fn}.rpy").write_bytes(src_bytes)
            (disk_dir / f"{fn}.rpyc").write_bytes(rpyc_bytes)
            script_files.append((str(disk_dir), fn))
            off = len(rpa_blob)
            rpa_blob.extend(rpyc_bytes)
            rpa_entries[f"{fn}.rpyc"] = [(off ^ rpa_key, len(rpyc_bytes) ^ rpa_key)]

        idx_off = len(rpa_blob)
        rpa_blob.extend(zlib.compress(pickle.dumps(rpa_entries, protocol=pickle.HIGHEST_PROTOCOL), 3))
        header_line = f"RPA-3.0 {idx_off:016x} {rpa_key:08x}\n".encode("ascii")
        rpa_blob[: len(header_line)] = header_line
        rpa_path = tmp / "scripts.rpa"
        rpa_path.write_bytes(rpa_blob)

        # Deobfuscated index for direct prefetch
        plain_index = {k: [(v[0][0] ^ rpa_key, v[0][1] ^ rpa_key)] for k, v in rpa_entries.items()}

        def run_disk_rpyc_200():
            if rust_active:
                import renpy._rust_loader as rl

                items = [(d, fn, ".rpyc") for d, fn in script_files]
                prefetched = rl.prefetch_disk_rpyc_batch(items, magic, False)
                assert len(prefetched) == 200
                for _slot, bindata, _dig in prefetched.values():
                    pickle.loads(bindata)
            else:
                for d, fn in script_files:
                    src = Path(d, fn + ".rpy").read_bytes()
                    rpy_dig = hashlib.md5(src + magic).digest()
                    with open(Path(d, fn + ".rpyc"), "rb") as f:
                        f.seek(-16, 2)
                        rpyc_dig = f.read(16)
                        assert rpy_dig == rpyc_dig
                        f.seek(0)
                        hdr = f.read(1024)
                        pos = len(rscript.RPYC2_HEADER)
                        while True:
                            slot, start, length = struct.unpack("III", hdr[pos : pos + 12])
                            if slot == 2:
                                break
                            pos += 12
                        f.seek(start)
                        bindata = zlib.decompress(f.read(length))
                    pickle.loads(bindata)

        def run_archive_rpyc_200():
            if rust_active:
                import renpy._rust_loader as rl

                items = [(fn, plain_index[f"{fn}.rpyc"][0][0], plain_index[f"{fn}.rpyc"][0][1]) for _d, fn in script_files]
                prefetched = rl.prefetch_archive_rpyc_batch(str(rpa_path), items)
                assert len(prefetched) == 200
                for _slot, bindata, _dig in prefetched.values():
                    pickle.loads(bindata)
            else:
                with open(rpa_path, "rb") as f:
                    for _d, fn in script_files:
                        off, length = plain_index[f"{fn}.rpyc"][0]
                        f.seek(off)
                        raw = f.read(length)
                        pos = len(rscript.RPYC2_HEADER)
                        slot, start, slen = struct.unpack("III", raw[pos : pos + 12])
                        assert slot == 2
                        bindata = zlib.decompress(raw[start : start + slen])
                        pickle.loads(bindata)

        bench("rpyc_disk_200_full_ms", run_disk_rpyc_200, warmup=1, iters=7)
        bench("rpyc_archive_200_full_ms", run_archive_rpyc_200, warmup=1, iters=7)

    print(json.dumps({"rust": rust_active, "avx2": avx2, "results": results}))


def main() -> None:
    if "--worker" in sys.argv:
        _run_worker()
        return

    env_base = os.environ.copy()
    env_base.setdefault("SDL_VIDEODRIVER", "dummy")
    env_base.setdefault("SDL_AUDIODRIVER", "dummy")

    env_off = env_base.copy()
    env_off["RENPY_RUST_DISABLE"] = "1"
    env_on = env_base.copy()
    env_on["RENPY_RUST_DISABLE"] = "0"

    p_off = subprocess.run([sys.executable, __file__, "--worker"], env=env_off, capture_output=True, text=True, check=True)
    p_on = subprocess.run([sys.executable, __file__, "--worker"], env=env_on, capture_output=True, text=True, check=True)

    d_off = json.loads(p_off.stdout.strip().splitlines()[-1])
    d_on = json.loads(p_on.stdout.strip().splitlines()[-1])

    print(f"### Ren'Py 8.6.2 Loading Benchmark ({sys.platform}, AVX2={d_on['avx2']})")
    print()
    print("| Benchmark | Baseline (C/Python) | Rust Enabled | Speedup |")
    print("| :--- | ---: | ---: | ---: |")
    for key, base_ms in d_off["results"].items():
        if key not in d_on["results"]:
            continue
        rust_ms = d_on["results"][key]
        speedup = base_ms / rust_ms if rust_ms > 0 else float("inf")
        print(f"| `{key}` | {base_ms:.2f} ms | {rust_ms:.2f} ms | **{speedup:.2f}x** |")
    for key, rust_ms in d_on["results"].items():
        if key not in d_off["results"]:
            print(f"| `{key}` | N/A (GPU path) | {rust_ms:.2f} ms | skips GPU FBO pass |")


if __name__ == "__main__":
    main()
