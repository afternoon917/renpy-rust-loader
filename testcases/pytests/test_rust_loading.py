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

import hashlib
import os
import pickle
import struct
import subprocess
import sys
import unicodedata
import zlib
from pathlib import Path

import pytest

import _renpy
import renpy
from renpy import _rust_loader, loader, pygame, script as rscript
from renpy.gl2.gl2draw import GL2Draw
from renpy.gl2.gl2texture import Texture, TextureLoader

pytestmark = pytest.mark.usefixtures("surface_deallocation")


def _surface_bytes(surf: pygame.Surface) -> bytes:
    return bytes(memoryview(surf))


def test_rust_loader_module_available_and_avx2_bool():
    """Verify the Rust loader extension imports cleanly and exposes expected feature flags."""
    assert isinstance(_rust_loader.has_avx2(), bool)
    assert _rust_loader.is_enabled("loader") is (os.environ.get("RENPY_RUST_DISABLE") != "1")


def test_bounding_rect_parity_with_disabled_fallback():
    """Rust SIMD get_bounding_rect must match the Cython fallback on borders, subsurfaces, empty, and opaque images."""
    cases = [
        (37, 19, None, 1),
        (37, 19, (0, 0, 37, 19), 1),
        (37, 19, (5, 3, 17, 11), 1),
        (64, 32, (16, 8, 12, 9), 128),
        (129, 17, (128, 16, 1, 1), 1),
    ]
    for w, h, rect, min_alpha in cases:
        surf = pygame.Surface((w, h), pygame.SRCALPHA, 32)
        surf.fill((0, 0, 0, 0))
        if rect is not None:
            surf.fill((120, 80, 200, 200), rect)
        got = tuple(surf.get_bounding_rect(min_alpha))
        expected = (0, 0, 0, 0) if rect is None or (min_alpha > 200) else rect
        assert got == expected, f"case={(w, h, rect, min_alpha)} got={got}"

    # Subsurface (pitched) test
    parent = pygame.Surface((100, 80), pygame.SRCALPHA, 32)
    parent.fill((0, 0, 0, 0))
    parent.fill((10, 20, 30, 255), (25, 18, 11, 7))
    sub = parent.subsurface((20, 15, 40, 30))
    assert tuple(sub.get_bounding_rect(1)) == (5, 3, 11, 7)


def test_gltexture_from_surface_cpu_premultiply_and_no_mutation():
    """CPU premultiplication prepares premul_pixels without mutating the source surface or properties dict."""
    if not _rust_loader.is_enabled("cpu_premultiply"):
        pytest.skip("CPU premultiply disabled")

    surf = pygame.Surface((16, 8), pygame.SRCALPHA, 32)
    surf.fill((200, 100, 50, 128))
    before = _surface_bytes(surf)

    tl = TextureLoader(GL2Draw.__new__(GL2Draw))
    tl.max_anisotropy = 1.0
    props = {"mipmap": False}
    tex = Texture((16, 8), tl)
    tex.from_surface(surf, props)

    assert props == {"mipmap": False}
    assert tex.properties == {"mipmap": False}
    assert _surface_bytes(surf) == before
    # Ensure GC/__dealloc__ cleans up premul_pixels without error.
    del tex


def test_core_pixel_kernels_match_disabled_baseline_subprocess():
    """Verify _renpy Rust SIMD kernels match the original C fallback bit-for-bit."""
    worker = r"""
import json
import renpy
from renpy import pygame
import _renpy

w, h = 29, 9
a = pygame.Surface((w, h), pygame.SRCALPHA, 32)
b = pygame.Surface((w, h), pygame.SRCALPHA, 32)
img = pygame.Surface((w, h), pygame.SRCALPHA, 32)
for y in range(h):
    for x in range(w):
        a.set_at((x, y), ((x * 9) % 256, (y * 29) % 256, ((x + y) * 13) % 256, (x * 17) % 256))
        b.set_at((x, y), ((x * 3 + 5) % 256, (y * 19 + 7) % 256, ((x * 2 + y) * 11) % 256, (y * 31) % 256))
        img.set_at((x, y), (x % 256, y % 256, (x + y) % 256, (x * 7 + y * 13) % 256))

out = {}
d = pygame.Surface((w, h), pygame.SRCALPHA, 32)
_renpy.premultiply_alpha(a, d); out["premul"] = bytes(memoryview(d)).hex()
_renpy.blend(a, b, d, 137); out["blend"] = bytes(memoryview(d)).hex()
_renpy.imageblend(a, b, d, img, 3, bytes(range(256))); out["imageblend"] = bytes(memoryview(d)).hex()
_renpy.colormatrix(
    a, d,
    0.393, 0.769, 0.189, 0.0, 0.04,
    0.349, 0.686, 0.168, 0.0, -0.02,
    0.272, 0.534, 0.131, 0.0, 0.08,
    0.0, 0.0, 0.0, 1.0, 0.0,
); out["colormatrix"] = bytes(memoryview(d)).hex()
_renpy.linmap(a, d, 210, 128, 300, 256); out["linmap"] = bytes(memoryview(d)).hex()
_renpy.map(a, d, bytes(range(255, -1, -1)), bytes(range(256)), bytes(range(256)), bytes(range(256))); out["map"] = bytes(memoryview(d)).hex()
_renpy.alpha_munge(a, d, 3, 3, bytes(range(255, -1, -1))); out["alphamunge"] = bytes(memoryview(d)).hex()
out["bbox"] = list(a.get_bounding_rect(1))
print(json.dumps(out))
"""
    root = str(Path(__file__).resolve().parents[2])
    env_on = os.environ.copy()
    env_on["RENPY_RUST_DISABLE"] = "0"
    env_off = os.environ.copy()
    env_off["RENPY_RUST_DISABLE"] = "1"

    p_on = subprocess.run([sys.executable, "-c", worker], cwd=root, env=env_on, capture_output=True, text=True)
    assert p_on.returncode == 0, f"rust=on failed:\n{p_on.stderr}"
    p_off = subprocess.run([sys.executable, "-c", worker], cwd=root, env=env_off, capture_output=True, text=True)
    assert p_off.returncode == 0, f"rust=off failed:\n{p_off.stderr}"
    assert p_on.stdout.strip() == p_off.stdout.strip()


def test_loader_walkdir_nfc_and_rpa_parallel(tmp_path: Path, mocker):
    """Rust walkdir, _nfc_lower, zlib-rs, and parallel RPA index loading match Ren'Py semantics."""
    (tmp_path / "game" / "images").mkdir(parents=True)
    (tmp_path / "game" / ".hidden").mkdir()
    (tmp_path / "game" / ".secret.rpy").write_text("label s:\n")
    (tmp_path / "game" / ".hidden" / "x.png").write_bytes(b"")
    nfd_name = unicodedata.normalize("NFD", "캐릭터_IDLE.png")
    (tmp_path / "game" / "images" / nfd_name).write_bytes(b"")
    (tmp_path / "game" / "SCRIPT.rpy").write_text("label start:\n")

    found = sorted(loader.walkdir(str(tmp_path / "game")))
    assert found == sorted(["SCRIPT.rpy", f"images/{nfd_name}"])
    assert loader._nfc_lower(f"images/{nfd_name}") == unicodedata.normalize("NFC", f"images/{nfd_name}".lower())

    # Build two RPAv3 archives and exercise parallel index_archives().
    def make_rpa(path: Path, files: dict[str, bytes], key: int) -> None:
        buf = bytearray(b"RPA-3.0 0000000000000000 00000000\n")
        index = {}
        for name, content in files.items():
            off = len(buf)
            buf.extend(content)
            index[name] = [(off ^ key, len(content) ^ key)]
        idx_off = len(buf)
        buf.extend(zlib.compress(pickle.dumps(index, protocol=pickle.HIGHEST_PROTOCOL), 3))
        header = f"RPA-3.0 {idx_off:016x} {key:08x}\n".encode("ascii")
        buf[: len(header)] = header
        path.write_bytes(buf)

    rpa1 = tmp_path / "a1.rpa"
    rpa2 = tmp_path / "a2.rpa"
    make_rpa(rpa1, {"one.txt": b"alpha"}, 0x1111)
    make_rpa(rpa2, {"two.txt": b"beta"}, 0x2222)

    mocker.patch.object(loader, "arc_files", [("a1", ".rpa", str(rpa1)), ("a2", ".rpa", str(rpa2))])
    mocker.patch.object(loader, "archives", [])
    mocker.patch.object(renpy.config, "archives", [])

    loader.index_archives()
    assert len(loader.archives) == 2
    names = set()
    for _fn, idx in loader.archives:
        names.update(idx.keys())
    assert names == {"one.txt", "two.txt"}


def test_rpyc_prefetch_disk_and_archive_roundtrip(tmp_path: Path):
    """Rust disk and archive .rpyc prefetchers validate MD5, prefer slot 2, and skip stale/conflicting files."""
    magic = rscript.RPYC_MAGIC

    def build_rpyc2(s1: bytes, s2: bytes, digest: bytes) -> bytes:
        c1 = zlib.compress(s1, 3)
        c2 = zlib.compress(s2, 3)
        hdr = bytearray(rscript.RPYC2_HEADER)
        off1 = len(hdr) + 36
        off2 = off1 + len(c1)
        hdr += struct.pack("III", 1, off1, len(c1))
        hdr += struct.pack("III", 2, off2, len(c2))
        hdr += struct.pack("III", 0, 0, 0)
        return bytes(hdr) + c1 + c2 + digest

    src = b"label start:\n    pass\n"
    dig = hashlib.md5(src + magic).digest()
    rpyc_bytes = build_rpyc2(b"SLOT1", b"SLOT2", dig)

    (tmp_path / "good.rpy").write_bytes(src)
    (tmp_path / "good.rpyc").write_bytes(rpyc_bytes)

    (tmp_path / "stale.rpy").write_bytes(b"label modified:\n")
    (tmp_path / "stale.rpyc").write_bytes(rpyc_bytes)

    (tmp_path / "both.rpy").write_bytes(src)
    (tmp_path / "both_ren.py").write_bytes(src)
    (tmp_path / "both.rpyc").write_bytes(rpyc_bytes)

    got = _rust_loader.prefetch_disk_rpyc_batch(
        [(str(tmp_path), "good", ".rpyc"), (str(tmp_path), "stale", ".rpyc"), (str(tmp_path), "both", ".rpyc")],
        magic,
        False,
    )
    assert list(got.keys()) == [("good", str(tmp_path))]
    assert got[("good", str(tmp_path))] == (2, b"SLOT2", dig)

    arc = tmp_path / "s.rpa"
    arc.write_bytes(b"HEADER" + rpyc_bytes)
    agot = _rust_loader.prefetch_archive_rpyc_batch(str(arc), [("good", 6, len(rpyc_bytes))])
    assert agot[("good", None)] == (2, b"SLOT2", dig)
