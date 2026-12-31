"""Code objects of kernels written as assembly: LLVM makes them, a file keeps them.

The tests need no LLVM: what they ask for is in ``tests/data/emu/objects.zip``, by a hash of its
text. A text that is not is assembled and added, which a change of a kernel leaves to commit.
"""

from __future__ import annotations

import functools
import hashlib
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

KEPT = Path(__file__).resolve().parents[1] / "data/emu/objects.zip"

DESCRIPTOR = {
    "user_sgpr_count": 2,
    "user_sgpr_kernarg_segment_ptr": 1,
    "system_sgpr_workgroup_id_x": 1,
    "next_free_vgpr": 128,
    "next_free_sgpr": 96,
    "float_denorm_mode_32": 3,
}
RDNA = {"wavefront_size32": 1, "workgroup_processor_mode": 1, "memory_ordered": 1}
CDNA = {"accum_offset": 128, "next_free_vgpr": 256}


def assembly(target: str, body: str, args=("ptr",), lds: int = 0, group: int = 1024, **fields):
    """A kernel ``k`` as a file: ``args`` are ``ptr``, ``lds``, or a value's bytes."""
    rdna = target.startswith("gfx12")
    sizes = [{"ptr": 8, "lds": 4}.get(a, a) for a in args]
    offsets, end = [], 0
    for size in sizes:
        offsets.append(-(-end // size) * size)
        end = offsets[-1] + size
    block = {"group_segment_fixed_size": lds, "kernarg_size": end}
    block |= DESCRIPTOR | (RDNA if rdna else CDNA) | fields
    kinds = {
        "ptr": "global_buffer, .address_space: global",
        "lds": "dynamic_shared_pointer, .address_space: local, .pointee_align: 16",
    }
    arguments = [
        f"      - {{.offset: {at}, .size: {size}, .value_kind: {kinds.get(a, 'by_value')}}}"
        for a, at, size in zip(args, offsets, sizes, strict=True)
    ]
    lines = [
        f'.amdgcn_target "amdgcn-amd-amdhsa--{target}"',
        ".amdhsa_code_object_version 6",
        ".text",
        ".globl k",
        ".p2align 8",
        ".type k,@function",
        "k:",
        body.strip("\n"),
        ".Lend:",
        ".size k, .Lend-k",
        '.section .rodata,"a",@progbits',
        ".p2align 6",
        ".amdhsa_kernel k",
        *(f"  .amdhsa_{name} {value}" for name, value in block.items()),
        ".end_amdhsa_kernel",
        ".amdgpu_metadata",
        "---",
        "amdhsa.kernels:",
        "  - .name: k",
        "    .symbol: k.kd",
        f"    .kernarg_segment_size: {end}",
        "    .kernarg_segment_align: 8",
        f"    .group_segment_fixed_size: {lds}",
        f"    .private_segment_fixed_size: {block.get('private_segment_fixed_size', 0)}",
        f"    .wavefront_size: {32 if rdna else 64}",
        f"    .sgpr_count: {block['next_free_sgpr'] + (0 if rdna else 6)}",
        f"    .vgpr_count: {block['next_free_vgpr']}",
        f"    .max_flat_workgroup_size: {group}",
        *(["    .args:", *arguments] if args else []),
        f"amdhsa.target: amdgcn-amd-amdhsa--{target}",
        "amdhsa.version: [1, 2]",
        "...",
        ".end_amdgpu_metadata",
    ]
    return "\n".join(lines) + "\n"


@functools.cache
def _kept() -> dict[str, bytes]:
    if not KEPT.exists():
        return {}
    with zipfile.ZipFile(KEPT) as z:
        return {name: z.read(name) for name in z.namelist()}


def assemble(target: str, body: str, *args, strip: str = "-s", **fields) -> bytes:
    """The code object of ``assembly``'s file."""
    text = assembly(target, body, *args, **fields)
    key = hashlib.sha256(text.encode()).hexdigest()[:24] + strip.replace("-s", "")
    if key not in _kept():
        _kept()[key] = llvm(target, text, strip)
        KEPT.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(KEPT, "a", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.writestr(zipfile.ZipInfo(key), _kept()[key], zipfile.ZIP_DEFLATED)
    return _kept()[key]


def llvm(target: str, text: str, strip: str = "-s") -> bytes:
    """Has LLVM assemble and link a file. (HIP does not load a stripped one: ``-x`` is without the
    local labels.)"""
    with tempfile.TemporaryDirectory() as d:
        source, linked = Path(d) / "k.s", Path(d) / "k.co"
        source.write_text(text)
        flags = ["-triple=amdgcn-amd-amdhsa", f"-mcpu={target}", "-filetype=obj"]
        done = subprocess.run(
            ["llvm-mc", *flags, source, "-o", f"{linked}.o"], capture_output=True, text=True
        )
        if done.returncode:
            raise ValueError(done.stderr)
        subprocess.run(["ld.lld", "-shared", strip, f"{linked}.o", "-o", linked], check=True)
        return linked.read_bytes()


def symbols(file: bytes) -> dict:
    """Where each symbol's bytes are in an ELF file, and how many."""
    (at,), (n,) = struct.unpack_from("<Q", file, 40), struct.unpack_from("<H", file, 60)
    parts = [struct.unpack_from("<IIQQQQIIQQ", file, at + 64 * k) for k in range(n)]
    table = next(s for s in parts if s[1] == 11)
    names, out = parts[table[6]][4], {}
    for place in range(table[4], table[4] + table[5], 24):
        name, _, _, section, value, size = struct.unpack_from("<IBBHQQ", file, place)
        end = file.index(b"\0", names + name)
        if section:
            out[file[names + name : end].decode()] = (
                value - parts[section][3] + parts[section][4],
                size,
            )
    return out
