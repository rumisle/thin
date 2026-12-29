"""Writes tests/data/matrix.gz: what the matrix and dot units of real chips gave.

    uv run --with numpy tests/captures.py OUT [WAVES]     # so many waves of a capture, 0 for all

A capture is a line, `target waves given first rows instruction`, and for each wave the VGPRs from v0
on that it was given and those from `first` on that it left, a row of u32 a register.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HOME = Path.home()
RDNA = HOME / "work/amdgpu-matrix-model"  # RX 9070 XT: every matrix instruction
SCALAR = HOME / "work/amdgpu-isa-model"  # the same: v_dot2_f32_f16
MI300 = HOME / "scratch/scan2_hw"
MI355 = HOME / "work/thin-public/tests/data/emu/gfx950_captures.json.gz"
MOST = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def capture(target, text, given, left):
    """One capture; `text` names registers by what they hold: {a} {b} {c} {d}, .."""
    n = MOST or len(left)
    names, at = {}, 0
    for name, rows in given.items():
        at += -at % 2
        names[name] = f"v[{at}:{at + rows.shape[1] - 1}]" if rows.shape[1] > 1 else f"v{at}"
        names[f"{name}0"], at = at, at + rows.shape[1]
    rows = [np.zeros((len(left), at, left.shape[2]), np.uint32), left]
    for name, x in given.items():
        rows[0][:, names[f"{name}0"] : names[f"{name}0"] + x.shape[1]] = x
    into = names["c0"] if "{d}" not in text else at + at % 2
    names["d"] = f"v[{into}:{into + left.shape[1] - 1}]" if left.shape[1] > 1 else f"v{into}"
    head = f"{target} {len(left[:n])} {at} {into} {left.shape[1]} {text.format(**names)}\n"
    return head.encode() + np.concatenate([x[:n] for x in rows], 1).astype("<u4").tobytes()


def rows(x, lanes, count):
    """[wave][lane][register] as [wave][register][lane]."""
    return np.asarray(x).astype(np.uint32).reshape(-1, lanes, count).transpose(0, 2, 1)


def rdna_matrix():
    sys.path.insert(0, str(RDNA))
    from amdgpu_matrix_model import evidence

    for path in sorted((RDNA / "evidence").glob("*.mmbin")):
        file = evidence.read_matrix_file(path)
        spec, sparse = file.spec, "swmmac" in path.stem
        for chunk, a, b, c, index, d in evidence.iter_chunk_data(file):
            fields = [
                f" {name}:[{','.join(map(str, bits[: 2 if sparse or 'iu' in path.stem else 3]))}]"
                for name, bits in (("neg_lo", chunk.neg_lo), ("neg_hi", chunk.neg_hi))
                if any(bits)
            ]
            fields += [" clamp"] * bool(chunk.clamp) + [" index_key:1"] * bool(chunk.index_key)
            given = {"a": rows(a, 32, spec.a_dwords), "b": rows(b, 32, spec.b_dwords)}
            given["c"] = rows(c, 32, spec.cd_dwords)
            if sparse:
                given["i"] = rows(index, 32, 1)
            operands = "{c}, {a}, {b}, {i}" if sparse else "{d}, {a}, {b}, {c}"
            left = rows(d, 32, spec.cd_dwords)
            yield capture("gfx1201", f"{path.stem} {operands}{''.join(fields)}", given, left)


def rdna_dot():
    sys.path.insert(0, str(SCALAR / "tools"))
    from evidence_spec import gen_random_inputs

    raw = (SCALAR / "evidence-scale-r5/V_DOT2_F32_F16.isaev").read_bytes()
    size = int.from_bytes(raw[8:12], "little")
    words, at, meta = np.frombuffer(raw[12 + size :], np.uint32), 0, {}
    for line in raw[12 : 12 + size].decode().splitlines():
        if not line.startswith("chunk "):
            meta.update([line.split("=", 1)])
            continue
        _, _, kind, count, seed = line.split()
        count, n = int(count), int(meta["in_words"])
        if kind == "explicit":
            x, at = words[at : at + count * n], at + count * n
        else:
            x = np.array(gen_random_inputs(meta["kind"], count, n, int(seed)), np.uint32)
        x, d, at = rows(x, 32, n), rows(words[at : at + 2 * count], 32, 2), at + 2 * count
        on = (x[:, -1] == 0xFFFFFFFF).all(1)
        given = {"a": x[on, :1], "b": x[on, 1:2], "c": x[on, 2:3]}
        yield capture("gfx1201", "v_dot2_f32_f16 {d}, {a}, {b}, {c}", given, d[on][:, :1])


def mi300():
    x, y = np.load(MI300 / "sem/inputs.npz"), np.load(MI300 / "sem/gpu_out.npz")
    for name in sorted(k.removesuffix("/a") for k in x.files if re.match("v_(mfma|dot).*/a$", k)):
        count = [len(x[f"{name}/{k}"]) for k in "abc"]
        lanes = 64 * (len(np.ravel(y[name])) // 64 // 16) if "dot" in name else 64 * 256
        lanes = min(count) if "dot" in name else lanes
        given = {k: rows(x[f"{name}/{k}"], 64, count[i] // lanes) for i, k in enumerate("abc")}
        left = np.asarray(y[name]).astype(np.uint32).reshape(-1, lanes // 64, 64).transpose(1, 0, 2)
        operands = "{c}, {a}, {b}" if "dot2c" in name else "{d}, {a}, {b}, {c}"
        text = name.replace("_neglo", "")
        yield capture("gfx942", f"{text} {operands}{' neg_lo:[1,0,0]' * (text != name)}", given, left)
    x, y = np.load(MI300 / "probe3/inputs.npz"), np.load(MI300 / "probe3/gpu_out.npz")
    given = {k: rows(x[f"p_fp8_red2/{k}"], 64, 4 if k == "c" else 2) for k in "abc"}
    text = "v_mfma_f32_16x16x32_fp8_fp8 {d}, {a}, {b}, {c}"
    yield capture("gfx942", text, given, rows(y["p_fp8_red2"], 64, 4))


def mi355():
    for case in json.loads(gzip.decompress(MI355.read_bytes()))["cases"]:
        if not case["group"].startswith("matrix"):
            continue
        name, rest = case["text"].split(None, 1)
        operands = re.findall(r"v\[\d+:\d+\]|v\d+|\b0(?=[, ]|$)", rest)[: 6 if "scale" in name else 4]
        fields = re.findall(r"[a-z_]+:(?:\d|\[[^\]]*\])", rest)
        u32 = lambda x: np.frombuffer(base64.b64decode(x), "<u4").reshape(-1, 64)  # noqa: E731
        given = {}
        for key, operand in zip("abcst", operands[1:], strict=False):
            if operand != "0":
                first, *last = map(int, re.findall(r"\d+", operand))
                numbers = range(first, (last or [first])[0] + 1)
                given[key] = np.stack([u32(case["inputs"][str(n)]) for n in numbers], 1)
        text = "{d}, {a}, {b}, " + ("{c}" if "c" in given else "0") + ", {s}, {t}" * ("s" in given)
        text = f"{name} {text} {' '.join(fields)}"
        yield capture("gfx950", text, given, rows(u32(case["want"]).ravel(), 64, case["dwords"]))


if __name__ == "__main__":
    with gzip.GzipFile(sys.argv[1], "wb", mtime=0) as out:
        for one in (one for source in (rdna_matrix, rdna_dot, mi300, mi355) for one in source()):
            out.write(one)
