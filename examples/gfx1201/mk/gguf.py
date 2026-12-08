"""A GGUF file read in place: its metadata, and each tensor's raw blocks (a numpy memory map).

The format (version 2 and 3): a header (magic, version, tensor and key counts), the metadata's
key-value pairs, each tensor's info (name, dims with ne0 first, type, offset), then the data from
the next multiple of general.alignment (default 32). A quantized tensor comes back as its blocks'
bytes, a row of K weights a row of bytes, for the converters (gemm.convert) to read as they are.
"""

from __future__ import annotations

import numpy as np

from examples.gfx1201.gemm.formats.records import TYPES

# ggml's type numbers: the plain ones (numpy dtypes) and the block types by their GGUF name
PLAIN = {0: ("F32", np.float32), 1: ("F16", np.float16), 30: ("BF16", np.uint16)}
BLOCK = {
    2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 10: "q2_k", 11: "q3_k", 12: "q4_k",
    13: "q5_k", 14: "q6_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl",
    21: "iq3_s", 22: "iq2_s", 23: "iq4_xs", 29: "iq1_m", 35: "tq2_0", 39: "mxfp4",
}  # fmt: skip
# metadata value types: numpy scalar dtypes (8 string, 9 array apart)
SCALAR = {0: "u1", 1: "i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "u1", 10: "<u8"}
SCALAR |= {11: "<i8", 12: "<f8"}


class _Cursor:
    """Little-endian reads from a byte buffer."""

    def __init__(self, buf):
        self.buf, self.at = buf, 0

    def scalar(self, dt):
        v = np.frombuffer(self.buf, dt, 1, self.at)[0]
        self.at += np.dtype(dt).itemsize
        return v.item()

    def string(self):
        n = self.scalar("<u8")
        s = bytes(self.buf[self.at : self.at + n]).decode("utf-8", "replace")
        self.at += n
        return s

    def value(self, typ):
        if typ == 8:
            return self.string()
        if typ == 9:
            inner, n = self.scalar("<u4"), self.scalar("<u8")
            if inner in SCALAR:
                dt = np.dtype(SCALAR[inner])
                v = np.frombuffer(self.buf, dt, n, self.at)
                self.at += n * dt.itemsize
                return v
            return [self.value(inner) for _ in range(n)]
        return self.scalar(SCALAR[typ])


class Gguf:
    """A GGUF file: fields (key -> value) and tensors (name -> (type, ne0-first dims, offset))."""

    def __init__(self, path):
        self.data = np.memmap(path, np.uint8, mode="r")
        c = _Cursor(self.data)
        if bytes(self.data[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        c.at = 4
        version, n_tensors, n_kv = c.scalar("<u4"), c.scalar("<u8"), c.scalar("<u8")
        if version not in (2, 3):
            raise ValueError(f"{path}: GGUF version {version} (2 and 3 read)")
        self.fields = {}
        for _ in range(n_kv):
            key = c.string()
            self.fields[key] = c.value(c.scalar("<u4"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = c.string()
            dims = [c.scalar("<u8") for _ in range(c.scalar("<u4"))]
            typ, off = c.scalar("<u4"), c.scalar("<u8")
            self.tensors[name] = (typ, dims, off)
        align = int(self.fields.get("general.alignment", 32))
        self.start = -(-c.at // align) * align

    def field(self, key, default=None):
        """A metadata value (an array of one element: the element)."""
        v = self.fields.get(key, default)
        if isinstance(v, np.ndarray) and v.size == 1:
            return v[0].item()
        return v

    def info(self, name):
        """(type name, dims ne0 first)."""
        typ, dims, _ = self.tensors[name]
        return (PLAIN[typ][0] if typ in PLAIN else BLOCK[typ]), dims

    def raw(self, name):
        """A tensor as (type, array), in place.

        F32 / F16 / BF16 (as u16): values [.., K]; a block type: its blocks' uint8 bytes [..,
        rows][a row's bytes] (an expert tensor: [experts][rows][bytes]).
        """
        typ, dims, off = self.tensors[name]
        shape = dims[::-1]
        at = self.start + off
        if typ in PLAIN:
            tname, dt = PLAIN[typ]
            n = int(np.prod(shape))
            return tname, self.data[at : at + n * np.dtype(dt).itemsize].view(dt).reshape(shape)
        if typ not in BLOCK:
            raise ValueError(f"{name}: ggml type {typ} not read")
        fmt = BLOCK[typ]
        t = TYPES[fmt]
        row = shape[-1] // t.k * t.bytes
        rows = int(np.prod(shape[:-1]))
        return fmt, self.data[at : at + rows * row].reshape(*shape[:-1], row)

    def vocab(self):
        """The tokenizer's tokens."""
        return list(self.fields["tokenizer.ggml.tokens"])


def detokenize(vocab, toks):
    """GPT-2 byte-level BPE tokens to text."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:] + [256 + i for i in range(256) if i not in bs]
    bs += [i for i in range(256) if i not in bs]
    dec = {chr(c): b for b, c in zip(bs, cs, strict=True)}
    return b"".join(bytes(dec.get(ch, 32) for ch in vocab[t]) for t in toks).decode(
        "utf-8", "replace"
    )
