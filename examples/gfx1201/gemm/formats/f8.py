"""The f8 form's decoder: e4m3 (OCP e4m3fn) bytes with an f32 scale a row.

W8A16 fp8 and GGUF F8_E4M3: W's bytes made 16-bit for the 16-bit WMMA.
"""

from examples.gfx1201.gemm.epilogue import to_half
from thin.dsl import O, f32


class F8Decoder:
    """A kernel's decode of f8 codes: its constants, made once, and the steps of a lane's bytes."""

    def __init__(self, b, half: str = "f16"):
        self.b, self.bits, self.bf16 = b, 8, half == "bf16"
        self.m7f = b.s.u32(0x007F007F, name="m7f")
        self.m80 = b.s.u32(0x00800080, name="m80")

    def __call__(self, qs: list, s32, steps: int | None = None, hs=None) -> list:
        """f8: each step's 4 pairs (dwords 2 s and 2 s + 1, bytes in k order) of e4m3 x s32.

        f16: a byte's magnitude << 7 and sign << 8 is the f16 of e4m3 / 256, exactly (subnormals
        too); then one multiply by the pair (256 s, 256 s): s rounded once to f16 (to `half` per
        row), the product once. bf16: the byte as the bf16 of e4m3 / 2^120, made f32 (exact),
        times 2^120 s in f32 (exact), rounded once.
        """
        steps = steps or len(qs) // 2
        b, v = self.b, self.b.v
        out = []
        s32 = f32(s32)  # (the row's scale dword: an f32's bits)
        if not self.bf16:
            s256 = v.f32(s32 * 256.0, name="s256")
            (s2,) = to_half(b, [s256, s256], "f16")
            for st in range(steps):
                w = v.u32(n=4, name="w8")
                for i in range(4):
                    t = v.u32(name="t8")
                    sel = 0x0C030C02 if i & 1 else 0x0C010C00  # (bytes 2 (i % 2), + 1: halves)
                    b.emit(O.op("v_perm_b32", t, qs[2 * st + i // 2], qs[2 * st + i // 2], sel))
                    w[i] = ((t & self.m7f) << 7) | ((t & self.m80) << 8)
                for i in range(4):
                    b.emit(O.op("v_pk_mul_f16", w[i], w[i], s2))
                out.append(w)
            return out
        sx = v.f32(s32 * float(2.0**120), name="s120")
        for st in range(steps):
            vals = []
            for e in range(8):
                byte = v.u32((qs[2 * st + e // 4] >> 8 * (e % 4)) & 255, name="b8")
                bits = v.u32(((byte & 0x7F) << 20) | ((byte & 0x80) << 24), name="f8b")
                f = v.f32(f32(bits) * sx, name="f8v")
                vals.append(f)
            out.append(to_half(b, vals, "bf16"))
        return out
