"""SQ thread trace (SQTT) decoding.

The RDNA 4 packet stream, and its instruction tokens mapped to a kernel's instructions, one record
per traced wave.

The packet formats and the decoding state machine are ported from tinygrad's
tinygrad/renderer/amd/sqtt.py (decode, map_insts), under its license:

    Copyright (c) 2024, the tiny corp

    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files (the "Software"), to deal in the Software
    without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
    to whom the Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
    INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
    PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
    FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

The stream is nibbles; a packet's first byte names its type (the most specific encoding that
matches), the type its length in nibbles and the bits of its time delta. Only the RDNA 4
layout (layout header 4) is decoded here; another layout is a table of the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["Packet", "TracedWave", "decode", "waves"]


@dataclass(frozen=True)
class Kind:
    """A packet type.

    Its encoding (bits hi..lo == value), its fields (name: (hi, lo)), its time delta's field, and
    its length in nibbles.
    """

    name: str
    encoding: tuple
    fields: dict
    delta: tuple | None
    nibbles: int = 0

    def __post_init__(self):
        his = [hi for hi, _ in self.fields.values()] + ([self.delta[0]] if self.delta else [])
        object.__setattr__(self, "nibbles", (max(his, default=self.encoding[0]) + 4) // 4)

    def matches(self, byte: int) -> bool:
        hi, lo, value = self.encoding
        mask = (1 << (hi - lo + 1)) - 1
        return (byte >> lo) & mask == value

    @property
    def specificity(self) -> int:
        return self.encoding[0] - self.encoding[1] + 1


def _k(name, enc, delta, **fields) -> Kind:
    return Kind(name, enc, fields, delta)


# The RDNA 4 (layout 4) packet types; padding is a field named _pad. Units of `delta`: clocks.
RDNA4 = [
    _k("VALUINST", (2, 0, 0b011), (5, 3), flag=(6, 6), wave=(11, 7)),
    _k("VMEMEXEC", (3, 0, 0b1111), (5, 4), src=(7, 6)),
    _k("ALUEXEC", (3, 0, 0b1110), (5, 4), src=(7, 6)),
    _k("IMMEDIATE", (3, 0, 0b1101), (6, 4), wave=(11, 7)),
    _k("IMMEDIATE_MASK", (4, 0, 0b00100), (7, 5), mask=(23, 8)),
    _k("WAVERDY", (4, 0, 0b10100), (7, 5), mask=(23, 8)),
    _k("TS_DELTA_S8_W3", (6, 0, 0b0100001), (10, 8), _pad=(71, 11)),
    _k("WAVEEND", (4, 0, 0b10101), (7, 5), sa=(8, 8), simd=(10, 9), wgp=(14, 11), wave=(19, 15)),
    _k(
        "WAVESTART",
        (4, 0, 0b01100),
        (6, 5),
        sa=(7, 7),
        simd=(9, 8),
        wgp=(13, 10),
        wave=(19, 15),
        id7=(31, 20),
    ),
    _k("TS_DELTA_S5_W2", (4, 0, 0b11100), (6, 5), _pad=(39, 7)),
    _k("WAVEALLOC", (4, 0, 0b00101), (7, 5), _pad=(23, 8)),
    _k("TS_DELTA_S5_W3", (4, 0, 0b00110), (9, 7), _pad=(55, 10)),
    _k("PERF", (4, 0, 0b10110), (9, 7), arg=(31, 10)),
    _k("UTILCTR", (6, 0, 0b0110001), (8, 7), ctr=(47, 9)),
    _k("TS_DELTA_SHORT", (3, 0, 0b1000), (7, 4)),
    _k("NOP", (3, 0, 0b0000), None, _pad=(3, 0)),
    _k("TS_WAVE_STATE", (6, 0, 0b1010001), (15, 7), coarse=(23, 16)),
    _k("EVENT", (7, 0, 0b01100001), (10, 8), event=(23, 11)),
    _k("EVENT_BIG", (7, 0, 0b11100001), (10, 8), event=(31, 11)),
    _k("REG", (3, 0, 0b1001), (6, 4), slot=(9, 7), hi_byte=(15, 8), subop=(31, 16), val32=(63, 32)),
    _k("SNAPSHOT", (6, 0, 0b1110001), (9, 7), snap=(63, 10)),
    _k("TS_DELTA_OR_MARK", (6, 0, 0b0000001), (63, 12), rt=(7, 7), pl=(8, 8), tl=(9, 9)),
    _k("LAYOUT_HEADER", (6, 0, 0b0010001), None, layout=(12, 7), simd=(14, 13), _pad=(63, 60)),
    _k("INST", (2, 0, 0b010), (5, 3), w64h=(6, 6), wave=(11, 7), op=(19, 12)),
]


def _table(kinds: list[Kind]) -> list[Kind]:
    """Byte → its packet type: the most specific encoding that matches it, NOP last."""
    order = sorted(kinds, key=lambda k: (-k.specificity, k.name == "NOP"))
    nop = next(k for k in kinds if k.name == "NOP")
    return [next((k for k in order if k.matches(b)), nop) for b in range(256)]


TABLE_RDNA4 = _table(RDNA4)


@dataclass(frozen=True)
class Packet:
    """A decoded packet: its type, time (clocks since the stream's start) and fields."""

    kind: str
    time: int
    fields: dict = field(default_factory=dict)

    def __getattr__(self, name):
        try:
            return self.fields[name]
        except KeyError:
            raise AttributeError(name) from None


def decode(data: bytes) -> list[Packet]:
    """The packets of one shader engine's trace bytes (RDNA 4 layout)."""
    total, at, time, out = 2 * len(data), 0, 0, []
    table = TABLE_RDNA4
    first = True
    while at + 2 <= total:
        byte_at = at >> 1
        raw = int.from_bytes(data[byte_at : byte_at + 9], "little") >> (4 * (at & 1))
        kind = table[raw & 0xFF]
        if at + kind.nibbles > total:
            break
        raw &= (1 << 64) - 1
        values = {
            n: (raw >> lo) & ((1 << (hi - lo + 1)) - 1)
            for n, (hi, lo) in kind.fields.items()
            if n != "_pad"
        }
        if first:
            if kind.name != "LAYOUT_HEADER" or values["layout"] != 4:
                found = values.get("layout") if kind.name == "LAYOUT_HEADER" else kind.name
                raise ValueError(f"a thread trace of layout {found}: only RDNA 4's (4) is decoded")
            first = False
        if kind.delta:
            hi, lo = kind.delta
            delta = (raw >> lo) & ((1 << (hi - lo + 1)) - 1)
            if kind.name == "TS_DELTA_OR_MARK" and values["rt"] and not values["pl"]:
                delta = 0  # a marker, no time
            elif kind.name == "TS_DELTA_SHORT":
                delta += 4
            time += delta
        if kind.name not in ("NOP", "TS_DELTA_SHORT"):
            out.append(Packet(kind.name, time, values))
        at += kind.nibbles
    return out


# Instruction tokens to instructions.

JUMP, JUMP_NO = 0x3, 0x4
"""INST ops of a branch: taken, not taken."""
OTHER_SIMD = frozenset([*range(0x50, 0x5A), *range(0xBC, 0xDE), 0x77, 0x78])
"""INST ops of memory instructions another SIMD issued: not this SIMD's instructions."""


@dataclass
class TracedWave:
    """One traced wave.

    Its shader engine, SIMD and slot, and each instruction it issued with a token: (issue time,
    instruction index).
    """

    se: int
    simd: int
    slot: int
    issued: list = field(default_factory=list)


def waves(packets: list[Packet], program, se: int = 0, untraced=()) -> list[TracedWave]:
    """The traced SIMD's waves (on WGP 0 of array 0, the traced one) of a decoded trace.

    ``program`` gives the kernel's instructions: ``starts`` (each one's address, in order, the
    first the entry), ``mnemonics``, and ``branch_target(i)`` (the index a taken branch goes
    to). An instruction whose mnemonic starts with one of ``untraced`` has no token: the wave
    passes it.
    """
    simd, at, live, done = 0, {}, {}, []
    starts, mnemonics = program.starts, program.mnemonics

    def advance(key, taken=None):
        i = at[key]
        while mnemonics[i].startswith(untraced):
            i += 1
        at[key] = program.branch_target(i) if taken else i + 1
        return i

    for p in packets:
        k = p.kind
        if k == "LAYOUT_HEADER":
            simd = p.simd
        elif k in ("WAVESTART", "WAVEEND"):
            if p.wgp or p.sa:
                continue
            key = (p.simd, p.wave)
            if k == "WAVESTART":
                if key in at:
                    raise ValueError(f"SE{se}: wave slot {key} started twice without an end")
                at[key] = 0
                if p.simd == simd:
                    live[key] = TracedWave(se, p.simd, p.wave)
            else:
                i = at.pop(key, None)
                w = live.pop(key, None)
                if w is not None and i is not None:
                    while i < len(mnemonics) and mnemonics[i].startswith(untraced):
                        i += 1
                    w.issued.append((p.time, i))
                    done.append(w)
        elif k == "IMMEDIATE_MASK":
            for slot in range(16):
                if p.mask >> slot & 1 and (simd, slot) in live:
                    live[simd, slot].issued.append((p.time, advance((simd, slot))))
        elif k in ("VALUINST", "IMMEDIATE", "INST"):
            if k == "INST" and p.op in OTHER_SIMD:
                continue
            key = (simd, p.wave)
            if key not in live:
                continue
            taken = k == "INST" and p.op == JUMP
            i = advance(key, taken)
            if "branch" in mnemonics[i] and not (k == "INST" and p.op in (JUMP, JUMP_NO)):
                raise ValueError(f"SE{se}: {mnemonics[i]} at {starts[i]:#x} without a JUMP token")
            live[key].issued.append((p.time, i))
    return done
