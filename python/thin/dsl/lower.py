"""Formulas to instructions.

An operand here is as the record has it: ``(value, lo, n, mods)``, ``(name, mods)``, an int or a
float. ``dest`` is where a result goes. Whether an instruction exists or takes an operand is the
compiler's to say: this only picks instructions and puts constants and scalars where one
instruction can read them.
"""

from __future__ import annotations

import math

from thin.dsl.expr import M32, MIRROR, Expr, Tree, binary, by_lane, magic, mulhi, text, type_of
from thin.dsl.types import f32, f32x2, i32, u32, u64
from thin.errors import ExprError, fail

VCC, EXEC, M0 = ("vcc", 0), ("exec", 0), ("m0", 0)

ARITHMETIC = {
    # (operator, type): SALU, VALU, VALU with its two operands exchanged
    ("add", "int"): ("s.add.u32", "v.add.u32", "v.add.u32"),
    ("sub", "int"): ("s.sub.u32", "v.sub.u32", "v.subrev.u32"),
    ("mul", "int"): ("s.mul.i32", "v.mul.lo.u32", "v.mul.lo.u32"),
    ("and", "int"): ("s.and.b32", "v.and.b32", "v.and.b32"),
    ("or", "int"): ("s.or.b32", "v.or.b32", "v.or.b32"),
    ("xor", "int"): ("s.xor.b32", "v.xor.b32", "v.xor.b32"),
    ("shl", "int"): ("s.lshl.b32", None, "v.lshlrev.b32"),
    ("shr", "u32"): ("s.lshr.b32", None, "v.lshrrev.b32"),
    ("shr", "i32"): ("s.ashr.i32", None, "v.ashrrev.i32"),
    ("shr", "u64"): ("s.lshr.b64", None, "v.lshrrev.b64"),
    ("add", "f32"): (None, "v.add.f32", "v.add.f32"),
    ("sub", "f32"): (None, "v.sub.f32", "v.subrev.f32"),
    ("mul", "f32"): (None, "v.mul.f32", "v.mul.f32"),
    ("mul24", "u32"): ("s.mul.i32", "v.mul.u32.u24", "v.mul.u32.u24"),
    ("mad24", "u32"): (None, "v.mad.u32.u24", None),
    ("mulhi", "u32"): ("s.mul.hi.u32", "v.mul.hi.u32", "v.mul.hi.u32"),
    ("not", "int"): ("s.not.b32", "v.not.b32", None),
}
for _t in ("u32", "i32", "f32"):
    for _name in ("min", "max"):
        ARITHMETIC[_name, _t] = (f"s.{_name}.{_t}", *[f"v.{_name}.{_t}"] * 2)
    for _name in ("min3", "max3", "med3"):
        ARITHMETIC[_name, _t] = (None, f"v.{_name}.{_t}", None)

UNIT = {"add": 0, "sub": 0, "or": 0, "xor": 0, "shl": 0, "shr": 0, "mul": 1, "and": M32}
"""The right operand that leaves the left one as it is."""

NOTHING = Tree("", u32, "s", ())

SIGN_BIT = {1: ("v.xor.b32", 1 << 31), 2: ("v.and.b32", M32 >> 1), 3: ("v.or.b32", 1 << 31)}
"""A float's modifiers as instructions: negated, absolute, both."""

INLINE = {0.0, 0.5, 1.0, 2.0, 4.0, -0.5, -1.0, -2.0, -4.0}


def literal(c) -> bool:
    """Whether a constant takes the literal an instruction has at most one of."""
    if type(c) is float:
        return c not in INLINE or (c == 0 and math.copysign(1, c) < 0)
    return not -16 <= (c + (1 << 31)) % (1 << 32) - (1 << 31) <= 64


def constant(c, ty):
    """A constant as an operand of a type."""
    if ty is f32:
        if not math.isinf(c) and abs(c) > 3.4028235677973366e38:
            fail(ExprError, "bad-constant", f"{c} is past the largest f32")
        return float(c)
    if type(c) is float:
        if ty is not None:
            fail(ExprError, "bad-constant", f"{c} is a float where a {ty} is computed")
        return c
    bits = 32
    if ty is not None and ty.sort == "wide":
        bits = 64
        if not -(1 << 63) <= c < 1 << 64:
            fail(ExprError, "bad-constant", f"{text(c)} does not fit in 64 bits")
    if not -(1 << bits - 1) <= c < 1 << bits:
        c &= M32  # as the arithmetic of 32 bits does
    return c - (1 << bits) if c >= (1 << bits) - 16 else c


def half(r, k: int):
    """Dword ``k`` of a two-dword operand."""
    if type(r) is not tuple:
        return constant(r >> (32 * k) & M32, None)
    return (r[0], r[1] + k, 1, r[3]) if len(r) == 4 else (f"{r[0]}_{'hi' if k else 'lo'}", r[1])


def unchanged(x: Tree):
    """The operand ``x`` equals, if its operator does nothing."""
    unit = UNIT.get(x.op)
    if unit is None or x.type.sort not in ("int", "wide"):
        return None
    a, b = x.args
    if type(b) is int and (b & M32 if unit == M32 else b) == unit:
        return a
    if type(a) is int and x.op not in ("sub", "shl", "shr"):
        return b if (a & M32 if unit == M32 else a) == unit else None
    return None


def shifted(x):
    """``(y, k)`` if ``x`` is ``y << k``, k a constant or a formula."""
    if isinstance(x, Tree) and x.op in ("shl", "mul"):
        a, b = x.args
        if x.op == "shl":
            return a, b
        a, b = (b, a) if type(a) is int else (a, b)
        if type(b) is int and b > 0 and b & (b - 1) == 0:
            return a, b.bit_length() - 1
    return None


def reads(x, dest) -> bool:
    """Whether a formula reads the value ``dest`` is in."""
    if isinstance(x, Tree):
        return any(reads(a, dest) for a in x.args)
    return isinstance(x, Expr) and x.reg[0] == dest[0]


class Lowering:
    """The lowering half of a Builder; it uses the Builder's ``ins`` and ``temp``."""

    def in_file(self, r) -> str:
        """The register file of an operand; named registers are scalars."""
        return self.values[r[0]][0] if len(r) == 4 else "s"

    def _vector(self, x) -> bool:
        return type(x) is tuple and len(x) == 4 and self.values[x[0]][0] != "s"

    # --- Operands

    def operand(self, x, ty=None):
        """Where a formula's value can be read; a float's sign may be a modifier."""
        if not isinstance(x, Expr):
            return constant(x, ty)
        if not isinstance(x, Tree):
            return x.reg
        if x.op in ("neg", "abs"):
            r = self.operand(x.args[0], x.type)
            if type(r) is not tuple:
                return -r if x.op == "neg" else abs(r)
            return (*r[:3], r[3] ^ 1 if x.op == "neg" else 2)
        if x.op == "cast":
            if type_of(x.args[0]).sort == "lanes":
                return self.lane_mask(x.args[0])
            return self.plain(x.args[0], type_of(x.args[0]) or x.type)
        kept = unchanged(x)
        return self.lower(x) if kept is None else self.operand(kept, x.type)

    def plain(self, x, ty=None):
        """``operand`` with no modifier: for instructions that take none."""
        signed = isinstance(x, Tree) and x.op in ("neg", "abs")
        return self.lower(x) if signed else self.operand(x, ty)

    def whole(self, r, ty, most=64):
        """An operand of ``ty``, in registers if it is a 64-bit constant past ``most``.

        A literal is 32 bits, the same signed or not up to 2^31 - 1. The emulator does not run one
        in a vector instruction's 64-bit operand.
        """
        wide = type(r) is int and ty.dwords == 2 and not -16 <= r <= most
        return self.mov(self.temp("s", 2), r) if wide else r

    def copy(self, x, file: str):
        """A temporary holding an operand."""
        n = x[2] if type(x) is tuple and len(x) == 4 else 1
        return self.mov(self.temp(file, n), x)

    def mov(self, dest, x):
        """Writes an operand into ``dest``."""
        if x == dest:
            return dest
        to = self.in_file(dest)
        two = dest[2] == 2 if len(dest) == 4 else dest in (VCC, EXEC) and self.target.wave == 64
        if two and (to != "s" or (type(x) is int and not -16 <= x < 1 << 31)):
            self.mov(half(dest, 0), half(x, 0))
            self.mov(half(dest, 1), half(x, 1))
            return dest
        from_ = self.in_file(x) if type(x) is tuple else None
        if to == "s":
            op = "s.mov.b64" if two else "s.mov.b32"
        elif to == "v":
            op = "v.accvgpr.read.b32" if from_ == "a" else "v.mov.b32"
        elif from_ == "a":
            op = "v.accvgpr.mov.b32"
        else:
            op = "v.accvgpr.write.b32"
            if from_ == "s" or (from_ is None and literal(x)):
                x = self.copy(x, "v")
        self.ins(op, (dest, x))
        return dest

    # --- Where an instruction can read its sources

    def valu(self, op, dest, srcs, swapped=None, *, fields=None, out=(), carry=()):
        """A VALU instruction: ``dest, *out, *srcs, *carry``.

        It reads ``constant_bus`` SGPRs and literals at most, ``carry`` among them, and one literal;
        where long encodings hold none, only as the first source of a short one.
        """
        if op is None or (swapped and not self._vector(srcs[1]) and self._vector(srcs[0])):
            op, srcs = swapped, srcs[::-1]
        srcs, seen = list(srcs), [c[:-1] for c in carry]
        room, one = self.target.constant_bus, False
        for k, x in enumerate(srcs):
            if self._vector(x):
                continue
            if type(x) is tuple:
                key, fits = x[:-1], True
            elif literal(x):
                key = x
                fits = not one and (
                    self.target.vop3_literal
                    or (
                        k == 0
                        and op.replace("_", ".") in self.target.short_literal
                        and not fields
                        and all(self._vector(s) and not s[3] for s in srcs[1:])
                        and (dest == VCC or self._vector(dest))
                    )
                )
            else:
                continue
            if key in seen:
                continue
            if fits and len(seen) < room:
                seen.append(key)
                one = one or type(x) is not tuple
                continue
            if type(x) is tuple:
                srcs[k] = (*self.copy((*x[:-1], 0), "v")[:-1], x[-1])
            else:
                srcs[k] = self.copy(x, "s" if len(seen) < room else "v")
                seen.append(srcs[k][:-1])
        self.ins(op, (dest, *out, *srcs, *carry), fields)
        return dest

    def salu(self, op, dest, srcs):
        """A SALU instruction, a second literal put in a register first."""
        a, b = srcs[0], srcs[-1]
        if type(a) is not tuple and type(b) is not tuple and a != b and literal(a) and literal(b):
            srcs = [*srcs[:-1], self.copy(b, "s")]
        self.ins(op, (*(() if dest is None else (dest,)), *srcs))
        return dest

    # --- Formulas

    def lower(self, x, dest=None, ty=None):
        """Computes a formula into ``dest``, or a temporary; returns where it is."""
        cast = isinstance(x, Tree) and x.op == "cast"
        if cast and dest and self.in_file(dest) == x.file and isinstance(x.args[0], Tree):
            return self.lower(x.args[0], dest)
        if cast or not isinstance(x, Tree):
            r = self.operand(x, ty)
            return r if dest is None else self.mov(dest, r)
        if dest is None:
            dest = self.temp(x.file, x.type.dwords or self.mask_type.dwords)
        elif self.in_file(dest) != x.file and x.type.sort != "lanes":
            return self.mov(dest, self.lower(x))
        kept = unchanged(x)
        if kept is not None:
            return self.lower(kept, dest, x.type)
        if x.type.sort == "lanes":
            return self.mask(x, dest)
        special = getattr(self, "_" + x.op, None)
        if special is not None:
            special(x, dest)
        elif x.type.sort == "wide" and x.op in ("add", "sub"):
            self._wide(x, dest)
        elif x.type is f32x2:
            self._packed(x, dest)
        elif x.type.sort != "int" or not self._fused(x, dest):
            self._arithmetic(x, dest)
        return dest

    def _arithmetic(self, x, dest):
        t = x.type
        row = ARITHMETIC.get((x.op, t.name)) or ARITHMETIC[x.op, "int"]
        amount = x.op == "shr" and t is u64
        srcs = [self.operand(a, u32 if amount and k else t) for k, a in enumerate(x.args)]
        if x.file == "s":
            self.salu(row[0], dest, srcs)
        else:
            self.valu(row[1], dest, srcs, row[2])

    def _fused(self, x, dest) -> bool:
        """The rewrites of integer formulas: one instruction for two, all exact."""
        op, scalar = x.op, x.file == "s"
        a, b = x.args[0], x.args[-1]
        inner = a if isinstance(a, Tree) and type(a.args[-1]) is int else NOTHING
        if op in ("add", "sub") and type(b) is int and inner.op in ("add", "sub"):
            c = (inner.args[1] if inner.op == "add" else -inner.args[1]) + (
                b if op == "add" else -b
            )
            c = (c + (1 << 31)) % (1 << 32) - (1 << 31)
            self.lower(binary("add" if c >= 0 else "sub", inner.args[0], abs(c)), dest)
            return True
        if op == "mul" and (s := shifted(x)):
            self.lower(binary("shl", *s), dest)
            return True
        if op in ("add", "or"):
            for y, s in ((a, shifted(b)), (b, shifted(a))):
                if s and not scalar:
                    fused = "v.lshl.add.u32" if op == "add" else "v.lshl.or.b32"
                    srcs = [self.operand(s[0], x.type), self.operand(s[1], u32)]
                    self.valu(fused, dest, [*srcs, self.operand(y, x.type)])
                    return True
                if s and op == "add" and type(s[1]) is int and 1 <= s[1] <= 4:
                    srcs = [self.operand(s[0], x.type), self.operand(y, x.type)]
                    self.salu(f"s.lshl{s[1]}.add.u32", dest, srcs)
                    return True
        if op == "and" and type(b) is int and inner.op == "shr":
            low, width = inner.args[1], b.bit_length()
            if b > 0 and b & (b + 1) == 0 and low >= 0 and low + width <= 32:
                y = self.operand(inner.args[0], x.type)
                if scalar:
                    self.salu("s.bfe.u32", dest, [y, low | width << 16])
                else:
                    self.valu("v.bfe.u32", dest, [y, low, width])
                return True
        return False

    def _wide(self, x, dest):
        """A 64-bit add or subtract: the low dwords, then the high ones with the carry."""
        a, b = x.args
        if (type_of(a) or x.type).sort != "wide":
            a, b = b, a
        p, q, t = self.operand(a, u64), self.operand(b, u64), type_of(b)
        if t is None or t.sort == "wide":
            low, high = half(q, 0), half(q, 1)
        elif t is i32:
            low, high = q, self.lower(b >> 31)
        else:
            low, high = q, 0
        parts = [half(p, 0), low], [half(p, 1), high]
        add = x.op == "add"
        if x.file == "s":
            self.salu("s.add.u32" if add else "s.sub.u32", half(dest, 0), parts[0])
            self.salu("s.addc.u32" if add else "s.subb.u32", half(dest, 1), parts[1])
            return
        ops = ("v.add.co.u32", "v.addc.co.u32") if add else ("v.sub.co.u32", "v.subb.co.u32")
        back = ops if add else ("v.subrev.co.u32", "v.subbrev.co.u32")
        self.valu(ops[0], half(dest, 0), parts[0], back[0], out=(VCC,))
        self.valu(ops[1], half(dest, 1), parts[1], back[1], out=(VCC,), carry=(VCC,))

    def _mul_wide(self, x, dest):
        to = self.temp(x.file, 2) if any(reads(a, dest) for a in x.args) else dest
        srcs = [self.operand(a, u32) for a in x.args]
        for k, op in enumerate(("mul", "mulhi")):
            scalar, vector, back = ARITHMETIC.get((op, "u32")) or ARITHMETIC[op, "int"]
            if x.file == "s":
                self.salu(scalar, half(to, k), srcs)
            else:
                self.valu(vector, half(to, k), srcs, back)
        self.mov(dest, to)

    def _div(self, x, dest):
        n, by = x.args
        if type(by) is int:
            if by & (by - 1) == 0:
                self.lower(binary("shr", n, by.bit_length() - 1), dest)
                return
            m, s, short = magic(by)
            if short:
                self.lower(mulhi(n, m) >> s, dest)
                return
            n = self.let(n)
            q = self.let(mulhi(n, m))
            self.lower((((n - q) >> 1) + q) >> (s - 1), dest)
            return
        # The multiplier has 33 bits, the top one implied: (n * m >> 32) + n, shifted as 64 bits.
        n = self.let(n)
        total = self.files[x.file].u64()
        self.lower(mulhi(n, by.mul), total.lo.reg)
        self.mov(total.hi.reg, 0)
        q = self.let(Tree("shr", u64, x.file, (total + n, by.shr)))
        self.mov(dest, q.lo.reg)

    def _mod(self, x, dest):
        n, by = x.args
        if type(by) is int and by & (by - 1) == 0:
            self.lower(binary("and", n, by - 1), dest)
            return
        n = self.let(n)
        self.lower(n - self.let(n // by) * by, dest)

    def _select(self, x, dest):
        c, a, b = x.args
        srcs = [self.plain(b, x.type), self.plain(a, x.type)]
        two = x.type.dwords == 2
        if x.file == "s":
            srcs = [self.whole(s, x.type, M32 >> 1) for s in srcs]
            self.scc(c)
            self.salu("s.cselect.b64" if two else "s.cselect.b32", dest, srcs[::-1])
            return
        m = self.lane_mask(c, VCC)
        for k in range(x.type.dwords):
            to, parts = (half(dest, k), [half(s, k) for s in srcs]) if two else (dest, srcs)
            self.valu("v.cndmask.b32", to, parts, carry=(m,))

    def _neg(self, x, dest):
        r = self.operand(x)
        if type(r) is not tuple or not r[3]:
            self.mov(dest, r)
            return
        op, bits = SIGN_BIT[r[3]]
        for to, y in [(dest, r)] if dest[2] == 1 else [(half(dest, k), half(r, k)) for k in (0, 1)]:
            self.valu(op, to, [bits, (*y[:3], 0)], op)

    _abs = _neg

    def _packed(self, x, dest):
        srcs = [self.operand(a) for a in x.args]
        flip = [r[3] & 1 for r in srcs]
        if x.op == "sub":
            flip[1] ^= 1
        op = "add" if x.op == "sub" else x.op
        fields = {"neg_lo": flip, "neg_hi": flip} if any(flip) else None
        self.ins(f"v.pk.{op}.f32", (dest, *((*r[:3], 0) for r in srcs)), fields)

    def _pair(self, x, dest):
        a, b = x.args
        late = self.lower(b) if reads(b, dest) else None
        self.lower(a, half(dest, 0), f32)
        self.lower(b, half(dest, 1), f32) if late is None else self.mov(half(dest, 1), late)

    def _op(self, x, dest):
        _, name, fields = x.val
        srcs = [self.operand(a) for a in x.args]
        if x.file == "v" and not fields:
            self.valu(name, dest, srcs)
        else:
            self.ins(name, (dest, *srcs), fields or None)

    def _pack2(self, x, dest):
        a, b, into = x.args
        self._into_itself(into, dest, x, "the dword's other half stays")
        op, at = x.val
        fields = {"op_sel": [0, 0, at]} if at else None
        self.valu(op, dest, [self.operand(a, f32), self.operand(b, f32)], fields=fields)

    def _into_itself(self, x, dest, whole, why):
        if not isinstance(x, Expr) or isinstance(x, Tree) or x.reg != dest:
            fail(
                ExprError,
                "not-in-place",
                f"`{text(whole)}` is written into another value than `{text(x)}`",
                notes=[why],
                help=[f"{text(x)}[...] = {text(whole)}"],
            )

    # --- Lanes

    def _popcount(self, x, dest):
        (a,) = x.args
        if (type_of(a) or u32).sort == "lanes":
            self.salu(f"s.bcnt1.i32.b{self.target.wave}", dest, [self.lane_mask(a, VCC)])
        elif x.file == "s":
            self.salu("s.bcnt1.i32.b32", dest, [self.operand(a, u32)])
        else:
            self.valu("v.bcnt.u32.b32", dest, [self.operand(a, u32), 0])

    def _first(self, x, dest):
        self.salu(f"s.ff1.i32.b{self.target.wave}", dest, [self.lane_mask(x.args[0], VCC)])

    def _first_lane(self, x, dest):
        r = self.plain(x.args[0], x.type)
        if self._vector(r):
            self.ins("v.readfirstlane.b32", (dest, r))
        else:
            self.mov(dest, r)

    def _lane_read(self, x, dest):
        a, k = x.args
        self.ins("v.readlane.b32", (dest, self.plain(a, x.type), self.operand(k, u32)))

    def _lane_write(self, x, dest):
        into, k, s = x.args
        self._into_itself(into, dest, x, "the other lanes stay")
        k, s = self.operand(k, u32), self.plain(s, x.type)
        spent = type(s) is tuple or literal(s)
        if type(k) is tuple and spent and s != k and self.target.constant_bus < 2:
            k = self.mov(M0, k)
        self.ins("v.writelane.b32", (dest, s, k))

    def _rank(self, x, dest):
        self._below(dest, self.lane_mask(x.args[0]), self.operand(x.args[1], u32))

    def _below(self, dest, m, base):
        """In each lane, ``base`` and the lanes below it in the mask ``m``."""
        if self.target.wave == 64:
            base = self.valu("v.mbcnt.lo.u32.b32", self.temp("v"), [half(m, 0), base])
            return self.valu("v.mbcnt.hi.u32.b32", dest, [half(m, 1), base])
        return self.valu("v.mbcnt.lo.u32.b32", dest, [m, base])

    def _from_lane(self, dest, address, x):
        """Each lane reads ``x`` of the lane whose number times 4 is ``address``."""
        self.ins("ds.bpermute.b32", (dest, address, x), None, {"auto": True})
        return dest

    def _shuffle(self, x, dest):
        a = self.plain(x.args[0], x.type)
        a = a if self._vector(a) else self.copy(a, "v")
        self._from_lane(dest, self.lower(x.args[1] << 2, self.temp("v")), a)

    def _across(self, x, dest):
        how, lanes = x.val
        self._fits_wave(x, lanes)
        op = f"v.{how}.{x.type}"
        a = self.plain(x.args[0], x.type)
        a = a if self._vector(a) else self.copy(a, "v")
        steps = "quad_perm:[1,0,3,2]", "quad_perm:[2,3,0,1]", "row_half_mirror", "row_mirror"
        for step in steps[: lanes.bit_length() - 1]:
            self.ins(op + ".dpp", (dest, a, a), {"dpp": step, "row_mask": 15, "bank_mask": 15})
            a = dest
        if lanes == 32 == self.target.wave:
            t = self.temp("v")
            low, high = self.copy(0x7654_3210, "s"), self.copy(0xFEDC_BA98, "s")
            self.ins("v.permlanex16.b32", (t, dest, low, high))
            self.valu(op, dest, [dest, t], op)
        elif lanes >= 32:
            lane = self._below(self.temp("v"), -1, 0)
            here = self.valu("v.lshlrev.b32", self.temp("v"), [2, lane])
            for far in (64, 128)[: lanes // 32]:
                there = self.valu("v.xor.b32", self.temp("v"), [far, here])
                self.valu(op, dest, [dest, self._from_lane(self.temp("v"), there, dest)], op)

    def _scan(self, x, dest):
        how, lanes = x.val
        wave = self.target.wave
        self._fits_wave(x, lanes)
        op = f"v.{how}.{x.type}"
        self.mov(dest, self.plain(x.args[0], x.type))
        for k in (1, 2, 4, 8):
            fields = {"dpp": f"row_shr:{k}", "row_mask": 15, "bank_mask": 15}
            self.ins(op + ".dpp", (dest, dest, dest), fields)
        # Rows of 16 lanes are done. Each later row of a group adds the last lane of the row before.
        for row in range(1, wave // 16):
            if row % (lanes // 16):
                last = self.temp("s")
                self.ins("v.readlane.b32", (last, dest, 16 * row - 1))
                more = self.valu(op, self.temp("v"), [dest, last], op)
                m = self.mov(self.temp("s", self.mask_type.dwords), 0xFFFF << 16 * row)
                self.valu("v.cndmask.b32", dest, [dest, more], carry=(m,))

    def _fits_wave(self, x, lanes):
        if lanes > self.target.wave:
            wave = f"a wave of {self.target.name} has {self.target.wave}"
            fail(ExprError, "too-many-lanes", f"`{text(x)}` is over {lanes} lanes: {wave}")

    # --- Conditions

    def lane_mask(self, c, scratch=None):
        """A register with a bit for each lane where ``c`` holds."""
        if not isinstance(c, Tree):
            return c.reg
        return self.mask(c, scratch or self.temp("s", self.mask_type.dwords))

    def mask(self, c, dest):
        """Writes the lanes where ``c`` holds into ``dest``."""
        b = f"b{self.target.wave}"
        if not isinstance(c, Tree):
            return self.mov(dest, c.reg)
        if c.op == "not":
            return self.salu(f"s.andn2.{b}", dest, [EXEC, self.lane_mask(c.args[0])])
        if c.op in ("and", "or", "xor"):
            x = self.lane_mask(c.args[0])
            return self.salu(f"s.{c.op}.{b}", dest, [x, self.lane_mask(c.args[1], VCC)])
        if not by_lane(c):
            self.scc(c)
            return self.salu(f"s.cselect.{b}", dest, [-1, 0])
        t, negated = c.val
        a, b = (self.whole(self.operand(x, t), t) for x in c.args)

        def named(op):
            if t is f32:
                op = {"eq": "neq", "ne": "eq"}.get(op, "n" + op) if negated else op
                op = "neq" if op == "ne" else op
            return f"v.cmp.{op}.{t}"

        return self.valu(named(c.op), dest, [a, b], named(MIRROR[c.op]))

    def scc(self, c):
        """Sets SCC to a condition the whole wave shares."""
        if not isinstance(c, Tree) or c.file != "s" or c.op not in (*MIRROR, "any", "all"):
            fail(
                ExprError,
                "lane-condition",
                f"`{text(c)}` differs from lane to lane, and a branch takes the whole wave",
                help=[
                    "to run a block in the lanes where it holds: with b.lanes(c)",
                    "to branch on it: any(c) or all(c)",
                ],
            )
        a, b = c.args[0], c.args[-1]
        if c.op in ("any", "all"):
            m = self.lane_mask(a, VCC)
            name, to = ("lg", 0) if c.op == "any" else ("eq", EXEC)
            self.salu(f"s.cmp.{name}.u{self.target.wave}", None, [m, to])
            return
        bit = type(b) is int and b == 0 and isinstance(a, Tree) and a.op == "and" and a.args[1]
        if type(bit) is int and bit > 0 and bit & (bit - 1) == 0 and c.op in ("eq", "ne"):
            srcs = [self.operand(a.args[0], u32), bit.bit_length() - 1]
            self.salu("s.bitcmp0.b32" if c.op == "eq" else "s.bitcmp1.b32", None, srcs)
            return
        t = c.val[0]
        name = "lg" if c.op == "ne" else c.op
        if t.dwords == 2 and c.op not in ("eq", "ne"):
            fail(
                ExprError,
                "no-scalar-order",
                f"`{text(c)}`: 64 bits in SGPRs compare with == and != alone",
                help=["order them in the lanes, V.u64(a) < b, and branch on any(..) of that"],
            )
        srcs = [self.whole(self.operand(x, t), t, M32 >> 1) for x in (a, b)]
        self.salu(f"s.cmp.{name}.{t}", None, srcs)
