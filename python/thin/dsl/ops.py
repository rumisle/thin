"""``O``: instructions, written out or by what they do to memory."""

from __future__ import annotations

from thin.dsl.expr import Expr, Named, Tree, text
from thin.dsl.lds import Address, Region, access, dma, split_buffer, split_global, split_scalar
from thin.errors import ExprError, FormError, fail


class Counter(str):
    """A counter of memory operations in flight, or a group of them, for ``b.wait``."""

    __slots__ = ()


VM, LGKM = Counter("vm"), Counter("lgkm")


class Ins:
    """An instruction not yet emitted.

    ``late(b, ins)``, if any, puts its address into registers and fields when it is.
    """

    __slots__ = ("abl", "args", "comment", "extra", "fields", "late", "op")

    def __init__(self, op, args, fields, comment="", tag=(), abl=(), late=None):
        self.op, self.args, self.comment, self.abl, self.late = op, args, comment, abl, late
        self.fields = {k: v for k, v in fields.items() if v not in (None, False, "", ())} or None
        self.extra = {"tag": repr(tag)} if tag else None


def _number(x: str):
    for read in (lambda: int(x, 0), lambda: float(x)):
        try:
            return read()
        except ValueError:
            pass
    return None


def operand(x):
    """An operand as the record has it; an LDS address stays one until it is emitted."""
    if type(x) in (int, float, tuple, Address):
        return x
    if isinstance(x, Tree):
        fail(
            ExprError,
            "formula-operand",
            f"`{text(x)}` is a formula, and an instruction reads registers",
            help=[f"write it into a value first: V.u32({text(x)})"],
        )
    if isinstance(x, Expr):
        return x.reg
    if isinstance(x, Region):
        return x + 0
    if isinstance(x, str):
        n = _number(x)
        return (x, 0) if n is None else n
    fail(
        FormError,
        "not-an-operand",
        f"{x!r} is no operand: a value, a named register, a number, or a label's name",
    )


def _bits(data, bytes, signed=False, load=False) -> str:
    if bytes is None:
        return f"b{32 * data.reg[2]}"
    return f"{'b' if bytes > 2 or not load else 'i' if signed else 'u'}{8 * bytes}"


class Maker:
    """Makes instructions; ``b.emit`` emits them."""

    VCC, EXEC, SCC, M0, NULL = (Named(n) for n in ("vcc", "exec", "scc", "m0", "null"))
    VCC_LO, VCC_HI, EXEC_LO, EXEC_HI = (
        Named(n) for n in ("vcc_lo", "vcc_hi", "exec_lo", "exec_hi")
    )
    VM, LGKM = VM, LGKM

    def op(self, name: str, *operands, comment="", tag=(), abl=(), **fields) -> Ins:
        """The instruction of a mnemonic or a dotted name."""
        args = [operand(x) for x in operands]
        late = access if any(type(a) is Address for a in args) else None
        return Ins(name, args, fields, comment, tag, abl, late)

    @staticmethod
    def phys(name: str) -> Named:
        """The register the hardware calls so."""
        return Named(name)

    @staticmethod
    def neg(x):
        """``-x`` as a source modifier."""
        x = operand(x)
        return (*x[:-1], x[-1] ^ 1) if type(x) is tuple else -x

    @staticmethod
    def abs_(x):
        """``|x|`` as a source modifier."""
        x = operand(x)
        return (*x[:-1], 2) if type(x) is tuple else abs(x)

    def s_load(self, dst, base, offset=0, *, comment="", tag=(), **fields) -> Ins:
        """Loads scalars from a pointer and a scalar offset."""
        args = (dst.reg, base, offset)
        return Ins(f"s.load.{_bits(dst, None)}", args, fields, comment, tag, late=split_scalar)

    def s_store(self, data, base, offset=0, *, comment="", tag=(), **fields) -> Ins:
        """Stores scalars at a pointer and a scalar offset."""
        args = (data.reg, base, offset)
        return Ins(f"s.store.{_bits(data, None)}", args, fields, comment, tag, late=split_scalar)

    def global_load(
        self,
        dst,
        addr,
        base=None,
        *,
        bytes=None,
        signed=False,
        comment="",
        tag=(),
        abl=(),
        **fields,
    ) -> Ins:
        """Loads from global memory: a formula, or a VGPR offset and an SGPR base."""
        if isinstance(dst, (Region, Address)):
            name = f"global.load.lds.{_bits(None, bytes or 4, signed, True)}"
            return Ins(name, (dst + 0, addr, base), fields, comment, tag, abl, dma)
        name = f"global.load.{_bits(dst, bytes, signed, True)}"
        return Ins(name, (dst.reg, addr, base), fields, comment, tag, abl, split_global)

    def global_store(
        self,
        addr,
        data,
        base=None,
        *,
        bytes=None,
        comment="",
        tag=(),
        abl=(),
        **fields,
    ) -> Ins:
        """Stores to global memory."""
        name = f"global.store.{_bits(data, bytes)}"
        return Ins(name, (data.reg, addr, base), fields, comment, tag, abl, split_global)

    def buffer_load(
        self,
        dst,
        voffset,
        desc,
        soffset=0,
        *,
        bytes=None,
        signed=False,
        comment="",
        tag=(),
        abl=(),
        **fields,
    ) -> Ins:
        """Loads through a buffer descriptor, into VGPRs or the LDS."""
        if isinstance(dst, (Region, Address)):
            name = f"buffer.load.{_bits(None, bytes or 4, signed, True)}"
            args = (dst + 0, voffset, desc, soffset)
            return Ins(name, args, fields, comment, tag, abl, dma)
        name = f"buffer.load.{_bits(dst, bytes, signed, True)}"
        args = (dst.reg, voffset, desc, soffset)
        return Ins(name, args, fields, comment, tag, abl, split_buffer)

    def buffer_store(
        self,
        data,
        voffset,
        desc,
        soffset=0,
        *,
        bytes=None,
        comment="",
        tag=(),
        abl=(),
        **fields,
    ) -> Ins:
        """Stores through a buffer descriptor."""
        args = (data.reg, voffset, desc, soffset)
        name = f"buffer.store.{_bits(data, bytes)}"
        return Ins(name, args, fields, comment, tag, abl, split_buffer)

    def ds_read(
        self,
        dst,
        addr,
        offset=0,
        *,
        bytes=None,
        signed=False,
        **more,
    ) -> Ins:
        """Loads from the LDS."""
        return self.op(
            f"ds.load.{_bits(dst, bytes, signed, True)}", dst, addr, offset=offset, **more
        )

    def ds_read_tr(self, dst, addr, bits=16, offset=0, **more) -> Ins:
        """Loads from the LDS, a lane's row of elements of ``bits`` bits transposed."""
        return self.op(f"ds.load.{_bits(dst, None)}.tr.b{bits}", dst, addr, offset=offset, **more)

    def ds_write(self, addr, data, offset=0, *, bytes=None, **more) -> Ins:
        """Stores into the LDS."""
        return self.op(f"ds.store.{_bits(data, bytes)}", addr, data, offset=offset, **more)

    def mfma(self, form: str, dst, a, b, c=None, **more) -> Ins:
        """A matrix multiply-accumulate; without ``c``, into what ``dst`` holds."""
        return self.op(f"v_mfma_{form}", dst, a, b, dst if c is None else c, **more)


O = Maker()  # noqa: E741
