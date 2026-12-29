"""``O``: instructions, written out or by what they do to memory."""

from __future__ import annotations

from thin.dsl.address import Address, Offset, plus, pointer_and_rest
from thin.dsl.expr import Expr, Named, Tree, text
from thin.dsl.lds import Region
from thin.errors import ExprError, FormError, fail


class Counter(str):
    """A counter of memory operations in flight, or a group of them, for ``b.wait``."""

    __slots__ = ()


VM, LGKM = Counter("vm"), Counter("lgkm")


class Ins:
    """An instruction not yet emitted; its addresses are formulas until it is."""

    __slots__ = ("abl", "args", "comment", "extra", "fields", "op")

    def __init__(self, op: str, *args, comment: str = "", tag=(), abl=(), **fields):
        self.op, self.args, self.comment, self.abl = op, args, comment, abl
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


def _bits(data, bytes: int | None, small: str = "b") -> str:
    """How much an access moves, in its mnemonic's words: what ``data`` holds, or ``bytes``."""
    if bytes is None:
        bytes = 4 if isinstance(data, (Region, Address)) else 4 * data.reg[2]
    return f"{small if bytes < 4 else 'b'}{8 * bytes}"


def _loaded(dst, bytes, signed) -> str:
    return _bits(dst, bytes, "i" if signed else "u")


OFF = ("off", 0)


def _scalar(base, offset) -> tuple:
    """A scalar access's pointer and its offset."""
    if not isinstance(base, Tree):
        return base.reg, Offset("smem", offset)
    base, rest = pointer_and_rest(base)
    return base.reg, Offset("smem", plus(rest, offset), base.name)


def _global(addr, base) -> tuple:
    """A global access's offset and its pointer, or the pointer in VGPRs alone."""
    if base is not None:
        return Offset("global", addr), base.reg
    if not isinstance(addr, Tree) and addr.file == "v":
        return addr.reg, OFF
    base, rest = pointer_and_rest(addr)
    return Offset("global", rest, base.name), base.reg


def _buffer(voffset, desc, soffset) -> tuple:
    where = OFF if voffset is None else Offset("buffer", voffset)
    return where, operand(desc), operand(soffset)


class Maker:
    """Makes instructions; ``b.emit`` emits them.

    Every method takes ``comment=``, ``tag=``, ``abl=`` and the instruction's fields.
    """

    VCC, EXEC, SCC, M0, NULL = map(Named, ("vcc", "exec", "scc", "m0", "null"))
    VCC_LO, VCC_HI, EXEC_LO, EXEC_HI = map(Named, ("vcc_lo", "vcc_hi", "exec_lo", "exec_hi"))
    VM, LGKM = VM, LGKM

    def op(self, name: str, *operands, **more) -> Ins:
        """The instruction of a mnemonic or a dotted name."""
        return Ins(name, *map(operand, operands), **more)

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

    def s_load(self, dst, base, offset=0, **more) -> Ins:
        """Loads scalars from a pointer and a scalar offset."""
        return Ins(f"s.load.{_bits(dst, None)}", dst.reg, *_scalar(base, offset), **more)

    def s_store(self, data, base, offset=0, **more) -> Ins:
        """Stores scalars at a pointer and a scalar offset."""
        return Ins(f"s.store.{_bits(data, None)}", data.reg, *_scalar(base, offset), **more)

    def global_load(self, dst, addr, base=None, *, bytes=None, signed=False, **more) -> Ins:
        """Loads from a formula, or a VGPR offset and an SGPR base, into VGPRs or the LDS."""
        lds = "lds." if isinstance(dst, (Region, Address)) else ""
        name = f"global.load.{lds}{_loaded(dst, bytes, signed)}"
        return Ins(name, operand(dst), *_global(addr, base), **more)

    def global_store(self, addr, data, base=None, *, bytes=None, **more) -> Ins:
        """Stores to global memory."""
        offset, base = _global(addr, base)
        return Ins(f"global.store.{_bits(data, bytes)}", offset, data.reg, base, **more)

    def buffer_load(
        self, dst, voffset, desc, soffset=0, *, bytes=None, signed=False, **more
    ) -> Ins:
        """Loads through a buffer descriptor, into VGPRs or the LDS."""
        name, where = _loaded(dst, bytes, signed), _buffer(voffset, desc, soffset)
        offen = voffset is not None
        return Ins(f"buffer.load.{name}", operand(dst), *where, offen=offen, **more)

    def buffer_store(self, data, voffset, desc, soffset=0, *, bytes=None, **more) -> Ins:
        """Stores through a buffer descriptor."""
        name, where = _bits(data, bytes), _buffer(voffset, desc, soffset)
        offen = voffset is not None
        return Ins(f"buffer.store.{name}", data.reg, *where, offen=offen, **more)

    def ds_read(self, dst, addr, offset=0, *, bytes=None, signed=False, **more) -> Ins:
        """Loads from the LDS."""
        return self.op(f"ds.load.{_loaded(dst, bytes, signed)}", dst, addr, offset=offset, **more)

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
