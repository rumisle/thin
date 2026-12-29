"""The language kernels are written in."""

from thin.codegen import compile_kernel
from thin.dsl import expr, types
from thin.dsl.builder import Builder, Entry
from thin.dsl.expr import *
from thin.dsl.lds import Address, Layout, Pointer, Region, Xor
from thin.dsl.ops import LGKM, VM, Counter, O
from thin.dsl.types import *
from thin.dsl.values import RegFile, TypedValue
from thin.errors import ExprError

SPIN = "[spin]"
"""The comment that marks a bounded poll's round counter, for the emulator."""

__all__ = [
    *expr.__all__,
    *types.__all__,
    *"Address Builder Counter Entry ExprError LGKM Layout O Pointer RegFile Region SPIN".split(),
    *"TypedValue VM Xor compile_kernel".split(),
]
