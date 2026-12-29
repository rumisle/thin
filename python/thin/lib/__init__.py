"""Parts of kernels, written in the DSL.

`xwg` has workgroups tell each other something, `Laps` notes when each wave was where. A part is a
declaration: ``args()`` are the arguments it adds to the kernel's, ``sizes()`` the bytes of memory
that they take at bind, and ``begin(b, k)`` gives what the body calls.
"""

from thin.lib import xwg
from thin.lib.laps import Laps, Timeline

__all__ = ["Laps", "Timeline", "xwg"]
