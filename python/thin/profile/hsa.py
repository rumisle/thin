"""A queue of our own on HIP's device, by HSA, on which HIP is built.

It takes packets for the command processor before and after a launch, which HIP's streams do not.
"""

from __future__ import annotations

import ctypes
import re
import struct
import time
from ctypes import byref, c_char_p, c_int, c_int64, c_uint32, c_uint64, c_void_p
from functools import partial

from thin.errors import LaunchError, fail

__all__ = ["Queue"]

HANDLE = c_uint64
# <hsa/hsa.h>, <hsa/hsa_ext_amd.h>
IS_GPU, PLACE, DOMAIN = 17, 0xA006, 0xA00F
SEGMENT, FLAGS, FINE = 0, 1, 2
EXECUTABLE = 1 << 2
OBJECT, LDS, SCRATCH = 22, 13, 14
VENDOR, DISPATCH, BARRIER = 0, 2, 3
FENCED = 1 << 8 | 2 << 9 | 2 << 11
"""Of a packet: it starts when those before it are done, and all caches are clean around it."""
SIZE = 64
"""Packets of the queue."""


class _Head(ctypes.Structure):
    """The start of a ``hsa_queue_t``."""

    _fields_ = [("kind", c_uint64), ("packets", c_uint64), ("doorbell", HANDLE)]


class Queue:
    """A queue, and what was loaded and allotted for it, as long as the ``with`` lasts."""

    def __init__(self, library: ctypes.CDLL, pci: str, of: str):
        """For kernel ``of``, on the device at ``pci``; ``library`` is HIP's, with HSA in it."""
        self._lib, self._of, self._undo, self._status = library, of, [], 0
        self._pci = pci

    def __enter__(self) -> Queue:
        try:
            self._call("hsa_init")
            self._undo.append(("hsa_shut_down",))
            self._open()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_) -> None:
        # (The queue ends first: what it runs still needs the rest.)
        self._undo.sort(key=lambda x: x[0] == "hsa_queue_destroy")
        while self._undo:
            name, *args = self._undo.pop()
            self._hsa(name, *args)

    def _hsa(self, name: str, *args, gives=c_int) -> int:
        """Calls HSA. Each of its arguments, and a handle too, is one word."""
        call = self._lib[name]
        call.restype = gives
        return call(*(c_uint64(a) if isinstance(a, int) else a for a in args))

    def _call(self, name: str, *args) -> None:
        status = self._hsa(name, *args)
        if status not in (0, 1):  # (1: a callback ended an iteration)
            what = f"the GPU does not run `{self._of}`"
            fail(LaunchError, "gpu", what, notes=[f"{name}: {self._said(status)}"])

    def _said(self, status: int) -> str:
        text = c_char_p()
        self._hsa("hsa_status_string", status, byref(text))
        return f"{(text.value or b'').decode()} ({status:#x})"

    def _made(self, name: str, *args, undo: str) -> int:
        """What a call makes and gives by its last argument; ``undo`` ends its life."""
        out = c_uint64()
        self._call(name, *args, byref(out))
        self._undo.append((undo, out.value))
        return out.value

    def _all(self, name: str, *args) -> list[int]:
        """What an iteration goes over."""
        found = []
        each = ctypes.CFUNCTYPE(c_int, HANDLE, c_void_p)(lambda x, _: found.append(x) or 0)
        self._call(name, *args, each, None)
        return found

    def _asked(self, name: str, of: int, what: int, kind=c_uint32) -> int:
        out = kind()
        self._call(name, of, what, byref(out))
        return out.value

    def _open(self) -> None:
        domain, bus, device, function = (int(x, 16) for x in re.split("[:.]", self._pci))
        place = domain, bus << 8 | device << 3 | function
        ask = partial(self._asked, "hsa_agent_get_info")
        agents = self._all("hsa_iterate_agents")
        cpus = [a for a in agents if ask(a, IS_GPU) == 0]
        here = [a for a in agents if (ask(a, DOMAIN), ask(a, PLACE)) == place and a not in cpus]
        if not here:
            what = f"HSA has no GPU at {self._pci}, where HIP runs `{self._of}`"
            fail(LaunchError, "gpu", what)
        self._gpu = here[0]
        ask = partial(self._asked, "hsa_amd_memory_pool_get_info")
        pools = [p for a in cpus for p in self._all("hsa_amd_agent_iterate_memory_pools", a)]
        self._host = next(p for p in pools if ask(p, SEGMENT) == 0 and ask(p, FLAGS) & FINE)

        @ctypes.CFUNCTYPE(None, c_int, c_void_p, c_void_p)
        def broke(status, _queue, _data):
            self._status = status

        self._broke = broke  # (Nobody else holds it.)
        most = [2**32 - 1] * 2
        make = "hsa_queue_create", self._gpu, SIZE, 1, broke, None, *most
        self._queue = self._made(*make, undo="hsa_queue_destroy")
        self._head = _Head.from_address(self._queue)
        self._done = self._made("hsa_signal_create", 1, 0, None, undo="hsa_signal_destroy")

    def packets(self, words: bytes) -> None:
        """Has the command processor run these, once all before them is done."""
        # (It runs them from executable memory alone, which HIP does not give.)
        make = "hsa_amd_memory_pool_allocate", self._host, len(words), EXECUTABLE
        at = self._made(*make, undo="hsa_amd_memory_pool_free")
        self._call("hsa_amd_agents_allow_access", 1, byref(HANDLE(self._gpu)), None, at)
        ctypes.memmove(at, words, len(words))
        jump = 3 << 30 | 2 << 16 | 0x3F << 8, at, len(words) // 4 | 1 << 23  # INDIRECT_BUFFER
        self._put(VENDOR | FENCED | 1 << 16, struct.pack("<IQII40x", *jump, 10))

    def launch(self, co: bytes, name: str, grid: tuple, group: tuple, lds: int, block: int) -> None:
        """Runs kernel ``name`` of a code object; its arguments are at address ``block``."""
        read = "hsa_code_object_reader_create_from_memory", co, len(co)
        reader = self._made(*read, undo="hsa_code_object_reader_destroy")
        self._held = co
        make = "hsa_executable_create_alt", 1, 0, None
        code = self._made(*make, undo="hsa_executable_destroy")
        self._call("hsa_executable_load_agent_code_object", code, self._gpu, reader, None, None)
        self._call("hsa_executable_freeze", code, None)
        symbol, gpu = HANDLE(), byref(HANDLE(self._gpu))
        find = "hsa_executable_get_symbol_by_name", code, f"{name}.kd".encode(), gpu
        self._call(*find, byref(symbol))
        ask = partial(self._asked, "hsa_executable_symbol_get_info", symbol.value)
        sizes = ask(SCRATCH), ask(LDS) + lds
        lanes = [n * g for n, g in zip(grid, group, strict=True)]
        rest = *group, 0, *lanes, *sizes, ask(OBJECT, c_uint64), block
        self._put(DISPATCH | FENCED | 3 << 16, struct.pack("<4H5I2Q16x", *rest))

    def wait(self, seconds: float) -> str:
        """Waits for all that it was given: why that did not end, if it did not."""
        self._put(BARRIER | FENCED, struct.pack("<52xQ", self._done))
        late = time.monotonic() + seconds
        while self._hsa("hsa_signal_wait_scacquire", self._done, 2, 1, 10**7, 0, gives=c_int64):
            if self._status:
                return self._said(self._status)
            if time.monotonic() > late:
                return f"it still ran after {seconds} s"
        return ""

    def _put(self, first: int, rest: bytes) -> None:
        """A packet of 64 bytes, whose first dword makes it valid."""
        n = self._hsa("hsa_queue_add_write_index_screlease", self._queue, 1, gives=c_uint64)
        at = self._head.packets + n % SIZE * 64
        ctypes.memmove(at + 4, rest, 60)
        c_uint32.from_address(at).value = first
        self._hsa("hsa_signal_store_screlease", self._head.doorbell, n, gives=None)
