"""A queue of our own on HIP's device, by HSA, on which HIP is built.

It takes packets for the command processor before and after a launch, which HIP's streams do not.
"""

from __future__ import annotations

import ctypes
import struct
import time
from ctypes import byref, c_char_p, c_int, c_int64, c_size_t, c_uint32, c_uint64, c_void_p

from thin.errors import LaunchError, fail

__all__ = ["Queue"]

HANDLE = c_uint64
CALLS = {
    "hsa_init": [],
    "hsa_shut_down": [],
    "hsa_status_string": [c_int, c_void_p],
    "hsa_iterate_agents": [c_void_p, c_void_p],
    "hsa_agent_get_info": [HANDLE, c_int, c_void_p],
    "hsa_amd_agent_iterate_memory_pools": [HANDLE, c_void_p, c_void_p],
    "hsa_amd_memory_pool_get_info": [HANDLE, c_int, c_void_p],
    "hsa_amd_memory_pool_allocate": [HANDLE, c_size_t, c_uint32, c_void_p],
    "hsa_amd_memory_pool_free": [c_void_p],
    "hsa_amd_agents_allow_access": [c_uint32, c_void_p, c_void_p, c_void_p],
    "hsa_queue_create": [HANDLE, c_uint32, c_int, *[c_void_p] * 2, *[c_uint32] * 2, c_void_p],
    "hsa_queue_destroy": [c_void_p],
    "hsa_signal_create": [c_int64, c_uint32, c_void_p, c_void_p],
    "hsa_signal_destroy": [HANDLE],
    "hsa_code_object_reader_create_from_memory": [c_char_p, c_size_t, c_void_p],
    "hsa_code_object_reader_destroy": [HANDLE],
    "hsa_executable_create_alt": [c_int, c_int, c_char_p, c_void_p],
    "hsa_executable_load_agent_code_object": [HANDLE, HANDLE, HANDLE, c_char_p, c_void_p],
    "hsa_executable_freeze": [HANDLE, c_char_p],
    "hsa_executable_get_symbol_by_name": [HANDLE, c_char_p, c_void_p, c_void_p],
    "hsa_executable_symbol_get_info": [HANDLE, c_int, c_void_p],
    "hsa_executable_destroy": [HANDLE],
}
"""What is called of HSA, and what each takes. Each gives a status: 0, or 1 where a callback ended
an iteration."""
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
        for name, takes in CALLS.items():
            getattr(library, name).argtypes = takes
        library.hsa_signal_store_screlease.argtypes = [HANDLE, c_int64]
        library.hsa_signal_store_screlease.restype = None
        library.hsa_signal_wait_scacquire.argtypes = [HANDLE, c_int, c_int64, c_uint64, c_int]
        library.hsa_signal_wait_scacquire.restype = c_int64
        library.hsa_queue_add_write_index_screlease.argtypes = [c_void_p, c_uint64]
        library.hsa_queue_add_write_index_screlease.restype = c_uint64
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
            getattr(self._lib, name)(*args)

    def _call(self, name: str, *args) -> None:
        self._check(name, getattr(self._lib, name)(*args))

    def _check(self, name: str, status: int) -> None:
        if status not in (0, 1):
            said = c_char_p()
            self._lib.hsa_status_string(status, byref(said))
            why = (said.value or b"").decode()
            what = f"the GPU does not run `{self._of}`"
            fail(LaunchError, "gpu", what, notes=[f"{name}: {why} ({status:#x})"])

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
        def agent(what: int, of: int) -> int:
            return self._asked("hsa_agent_get_info", of, what)

        domain, bus, rest = self._pci.split(":")
        device, function = rest.split(".")
        place = int(bus, 16) << 8 | int(device, 16) << 3 | int(function)
        agents = self._all("hsa_iterate_agents")
        gpus = [a for a in agents if agent(IS_GPU, a) == 1]
        here = [a for a in gpus if (agent(DOMAIN, a), agent(PLACE, a)) == (int(domain, 16), place)]
        if not here:
            what = f"HSA has no GPU at {self._pci}, where HIP runs `{self._of}`"
            fail(LaunchError, "gpu", what)
        self._gpu = here[0]

        def pool(what: int, of: int) -> int:
            return self._asked("hsa_amd_memory_pool_get_info", of, what)

        cpus = [a for a in agents if agent(IS_GPU, a) == 0]
        pools = [p for a in cpus for p in self._all("hsa_amd_agent_iterate_memory_pools", a)]
        self._host = next(p for p in pools if pool(SEGMENT, p) == 0 and pool(FLAGS, p) & FINE)

        @ctypes.CFUNCTYPE(None, c_int, c_void_p, c_void_p)
        def broke(status, _queue, _data):
            self._status = status

        self._broke = broke  # (Nobody else holds it.)
        most = [2**32 - 1] * 2
        make = "hsa_queue_create", self._gpu, SIZE, 1, broke, None, *most
        self._queue = self._made(*make, undo="hsa_queue_destroy")
        self._head = _Head.from_address(self._queue)
        self._done = self._made("hsa_signal_create", 1, 0, None, undo="hsa_signal_destroy")

    def room(self, data: bytes | int) -> int:
        """The address of host memory that the GPU may read, write and run: a copy, or zeros."""
        data = bytes(data)
        at = self._made(
            "hsa_amd_memory_pool_allocate",
            *(self._host, max(len(data), 4096), EXECUTABLE),
            undo="hsa_amd_memory_pool_free",
        )
        self._call("hsa_amd_agents_allow_access", 1, byref(HANDLE(self._gpu)), None, at)
        ctypes.memmove(at, data, len(data))
        return at

    def packets(self, words: bytes) -> None:
        """Has the command processor run these, once all before them is done."""
        at = self.room(words)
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
        ask = "hsa_executable_symbol_get_info", symbol.value
        sizes = self._asked(*ask, SCRATCH), self._asked(*ask, LDS) + lds
        lanes = [n * g for n, g in zip(grid, group, strict=True)]
        rest = *group, 0, *lanes, *sizes, self._asked(*ask, OBJECT, c_uint64), block
        self._put(DISPATCH | FENCED | 3 << 16, struct.pack("<4H5I2Q16x", *rest))

    def wait(self, seconds: float) -> str:
        """Waits for all that it was given: why that did not end, if it did not."""
        self._put(BARRIER | FENCED, struct.pack("<52xQ", self._done))
        late = time.monotonic() + seconds
        while self._lib.hsa_signal_wait_scacquire(self._done, 2, 1, 10**7, 0):
            if self._status:
                said = c_char_p()
                self._lib.hsa_status_string(self._status, byref(said))
                return (said.value or b"it broke").decode()
            if time.monotonic() > late:
                return f"it still ran after {seconds} s"
        return ""

    def _put(self, first: int, rest: bytes) -> None:
        """A packet of 64 bytes, whose first dword makes it valid."""
        n = self._lib.hsa_queue_add_write_index_screlease(self._queue, 1)
        at = self._head.packets + n % SIZE * 64
        ctypes.memmove(at + 4, rest, 60)
        c_uint32.from_address(at).value = first
        self._lib.hsa_signal_store_screlease(self._head.doorbell, n)
