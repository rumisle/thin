"""The ROCm runtime (HSA) in-process: one GPU agent, its memory, an AQL queue of thin's own.

thin.profile submits a launch here with PM4 command buffers around it: a kernel dispatch
packet, and before and after it the AMD vendor-specific AQL packet that runs a PM4 indirect
buffer (``AMD_AQL_FORMAT_PM4_IB``, hsa_ven_amd_aqlprofile.h's ``hsa_ext_amd_aql_pm4_packet_t``).
Constants are hsa.h's and hsa_ext_amd.h's.

One ROCm a process: the runtime library is the libhsa-runtime64 already loaded (a HIP
runtime's, as torch's), else the one thin's HIP runtime loads.
This module loads only itself, ctypes and the error classes (and thin.runtime.hip when no
runtime is loaded yet).
"""

from __future__ import annotations

import ctypes
import struct

from thin.runtime.errors import LaunchError

__all__ = ["Runtime", "dispatch_packet", "library", "pm4_packet", "runtime"]

_vp, _u32, _u64, _sz, _i32 = (
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_size_t,
    ctypes.c_int,
)

AGENT_INFO_NAME, AGENT_INFO_DEVICE, AGENT_INFO_NODE = 0, 17, 0xA004
"""HSA_AGENT_INFO_NAME, _DEVICE and HSA_AMD_AGENT_INFO_DRIVER_NODE_ID (the KFD topology node)."""
DEVICE_TYPE_GPU = 1
POOL_SEGMENT, POOL_FLAGS, POOL_ALLOC_ALLOWED = 0, 1, 5
FLAG_KERNARG, FLAG_FINE, FLAG_COARSE = 1, 2, 4
ALLOC_EXECUTABLE = 1 << 2
"""HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG: the CP faults fetching a PM4 buffer from a page not
mapped executable (the runtime's own PM4 buffer is allocated so)."""
QUEUE_TYPE_SINGLE = 1
SYM_OBJECT, SYM_KERNARG, SYM_GROUP, SYM_PRIVATE = 22, 11, 13, 14
PACKET_VENDOR, PACKET_DISPATCH, PACKET_BARRIER_AND = 0, 2, 3
AMD_AQL_FORMAT_PM4_IB = 1
INDIRECT_BUFFER = (3 << 30) | (0x3F << 8) | (2 << 16)
"""PACKET3(PACKET3_INDIRECT_BUFFER, 2) (nvd.h)."""
INDIRECT_BUFFER_VALID = 1 << 23


def header(kind: int) -> int:
    """A packet header: barrier bit, system-scope acquire and release fences."""
    return kind | (1 << 8) | (2 << 9) | (2 << 11)


class Handle(ctypes.Structure):
    _fields_ = [("handle", _u64)]


class Queue(ctypes.Structure):
    """hsa_queue_t."""

    _fields_ = [
        ("type", _u32),
        ("features", _u32),
        ("base_address", _u64),
        ("doorbell_signal", Handle),
        ("size", _u32),
        ("reserved1", _u32),
        ("id", _u64),
    ]


def _loaded(name: str) -> str | None:
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                at = line.find("/")
                if at >= 0 and f"/{name}" in line:
                    return line[at:].strip()
    except OSError:
        pass
    return None


def library() -> str:
    """The libhsa-runtime64 of the process, so that profile and run share one ROCm.

    The one loaded, else the one thin's HIP runtime (``thin.runtime.hip``) loads.
    """
    found = _loaded("libhsa-runtime64.so")
    if found is None:
        from thin.runtime import hip

        try:
            hip.lib()
        except OSError as e:
            raise LaunchError(f"profile: no HIP runtime ({hip.runtime()}: {e})") from None
        found = _loaded("libhsa-runtime64.so")
    if found is None:
        raise LaunchError(f"profile: the HIP runtime {hip.runtime()} loaded no libhsa-runtime64")
    return found


_SIGS = {
    "hsa_init": [],
    "hsa_status_string": [_i32, ctypes.POINTER(ctypes.c_char_p)],
    "hsa_iterate_agents": [_vp, _vp],
    "hsa_agent_get_info": [Handle, _i32, _vp],
    "hsa_amd_agent_iterate_memory_pools": [Handle, _vp, _vp],
    "hsa_amd_memory_pool_get_info": [Handle, _i32, _vp],
    "hsa_amd_memory_pool_allocate": [Handle, _sz, _u32, ctypes.POINTER(_vp)],
    "hsa_amd_memory_pool_free": [_vp],
    "hsa_amd_agents_allow_access": [_u32, ctypes.POINTER(Handle), _vp, _vp],
    "hsa_memory_copy": [_vp, _vp, _sz],
    "hsa_queue_create": [
        Handle,
        _u32,
        _i32,
        _vp,
        _vp,
        _u32,
        _u32,
        ctypes.POINTER(ctypes.POINTER(Queue)),
    ],
    "hsa_signal_create": [ctypes.c_int64, _u32, _vp, ctypes.POINTER(Handle)],
    "hsa_signal_store_screlease": [Handle, ctypes.c_int64],
    "hsa_signal_wait_scacquire": [Handle, _i32, ctypes.c_int64, _u64, _i32],
    "hsa_code_object_reader_create_from_memory": [_vp, _sz, ctypes.POINTER(Handle)],
    "hsa_executable_create_alt": [_i32, _i32, ctypes.c_char_p, ctypes.POINTER(Handle)],
    "hsa_executable_load_agent_code_object": [Handle, Handle, Handle, ctypes.c_char_p, _vp],
    "hsa_executable_freeze": [Handle, ctypes.c_char_p],
    "hsa_executable_get_symbol_by_name": [
        Handle,
        ctypes.c_char_p,
        ctypes.POINTER(Handle),
        ctypes.POINTER(Handle),
    ],
    "hsa_executable_symbol_get_info": [Handle, _i32, _vp],
    "hsa_queue_add_write_index_screlease": [ctypes.POINTER(Queue), _u64],
    "hsa_queue_load_read_index_scacquire": [ctypes.POINTER(Queue)],
}
_RESULT = {
    "hsa_signal_wait_scacquire": ctypes.c_int64,
    "hsa_queue_add_write_index_screlease": _u64,
    "hsa_queue_load_read_index_scacquire": _u64,
}
_AGENT_CB = ctypes.CFUNCTYPE(_i32, Handle, _vp)


def _bind(path: str):
    h = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    for name, args in _SIGS.items():
        f = getattr(h, name)
        f.argtypes, f.restype = args, _RESULT.get(name, _i32)
    return h


class Runtime:
    """The runtime's first GPU agent of an arch: its pools, one queue and loaded code objects."""

    def __init__(self, arch: str, queue_size: int = 1024):
        self.lib_path = library()
        self.h = h = _bind(self.lib_path)
        self.check(h.hsa_init(), "hsa_init")
        gpus, cpus = [], []

        def agent(a, _):
            kind, name, node = _u32(), ctypes.create_string_buffer(64), _u32()
            h.hsa_agent_get_info(a, AGENT_INFO_DEVICE, ctypes.byref(kind))
            h.hsa_agent_get_info(a, AGENT_INFO_NAME, name)
            h.hsa_agent_get_info(a, AGENT_INFO_NODE, ctypes.byref(node))
            entry = (Handle(a.handle), name.value.decode(), node.value)
            (gpus if kind.value == DEVICE_TYPE_GPU else cpus).append(entry)
            return 0

        callback = _AGENT_CB(agent)
        self.check(h.hsa_iterate_agents(callback, None), "hsa_iterate_agents")
        mine = [g for g in gpus if g[1] == arch]
        if not mine or not cpus:
            raise LaunchError(
                f"profile: no {arch} GPU (the runtime's GPUs: {[g[1] for g in gpus]})"
            )
        self.agent, self.arch, self.node = mine[0]
        self.cpu = cpus[0][0]
        self.vram = self._pool(self.agent, lambda f: f & FLAG_COARSE)
        self.host = self._pool(self.cpu, lambda f: f & FLAG_FINE and not f & FLAG_KERNARG)
        self.host = self.host or self._pool(self.cpu, lambda f: f & FLAG_FINE)
        q = ctypes.POINTER(Queue)()
        status = h.hsa_queue_create(
            self.agent,
            queue_size,
            QUEUE_TYPE_SINGLE,
            None,
            None,
            2**32 - 1,
            2**32 - 1,
            ctypes.byref(q),
        )
        self.check(status, "hsa_queue_create")
        self.queue = q
        self.done = self.signal()
        self.loaded: dict = {}
        self._keep: list = []
        self._stage, self._stage_n = 0, 0

    def check(self, status: int, what: str) -> None:
        """Raises LaunchError for a status other than success (or an iteration's break)."""
        if status not in (0, 1):
            text = ctypes.c_char_p()
            self.h.hsa_status_string(status, ctypes.byref(text))
            said = text.value.decode() if text.value else hex(status)
            raise LaunchError(f"profile: {what}: {said}")

    def _pool(self, agent, want):
        found = []

        def pool(p, _):
            seg, flags, ok = _u32(), _u32(), ctypes.c_bool()
            self.h.hsa_amd_memory_pool_get_info(p, POOL_SEGMENT, ctypes.byref(seg))
            self.h.hsa_amd_memory_pool_get_info(p, POOL_FLAGS, ctypes.byref(flags))
            self.h.hsa_amd_memory_pool_get_info(p, POOL_ALLOC_ALLOWED, ctypes.byref(ok))
            if seg.value == 0 and ok.value and want(flags.value) and not found:
                found.append(Handle(p.handle))
            return 0

        callback = _AGENT_CB(pool)
        self.check(self.h.hsa_amd_agent_iterate_memory_pools(agent, callback, None), "pools")
        return found[0] if found else None

    # Memory.

    def alloc(self, n: int, where: str = "vram") -> int:
        """An allocation of n bytes (at least a page); the GPU and the host may access it.

        where: ``vram``, ``host``, or ``code`` (executable host memory: for PM4 buffers).
        """
        p = _vp()
        pool = self.vram if where == "vram" else self.host
        flags = ALLOC_EXECUTABLE if where == "code" else 0
        status = self.h.hsa_amd_memory_pool_allocate(pool, max(n, 4096), flags, ctypes.byref(p))
        self.check(status, f"allocating {n} bytes ({where})")
        agents = (Handle * 2)(self.agent, self.cpu)
        self.check(self.h.hsa_amd_agents_allow_access(2, agents, None, p), "allow access")
        return p.value

    def free(self, ptr: int) -> None:
        """Frees an allocation of ``alloc``."""
        self.h.hsa_amd_memory_pool_free(_vp(ptr))

    def copy(self, dst: int, src: int, n: int) -> None:
        """Copies n bytes between two allocations, synchronously."""
        if n:
            self.check(self.h.hsa_memory_copy(_vp(dst), _vp(src), n), "copy")

    def _staging(self, n: int) -> int:
        if self._stage_n < n:
            if self._stage:
                self.free(self._stage)
            self._stage_n = max(n, 1 << 20)
            self._stage = self.alloc(self._stage_n, "host")
        return self._stage

    def write(self, dst: int, data: bytes) -> None:
        """Writes host bytes at an allocation's address (through host memory of its own)."""
        s = self._staging(len(data))
        ctypes.memmove(s, bytes(data), len(data))
        self.copy(dst, s, len(data))

    def read(self, src: int, n: int) -> bytes:
        """The n bytes at an allocation's address."""
        s = self._staging(n)
        self.copy(s, src, n)
        return ctypes.string_at(s, n)

    def signal(self, value: int = 1) -> Handle:
        """A new signal of that value."""
        s = Handle()
        self.check(self.h.hsa_signal_create(value, 0, None, ctypes.byref(s)), "hsa_signal_create")
        return s

    # Code objects.

    def load(self, co: bytes, symbol: str) -> dict:
        """The kernel's code object, loaded once.

        Returns its kernel object, kernarg, group and private bytes.
        """
        key = (bytes(co), symbol)
        if key in self.loaded:
            return self.loaded[key]
        h, reader, exe, sym = self.h, Handle(), Handle(), Handle()
        buf = ctypes.create_string_buffer(bytes(co), len(co))
        self._keep.append(buf)
        self.check(
            h.hsa_code_object_reader_create_from_memory(buf, len(co), ctypes.byref(reader)),
            "reader",
        )
        self.check(h.hsa_executable_create_alt(1, 0, None, ctypes.byref(exe)), "executable")
        self.check(
            h.hsa_executable_load_agent_code_object(exe, self.agent, reader, None, None), "load"
        )
        self.check(h.hsa_executable_freeze(exe, None), "freeze")
        name = f"{symbol}.kd".encode()
        status = h.hsa_executable_get_symbol_by_name(
            exe, name, ctypes.byref(self.agent), ctypes.byref(sym)
        )
        self.check(status, f"symbol {symbol}.kd")
        out = {}
        for k, attr, t in (
            ("object", SYM_OBJECT, _u64),
            ("kernarg", SYM_KERNARG, _u32),
            ("group", SYM_GROUP, _u32),
            ("private", SYM_PRIVATE, _u32),
        ):
            v = t()
            self.check(h.hsa_executable_symbol_get_info(sym, attr, ctypes.byref(v)), f"symbol {k}")
            out[k] = v.value
        self.loaded[key] = out
        return out

    # Packets.

    def _put(self, body: bytes, first: int) -> None:
        """Puts a 64-byte packet on the queue.

        All but its first dword, then that dword (which publishes it: one aligned store, after the
        others), then the doorbell.
        """
        q = self.queue.contents
        idx = self.h.hsa_queue_add_write_index_screlease(self.queue, 1)
        while idx - self.h.hsa_queue_load_read_index_scacquire(self.queue) >= q.size:
            pass
        at = q.base_address + (idx % q.size) * 64
        ctypes.memmove(at + 4, body[4:], 60)
        ctypes.c_uint32.from_address(at).value = first
        self.h.hsa_signal_store_screlease(q.doorbell_signal, idx)

    def dispatch(self, kernel: dict, grid, block, kernarg: int) -> None:
        """Puts a kernel dispatch packet (``dispatch_packet``)."""
        self._put(*dispatch_packet(kernel, grid, block, kernarg))

    def pm4(self, address: int, dwords: int) -> None:
        """Puts the vendor packet that runs a PM4 indirect buffer (``pm4_packet``)."""
        self._put(*pm4_packet(address, dwords))

    def finish(self, seconds: float = 60.0) -> None:
        """A barrier packet behind everything queued; waits for it."""
        self.h.hsa_signal_store_screlease(self.done, 1)
        body = struct.pack("<HHI5QQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, self.done.handle)
        self._put(body, header(PACKET_BARRIER_AND))
        left = self.h.hsa_signal_wait_scacquire(self.done, 2, 1, int(seconds * 1e9), 0)
        if left != 0:
            raise LaunchError(f"profile: the queue did not finish in {seconds:g} s")


def dispatch_packet(kernel: dict, grid, block, kernarg: int) -> tuple[bytes, int]:
    """A kernel dispatch packet: its 64 bytes, then its first dword.

    grid in workgroups, block in work-items, the kernel's object and segment sizes as
    ``Runtime.load`` gives them.
    """
    (gx, gy, gz), (bx, by, bz) = grid, (*block, 1, 1)[:3]
    first = header(PACKET_DISPATCH) | (3 << 16)  # setup: 3 dimensions
    body = struct.pack(
        "<IHHHHIIIIIQQQQ",
        first,
        bx,
        by,
        bz,
        0,
        gx * bx,
        gy * by,
        gz * bz,
        kernel["private"],
        kernel["group"],
        kernel["object"],
        kernarg,
        0,
        0,
    )
    return body, first


def pm4_packet(address: int, dwords: int) -> tuple[bytes, int]:
    """The vendor packet that runs a PM4 indirect buffer: its 64 bytes, then its first dword.

    The buffer is that many dwords at address, in executable memory (``Runtime.alloc(n, "code")``).
    """
    if address % 4 or not 0 < dwords < 1 << 20:
        raise LaunchError(f"profile: a PM4 buffer of {dwords} dwords at {address:#x}")
    first = header(PACKET_VENDOR) | (AMD_AQL_FORMAT_PM4_IB << 16)
    ib = [INDIRECT_BUFFER, address & 0xFFFFFFFF, address >> 32, dwords | INDIRECT_BUFFER_VALID]
    return struct.pack("<14IQ", first, *ib, 10, *[0] * 8, 0), first


_RUNTIMES: dict = {}


def runtime(arch: str) -> Runtime:
    """The process's Runtime for an arch's first GPU, made once."""
    if arch not in _RUNTIMES:
        _RUNTIMES[arch] = Runtime(arch)
    return _RUNTIMES[arch]
