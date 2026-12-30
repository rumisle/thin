"""The GPU, by HIP: code objects, memory, launches and time."""

from __future__ import annotations

import ctypes
import functools
import sys
import time as clock
import weakref
from ctypes import byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p
from pathlib import Path

import numpy as np

from thin.emu import Memory
from thin.errors import LaunchError, fail
from thin.kernel import Call, Kernel, is_tensor

__all__ = ["Gpu", "Placed", "Room", "gpu", "place", "run", "time"]

CALLS = {
    "hipGetDevice": [c_void_p],
    "hipDeviceGetName": [c_char_p, c_int, c_int],
    "hipDeviceGetPCIBusId": [c_char_p, c_int, c_int],
    "hipModuleLoadData": [c_void_p, c_char_p],
    "hipModuleGetFunction": [c_void_p, c_void_p, c_char_p],
    "hipModuleUnload": [c_void_p],
    "hipModuleLaunchKernel": [c_void_p, *[c_uint] * 7, c_void_p, c_void_p, c_void_p],
    "hipModuleLaunchCooperativeKernel": [c_void_p, *[c_uint] * 7, c_void_p, c_void_p],
    "hipExtMallocWithFlags": [c_void_p, c_size_t, c_uint],
    "hipFree": [c_void_p],
    "hipMemsetD32": [c_void_p, c_int, c_size_t],
    "hipMemcpyHtoD": [c_void_p, c_void_p, c_size_t],
    "hipMemcpyDtoH": [c_void_p, c_void_p, c_size_t],
    "hipDeviceSynchronize": [],
    "hipEventQuery": [c_void_p],
    "hipEventCreate": [c_void_p],
    "hipEventRecord": [c_void_p, c_void_p],
    "hipEventElapsedTime": [c_void_p, c_void_p, c_void_p],
    "hipEventDestroy": [c_void_p],
}
"""What is called of HIP, and what each takes. Each gives an error, or 0."""
UNCACHED = 3  # hipDeviceMallocUncached
NOT_READY, NO_CODE, NO_DEVICE, NO_MEMORY = 600, 209, 100, 2


class Gpu:
    """HIP's library and the device it is on: torch's, if the process has torch."""

    def __init__(self):
        torch = sys.modules.get("torch")
        own = Path(torch.__file__).parent / "lib/libamdhip64.so" if torch else Path()
        names = "libamdhip64.so", "libamdhip64.so.7", "/opt/rocm/lib/libamdhip64.so"
        for name in [str(own)] if own.is_file() else names:
            try:
                self.library = ctypes.CDLL(name)
                break
            except OSError as e:
                why = e
        else:
            what = "there is no HIP library here, which a run on the GPU needs"
            fail(LaunchError, "no-gpu", what, notes=[str(why)], help=["emulate() needs none"])
        for name, takes in CALLS.items():
            getattr(self.library, name).argtypes = takes
        self.library.hipGetErrorString.restype = c_char_p
        self.launch = self.library.hipModuleLaunchKernel
        self.torch = torch
        self.lost = ""
        """Why this process can no longer use the GPU, if it cannot."""
        self.captured: list = []
        """The calls in graphs of torch, which may replay them as long as the process lives."""

    def call(self, name: str, *args, of: str) -> None:
        """Calls HIP for the kernel ``of``."""
        code = getattr(self.library, name)(*args)
        if code:
            self.refuse(name, code, of)

    def refuse(self, name: str, code: int, of: str) -> None:
        """An error of HIP's."""
        said = self.library.hipGetErrorString(code).decode()
        self.library.hipGetLastError()  # (or torch would report it as its own)
        notes = [f"{name}: {said} ({code})"]
        if code == NO_DEVICE:
            what = "HIP finds no GPU here, which a run on the GPU needs"
            fail(LaunchError, "no-gpu", what, notes=notes, help=["emulate() needs none"])
        what = f"the GPU does not run `{of}`"
        if code == NO_CODE:
            what = f"`{of}` is for another GPU than `{self.name()}`"
        elif code == NO_MEMORY:
            what = f"the GPU has no memory left for `{of}`"
        fail(LaunchError, "gpu", what, notes=notes)

    def made(self, name: str, *args, of: str) -> int:
        """What a call of HIP's makes and gives by its first argument."""
        out = c_void_p()
        self.call(name, byref(out), *args, of=of)
        return out.value

    def device(self) -> int:
        """The number of the device in use."""
        out = c_int()
        self.call("hipGetDevice", byref(out), of="a kernel")
        return out.value

    def name(self) -> str:
        """What the device is called."""
        return self._said("hipDeviceGetName")

    def pci(self) -> str:
        """Where on the bus it is, as sysfs has it."""
        return self._said("hipDeviceGetPCIBusId")

    def _said(self, what: str) -> str:
        out = ctypes.create_string_buffer(256)
        self.call(what, out, 256, self.device(), of="a kernel")
        return out.value.decode()

    def function(self, kernel: Kernel) -> int:
        """The kernel's code on the device, loaded as long as the kernel lives."""
        key = "code", self.device()
        if key not in kernel.kept:
            module = self.made("hipModuleLoadData", kernel.co, of=kernel.name)
            function = self.made(
                "hipModuleGetFunction", module, kernel.name.encode(), of=kernel.name
            )
            kernel.kept[key] = function
            _at_end(kernel, self._unload, module)
        return kernel.kept[key]

    def _unload(self, module: int) -> None:
        self.library.hipDeviceSynchronize()
        self.library.hipModuleUnload(module)

    def mark(self, stream: int | None, of: str) -> int:
        """An event after all that is on a stream."""
        event = self.made("hipEventCreate", of=of)
        self.call("hipEventRecord", event, stream, of=of)
        return event

    def wait(self, event: int, seconds: float, of: str) -> None:
        """Waits for an event, and gives up on it."""
        late = clock.perf_counter() + seconds
        while code := self.library.hipEventQuery(event):
            if code != NOT_READY:
                self.refuse("hipEventQuery", code, of)
            if clock.perf_counter() > late:
                self.lose(f"`{of}` still ran on it after {seconds} s")
            clock.sleep(20e-6)

    def lose(self, why: str) -> None:
        """Gives up on the GPU."""
        self.lost = why
        self.usable()

    def usable(self) -> None:
        """Refuses to go on after a kernel that did not end."""
        if self.lost:
            notes = [self.lost]
            what = "this process can no longer use the GPU"
            fail(LaunchError, "gpu-hangs", what, notes=notes, help=["emulate() it to see why"])


def _at_end(owner, does, *args) -> None:
    """Has something done when nobody has ``owner`` any more, but not at exit: HIP is gone then."""
    weakref.finalize(owner, does, *args).atexit = False


@functools.cache
def gpu() -> Gpu:
    """The one HIP library of this process, loaded when it is first asked for."""
    return Gpu()


class Room:
    """Memory of the GPU."""

    def __init__(self, on: Gpu, size: int, of: str, uncached: bool = False):
        self.size, self._on = size, on
        flags = UNCACHED if uncached else 0
        self.address = on.made("hipExtMallocWithFlags", max(size, 256), flags, of=of)
        _at_end(self, on.library.hipFree, self.address)

    def write(self, array: np.ndarray, of: str) -> None:
        """Copies an array there."""
        self._on.call("hipMemcpyHtoD", self.address, array.ctypes.data, array.nbytes, of=of)

    def read(self, array: np.ndarray, of: str, start: int = 0) -> None:
        """Copies it into an array, from byte ``start`` on."""
        self._on.call("hipMemcpyDtoH", array.ctypes.data, self.address + start, array.nbytes, of=of)


class Placed:
    """A call on the GPU: its code, its arrays, and its arguments with the addresses of those."""

    def __init__(self, on: Gpu, call: Call, stream: int | None):
        self.on, self.kernel, self.device = on, call.kernel, on.device()
        self.function = on.function(call.kernel)
        # (Launches of two streams may overlap, and may not meet in the kernel's own memory.)
        self.own = call.own(("gpu", self.device, stream), self._make)
        self._memory, self._rooms = Memory(), []
        self.block = call.block(self._address)
        """The bytes of its arguments."""
        # What HIP takes for a launch: the grid, the workgroup, its LDS, the stream, the arguments.
        held = ctypes.create_string_buffer(self.block, max(len(self.block), 1))
        size = c_size_t(len(self.block))
        self._extra = (c_void_p * 5)(1, ctypes.addressof(held), 2, ctypes.addressof(size), 3)
        self._one = (c_void_p * 1)(ctypes.addressof(held))
        self._held = held, size
        self._shape = self.function, *call.grid, *call.group, call.lds
        needs = call.kernel.manifest and call.kernel.manifest.needs
        self._together = bool(needs and "co_resident" in needs)

    def _make(self, size: int, first: int | None, uncached: bool) -> Room:
        room = Room(self.on, size, self.kernel.name, uncached)
        if first is not None:
            first = first - (1 << 32) if first >> 31 else first
            of = self.kernel.name
            self.on.call("hipMemsetD32", room.address, first, size // 4, of=of)
            self.on.call("hipDeviceSynchronize", of=of)
        return room

    def _address(self, a, v) -> int:
        if a.kind == "ranks":
            what = f"argument `{a.name}` is memory of several ranks, which only the emulator runs"
            fail(LaunchError, "bad-launch", what)
        if a.own:
            return self.own[a.name].address
        if is_tensor(v):
            return v.data_ptr()
        if isinstance(v, int):
            if v:
                a.refuse("an array", v)
            return 0
        # (One array may be part of another.)
        at = self._memory.add(v, a.name)
        for _, first, array, _, size in self._memory.arrays[len(self._rooms) :]:
            self._rooms.append((first, array, Room(self.on, size, self.kernel.name)))
        first, _, room = max((x for x in self._rooms if x[0] <= at), key=lambda x: x[0])
        return room.address + at - first

    def there(self) -> None:
        """Copies its numpy arrays to the GPU."""
        for _, array, room in self._rooms:
            room.write(array, self.kernel.name)

    def done(self, stream: int | None, seconds: float) -> None:
        """Waits until it has run, and all that was on the stream before it."""
        event = self.on.mark(stream, self.kernel.name)
        self.on.wait(event, seconds, self.kernel.name)
        self.on.call("hipEventDestroy", event, of=self.kernel.name)

    def back(self) -> None:
        """Copies them back."""
        for _, array, room in self._rooms:
            if array.flags.writeable:
                room.read(array, self.kernel.name)

    def launch(self, stream: int | None = None) -> None:
        """Has it run on a stream, after all that is on it already."""
        on = self.on
        if on.lost:
            on.usable()
        if self._together:  # (HIP lets no other such kernel run beside it)
            name = "hipModuleLaunchCooperativeKernel"
            return on.call(name, *self._shape, stream, self._one, of=self.kernel.name)
        code = on.launch(*self._shape, stream, None, self._extra)
        if code:
            on.refuse("hipModuleLaunchKernel", code, self.kernel.name)
        return None


def place(call: Call) -> tuple[Placed, bool]:
    """A call on the GPU, and whether its arrays are torch's."""
    on, placed, stream = gpu(), call.placed, None
    # (A graph keeps the memory of the stream that the call ran on last.)
    if placed and placed.tensors and not on.torch.cuda.is_current_stream_capturing():
        stream = on.torch.cuda.current_stream(placed.device).cuda_stream
        placed = call.placed = call.streams.get(stream)
    if placed is None:
        on.usable()
        given = {a.name: v for a, v in call.pointers if not a.own and not isinstance(v, int)}
        tensors = {n: v for n, v in given.items() if is_tensor(v)}
        if tensors and len(tensors) < len(given):
            what = f"`{call.kernel.name}` is given both numpy arrays and torch tensors"
            fail(LaunchError, "bad-argument", what, notes=[f"tensors: {', '.join(tensors)}"])
        if tensors:
            _same_device(on, tensors)
            stream = on.torch.cuda.current_stream().cuda_stream
        placed = call.placed = call.streams[stream] = Placed(on, call, stream)
        placed.tensors = bool(tensors)
        call.owned = _Left(placed.own)
    return placed, placed.tensors


def _same_device(on: Gpu, tensors: dict) -> None:
    if on.torch is None:
        what = "HIP was loaded before torch, which brings another one"
        fail(LaunchError, "gpu", what, help=["import torch before the first run on the GPU"])
    now = on.torch.device("cuda", on.torch.cuda.current_device())
    for name, tensor in tensors.items():
        if tensor.device != now:
            what = f"argument `{name}` is on {tensor.device}, and the current device is {now}"
            help_ = "move it, or run in `with torch.cuda.device(tensor.device):`"
            fail(LaunchError, "bad-argument", what, help=[help_])
    if on.torch.cuda.is_current_stream_capturing():
        what = "a call cannot run for the first time while torch captures a graph"
        fail(LaunchError, "bad-launch", what, help=["run() it once before"])


class _Left(dict):
    """The kernel's own memory, read from the GPU when it is asked for."""

    def __getitem__(self, name: str) -> np.ndarray:
        room = super().__getitem__(name)
        out = np.empty(room.size, np.uint8)
        room.read(out, name)
        return out


def _stream(call: Call) -> int:
    """Torch's current stream."""
    placed = call.placed
    cuda = placed.on.torch.cuda
    if cuda.is_current_stream_capturing():
        placed.on.captured.append(call)
    return cuda.current_stream(placed.device).cuda_stream


def run(call: Call, seconds: float) -> None:
    """Runs a call: see `Call.run`."""
    placed, tensors = place(call)
    if tensors:
        return placed.launch(_stream(call))
    placed.there()
    placed.launch()
    placed.done(None, seconds)
    return placed.back()


def time(call: Call, iters: int, seconds: float) -> float:
    """The mean microseconds of a run after a first one: see `Call.time`."""
    placed, tensors = place(call)
    on, of = placed.on, call.kernel.name
    if type(iters) is not int or iters < 1:
        fail(LaunchError, "bad-argument", f"time(iters={iters!r}): a whole number from 1 on")
    stream = _stream(call) if tensors else None
    placed.there()
    placed.launch(stream)
    first = on.mark(stream, of)
    for _ in range(iters):
        placed.launch(stream)
    last, took = on.mark(stream, of), c_float()
    on.wait(last, seconds, of)
    on.call("hipEventElapsedTime", byref(took), first, last, of=of)
    for event in (first, last):
        on.call("hipEventDestroy", event, of=of)
    placed.back()
    return took.value * 1000 / iters
