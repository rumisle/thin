"""thin: AMD GPU kernels written instruction by instruction in Python."""

import importlib

_FROM = {
    "Call": "kernel",
    "Diag": "errors",
    "Kernel": "kernel",
    "KernelDef": "kernel",
    "LaunchError": "errors",
    "RunError": "errors",
    "cdiv": "kernel",
    "compile": "kernel",
    "target": "target",
    "targeting": "target",
}
"""The public names and the module of each, which is loaded when one of them is asked for."""

__all__ = list(_FROM)


def __getattr__(name: str):
    if name == "__version__":
        from importlib.metadata import version

        return version("thin")
    if name not in _FROM:
        raise AttributeError(f"module 'thin' has no attribute {name!r}")
    return getattr(importlib.import_module(f"thin.{_FROM[name]}"), name)


def _lacking(cpuinfo: str) -> list[str]:
    """What thin's Rust half is compiled for and an x86 CPU lacks, by Linux's description of it."""
    flags = next((line.split() for line in cpuinfo.splitlines() if line.startswith("flags")), None)
    return [] if flags is None else [f for f in ("avx2", "fma", "bmi2") if f not in flags]


def _check_cpu() -> None:
    try:
        with open("/proc/cpuinfo") as f:
            lacking = _lacking(f.read(8192))  # the first core's
    except OSError:
        return
    if lacking:
        what = ", ".join(lacking).upper()
        raise ImportError(f"thin needs an x86-64-v3 CPU, and this one has no {what}")


_check_cpu()
