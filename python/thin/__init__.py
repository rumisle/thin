"""thin: AMD GPU kernels written instruction by instruction in Python."""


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
