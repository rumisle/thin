"""A pytest plugin: what a test emulates runs on the GPU after it, and must give the same bytes.

uv run python -m pytest -p tests.hw.both tests/test_examples.py
"""

import numpy as np

from thin.kernel import Call

emulate = Call.emulate


def both(call: Call, **how) -> dict:
    """`Call.emulate`, and then `Call.run` on what was given."""
    arrays = {n: a for n, a in call.arrays().items() if isinstance(a, np.ndarray)}
    given = {n: a.copy() for n, a in arrays.items()}
    emulate(call, **how)
    if call.kernel.target != "gfx1201":
        return call.arrays()
    want = {n: a.copy() for n, a in arrays.items()}
    for n, a in arrays.items():
        if a.flags.writeable:
            a[...] = given[n]
    call.run()
    for n, a in arrays.items():
        differ = np.flatnonzero(a.view(np.uint8) != want[n].view(np.uint8))
        assert not differ.size, f"`{n}` of `{call.kernel.name}`: {differ.size} bytes, {differ[:4]}"
    return call.arrays()


def pytest_configure() -> None:
    """From here on."""
    Call.emulate = both
