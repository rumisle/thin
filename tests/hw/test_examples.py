"""Every kernel of the examples gives the emulator's bytes on the GPU."""

import subprocess
import sys

import pytest

from tests.hw.chip import NoChipError, _chip, alone


def test_the_examples():
    try:
        _chip()
        with alone():
            command = [sys.executable, "-m", "pytest", "-q", "-p", "tests.hw.both"]
            command += ["tests/test_examples.py"]
            done = subprocess.run(command, timeout=300, capture_output=True, text=True)
    except NoChipError as e:
        pytest.skip(str(e))
    if "No module named 'thin.lib'" in done.stdout:
        pytest.skip("thin has no library yet")
    print(done.stdout[-3000:])
    assert done.returncode == 0
