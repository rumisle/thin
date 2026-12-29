"""Every test may import the old thin's runtime and kernels, where they are: they run on this core."""

from tests import old

if old.OLD.exists():
    old.install()
