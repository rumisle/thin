"""Every test may use the old thin's library, where that is."""

from tests import old

if old.OLD.exists():
    old.library()
