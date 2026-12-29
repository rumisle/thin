import pytest

from tests.hw.chip import Chip, NoChipError


@pytest.fixture(scope="session")
def chip():
    try:
        chip = Chip()
    except NoChipError as e:
        pytest.skip(str(e))
    with chip:
        yield chip
