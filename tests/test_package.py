"""What is installed: one version, and a package that says it has types."""

import importlib.metadata
import re
from pathlib import Path

import thin


def test_the_version_is_cargos():
    cargo = (Path(__file__).parents[1] / "Cargo.toml").read_text()
    version = re.search(r'^version = "(.+)"$', cargo, re.M)[1]
    assert thin.__version__ == importlib.metadata.version("thin") == version


def test_type_checkers_are_told():
    assert (Path(thin.__file__).parent / "py.typed").exists()
