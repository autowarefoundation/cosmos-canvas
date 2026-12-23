import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bump_version", Path(__file__).resolve().parent.parent / "tools" / "bump_version.py"
)
bump_version = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bump_version)

PYPROJECT = """\
[project]
name = "cosmos-canvas"
version = "0.2.0"
dependencies = ["carla-canvas>=0.4"]

[project.optional-dependencies]
test = ["pytest"]

[tool.other]
version = "9.9.9"
"""


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("patch", "0.2.1"), ("minor", "0.3.0"), ("major", "1.0.0"), ("1.4.2", "1.4.2")],
)
def test_bump_changes_only_the_project_version(tmp_path, spec, expected):
    path = tmp_path / "pyproject.toml"
    path.write_text(PYPROJECT)
    assert bump_version.bump(spec, path) == expected
    assert path.read_text() == PYPROJECT.replace('version = "0.2.0"', f'version = "{expected}"')
    assert bump_version.current_version(path) == expected


def test_the_version_of_another_table_is_not_read(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text('[tool.other]\nversion = "9.9.9"\n\n[project]\nname = "x"\nversion = "0.2.0"\n')
    assert bump_version.current_version(path) == "0.2.0"


def test_a_project_table_without_a_version_fails(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text('[project]\nname = "x"\n\n[tool.other]\nversion = "9.9.9"\n')
    with pytest.raises(SystemExit):
        bump_version.current_version(path)


@pytest.mark.parametrize("spec", ["minor ", "1.4", "v1.4.2", "next"])
def test_a_bad_spec_fails(spec):
    with pytest.raises(SystemExit):
        bump_version.next_version("0.2.0", spec)


def test_the_repository_version_is_x_y_z():
    assert bump_version._SEMVER.fullmatch(bump_version.current_version())
