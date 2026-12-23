#!/usr/bin/env python3
"""Bumps the package version, the `version` of pyproject.toml's [project] table.
The auto-release job of .github/workflows/release.yml calls it for a merged PR's
release label.

    tools/bump_version.py patch          # 0.2.0 -> 0.2.1
    tools/bump_version.py minor          # 0.2.0 -> 0.3.0
    tools/bump_version.py major          # 0.2.0 -> 1.0.0
    tools/bump_version.py 1.4.2          # set exactly
    tools/bump_version.py --current      # print the version, change nothing

The one line printed is the new (or current) version.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
_TABLE = re.compile(r"(?m)^\[([^\]]+)\]\s*$")
_LINE = re.compile(r'(?m)^(version\s*=\s*)"([^"]+)"')
_SEMVER = re.compile(r"\d+\.\d+\.\d+")


def _project_span(text: str) -> tuple[int, int]:
    """Where the [project] table's body starts and ends in pyproject.toml."""
    tables = list(_TABLE.finditer(text))
    for i, table in enumerate(tables):
        if table.group(1).strip() == "project":
            end = tables[i + 1].start() if i + 1 < len(tables) else len(text)
            return table.end(), end
    raise SystemExit("no [project] table in pyproject.toml")


def _find(text: str, path: Path) -> re.Match[str]:
    start, end = _project_span(text)
    match = _LINE.search(text, start, end)
    if match is None:
        raise SystemExit(f'no version = "..." in the [project] table of {path}')
    return match


def current_version(path: Path = PYPROJECT) -> str:
    return _find(path.read_text(), path).group(2)


def next_version(current: str, spec: str) -> str:
    if spec not in {"major", "minor", "patch"}:
        if not _SEMVER.fullmatch(spec):
            raise SystemExit(f"expected major|minor|patch or an X.Y.Z version, got {spec!r}")
        return spec
    if not _SEMVER.fullmatch(current):
        raise SystemExit(f"cannot bump {current!r}: not an X.Y.Z version; give one explicitly")
    major, minor, patch = (int(part) for part in current.split("."))
    if spec == "major":
        return f"{major + 1}.0.0"
    if spec == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def bump(spec: str, path: Path = PYPROJECT) -> str:
    text = path.read_text()
    match = _find(text, path)
    new = next_version(match.group(2), spec)
    path.write_text(f'{text[: match.start()]}{match.group(1)}"{new}"{text[match.end() :]}')
    return new


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print(current_version() if argv[0] == "--current" else bump(argv[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
