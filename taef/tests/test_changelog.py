"""The newest release in CHANGELOG.md is the version pyproject.toml builds."""

import re
import tomllib
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parent.parent
# Absolute, because the autouse fixture moves the working directory into tmp_path; read when each test runs.
CHANGELOG = PLUGIN / "CHANGELOG.md"
PYPROJECT = PLUGIN / "pyproject.toml"

RELEASE_HEADING = re.compile(r"## \[(?P<version>\d+\.\d+\.\d+)\] - \d{4}-\d{2}-\d{2}")


def top_release(changelog: str) -> str | None:
    """The version of the first second-level heading other than [Unreleased], or None when there is none. That
    heading must read `## [X.Y.Z] - YYYY-MM-DD`."""
    for line in changelog.splitlines():
        if not line.startswith("## ") or line.rstrip() == "## [Unreleased]":
            continue
        match = RELEASE_HEADING.fullmatch(line.rstrip())
        if match is None:
            raise ValueError(f"CHANGELOG.md heading {line!r} is not `## [X.Y.Z] - YYYY-MM-DD`")
        return match["version"]
    return None


def test_top_release_is_the_first_heading_after_unreleased() -> None:
    """Bug: the reader takes the [Unreleased] heading, or the last release heading, as the newest release."""
    text = "# Changelog\n\n## [Unreleased]\n\n- a line\n\n## [1.4.0] - 2026-12-01\n\n## [1.3.9] - 2026-11-01\n"
    assert top_release(text) == "1.4.0"


def test_no_release_heading_means_no_release() -> None:
    """Bug: a CHANGELOG with only [Unreleased] reads as a release, or a link line `[1.0.0]: https://...` counts."""
    text = "# Changelog\n\n## [Unreleased]\n\n### Added\n\n- a line\n\n[1.0.0]: https://example.com/1.0.0\n"
    assert top_release(text) is None


@pytest.mark.parametrize(
    "heading",
    [
        "## [1.5.0]",
        "## [1.5.0] 2026-12-04",
        "## [1.5] - 2026-12-04",
        "## 1.5.0 - 2026-12-04",
        "## [1.5.0] - 2026-12-04 draft",
    ],
)
def test_a_release_heading_without_the_dated_form_is_refused(heading: str) -> None:
    """Bug: a top release heading that is not `## [X.Y.Z] - YYYY-MM-DD` is skipped, so the next, older release is
    compared with the version and the new release goes out with no dated entry; or text after the date is accepted."""
    text = f"# Changelog\n\n## [Unreleased]\n\n{heading}\n\n## [1.4.0] - 2026-12-01\n"
    with pytest.raises(ValueError, match="X.Y.Z"):
        top_release(text)


def test_changelog_top_release_is_the_project_version() -> None:
    """Bug: a release bumps project.version in pyproject.toml without moving the CHANGELOG entries under a
    `## [X.Y.Z] - YYYY-MM-DD` heading for it (or the heading names another version), so the published package's
    changelog does not describe it. Also: a first release bumps the version but leaves its entries under
    [Unreleased]; a plugin with no release heading has never been released, so its version is 0.0.0."""
    released = top_release(CHANGELOG.read_text(encoding="utf-8"))
    version = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"]
    if released is None:
        assert version == "0.0.0", (
            f"CHANGELOG.md has no release heading, so version {version} must stay 0.0.0 until the first release "
            "heading exists"
        )
    else:
        assert released == version, f"CHANGELOG.md's newest release is {released}, pyproject.toml's is {version}"
