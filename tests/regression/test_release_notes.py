"""The release notes keep one page for the next version, dated ``the-future``, at the top of the index."""

import re
from pathlib import Path

NOTES = Path(__file__).resolve().parents[2] / "docs" / "release-notes"


def _included() -> list[Path]:
    index = (NOTES / "index.md").read_text()
    return [NOTES / name for name in re.findall(r"```\{include\} /release-notes/(.+?\.md)", index)]


def _heading(page: Path) -> str:
    return page.read_text().splitlines()[0]


def test_every_included_page_exists_and_is_a_version():
    pages = _included()
    assert pages
    for page in pages:
        assert page.exists(), page
        assert re.fullmatch(r"\d+\.\d+\.\d+\.md", page.name), page.name
        assert _heading(page).startswith(f"### {page.stem} "), _heading(page)


def test_one_page_for_the_next_version_at_the_top():
    pages = _included()
    future = [p.name for p in pages if "the-future" in _heading(p)]
    assert future == [pages[0].name], (
        "docs/release-notes/index.md must include exactly one X.Y.Z.md dated `the-future`, first; "
        "start it from blank.md (see docs/contributing.md)"
    )


def test_every_version_page_is_included():
    pages = {p.name for p in NOTES.glob("*.md") if re.fullmatch(r"\d+\.\d+\.\d+\.md", p.name)}
    assert pages == {p.name for p in _included()}
