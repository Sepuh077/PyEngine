import re
from pathlib import Path

import pytest

from engine import agentdocs, apiref

ROOT = Path(__file__).resolve().parents[1]


def test_api_reference_is_up_to_date():
    stale = apiref.stale()
    assert not stale, f"API reference is stale ({stale}). Run: python -m engine.apiref"


def test_api_reference_check_mode(tmp_path, monkeypatch, capsys):
    target = tmp_path / "API.md"
    monkeypatch.setattr(apiref, "targets", lambda: [target])
    assert apiref.main(["--check"]) == 1
    assert apiref.main([]) == 0
    assert apiref.main(["--check"]) == 0
    text = target.read_text(encoding="utf-8")
    assert "### Shooter()" in text and "create_shooter(" in text


def test_api_reference_ignores_line_endings(tmp_path, monkeypatch):
    text = apiref.generate()
    target = tmp_path / "API.md"
    target.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setattr(apiref, "targets", lambda: [target])
    assert apiref.stale(text) == []
    target.write_bytes(text.encode("utf-8") + b"changed")
    assert apiref.stale(text) == [target]

    src = tmp_path / "src"
    for _, mods in apiref.SECTIONS:
        for path, _, _ in mods:
            dst = src / f"{path}.py"
            dst.parent.mkdir(parents=True, exist_ok=True)
            body = apiref._read(apiref.ENGINE_DIR / f"{path}.py")
            dst.write_bytes(body.replace("\n", "\r\n").encode("utf-8"))
    monkeypatch.setattr(apiref, "ENGINE_DIR", src)
    assert apiref.generate() == text


def test_api_summary_ignores_docstring_indentation():
    import ast
    a = ast.parse('def f():\n    """First line\n    second line\n    \n    More."""')
    b = ast.parse('def f():\n    """First line\nsecond line\n\nMore."""')
    assert apiref._summary(a.body[0]) == apiref._summary(b.body[0]) == "First line second line"


def test_documented_imports_resolve():
    import importlib
    for _, mods in apiref.SECTIONS:
        for _, module, names in mods:
            mod = importlib.import_module(module)
            for name in names:
                assert hasattr(mod, name), f"{module}.{name}"


@pytest.mark.parametrize("kind", ["3D", "2D", "FPS"])
def test_project_agents_md(tmp_path, kind):
    assert agentdocs.write(tmp_path, "Demo", kind) == ["AGENTS.md", "PYENGINE_API.md"]
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for heading in ("## Project layout", "## Core concepts", "## Lifecycle", "## Recipes",
                    "## Pitfalls", "## Run and verify"):
        assert heading in text
    assert "test-run" in text


def test_root_agents_md_links_resolve():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for link in re.findall(r"\]\(([^)#]+)\)", text):
        if "://" not in link:
            assert (ROOT / link).exists(), link
