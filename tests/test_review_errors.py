"""Regression tests for swallowed-error logging and README accuracy."""
import ast
import logging
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from engine import log

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"

# Only guards around logging itself remain, with a little headroom.
MAX_SILENT_HANDLERS = 6


@pytest.fixture
def records():
    """Capture pyengine.ignored records independently of root handlers."""
    seen = []

    class Catcher(logging.Handler):
        def emit(self, record):
            seen.append(record)

    logger = logging.getLogger("pyengine.ignored")
    handler = Catcher(logging.DEBUG)
    old_level, old_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    log._reset_ignored()
    try:
        yield seen
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate
        log._reset_ignored()


def _swallow(context, message="boom"):
    try:
        raise ValueError(message)
    except Exception:
        log.log_ignored(context)


def test_log_ignored_records_debug_with_traceback(records):
    _swallow("test: area")
    assert len(records) == 1
    rec = records[0]
    assert rec.levelno == logging.DEBUG
    assert "test: area" in rec.getMessage()
    assert rec.exc_info[0] is ValueError and rec.exc_info[2] is not None


def test_log_ignored_once_per_context(records):
    for _ in range(50):
        _swallow("test: hot path")
    _swallow("test: other")
    assert len(records) == 2


def test_log_ignored_is_inert_when_debug_is_off(records):
    logging.getLogger("pyengine.ignored").setLevel(logging.WARNING)
    _swallow("test: quiet")
    assert records == [] and not log._ignored_seen
    # Turning debug on later still reports that context.
    logging.getLogger("pyengine.ignored").setLevel(logging.DEBUG)
    _swallow("test: quiet")
    assert len(records) == 1


def test_log_ignored_memory_is_bounded(records, monkeypatch):
    monkeypatch.setattr(log, "_MAX_IGNORED_CONTEXTS", 3)
    for i in range(10):
        _swallow(f"test: {i}")
    assert len(records) == 3 and len(log._ignored_seen) == 3


def test_log_ignored_never_raises(records, monkeypatch):
    log.log_ignored("test: outside except")
    assert records[0].exc_info is None
    log.log_ignored(["unhashable"])

    def broken(*args, **kwargs):
        raise RuntimeError("logging broke")

    monkeypatch.setattr(log._ignored_logger, "debug", broken)
    _swallow("test: broken logger")


@pytest.fixture
def pyengine_logger():
    logger = logging.getLogger("pyengine")
    old_level, old_handlers = logger.level, list(logger.handlers)
    yield logger
    logger.handlers[:] = old_handlers
    logger.setLevel(old_level)


def test_env_level_configures_logger(pyengine_logger, monkeypatch):
    monkeypatch.setenv("PYENGINE_LOG_LEVEL", " debug ")
    assert log._configure_from_env() == logging.DEBUG
    assert log._configure_from_env("INFO") == logging.INFO
    assert pyengine_logger.level == logging.INFO
    assert sum(isinstance(h, log._EnvHandler) for h in pyengine_logger.handlers) == 1


def test_env_level_unset_or_invalid(pyengine_logger, monkeypatch, caplog):
    before = (pyengine_logger.level, list(pyengine_logger.handlers))
    monkeypatch.delenv("PYENGINE_LOG_LEVEL", raising=False)
    assert log._configure_from_env() is None
    with caplog.at_level(logging.WARNING, logger="pyengine"):
        assert log._configure_from_env("LOUD") is None
    assert "Valid values: DEBUG" in caplog.text
    assert (pyengine_logger.level, list(pyengine_logger.handlers)) == before


def test_env_var_shows_ignored_errors_in_a_fresh_process():
    code = (
        "import engine\n"
        "from engine.log import log_ignored\n"
        "for _ in range(3):\n"
        "    try:\n"
        "        raise KeyError('hidden-detail')\n"
        "    except Exception:\n"
        "        log_ignored('test: subprocess')\n"
    )
    env = dict(os.environ, PYENGINE_LOG_LEVEL="DEBUG", PYENGINE_PURE_PYTHON="1",
               PYGAME_HIDE_SUPPORT_PROMPT="1", PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stderr.count("Ignored error in test: subprocess") == 1
    assert "Traceback" in out.stderr and "hidden-detail" in out.stderr


def test_gameobject_deserialize_failure_is_logged(records):
    from engine.gameobject import GameObject
    value = {"__type__": "enum", "enum_class": "no_such_module_xyz.Thing", "value": 7}
    assert GameObject._deserialize_value(value) == 7
    assert [r.getMessage().split(" (")[0] for r in records] == [
        "Ignored error in gameobject: deserialize enum"]
    assert issubclass(records[0].exc_info[0], ImportError)


def test_scriptable_lookup_failure_is_logged(records, monkeypatch):
    from engine.scriptable_object import ScriptableObject

    def fail(cls, path):
        raise OSError("unreadable")

    monkeypatch.setattr(ScriptableObject, "_find_asset_path_by_name",
                        classmethod(lambda cls, name: "x.asset"))
    monkeypatch.setattr(ScriptableObject, "load", classmethod(fail))
    assert ScriptableObject.get("no-such-asset-xyz") is None
    assert len(records) == 1 and "scriptable_object" in records[0].getMessage()


def test_asset_index_still_skips_bad_files(tmp_path, monkeypatch):
    from engine.scriptable_object import ScriptableObject
    monkeypatch.setattr(ScriptableObject, "_asset_name_to_path", {})
    (tmp_path / "bad.asset").write_text("{nope", encoding="utf-8")
    (tmp_path / "list.asset").write_text("[1, 2]", encoding="utf-8")
    (tmp_path / "bin.asset").write_bytes(b"\xff\xfe\x00")
    (tmp_path / "good.asset").write_text('{"_name": "Good"}', encoding="utf-8")
    ScriptableObject._build_asset_index(str(tmp_path))
    assert list(ScriptableObject._asset_name_to_path) == ["Good"]


def test_editor_narrowed_and_logged_handlers(records, tmp_path):
    pytest.importorskip("PySide6")
    from engine.editor.mixins.scene_io import SceneIoMixin
    from engine.editor.undo import FieldChangeCommand

    assert SceneIoMixin._detect_scene_mode(tmp_path / "missing.scene") == "3d"
    scene = tmp_path / "a.scene"
    for text, mode in (("{", "3d"), ("[]", "3d"), ('{"camera": null}', "3d"),
                       ('{"_mode": "2d"}', "2d")):
        scene.write_text(text, encoding="utf-8")
        assert SceneIoMixin._detect_scene_mode(scene) == mode

    class Odd:
        def to_tuple(self):
            raise RuntimeError("no tuple")

    odd = Odd()
    assert FieldChangeCommand._freeze_value(odd) is odd
    assert any("editor.undo: to_tuple" in r.getMessage() for r in records)


def _is_broad(handler):
    node = handler.type
    if node is None:
        return True
    nodes = node.elts if isinstance(node, ast.Tuple) else [node]
    return any(isinstance(n, ast.Name) and n.id in ("Exception", "BaseException") for n in nodes)


@pytest.fixture(scope="module")
def engine_trees():
    return {p.relative_to(ENGINE).as_posix(): ast.parse(p.read_text(encoding="utf-8-sig"))
            for p in ENGINE.rglob("*.py")}


def _silent_handlers(trees):
    counts = Counter()
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if (isinstance(node, ast.ExceptHandler) and _is_broad(node)
                    and all(isinstance(s, (ast.Pass, ast.Continue)) for s in node.body)):
                counts[name] += 1
    return counts


def test_silent_broad_handlers_stay_capped(engine_trees):
    counts = _silent_handlers(engine_trees)
    total = sum(counts.values())
    assert total <= MAX_SILENT_HANDLERS, (
        f"{total} silent 'except Exception: pass' handlers in engine/ "
        f"(limit {MAX_SILENT_HANDLERS}): {dict(counts.most_common())}. Catch the specific "
        "exception or call engine.log.log_ignored('area: what failed').")


@pytest.mark.parametrize("name", ["editor/window.py", "editor/mixins/play_mode.py",
                                  "editor/undo.py", "gameobject.py"])
def test_priority_files_have_no_silent_handlers(engine_trees, name):
    assert not _silent_handlers({name: engine_trees[name]})


def test_log_ignored_is_imported_where_used(engine_trees):
    for name, tree in engine_trees.items():
        if name == "log.py":
            continue
        nodes = list(ast.walk(tree))
        used = any(isinstance(n, ast.Name) and n.id == "log_ignored" for n in nodes)
        if used:
            assert any(isinstance(n, ast.ImportFrom) and any(a.name == "log_ignored" for a in n.names)
                       for n in nodes), f"{name} uses log_ignored without importing it"


def test_readme_links_and_claims():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Sepuh077/3D-engine" not in text
    assert "git clone https://github.com/Sepuh077/PyEngine.git\ncd PyEngine" in text
    assert "https://github.com/Sepuh077/PyEngine/issues" in text
    assert "**Post-process** (default on)" not in text
    assert "PYENGINE_LOG_LEVEL=DEBUG" in text
