"""Engine cursor request and editor play-mode cursor mirroring."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "engine" / "templates" / "fps"


@pytest.fixture(autouse=True)
def _reset_cursor():
    from engine.input import Input
    Input.reset_cursor()
    yield
    Input.reset_cursor()


def test_input_cursor_defaults_and_setter():
    from engine.input import Input
    assert Input.cursor_visible is True
    assert Input.cursor_locked is False
    Input.set_cursor(visible=False, locked=True)
    assert Input.cursor_visible is False
    assert Input.cursor_locked is True
    Input.cursor_visible = True
    Input.cursor_locked = False
    assert Input.get_cursor_visible() is True
    assert Input.get_cursor_locked() is False
    Input.set_cursor_visible(False)
    assert Input.cursor_visible is False
    Input.set_cursor_locked(True)
    assert Input.cursor_locked is True
    Input.reset_cursor()
    assert Input.cursor_visible is True
    assert Input.cursor_locked is False


def test_pygame_cursor_calls_are_recorded_without_display(monkeypatch):
    import pygame
    from engine.input import Input
    from engine.input.input import install_pygame_cursor_hooks

    install_pygame_cursor_hooks()
    monkeypatch.setattr(pygame.display, "get_surface", lambda: None)
    try:
        pygame.mouse.set_visible(False)
    except Exception:
        pass
    assert Input.cursor_visible is False
    try:
        pygame.event.set_grab(True)
    except Exception:
        pass
    assert Input.cursor_locked is True
    try:
        pygame.mouse.set_visible(True)
        pygame.event.set_grab(False)
    except Exception:
        pass
    assert Input.cursor_visible is True
    assert Input.cursor_locked is False


def _fps_player_class():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fps_player_cursor_test", TEMPLATE / "scripts" / "fps_player.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FpsPlayer


def test_fps_player_records_cursor_without_pygame_display(monkeypatch):
    import pygame
    from engine.input import Input
    monkeypatch.setattr(pygame.display, "get_surface", lambda: None)
    FpsPlayer = _fps_player_class()
    player = FpsPlayer()
    player.set_mouse_captured(True)
    assert Input.cursor_visible is False
    assert Input.cursor_locked is True
    assert player._captured is True
    player.set_mouse_captured(False)
    assert Input.cursor_visible is True
    assert Input.cursor_locked is False
    assert player._captured is False


def test_fps_player_recapture_hook_restores_capture():
    from engine.input import Input
    FpsPlayer = _fps_player_class()
    player = FpsPlayer()
    player.set_mouse_captured(True)
    player.set_mouse_captured(False)
    player.on_cursor_recapture()
    assert player._captured is True
    assert Input.cursor_locked is True
    assert Input.cursor_visible is False


class _FakeCursor:
    def __init__(self, shape):
        self._shape = shape

    def shape(self):
        return self._shape


class _FakeViewport:
    def __init__(self):
        from PySide6 import QtCore
        from PySide6 import QtGui
        self._cursor = QtGui.QCursor(QtCore.Qt.CursorShape.ArrowCursor)
        self.grabbed = False

    def cursor(self):
        return self._cursor

    def setCursor(self, cursor):
        from PySide6 import QtGui
        shape = cursor.shape() if isinstance(cursor, QtGui.QCursor) else cursor
        self._cursor = QtGui.QCursor(shape)

    def rect(self):
        from PySide6 import QtCore
        return QtCore.QRect(0, 0, 400, 300)

    def mapToGlobal(self, point):
        return point

    def grabMouse(self):
        self.grabbed = True

    def releaseMouse(self):
        self.grabbed = False

    def setFocus(self):
        pass


class _FakeScene:
    def __init__(self):
        self.objects = []
        self.motions = []
        self.presses = []
        self.releases = []
        self.keys = []

    def _comps(self):
        for obj in self.objects:
            for comp in obj.components:
                yield comp

    def on_mouse_motion(self, x, y, dx, dy):
        self.motions.append((x, y, dx, dy))
        for comp in self._comps():
            comp.on_mouse_motion(x, y, dx, dy)

    def on_mouse_press(self, x, y, button, modifiers):
        self.presses.append(button)
        for comp in self._comps():
            comp.on_mouse_press(x, y, button, modifiers)

    def on_mouse_release(self, x, y, button, modifiers):
        self.releases.append(button)

    def on_key_press(self, key, modifiers):
        self.keys.append(key)
        for comp in self._comps():
            comp.on_key_press(key, modifiers)

    def on_key_release(self, key, modifiers):
        pass

    def on_cursor_recapture(self):
        for comp in self._comps():
            comp.on_cursor_recapture()

    def on_cursor_release(self):
        for comp in self._comps():
            comp.on_cursor_release()


class _FakeObject:
    def __init__(self, comps):
        self.components = comps


class _FakeMouseEvent:
    def __init__(self, x, y, button):
        from PySide6 import QtCore
        self._pos = QtCore.QPoint(x, y)
        self._button = button

    def pos(self):
        return self._pos

    def button(self):
        return self._button


@pytest.fixture
def fake_editor():
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets
    from engine.editor.mixins.play_mode import PlayModeMixin
    from engine.editor.window import EditorWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class Host(PlayModeMixin):
        def __init__(self):
            self._viewport = _FakeViewport()
            self._window = type("W", (), {"_mouse_position": (0, 0)})()
            self._scene = _FakeScene()
            self._playing = False
            self._paused = False
            self._camera_control = {"last_mouse_pos": None}
            self._hierarchy_tree = type("T", (), {"clearSelection": lambda self: None})()

        def _select_object(self, obj):
            self.selected = obj

        _on_mouse_pressed = EditorWindow._on_mouse_pressed
        _on_mouse_released = EditorWindow._on_mouse_released
        _on_mouse_moved = EditorWindow._on_mouse_moved
        _on_key_pressed = EditorWindow._on_key_pressed
        _map_qt_key_to_pygame = EditorWindow._map_qt_key_to_pygame
        _on_key_released = EditorWindow._on_key_released
        _viewport_mouse_to_pixels = EditorWindow._viewport_mouse_to_pixels
        _deselect_all = EditorWindow._deselect_all

    host = Host()
    yield host
    host._playing = False
    host._end_play_cursor()


def _shape(host):
    return host._viewport.cursor().shape()


def _enter_play(host, fps):
    host._scene.objects.append(_FakeObject([fps]))
    host._prepare_play_cursor()
    fps.set_mouse_captured(True)
    host._playing = True
    host._begin_play_cursor()


def test_editor_play_cursor_follows_game_request(fake_editor):
    from PySide6 import QtCore
    from engine.input import Input
    host = fake_editor
    fps = _fps_player_class()()
    _enter_play(host, fps)
    assert _shape(host) == QtCore.Qt.CursorShape.BlankCursor
    assert host._viewport.grabbed

    Input.set_cursor(visible=True, locked=False)
    host._sync_play_cursor()
    assert _shape(host) == QtCore.Qt.CursorShape.ArrowCursor
    assert not host._viewport.grabbed

    Input.set_cursor(visible=False, locked=True)
    host._sync_play_cursor()
    assert _shape(host) == QtCore.Qt.CursorShape.BlankCursor

    host._playing = False
    host._end_play_cursor()
    assert _shape(host) == QtCore.Qt.CursorShape.ArrowCursor
    assert Input.cursor_visible is True
    assert Input.cursor_locked is False


def test_editor_escape_releases_and_click_recaptures(fake_editor):
    from PySide6 import QtCore
    from engine.input import Input, Keys
    host = fake_editor
    fps = _fps_player_class()()
    _enter_play(host, fps)
    assert _shape(host) == QtCore.Qt.CursorShape.BlankCursor

    host._deselect_all()
    assert host._play_cursor_released is True
    assert _shape(host) == QtCore.Qt.CursorShape.ArrowCursor
    assert Keys.ESCAPE in host._scene.keys
    assert fps._captured is False

    host._camera_control["last_mouse_pos"] = (10, 10)
    host._on_mouse_moved(_FakeMouseEvent(40, 30, QtCore.Qt.MouseButton.NoButton))
    assert host._scene.motions[-1][2:] == (0, 0)

    press = _FakeMouseEvent(50, 50, QtCore.Qt.MouseButton.LeftButton)
    host._on_mouse_pressed(press)
    assert host._play_cursor_released is False
    assert _shape(host) == QtCore.Qt.CursorShape.BlankCursor
    assert fps._captured is True
    assert Input.cursor_locked is True
    assert host._scene.presses == []
    assert 1 not in Input._mouse_buttons

    release = _FakeMouseEvent(50, 50, QtCore.Qt.MouseButton.LeftButton)
    host._on_mouse_released(release)
    assert host._scene.releases == []

    host._on_mouse_pressed(press)
    assert host._scene.presses == [1]
    host._on_mouse_released(release)
    Input._mouse_buttons.clear()

    host._playing = False
    host._end_play_cursor()
    assert _shape(host) == QtCore.Qt.CursorShape.ArrowCursor


def test_editor_escape_key_handler_releases_cursor(fake_editor):
    from PySide6 import QtCore, QtGui
    from engine.input import Keys
    host = fake_editor
    fps = _fps_player_class()()
    _enter_play(host, fps)
    event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Escape, QtCore.Qt.KeyboardModifier.NoModifier)
    host._on_key_pressed(event)
    assert host._play_cursor_released is True
    assert _shape(host) == QtCore.Qt.CursorShape.ArrowCursor
    assert Keys.ESCAPE in host._scene.keys
    assert fps._captured is False
    host._playing = False
    host._end_play_cursor()


def test_editor_locked_mouse_motion_is_forwarded(fake_editor):
    from PySide6 import QtCore
    host = fake_editor
    fps = _fps_player_class()()
    _enter_play(host, fps)
    center = host._viewport.rect().center()
    host._play_warp_target = None
    host._camera_control["last_mouse_pos"] = (center.x(), center.y())
    host._on_mouse_moved(_FakeMouseEvent(center.x() + 12, center.y() - 5, QtCore.Qt.MouseButton.NoButton))
    assert host._scene.motions[-1][2:] == (12, -5)
    host._playing = False
    host._end_play_cursor()


@pytest.mark.window
def test_editor_window_play_cursor(tmp_path):
    pytest.importorskip("PySide6")
    import subprocess
    from tests.window_support import require_display, skip_or_fail
    require_display()
    from PySide6 import QtCore, QtWidgets, QtTest
    from engine.input import Input

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYENGINE_PURE_PYTHON"] = "1"
    env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "engine.cli", "startproject", "--fps", "--no-venv", "CursorArena"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    project = tmp_path / "CursorArena"

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from engine.editor.window import EditorWindow
    editor = EditorWindow(str(project), mode="3d")
    editor.resize(900, 600)
    editor.show()

    def pump(n=10):
        for _ in range(n):
            app.processEvents()
            time.sleep(0.01)

    pump(20)
    if editor._window is None:
        editor._init_engine()
    if editor._window is None:
        skip_or_fail("editor engine did not start")

    try:
        editor._on_play_clicked()
        pump()
        assert editor._playing
        assert editor._viewport.cursor().shape() == QtCore.Qt.CursorShape.BlankCursor
        assert Input.cursor_visible is False

        QtTest.QTest.keyClick(editor._viewport, QtCore.Qt.Key.Key_Escape)
        pump()
        assert editor._play_cursor_released is True
        assert editor._viewport.cursor().shape() == QtCore.Qt.CursorShape.ArrowCursor

        center = editor._viewport.rect().center()
        QtTest.QTest.mouseClick(editor._viewport, QtCore.Qt.MouseButton.LeftButton,
                                QtCore.Qt.KeyboardModifier.NoModifier, center)
        pump()
        assert editor._play_cursor_released is False
        assert editor._viewport.cursor().shape() == QtCore.Qt.CursorShape.BlankCursor

        editor._on_stop_clicked()
        pump()
        assert editor._viewport.cursor().shape() == QtCore.Qt.CursorShape.ArrowCursor
    finally:
        if editor._playing:
            editor._on_stop_clicked()
        editor._scene_dirty = False
        editor.close()
        pump(3)
