"""Editor viewport: selected-only colliders, click selection and transform gizmos."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _project(tmp_path: Path, flag: str, name: str) -> Path:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYENGINE_PURE_PYTHON"] = "1"
    env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    result = subprocess.run(
        [sys.executable, "-m", "engine.cli", "startproject", flag, "--no-venv", name],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return tmp_path / name


class _Editor:
    def __init__(self, project: Path, mode: str):
        from PySide6 import QtWidgets
        from engine.editor.window import EditorWindow
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        self.ed = EditorWindow(str(project), mode=mode)
        self.ed.resize(960, 640)
        self.ed.show()
        self.pump(20)
        if self.ed._window is None:
            self.ed._init_engine()
        if self.ed._window is None:
            from tests.window_support import skip_or_fail
            skip_or_fail("editor engine did not start")
        self.win = self.ed._window

    def pump(self, n=8):
        for _ in range(n):
            self.app.processEvents()
            time.sleep(0.01)

    def close(self):
        if getattr(self.ed, "_playing", False):
            self.ed._on_stop_clicked()
        self.ed._scene_dirty = False
        self.ed.close()
        self.pump(3)

    def mouse(self, kind, x, y, modifiers=None):
        from PySide6 import QtCore, QtGui
        modifiers = modifiers if modifiers is not None else QtCore.Qt.KeyboardModifier.NoModifier
        dpr = self.ed._viewport.devicePixelRatio()
        pos = QtCore.QPointF(float(x) / dpr, float(y) / dpr)
        left = QtCore.Qt.MouseButton.LeftButton
        none = QtCore.Qt.MouseButton.NoButton
        if kind == "press":
            ev = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonPress, pos, self.ed._viewport.mapToGlobal(pos), left, left, modifiers)
            self.ed._on_mouse_pressed(ev)
        elif kind == "move":
            ev = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseMove, pos, self.ed._viewport.mapToGlobal(pos), none, left, modifiers)
            self.ed._on_mouse_moved(ev)
        else:
            ev = QtGui.QMouseEvent(QtCore.QEvent.Type.MouseButtonRelease, pos, self.ed._viewport.mapToGlobal(pos), left, none, modifiers)
            self.ed._on_mouse_released(ev)

    def click(self, x, y, modifiers=None):
        self.mouse("press", x, y, modifiers)
        self.mouse("release", x, y, modifiers)

    def drag(self, x0, y0, x1, y1):
        self.mouse("press", x0, y0)
        self.mouse("move", (x0 + x1) * 0.5, (y0 + y1) * 0.5)
        self.mouse("move", x1, y1)
        self.mouse("release", x1, y1)

    def render(self):
        # grabFramebuffer() renders one frame through paintGL itself.
        return self.ed._viewport.grabFramebuffer()


def _selected(ed):
    return [o.name for o in ed._selection.game_objects]


@pytest.fixture
def editor3d(tmp_path):
    pytest.importorskip("PySide6")
    from tests.window_support import require_display
    require_display()
    host = _Editor(_project(tmp_path, "--fps", "Arena"), "3d")
    try:
        yield host
    finally:
        host.close()


@pytest.fixture
def editor2d(tmp_path):
    pytest.importorskip("PySide6")
    from tests.window_support import require_display
    require_display()
    host = _Editor(_project(tmp_path, "--2d", "Flat"), "2d")
    try:
        yield host
    finally:
        host.close()


def _frame_3d(host, target):
    ed = host.ed
    ed._camera_control["target"] = np.array(tuple(target.transform.world_position), dtype="float32")
    ed._camera_control["distance"] = 8.0
    ed._camera_control["azimuth"] = 40.0
    ed._camera_control["elevation"] = 30.0
    ed._update_camera_position()
    host.pump(5)


def _add_cube(ed, name, position, parent=None):
    import trimesh
    from engine.gameobject import GameObject
    from engine.d3.object3d import Object3D
    from engine.d3.physics import BoxCollider3D
    go = GameObject(name)
    obj = Object3D()
    obj.mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    go.add_component(obj)
    go.add_component(BoxCollider3D())
    ed._scene.add_object(go)
    if parent is not None:
        go.transform.parent = parent.transform
    go.transform.position = position
    return go


def _add_sprite(ed, name, position, size=(1.0, 1.0), parent=None):
    from engine.gameobject import GameObject
    from engine.d2.object2d import Object2D
    from engine.d2.physics.collider import BoxCollider2D
    go = GameObject(name)
    go.add_component(Object2D(color=(0.9, 0.5, 0.2), size=size))
    go.add_component(BoxCollider2D(size=(1.0, 1.0)))
    ed._scene.add_object(go)
    if parent is not None:
        go.transform.parent = parent.transform
    go.transform.position = position
    return go


def _setup_2d(host):
    ed = host.ed
    for obj in list(ed._scene.objects):
        if obj.get_components(__import__("engine.d2.object2d", fromlist=["Object2D"]).Object2D):
            ed._scene.remove_object(obj)
    parent = _add_sprite(ed, "Parent", (0.0, 0.0, 0.0), size=(2.0, 1.0))
    parent.transform.rotation = (0.0, 0.0, 30.0)
    child = _add_sprite(ed, "Child", (2.0, 0.0, 0.0), parent=parent)
    other = _add_sprite(ed, "Other", (-3.0, 1.0, 0.0), size=(1.5, 1.5))
    ed._refresh_hierarchy()
    ed._camera_control["cam_x"] = 0.0
    ed._camera_control["cam_y"] = 0.0
    ed._camera_control["zoom"] = 60.0
    ed._update_camera_position()
    host.pump(5)
    return parent, child, other


def _drawn_colliders_3d(host):
    win = host.win
    drawn = []
    original = win.draw_collider

    def spy(obj, *args, **kwargs):
        drawn.append(obj.name)
        return original(obj, *args, **kwargs)

    win.draw_collider = spy
    try:
        host.render()
    finally:
        win.draw_collider = original
    return drawn


@pytest.mark.window
def test_3d_colliders_only_for_selected_objects(editor3d):
    host = editor3d
    ed = host.ed
    objs = {o.name: o for o in ed._scene.objects}
    crate = objs["Crate"]
    _frame_3d(host, crate)
    ed._select_object(None)
    assert _drawn_colliders_3d(host) == []
    ed._select_object(crate)
    assert [o.name for o in host.win.editor_selected_objects] == ["Crate"]
    assert _drawn_colliders_3d(host) == ["Crate"]
    other = next(o for o in ed._scene.objects if o is not crate and o.name == "Floor")
    ed._select_objects([crate, other])
    assert sorted(_drawn_colliders_3d(host)) == ["Crate", "Floor"]


@pytest.mark.window
def test_2d_colliders_only_for_selected_objects(editor2d):
    host = editor2d
    ed = host.ed
    parent, child, other = _setup_2d(host)
    win = host.win
    seen = []
    from engine.d2.physics.collider import BoxCollider2D
    originals = {}
    for obj in (parent, child, other):
        coll = obj.get_component(BoxCollider2D)
        originals[obj.name] = coll.update_bounds
        def spy(coll=coll, name=obj.name, orig=coll.update_bounds):
            seen.append(name)
            return orig()
        coll.update_bounds = spy

    ed._select_object(None)
    seen.clear()
    host.render()
    assert seen == []
    ed._select_object(child)
    assert [o.name for o in win.editor_selected_objects] == ["Child"]
    seen.clear()
    host.render()
    assert set(seen) == {"Child"}


@pytest.mark.window
def test_3d_click_selects_object_under_cursor(editor3d):
    host = editor3d
    ed, win = host.ed, host.win
    objs = {o.name: o for o in ed._scene.objects}
    crate = objs["Crate"]
    _frame_3d(host, crate)
    ed._select_object(None)
    sp = win.project_point(tuple(crate.transform.world_position))
    host.click(sp[0], sp[1])
    assert _selected(ed) == ["Crate"]
    assert [o.name for o in win.editor_selected_objects] == ["Crate"]

    # Empty corner of the viewport deselects.
    host.click(3, 3)
    assert _selected(ed) == []
    assert list(win.editor_selected_objects) == []

    # A parented mesh is picked where it is drawn.
    parent = _add_cube(ed, "Parent3", tuple(crate.transform.world_position))
    parent.transform.rotation = (0.0, 40.0, 0.0)
    child = _add_cube(ed, "Child3", (0.0, 2.5, 0.0), parent=parent)
    ed._refresh_hierarchy()
    host.pump(3)
    sp = win.project_point(tuple(child.transform.world_position))
    host.click(sp[0], sp[1])
    assert _selected(ed) == ["Child3"]


@pytest.mark.window
def test_2d_click_selects_object_under_cursor(editor2d):
    host = editor2d
    ed, win = host.ed, host.win
    parent, child, other = _setup_2d(host)
    ed._select_object(None)
    sp = win.project_point(tuple(child.transform.position))
    host.click(sp[0], sp[1])
    assert _selected(ed) == ["Child"]
    assert [o.name for o in win.editor_selected_objects] == ["Child"]
    sp = win.project_point(tuple(other.transform.position))
    host.click(sp[0], sp[1])
    assert _selected(ed) == ["Other"]
    host.click(3, 3)
    assert _selected(ed) == []


def _axis_pixel(host, obj, axis_dir, fraction=0.6):
    g = host.ed._translate_gizmo
    win = host.win
    cam = win.active_camera_override
    center = g._center([obj])
    scale = g._screen_scale(center, cam, win)
    c = win.project_point(tuple(center))
    p = win.project_point(tuple(center + axis_dir * fraction * scale))
    return center, scale, c, p


@pytest.mark.window
def test_3d_gizmo_sits_on_selection_and_drags(editor3d):
    from engine.editor.gizmo import (
        MODE_TRANSLATE, MODE_ROTATE, MODE_SCALE, AXIS_X, AXIS_Y, AXIS_NONE,
    )
    host = editor3d
    ed, win = host.ed, host.win
    crate = {o.name: o for o in ed._scene.objects}["Crate"]
    _frame_3d(host, crate)
    parent = _add_cube(ed, "Parent3", tuple(crate.transform.world_position))
    parent.transform.rotation = (0.0, 35.0, 15.0)
    child = _add_cube(ed, "Child3", (1.5, 0.5, 0.0), parent=parent)
    ed._refresh_hierarchy()
    host.pump(3)
    ed._select_object(child)
    g = ed._translate_gizmo

    center = g._center([child])
    np.testing.assert_allclose(center, tuple(child.transform.world_position), atol=1e-5)

    # Move along X.
    ed._set_gizmo_mode(MODE_TRANSLATE)
    center, scale, c, mid = _axis_pixel(host, child, np.array([1.0, 0.0, 0.0]))
    assert g.hit_test(mid[0], mid[1], win, [child]) == AXIS_X
    before = np.array(tuple(child.transform.world_position), dtype=float)
    tip = win.project_point(tuple(center + np.array([scale, 0.0, 0.0])))
    host.drag(mid[0], mid[1], mid[0] + (tip[0] - c[0]) * 0.4, mid[1] + (tip[1] - c[1]) * 0.4)
    after = np.array(tuple(child.transform.world_position), dtype=float)
    assert after[0] - before[0] > 0.2
    np.testing.assert_allclose(after[1:], before[1:], atol=1e-4)
    assert _selected(ed) == ["Child3"]
    ed._undo_manager.undo()
    np.testing.assert_allclose(tuple(child.transform.world_position), before, atol=1e-4)

    # Rotate around Y.
    ed._set_gizmo_mode(MODE_ROTATE)
    center, scale, c, _ = _axis_pixel(host, child, np.array([1.0, 0.0, 0.0]))
    ring = g._ring_points(center, np.array([0.0, 1.0, 0.0]), scale)
    hit_i = None
    for i, p in enumerate(ring[:-1]):
        sp = win.project_point(tuple(p))
        if sp is not None and g.hit_test(sp[0], sp[1], win, [child]) == AXIS_Y:
            hit_i = i
            break
    assert hit_i is not None
    p0 = win.project_point(tuple(ring[hit_i]))
    p1 = win.project_point(tuple(ring[(hit_i + 5) % (len(ring) - 1)]))
    before_rot = np.array(tuple(child.transform.world_rotation), dtype=float)
    host.drag(p0[0], p0[1], p1[0], p1[1])
    after_rot = np.array(tuple(child.transform.world_rotation), dtype=float)
    assert np.max(np.abs(after_rot - before_rot)) > 5.0
    np.testing.assert_allclose(tuple(child.transform.world_position), center, atol=1e-3)
    ed._undo_manager.undo()
    np.testing.assert_allclose(tuple(child.transform.world_rotation), before_rot, atol=1e-3)

    # Scale along local X.
    ed._set_gizmo_mode(MODE_SCALE)
    direction = g._axis_direction(AXIS_X, [child])
    center, scale, c, mid = _axis_pixel(host, child, direction)
    assert g.hit_test(mid[0], mid[1], win, [child]) == AXIS_X
    before_s = np.array(tuple(child.transform.scale_xyz), dtype=float)
    tip = win.project_point(tuple(center + direction * scale))
    host.drag(mid[0], mid[1], mid[0] + (tip[0] - c[0]) * 0.4, mid[1] + (tip[1] - c[1]) * 0.4)
    after_s = np.array(tuple(child.transform.scale_xyz), dtype=float)
    assert after_s[0] > before_s[0] + 0.1
    np.testing.assert_allclose(after_s[1:], before_s[1:], atol=1e-4)
    assert g.hit_test(c[0], c[1], win, [child]) != AXIS_NONE
    ed._set_gizmo_mode(MODE_TRANSLATE)


@pytest.mark.window
def test_2d_gizmo_sits_on_drawn_sprite_and_drags(editor2d):
    from engine.editor.gizmo import MODE_TRANSLATE, MODE_ROTATE, MODE_SCALE, AXIS_X, AXIS_Y, AXIS_Z
    host = editor2d
    ed, win = host.ed, host.win
    parent, child, other = _setup_2d(host)
    ed._select_object(child)
    g = ed._translate_gizmo

    # Window2D draws the sprite at its local position.
    np.testing.assert_allclose(g._center([child])[:2], tuple(child.transform.position)[:2], atol=1e-5)

    ed._set_gizmo_mode(MODE_TRANSLATE)
    center, scale, c, mid = _axis_pixel(host, child, np.array([1.0, 0.0, 0.0]))
    drawn = win.project_point(tuple(child.transform.position))
    np.testing.assert_allclose(c[:2], drawn[:2], atol=0.5)
    assert g.hit_test(mid[0], mid[1], win, [child]) == AXIS_X
    before = np.array(tuple(child.transform.position), dtype=float)
    host.drag(mid[0], mid[1], mid[0] + 50, mid[1])
    after = np.array(tuple(child.transform.position), dtype=float)
    assert after[0] > before[0] + 0.3
    assert abs(after[1] - before[1]) < 1e-3
    ed._undo_manager.undo()
    np.testing.assert_allclose(tuple(child.transform.position), before, atol=1e-4)

    ed._set_gizmo_mode(MODE_ROTATE)
    center, scale, c, _ = _axis_pixel(host, child, np.array([1.0, 0.0, 0.0]))
    ring = g._ring_points(center, np.array([0.0, 0.0, 1.0]), scale)
    p0 = win.project_point(tuple(ring[0]))
    p1 = win.project_point(tuple(ring[6]))
    assert g.hit_test(p0[0], p0[1], win, [child]) == AXIS_Z
    host.drag(p0[0], p0[1], p1[0], p1[1])
    assert abs(float(child.transform.rotation[2])) > 10.0
    np.testing.assert_allclose(tuple(child.transform.position)[:2], before[:2], atol=1e-4)
    ed._undo_manager.undo()
    assert abs(float(child.transform.rotation[2])) < 1e-3

    ed._set_gizmo_mode(MODE_SCALE)
    center, scale, c, mid = _axis_pixel(host, child, np.array([1.0, 0.0, 0.0]))
    assert g.hit_test(mid[0], mid[1], win, [child]) == AXIS_X
    host.drag(mid[0], mid[1], mid[0] + 40, mid[1])
    assert float(child.transform.scale_xyz[0]) > 1.1
    assert abs(float(child.transform.scale_xyz[1]) - 1.0) < 1e-3
    ed._set_gizmo_mode(MODE_TRANSLATE)


@pytest.mark.window
def test_play_mode_left_click_does_not_change_selection(editor3d):
    host = editor3d
    ed, win = host.ed, host.win
    crate = {o.name: o for o in ed._scene.objects}["Crate"]
    _frame_3d(host, crate)
    ed._select_object(None)
    ed._on_play_clicked()
    host.pump(5)
    try:
        assert ed._playing
        sp = win.project_point(tuple(crate.transform.world_position))
        host.click(sp[0], sp[1])
        assert _selected(ed) == []
    finally:
        ed._on_stop_clicked()
        host.pump(3)


def _wheel(host, widget, dy=-120, target=None):
    from PySide6 import QtCore, QtGui, QtWidgets
    target = target or widget
    local = target.rect().center()
    ev = QtGui.QWheelEvent(
        QtCore.QPointF(local),
        QtCore.QPointF(target.mapToGlobal(local)),
        QtCore.QPoint(0, 0),
        QtCore.QPoint(0, dy),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QtWidgets.QApplication.sendEvent(target, ev)
    host.pump(2)


def _pixel(img, x, y):
    c = img.pixelColor(int(round(x)), int(round(y)))
    return np.array([c.red(), c.green(), c.blue()], dtype=float)


@pytest.mark.window
def test_inspector_wheel_scrolls_panel_without_changing_values(editor3d):
    from PySide6 import QtWidgets
    from engine.editor.widgets import NoWheelComboBox, NoWheelSpinBox, NoWheelIntSpinBox, NoWheelSlider
    host = editor3d
    ed = host.ed
    crate = {o.name: o for o in ed._scene.objects}["Crate"]
    ed._select_object(crate)
    host.pump(5)
    scroll = ed._inspector_scroll
    bar = scroll.verticalScrollBar()
    assert bar.maximum() > bar.minimum()

    combos = [c for c in scroll.findChildren(QtWidgets.QComboBox) if c.isVisible()]
    assert combos
    assert all(isinstance(c, NoWheelComboBox) for c in combos)
    # A raw combo added later must also be covered by the inspector guard.
    raw = QtWidgets.QComboBox(scroll.widget())
    raw.addItems(["a", "b", "c"])
    raw.setCurrentIndex(1)
    scroll.widget().layout().addWidget(raw)
    raw.show()
    host.pump(3)

    for combo in combos + [raw]:
        bar.setValue(0)
        host.pump(2)
        before = combo.currentIndex()
        _wheel(host, combo)
        assert combo.currentIndex() == before
        assert bar.value() > 0
        line = combo.lineEdit()
        if line is not None:
            bar.setValue(0)
            _wheel(host, combo, target=line)
            assert combo.currentIndex() == before
            assert bar.value() > 0
        # Choosing an item still works.
        if combo.count() > 1:
            combo.setCurrentIndex(1 if before == 0 else 0)
            assert combo.currentIndex() != before
            combo.setCurrentIndex(before)

    spins = [s for s in scroll.findChildren(QtWidgets.QAbstractSpinBox) if s.isVisible()]
    assert spins
    assert all(isinstance(s, (NoWheelSpinBox, NoWheelIntSpinBox)) for s in spins)
    for spin in spins[:6]:
        bar.setValue(0)
        before = spin.value()
        _wheel(host, spin)
        assert spin.value() == before
        assert bar.value() > 0
        line = spin.lineEdit()
        if line is not None:
            bar.setValue(0)
            _wheel(host, spin, target=line)
            assert spin.value() == before
            assert bar.value() > 0

    slider = QtWidgets.QSlider(__import__("PySide6").QtCore.Qt.Orientation.Horizontal, scroll.widget())
    slider.setRange(0, 100)
    slider.setValue(50)
    scroll.widget().layout().addWidget(slider)
    slider.show()
    host.pump(3)
    bar.setValue(0)
    _wheel(host, slider)
    assert slider.value() == 50
    assert bar.value() > 0
    slider.deleteLater()
    raw.deleteLater()
    host.pump(3)
    _ = NoWheelSlider


def _gizmo_pixels(host, center_world, radius=12):
    win = host.win
    win.editor_show_gizmo = False
    hidden = host.render()
    win.editor_show_gizmo = True
    shown = host.render()
    c = win.project_point(tuple(center_world))
    cx, cy = int(round(c[0])), int(round(c[1]))
    changed = 0
    for y in range(cy - radius, cy + radius + 1):
        for x in range(cx - radius, cx + radius + 1):
            if np.max(np.abs(_pixel(hidden, x, y) - _pixel(shown, x, y))) > 40:
                changed += 1
    return changed


def _inside(img, x, y):
    return 0 <= x < img.width() and 0 <= y < img.height()


def _rotate_ring_samples(host, band=3):
    """Pixel coordinates lying on the rotate gizmo rings."""
    from engine.editor.gizmo import _gizmo_camera, _camera_forward
    win = host.win
    g = host.ed._translate_gizmo
    objs = list(win.editor_selected_objects)
    center = g._center(objs)
    cam = _gizmo_camera(win)
    scale = g._screen_scale(center, cam, win)
    radius = g.SHAFT_LENGTH * scale
    rings = []
    for axis_id in g._rotate_axes():
        axis = g._axis_direction(axis_id, objs)
        rings.append(g._ring_points(center, axis, radius, segments=360))
    if not g._IS_2D:
        rings.append(g._ring_points(center, _camera_forward(cam), radius * 1.15, segments=360))
    samples = set()
    for ring in rings:
        for point in ring:
            sp = win.project_point(tuple(point))
            if sp is None:
                continue
            px, py = int(round(sp[0])), int(round(sp[1]))
            for dy in range(-band, band + 1):
                for dx in range(-band, band + 1):
                    if dx * dx + dy * dy <= band * band:
                        samples.add((px + dx, py + dy))
    return samples


def _assert_gizmo_on_top(host, center_world, occluder):
    from engine.editor.gizmo import MODE_TRANSLATE, MODE_ROTATE, MODE_SCALE
    ed, win = host.ed, host.win
    for mode in (MODE_TRANSLATE, MODE_ROTATE, MODE_SCALE):
        ed._set_gizmo_mode(mode)
        if mode != MODE_ROTATE:
            changed = _gizmo_pixels(host, center_world)
            assert changed > 40, (mode, changed)
            continue
        # Rotate rings sit away from the centre, so sample the rings themselves.
        win.editor_show_gizmo = False
        hidden = host.render()
        win.editor_show_gizmo = True
        shown = host.render()
        home = tuple(occluder.transform.position)
        occluder.transform.position = (home[0] + 1000.0, home[1] + 1000.0, home[2])
        win.editor_show_gizmo = False
        uncovered = host.render()
        occluder.transform.position = home
        win.editor_show_gizmo = True
        host.render()
        covered = 0
        on_top = 0
        for x, y in _rotate_ring_samples(host):
            if not _inside(hidden, x, y):
                continue
            base = _pixel(hidden, x, y)
            if np.max(np.abs(base - _pixel(uncovered, x, y))) <= 40:
                continue
            covered += 1
            if np.max(np.abs(base - _pixel(shown, x, y))) > 40:
                on_top += 1
        # The occluder must cover a good part of the ring, and the ring must
        # still be drawn over that covered part.
        assert covered > 200, (mode, "ring not covered", covered)
        assert on_top > 80, (mode, on_top, covered)
    ed._set_gizmo_mode(MODE_TRANSLATE)


@pytest.mark.window
def test_3d_gizmo_draws_on_top_of_occluding_geometry(editor3d):
    host = editor3d
    ed, win = host.ed, host.win
    crate = {o.name: o for o in ed._scene.objects}["Crate"]
    _frame_3d(host, crate)
    cam = win.active_camera_override or ed._scene.camera
    cpos = np.array(tuple(cam.game_object.transform.world_position), dtype=float)
    opos = np.array(tuple(crate.transform.world_position), dtype=float)
    slab = _add_cube(ed, "Occluder", tuple(opos + (cpos - opos) * 0.4))
    slab.transform.scale = (3.0, 3.0, 3.0)
    ed._select_object(crate)
    host.pump(3)
    _assert_gizmo_on_top(host, opos, slab)
    assert [o.name for o in win.editor_selected_objects] == ["Crate"]


@pytest.mark.window
def test_2d_gizmo_draws_on_top_of_covering_sprite(editor2d):
    from engine.d2.object2d import Object2D
    host = editor2d
    ed = host.ed
    parent, child, other = _setup_2d(host)
    # Large enough to cover the whole rotate ring (about 110 px from the centre).
    cover = _add_sprite(ed, "Cover", (2.0, 0.0, 0.0), size=(8.0, 8.0))
    cover.get_components(Object2D)[0].sorting_order = 50
    ed._camera_control["cam_x"] = 2.0
    ed._camera_control["cam_y"] = 0.0
    ed._update_camera_position()
    ed._select_object(child)
    host.pump(3)
    _assert_gizmo_on_top(host, np.array(tuple(child.transform.position), dtype=float), cover)
    assert [o.name for o in host.win.editor_selected_objects] == ["Child"]
