"""Tests for engine.gc_control and WindowBase GC lifecycle integration."""
import gc
import weakref

import pytest

from engine import GCController, collect_now, freeze_scene, get_gc_stats
from engine.gc_control import get_active_controller
from tests.window_support import has_display, make_window3d, safe_close


def _make_cycle():
    class Node:
        pass
    a, b = Node(), Node()
    a.other = b
    b.other = a
    return weakref.ref(a)


def test_gc_controller_lifecycle_restores_enabled_state():
    was_enabled = gc.isenabled()
    gc.enable()
    ctrl = GCController(enabled=True, debug=True)
    try:
        ctrl.activate()
        assert ctrl.active is True
        assert gc.isenabled() is False
        assert get_active_controller() is ctrl

        ctrl.on_scene_loaded()
        assert ctrl.frozen is True
        assert gc.isenabled() is False

        ctrl.end_of_frame()
        stats = ctrl.get_stats()
        assert stats["collections"] >= 2
        assert stats["by_generation"][0] >= 1
        assert stats["total_ms"] >= 0.0
    finally:
        ctrl.restore()
        if not was_enabled:
            gc.disable()

    assert ctrl.active is False
    assert ctrl.frozen is False
    assert get_active_controller() is None
    assert gc.isenabled() is True
    assert ctrl._gc_callback not in gc.callbacks


def test_gc_controller_restores_disabled_state():
    was_enabled = gc.isenabled()
    gc.disable()
    ctrl = GCController(enabled=True)
    try:
        ctrl.activate()
        ctrl.on_scene_loaded()
        ctrl.restore()
        assert gc.isenabled() is False
    finally:
        if was_enabled:
            gc.enable()


def test_gc_controller_disabled_is_noop():
    was_enabled = gc.isenabled()
    gc.enable()
    ctrl = GCController(enabled=False, debug=True)
    try:
        ctrl.activate()
        assert ctrl.active is False
        assert gc.isenabled() is True
        assert ctrl.on_scene_loaded() == 0
        assert ctrl.end_of_frame() == 0
        ctrl.restore()
        assert gc.isenabled() is True
    finally:
        if not was_enabled:
            gc.disable()


def test_scene_switch_unfreezes_and_reclaims_old_cycles():
    was_enabled = gc.isenabled()
    gc.enable()
    ctrl = GCController(enabled=True)
    try:
        ctrl.activate()
        # Simulate first scene creating an object with a cycle that is live at freeze time
        class SceneNode:
            pass
        a, b = SceneNode(), SceneNode()
        a.other = b
        b.other = a
        ref = weakref.ref(a)

        ctrl.on_scene_loaded()
        assert ctrl.frozen is True

        # Drop references (simulating switching away from the old scene)
        del a, b
        # Next scene load must unfreeze so old cyclic garbage is reclaimed
        ctrl.on_scene_loaded()
        assert ref() is None
        assert ctrl.frozen is True
    finally:
        ctrl.restore()
        if not was_enabled:
            gc.disable()


def test_public_collect_now_and_get_gc_stats():
    was_enabled = gc.isenabled()
    gc.enable()
    ctrl = GCController(enabled=True, debug=True)
    try:
        ctrl.activate()
        ctrl.on_scene_loaded()
        ref = _make_cycle()
        collect_now(generation=2)
        assert ref() is None
        assert get_gc_stats()["active"] is True
        assert gc.isenabled() is False
    finally:
        ctrl.restore()
        if not was_enabled:
            gc.disable()


@pytest.mark.skipif(not has_display(), reason="OpenGL display unavailable")
def test_window3d_gc_integration_and_restore():
    from engine.d3 import Scene3D, Window3D
    was_enabled = gc.isenabled()
    gc.enable()
    win = None
    try:
        win = make_window3d(128, 96, "gc-test")
        assert win.gc_controller.active is True
        assert gc.isenabled() is False
        scene = Scene3D()
        win.show_scene(scene)
        assert win.gc_controller.frozen is True
        win.tick(0)
        assert gc.isenabled() is False
        win.close()
        assert win.gc_controller.active is False
        assert gc.isenabled() is True
    finally:
        safe_close(win)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


@pytest.mark.skipif(not has_display(), reason="OpenGL display unavailable")
def test_window3d_manage_gc_false():
    from engine.d3 import Window3D
    from tests.window_support import prepare_for_gl_window
    was_enabled = gc.isenabled()
    gc.enable()
    win = None
    try:
        prepare_for_gl_window()
        win = Window3D(128, 96, "no-gc", auto_load_scriptable_assets=False, manage_gc=False)
        assert win.gc_controller.active is False
        assert gc.isenabled() is True
    finally:
        safe_close(win)
        if was_enabled:
            gc.enable()
        else:
            gc.disable()
