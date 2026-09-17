"""Regression tests for scene/prefab load, inspector defaults, and editor imports."""
import os
import tempfile

import pytest

from engine.component import InspectorField, Script
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.scene import Scene3D
from engine.gameobject import GameObject, Prefab
from engine.transform import Transform


class _UpdateScript(Script):
    scores = InspectorField(list, default=None, list_item_type=int)

    def update(self):
        pass

    def fixed_update(self):
        pass


def test_inspector_list_defaults_are_not_shared():
    a = _UpdateScript()
    b = _UpdateScript()
    assert a.scores == []
    assert b.scores == []
    assert a.scores is not b.scores
    a.scores.append(1)
    assert b.scores == []


def test_scene_load_registers_updatables_and_transform_index():
    scene = Scene3D()
    player = GameObject("player")
    player.add_component(_UpdateScript())
    player.add_component(Rigidbody3D())
    scene.add_object(player)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "roundtrip.scene")
        scene.save(path)
        loaded = Scene3D.load(path)

    names = [obj.name for obj in loaded.objects]
    assert "player" in names
    loaded_player = next(obj for obj in loaded.objects if obj.name == "player")
    assert loaded_player in loaded._updatables
    assert loaded_player in loaded._fixed_updatables
    assert loaded_player.transform is loaded_player.get_component(Transform)
    assert loaded_player._rigidbody is not None


def test_prefab_instances_get_unique_ids():
    Prefab._registry.clear()
    src = GameObject("unit")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "unit.prefab")
        prefab = Prefab.create_from_gameobject(src, path)
        a = prefab.instantiate()
        b = prefab.instantiate()
    assert a._id != b._id
    assert a._id != src._id


def test_parent_cycle_is_rejected():
    a = GameObject("a")
    b = GameObject("b")
    a.transform.parent = b.transform
    with pytest.raises(ValueError):
        b.transform.parent = a.transform


def test_transform_axes_use_columns():
    import numpy as np

    go = GameObject("axes")
    go.transform.rotation = (0, 90, 0)
    right = np.asarray(go.transform.right, dtype=float)
    # 90 deg yaw around Y: local +X should point roughly toward -Z or +Z
    assert abs(float(np.linalg.norm(right)) - 1.0) < 1e-5
    forward = np.asarray(go.transform.forward, dtype=float)
    assert abs(float(np.dot(right, forward))) < 1e-5


def test_editor_mixin_modules_import_their_types():
    pytest.importorskip("PySide6")
    from engine.editor.mixins import files_panel, play_mode, scene_io

    assert hasattr(files_panel, "FileIconView")
    assert hasattr(files_panel, "ConsoleWidget")
    assert hasattr(play_mode, "EditorScene")
    assert hasattr(play_mode, "EditorScene2D")
    assert hasattr(scene_io, "EditorScene")
    assert hasattr(scene_io, "EditorScene2D")
