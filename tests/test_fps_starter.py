"""Tests for the pyengine startproject --fps starter."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "engine" / "templates" / "fps"


def _cli(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYENGINE_PURE_PYTHON"] = "1"
    # Windows consoles often use cp1252, so the CLI must not print characters it cannot encode.
    env["PYTHONIOENCODING"] = "cp1252"
    env["PYTHONUTF8"] = "0"
    env["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "engine.cli", *args],
        cwd=str(cwd), env=env, capture_output=True, text=True, encoding="cp1252", errors="replace", timeout=60,
    )


@pytest.fixture(scope="module")
def fps_project(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("fps")
    result = _cli(base, "startproject", "--fps", "--no-venv", "StarterArena")
    assert result.returncode == 0, result.stdout + result.stderr
    return base / "StarterArena"


def _load(project: Path):
    from engine.d3.scene import Scene3D
    root = str(project)
    saved = {name: mod for name, mod in sys.modules.items() if name == "scripts" or name.startswith("scripts.")}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, root)
    try:
        return Scene3D.load(str(project / "scenes" / "main.scene"))
    finally:
        sys.path.remove(root)


def _by_name(scene, name):
    for obj in scene.objects:
        if obj.name == name:
            return obj
    raise AssertionError(f"missing object {name}")


def _classes(obj):
    return [type(c).__name__ for c in obj.components]


def test_cli_fps_creates_scene_file_project(fps_project):
    expected = [
        "main.py", "settings.py", "README.md", "AGENTS.md", "PYENGINE_API.md", "scenes/main.scene",
        "scripts/fps_player.py", "scripts/fps_bullet.py",
        "scripts/fps_target.py", "scripts/fps_viewmodel.py",
        "assets/weapons/blaster-b.glb", "assets/weapons/blaster-d.glb",
        "assets/weapons/blaster-f.glb", "assets/weapons/blaster-g.glb",
        "assets/weapons/blaster-h.glb", "assets/weapons/CREDITS.md",
    ]
    for rel in expected:
        assert (fps_project / rel).is_file(), rel
    assert not list(fps_project.rglob("__pycache__"))


def test_cli_fps_substitutes_placeholders(fps_project):
    for rel in ("main.py", "settings.py", "README.md", "pyproject.toml", "AGENTS.md"):
        text = (fps_project / rel).read_text(encoding="utf-8")
        assert "{project_name}" not in text
        assert "StarterArena" in text
    main_src = (fps_project / "main.py").read_text(encoding="utf-8")
    assert 'print(f"Starting {GAME_TITLE}...")' in main_src
    assert "{{" not in main_src and "}}" not in main_src
    assert 'GAME_TITLE = "StarterArena"' in (fps_project / "settings.py").read_text(encoding="utf-8")
    compile(main_src, "main.py", "exec")
    assert "scenes/main.scene" in (fps_project / "settings.py").read_text(encoding="utf-8")


def test_cli_fps_flag_before_command(tmp_path):
    result = _cli(tmp_path, "--fps", "startproject", "--no-venv", "BeforeFlag")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "BeforeFlag" / "scenes" / "main.scene").is_file()


def test_cli_fps_and_2d_conflict(tmp_path):
    result = _cli(tmp_path, "startproject", "--fps", "--2d", "--no-venv", "Both")
    assert result.returncode != 0
    assert not (tmp_path / "Both").exists()


def test_default_startproject_is_not_fps(tmp_path):
    result = _cli(tmp_path, "startproject", "--no-venv", "Plain")
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "Plain" / "scripts" / "fps_player.py").exists()


def test_scene_file_holds_arena_objects(fps_project):
    data = json.loads((fps_project / "scenes" / "main.scene").read_text(encoding="utf-8"))
    assert data["_mode"] == "3d"
    names = {o["name"] for o in data["objects"]}
    for name in ("Main Camera", "Floor", "Wall Back", "Wall Front", "Wall Left", "Wall Right",
                 "Sun", "Arena Lamp", "Player", "Viewmodel Pistol", "Dummy 1", "Enemy 1"):
        assert name in names


def test_scene_loads_colliders_and_scripts(fps_project):
    scene = _load(fps_project)
    player = _by_name(scene, "Player")
    classes = _classes(player)
    for cls in ("CapsuleCollider3D", "CharacterController3D", "Rigidbody3D", "Health", "Shooter", "FpsPlayer"):
        assert cls in classes
    assert classes.count("Weapon") == 5
    for name in ("Floor", "Wall Back", "Cover Left", "Crate"):
        assert "BoxCollider3D" in _classes(_by_name(scene, name))
    targets = [o for o in scene.objects if "FpsTarget" in _classes(o)]
    assert len(targets) >= 10
    for t in targets:
        assert "Health" in _classes(t)
        assert "BoxCollider3D" in _classes(t)
    viewmodels = [o for o in scene.objects if "FpsViewmodel" in _classes(o)]
    assert len(viewmodels) == 5
    assert "DirectionalLight3D" in _classes(_by_name(scene, "Sun"))
    assert "PointLight3D" in _classes(_by_name(scene, "Arena Lamp"))
    assert "Camera3D" in _classes(_by_name(scene, "Main Camera"))


def test_scene_meshes_and_models_load(fps_project):
    from engine.d3.object3d import Object3D
    scene = _load(fps_project)
    for obj in scene.objects:
        mesh = obj.get_component(Object3D)
        if mesh is None:
            continue
        assert mesh.mesh is not None and len(mesh.mesh.vertices) > 0, obj.name
    pistol = _by_name(scene, "Viewmodel Pistol").get_component(Object3D)
    assert pistol._source_type == "file"
    assert pistol._uses_texture is True
    assert np.allclose(pistol._get_flattened_geometry()[2][:, :3], 1.0)
    colors = np.asarray(pistol.mesh.visual.vertex_colors)[:, :3]
    assert colors.max() > 0
    assert len(np.unique(colors, axis=0)) > 1


def test_scene_round_trip_keeps_components(fps_project, tmp_path):
    from engine.d3.scene import Scene3D
    from engine.d3.weapon import Shooter, Weapon
    from engine.d3.health import Health
    from engine.d3.physics.character import CharacterController3D

    scene = _load(fps_project)
    out = tmp_path / "copy" / "scenes" / "main.scene"
    out.parent.mkdir(parents=True)
    scene.save(str(out))
    # Models resolve relative to the original project, so copy the assets beside the copy.
    import shutil
    shutil.copytree(fps_project / "assets", out.parent.parent / "assets")
    root = str(fps_project)
    sys.path.insert(0, root)
    try:
        again = Scene3D.load(str(out))
    finally:
        sys.path.remove(root)
    player = _by_name(again, "Player")
    assert player.get_component(CharacterController3D) is not None
    assert player.get_component(Health) is not None
    shooter = player.get_component(Shooter)
    assert shooter is not None
    assert len(player.get_components(Weapon)) == 5
    assert "FpsPlayer" in _classes(player)
    from engine.d3.object3d import Object3D
    pistol = _by_name(again, "Viewmodel Pistol").get_component(Object3D)
    assert len(pistol.mesh.vertices) > 0


def test_template_is_packaged():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "templates/fps" in pyproject
    assert "engine/templates/fps" in manifest
    assert "templates/agents" in pyproject
    assert "engine/templates/agents" in manifest
    assert (TEMPLATE / "scenes" / "main.scene").is_file()


def test_editor_frames_scene_bounds():
    pytest.importorskip("PySide6")
    from engine.editor.mixins.scene_io import SceneIoMixin
    assert hasattr(SceneIoMixin, "_frame_editor_camera_on_scene")


def test_shadow_light_render_path_has_no_shadowed_point_light():
    import inspect
    from engine.d3.window import Window3D
    src = inspect.getsource(Window3D._render_camera)
    assert "import PointLight3D" not in src


@pytest.mark.window
def test_generated_scene_is_playable(window3d, fps_project):
    from engine.d3.health import Health
    from engine.d3.object3d import Object3D
    from engine.d3.weapon import Shooter
    from engine.input import Input, Keys, MouseButtons

    root = str(fps_project)
    sys.path.insert(0, root)
    try:
        scene = _load(fps_project)
        window3d.show_scene(scene)
        player = _by_name(scene, "Player")
        shooter = player.get_component(Shooter)
        fps = next(c for c in player.components if type(c).__name__ == "FpsPlayer")
        fps.capture_mouse = False
        fps._captured = True
        for _ in range(10):
            window3d.tick()

        start = np.asarray(tuple(player.transform.position), dtype=float)
        Input._keys_pressed.add(Keys.W)
        for _ in range(30):
            window3d.tick()
        Input._keys_pressed.discard(Keys.W)
        moved = np.asarray(tuple(player.transform.position), dtype=float)
        assert moved[2] < start[2] - 0.2

        ammo = shooter.current.ammo
        Input._mouse_buttons.add(MouseButtons.LEFT)
        window3d.tick()
        Input._mouse_buttons.discard(MouseButtons.LEFT)
        window3d.tick()
        assert shooter.current.ammo < ammo
        assert fps._shots >= 1

        shooter.select(1)
        window3d.tick()
        visible = [
            o.name for o in scene.objects
            if o.name.startswith("Viewmodel") and o.get_component(Object3D).visible
        ]
        assert visible == ["Viewmodel Rifle"]
        assert player.get_component(Health).is_alive
    finally:
        Input._keys_pressed.clear()
        Input._mouse_buttons.clear()
        if root in sys.path:
            sys.path.remove(root)
