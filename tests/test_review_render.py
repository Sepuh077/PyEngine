"""Regression tests for lighting, shadows, mesh caching, textures and GL setup."""
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from PIL import Image

from engine import gl_context
from engine.d3 import DirectionalLight3D, Object3D, PointLight3D, Scene3D, create_cube, create_plane, create_sphere
from engine.d3 import object3d
from engine.d3.shaders import FRAGMENT_SHADER, SHADOW_FRAGMENT_SHADER
from engine.gameobject import GameObject
from engine.graphics import LitMaterial, PBRMaterial, SpecularMaterial, UnlitMaterial
from engine.graphics.material import Material
from engine.graphics.shadow import PointShadowAtlas
from engine.graphics.textures import build_model_texture, to_rgba8

ROOT = Path(__file__).resolve().parent.parent


# -- GL context ---------------------------------------------------------------
def _fake_pygame():
    calls = {}
    pg = SimpleNamespace(GL_CONTEXT_MAJOR_VERSION="major", GL_CONTEXT_MINOR_VERSION="minor",
                         GL_CONTEXT_PROFILE_MASK="profile", GL_CONTEXT_PROFILE_CORE="core",
                         GL_CONTEXT_FORWARD_COMPATIBLE_FLAG="fwd")
    pg.display = SimpleNamespace(gl_set_attribute=lambda k, v: calls.__setitem__(k, v))
    return pg, calls


def test_macos_requests_core_profile():
    pg, calls = _fake_pygame()
    assert gl_context.request_gl_context(pg, "darwin")
    assert calls == {"major": 3, "minor": 3, "profile": "core", "fwd": 1}


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_other_platforms_keep_default_context(platform):
    pg, calls = _fake_pygame()
    assert not gl_context.request_gl_context(pg, platform)
    assert calls == {}


def test_every_gl_window_requests_the_context():
    import inspect
    from engine import testing, window_base
    from tests import window_support
    for code in (inspect.getsource(window_base.WindowBase.__init__), testing._PROBE, window_support._PROBE_SCRIPT):
        assert code.index("request_gl_context") < code.index("set_mode(")
    assert os.path.exists(window_support._GL_CONTEXT_HELPER)


# -- shaders ------------------------------------------------------------------
def test_forward_shader_fits_gl33_sampler_limit():
    assert len(re.findall(r"uniform\s+sampler", FRAGMENT_SHADER)) <= 16


def test_shadow_shader_always_writes_depth():
    assert "gl_FragDepth = gl_FragCoord.z" in SHADOW_FRAGMENT_SHADER


def test_atlas_tiles_do_not_overlap():
    atlas = PointShadowAtlas.__new__(PointShadowAtlas)
    atlas.resolution = 64
    atlas.width, atlas.height = 64 * 6, 64 * 4
    tiles = {atlas.tile_origin(s, f) for s in range(4) for f in range(6)}
    assert len(tiles) == 24
    assert all(x + 64 <= atlas.width and y + 64 <= atlas.height for x, y in tiles)


# -- light direction ----------------------------------------------------------
def _light(rotation=None, **kw):
    go = GameObject("Light")
    light = go.add_component(DirectionalLight3D(**kw))
    if rotation is not None:
        go.transform.rotation = rotation
    return light


def _vec(v):
    return np.array(tuple(v), dtype=float)


def test_default_sun_shines_down():
    scene = Scene3D()
    scene.setup()
    assert scene.light.direction.y < -0.5


def test_light_direction_follows_look_at():
    light = _light()
    light.game_object.transform.position = (0, 10, 10)
    light.game_object.transform.look_at((0, 0, 0))
    assert np.allclose(_vec(light.direction), _vec((0, -1, -1)) / np.sqrt(2), atol=1e-4)


@pytest.mark.parametrize("d", [(0.4, -1, -0.3), (0, -1, 0), (0, 1, 0), (1, 0, 0), (-0.2, -0.5, 1)])
def test_setting_direction_rotates_light(d):
    light = _light()
    light.direction = d
    want = _vec(d) / np.linalg.norm(d)
    assert np.allclose(_vec(light.direction), want, atol=1e-3)


def test_direction_set_before_attach_and_point_from():
    light = DirectionalLight3D()
    light.direction = (1, -1, 0)
    GameObject("L").add_component(light)
    assert np.allclose(_vec(light.direction), _vec((1, -1, 0)) / np.sqrt(2), atol=1e-3)
    light.point_from((0, 5, 5), (0, 0, 0))
    assert np.allclose(_vec(light.direction), _vec((0, -1, -1)) / np.sqrt(2), atol=1e-3)
    with pytest.raises(ValueError):
        light.direction = (0, 0, 0)


def test_saved_light_keeps_its_rotation(tmp_path):
    scene = Scene3D()
    scene.setup()
    scene.light._fallback_direction = scene.light.direction * -1
    before = _vec(scene.light.direction)
    path = str(tmp_path / "s.scene")
    scene.save(path)
    assert np.allclose(_vec(Scene3D.load(path).light.direction), before, atol=1e-3)


# -- mesh keys and normals ----------------------------------------------------
def _box(color, uv=None):
    mesh = trimesh.creation.box()
    if uv is None:
        mesh.visual.vertex_colors = np.tile(np.array(color, np.uint8), (len(mesh.vertices), 1))
    else:
        mesh.visual = trimesh.visual.TextureVisuals(uv=uv)
    obj = Object3D()
    obj.mesh = mesh
    return obj


def test_mesh_key_includes_colors_and_uvs():
    red, blue = _box((255, 0, 0, 255)), _box((0, 0, 255, 255))
    assert red.get_mesh_key() != blue.get_mesh_key()
    assert red.get_mesh_key() == _box((255, 0, 0, 255)).get_mesh_key()
    assert _box(None, np.zeros((8, 2))).get_mesh_key() != _box(None, np.ones((8, 2))).get_mesh_key()


def test_sphere_key_depends_on_detail():
    key = lambda r, s: create_sphere(r, subdivisions=s).get_component(Object3D).get_mesh_key()
    assert key(1, 1) != key(1, 3)
    assert key(1, 2) == key(5, 2)
    loaded = GameObject._from_prefab_dict(create_sphere(1, subdivisions=3)._to_prefab_dict())
    assert loaded.get_component(Object3D).get_mesh_key() == key(1, 3)


def test_normals_without_scipy(monkeypatch, caplog):
    ref = np.array(trimesh.creation.icosphere(subdivisions=2).vertex_normals)
    mesh = trimesh.creation.icosphere(subdivisions=2)
    assert np.allclose(object3d._compute_vertex_normals(mesh), ref, atol=1e-3)
    monkeypatch.setattr(object3d, "_HAS_SCIPY", False)
    import trimesh.geometry as geometry

    def boom(*a, **k):
        raise AssertionError("trimesh normal computation used")
    monkeypatch.setattr(geometry, "weighted_vertex_normals", boom)
    with caplog.at_level(logging.WARNING):
        for go in (create_cube(), create_plane(), create_sphere()):
            assert np.isfinite(go.get_component(Object3D)._get_flattened_geometry()[1]).all()
        obj = Object3D()
        obj.mesh = mesh
        assert np.allclose(object3d._vertex_normals(mesh), ref, atol=1e-3)


# -- textures -----------------------------------------------------------------
def _quad_image(n=64):
    """Top half red, bottom half blue, with a little variation."""
    img = np.zeros((n, n, 4), np.uint8)
    img[: n // 2] = (255, 0, 0, 255)
    img[n // 2:] = (0, 0, 255, 255)
    img[::8, ::8, 1] = 40
    return img


def _quad_mesh(img, x=0.0, mode="OPAQUE"):
    mesh = trimesh.Trimesh(vertices=[(x - 1, -1, 0), (x + 1, -1, 0), (x + 1, 1, 0), (x - 1, 1, 0)],
                           faces=[(0, 1, 2), (0, 2, 3)], process=False)
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(img), alphaMode=mode)
    mesh.visual = trimesh.visual.TextureVisuals(uv=[(0.01, 0.01), (0.99, 0.01), (0.99, 0.99), (0.01, 0.99)],
                                                material=mat)
    return mesh


def _glb(tmp_path, *meshes, name="m.glb"):
    path = str(tmp_path / name)
    trimesh.Scene(list(meshes)).export(path)
    return path


def test_opaque_gltf_uses_real_texture(tmp_path):
    img = _quad_image()
    img[..., 3] = 128  # ignored for opaque materials
    obj = Object3D(_glb(tmp_path, _quad_mesh(img)))
    assert obj._uses_texture
    assert np.allclose(obj._texture_image[..., 3], 1.0)
    assert np.allclose(obj._get_flattened_geometry()[2], 1.0)
    assert np.asarray(obj.mesh.visual.vertex_colors)[:, 1].max() < 128  # baked copy kept


def test_multipart_gltf_shares_one_atlas(tmp_path):
    other = _quad_image()[..., [1, 0, 2, 3]].copy()
    plain = trimesh.creation.box()
    plain.apply_translation((5, 0, 0))
    obj = Object3D(_glb(tmp_path, _quad_mesh(_quad_image()), _quad_mesh(other, 3), plain))
    assert obj._uses_texture
    assert len(obj._uv) == len(obj.mesh.vertices)
    assert obj._uv.min() >= 0 and obj._uv.max() <= 1


def test_atlas_gives_up_on_tiled_uvs():
    a, b = _quad_image(), _quad_image()[::-1].copy()
    c = np.ones((2, 4))
    assert build_model_texture([(a, np.array([[0, 0], [3, 3.0]]), c), (b, np.zeros((2, 2)), c)]) is None


def test_to_rgba8_handles_palette_and_gray():
    assert to_rgba8(Image.new("RGB", (4, 4), (255, 0, 0)).convert("P"))[0, 0].tolist() == [255, 0, 0, 255]
    assert to_rgba8(np.full((2, 2), 0.5))[0, 0].tolist() == [128, 128, 128, 255]
    with pytest.raises(ValueError):
        to_rgba8(np.zeros(5))


def test_color_map_round_trips(tmp_path):
    for cls in (LitMaterial, PBRMaterial, UnlitMaterial, SpecularMaterial):
        path = str(tmp_path / "m.mat3d")
        cls(color_map="wood.png").save(path)
        assert Material.load(path).color_map == "wood.png"
    assert "color_map" not in LitMaterial()._to_dict()["state"]


def test_primitives_have_uvs():
    for go in (create_cube(), create_plane(), create_sphere()):
        uv = go.get_component(Object3D)._get_flattened_geometry()[3]
        assert np.ptp(uv[:, 0]) > 0.9 and np.ptp(uv[:, 1]) > 0.9


def test_skinned_model_uses_texture():
    from engine.d3.skinned import SkinnedMesh3D, character_asset
    a = SkinnedMesh3D(character_asset("Fox.glb"))
    b = SkinnedMesh3D(character_asset("Fox.glb"))
    assert a._uses_texture and a._texture_image is b._texture_image


def test_window_is_split_into_modules():
    from engine.d3.window import Window3D
    assert Window3D._process_collisions.__module__ != "engine.d3.window"
    assert Window3D._render_shadow_pass.__module__ != "engine.d3.window"
    assert len((ROOT / "engine/d3/window.py").read_text(encoding="utf-8").splitlines()) < 1500


# -- picture tests ------------------------------------------------------------
@pytest.fixture
def view(window3d):
    """Renders a scene offscreen and samples pixels at world positions."""
    ctx = window3d._ctx
    fbo = ctx.simple_framebuffer((window3d.width, window3d.height))
    window3d._screen_fbo = fbo

    class View:
        window = window3d

        def __init__(self):
            self.scene = Scene3D()
            self.scene.setup()
            self.scene.camera.skybox = None
            self.scene.camera.background_color = (0, 0, 0)
            self.look((0, 0, 6))

        def look(self, pos, target=(0, 0, 0)):
            self.scene.camera.position = pos
            self.scene.camera.look_at(target)

        def add(self, go, material=None):
            if material is not None:
                go.get_component(Object3D).material = material
            self.scene.add_object(go)
            return go

        def render(self):
            if window3d._current_scene is not self.scene:
                window3d.show_scene(self.scene)
            errors = []
            real = window3d._render_camera

            def guarded(cam):
                try:
                    real(cam)
                except Exception as exc:
                    errors.append(exc)
                    raise
            window3d._render_camera = guarded
            try:
                window3d._render()
            finally:
                del window3d._render_camera
            if errors:
                raise errors[0]
            w, h = fbo.size
            self.img = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)[::-1].astype(float)
            return self.img

        def at(self, p):
            x, y, _ = window3d.project_point(p)
            x, y = int(x), int(y)
            return self.img[y - 2:y + 3, x - 2:x + 3].reshape(-1, 3).mean(axis=0)

    yield View()
    window3d._screen_fbo = None
    ctx.screen.use()
    fbo.release()


def _floor(view):
    return view.add(create_plane(20, 20), LitMaterial(color=(0.8, 0.8, 0.8), roughness=1.0))


@pytest.mark.window
def test_picture_floor_is_lit_by_default_sun(view):
    _floor(view)
    view.look((0, 6, 6))
    view.render()
    lit = view.at((0, 0, 0)).mean()
    view.scene.light.direction = (0.3, 1, 0.2)
    view.render()
    ambient = view.at((0, 0, 0)).mean()
    assert ambient > 20
    assert lit > ambient + 15


@pytest.mark.window
def test_picture_sun_shadow_falls_beside_cube(view):
    _floor(view)
    view.add(create_cube(2, position=(0, 2, 0)))
    light = view.scene.light
    light.direction = (1, -1, 0)
    light.ambient, light.intensity = 0.1, 2.0
    view.look((2, 12, 4), (2, 0, 0))
    view.render()
    shadow, open_ = view.at((2.6, 0, 0)).mean(), view.at((-3, 0, 0)).mean()
    top = view.at((0, 3, 0)).mean()
    assert open_ > shadow + 25
    assert top > shadow + 25  # the caster itself is lit


@pytest.mark.window
def test_picture_each_mesh_keeps_its_colors(view):
    for x, color in ((-1.5, (255, 0, 0, 255)), (1.5, (0, 0, 255, 255))):
        go = GameObject("box")
        go.transform.position = (x, 0, 0)
        obj = _box(color)
        obj.material = UnlitMaterial()
        go.add_component(obj)
        view.add(go)
    view.render()
    left, right = view.at((-1.5, 0, 0.5)), view.at((1.5, 0, 0.5))
    assert left[0] > 200 and left[2] < 50
    assert right[2] > 200 and right[0] < 50


@pytest.mark.window
@pytest.mark.parametrize("instanced", [False, True])
def test_picture_color_map_is_upright(view, instanced):
    view.window.instancing_auto = False
    view.window.enable_instancing = instanced
    mat = UnlitMaterial(color_map=_quad_image())
    view.add(create_cube(2), mat)
    view.add(create_cube(2, position=(2.5, 0, 0)), mat)
    view.render()
    assert (view.window._frame_stats["instanced_objs"] == 2) == instanced
    top, bottom = view.at((0, 0.5, 1)), view.at((0, -0.5, 1))
    assert top[0] > 200 and top[2] < 50
    assert bottom[2] > 200 and bottom[0] < 50


@pytest.mark.window
def test_picture_gltf_texture(view, tmp_path):
    go = GameObject("quad")
    go.add_component(Object3D(_glb(tmp_path, _quad_mesh(_quad_image()))))
    view.add(go, UnlitMaterial())
    view.render()
    top, bottom = view.at((0, 0.5, 0)), view.at((0, -0.5, 0))
    assert top[0] > 200 and top[2] < 50
    assert bottom[2] > 200 and bottom[0] < 50


@pytest.mark.window
def test_picture_mra_map_is_used(view):
    mat = LitMaterial(color=(1, 1, 1))
    view.add(create_cube(2), mat)
    view.scene.light.ambient = 0.8
    view.render()
    before = view.at((0, 0, 1)).mean()
    mat.mra_map = np.tile(np.array([0, 200, 0], np.uint8), (4, 4, 1))
    mat.normal_map = np.tile(np.array([128, 128, 255], np.uint8), (4, 4, 1))
    view.render()
    assert view.at((0, 0, 1)).mean() < before - 20


@pytest.mark.window
@pytest.mark.parametrize("material", [LitMaterial, SpecularMaterial])
def test_picture_second_sun_adds_light_and_own_shadow(view, material):
    view.add(create_plane(30, 30), material(color=(0.7, 0.7, 0.7)))
    view.add(create_cube(2, position=(0, 2, 0)))
    first = view.scene.light
    first.color, first.ambient, first.intensity = (1, 0, 0), 0.0, 2.0
    first.direction = (1, -1, 0)
    view.look((0, 12, 4))
    view.render()
    assert view.at((0, 0, 4))[2] < 10
    second = _light(color=(0, 0, 1), intensity=2.0, ambient=0.0)
    second.direction = (-1, -1, 0)
    view.add(second.game_object)
    view.render()
    both = view.at((0, 0, 4))
    assert both[0] > 40 and both[2] > 40
    east, west = view.at((2.6, 0, 0)), view.at((-2.6, 0, 0))
    assert east[2] > east[0] + 30    # red sun blocked
    assert west[0] > west[2] + 30    # blue sun blocked


@pytest.mark.window
def test_picture_every_point_light_casts_shadows(view):
    view.add(create_plane(60, 20), LitMaterial(color=(0.8, 0.8, 0.8), roughness=1.0))
    view.scene.light.intensity = 0.0
    view.scene.light.cast_shadows = False
    xs = (-12, -4, 4, 12)
    for x in xs:
        go = GameObject("pl")
        go.transform.position = (x - 1.5, 3, 0)
        go.add_component(PointLight3D(intensity=8.0, range=7.0, shadow_resolution=256, shadow_far=10.0))
        view.add(go)
        view.add(create_cube(1, position=(x, 1.5, 0)))
    view.look((0, 22, 8))
    view.render()
    assert view.window._point_shadow_atlas.slots == 4
    for x in xs:
        shadow, lit = view.at((x + 1.5, 0, 0)).mean(), view.at((x - 1.5, 0, 3)).mean()
        assert lit > shadow + 20, (x, lit, shadow)
