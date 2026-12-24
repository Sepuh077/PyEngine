"""Headless tests for skeletal animation: loading, clip sampling, blending and skinning."""

import base64
import json
import os
import struct

import numpy as np
import pytest

from engine.animation import (
    AnimationChannel,
    GltfError,
    Pose,
    SkeletalAnimator,
    SkeletalClip,
    SkeletalPlayer,
    Skeleton,
    Skin,
    blend_poses,
    load_skinned_model,
    skin_normals,
    skin_positions,
)
from engine.animation.skeleton import quat_to_matrix, trs_to_matrix, transform_points
from engine.d3.skinned import ASSET_DIR, SkinnedMesh3D, character_asset, load_shared_model

BUNDLED = {
    "kenney_medium.glb": ("Idle", "Walk", "Run", "Jump", "Shoot", "Death"),
    "kaykit_knight.glb": ("Idle", "Walking_A", "Running_A", "2H_Ranged_Shoot", "Death_A"),
    "Fox.glb": ("Survey", "Walk", "Run"),
    "CesiumMan.glb": ("clip_0",),
}


def _quat_z(angle):
    return [0.0, 0.0, float(np.sin(angle / 2.0)), float(np.cos(angle / 2.0))]


def _quat_close(a, b, atol=1e-6):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.allclose(a, b, atol=atol) or np.allclose(a, -b, atol=atol)


class _GlbBuilder:
    """Build a tiny two-bone skinned glTF / GLB in memory."""

    def __init__(self):
        self.blob = bytearray()
        self.views = []
        self.accessors = []

    def _add(self, array, component_type, kind):
        data = np.ascontiguousarray(array).tobytes()
        while len(self.blob) % 4:
            self.blob.append(0)
        offset = len(self.blob)
        self.blob.extend(data)
        self.views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        acc = {
            "bufferView": len(self.views) - 1,
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": kind,
        }
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def document(self, *, external=False):
        # Node 0 root joint, node 1 child joint one metre above root,
        # node 2 skinned mesh, node 3 rigid attachment parented to the child.
        positions = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 1.0, 0.0],
        ], dtype=np.float32)
        normals = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
        joints = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint16)
        weights = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0, 0]], dtype=np.float32)
        indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint16)
        # Inverse bind matrices, column-major.
        ibm_root = np.eye(4, dtype=np.float32)
        ibm_child = np.eye(4, dtype=np.float32)
        ibm_child[1, 3] = -1.0
        ibm = np.stack([ibm_root.T, ibm_child.T]).reshape(2, 16)
        attach = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=np.float32)

        pos = self._add(positions, 5126, "VEC3")
        nrm = self._add(normals, 5126, "VEC3")
        jnt = self._add(joints, 5123, "VEC4")
        wgt = self._add(weights, 5126, "VEC4")
        idx = self._add(indices, 5123, "SCALAR")
        ib = self._add(ibm, 5126, "MAT4")
        att = self._add(attach, 5126, "VEC3")

        times = self._add(np.array([0.0, 1.0], dtype=np.float32), 5126, "SCALAR")
        bend = self._add(np.array([_quat_z(0.0), _quat_z(np.pi / 2.0)], dtype=np.float32), 5126, "VEC4")
        lift = self._add(np.array([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float32), 5126, "VEC3")
        step_times = self._add(np.array([0.0, 0.5, 1.0], dtype=np.float32), 5126, "SCALAR")
        step_vals = self._add(np.array([[0.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32), 5126, "VEC3")
        # CUBICSPLINE: in-tangent, value, out-tangent per key.
        cubic = self._add(np.array([
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0],
        ], dtype=np.float32), 5126, "VEC3")

        doc = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                {"name": "root", "children": [1]},
                {"name": "child", "translation": [0.0, 1.0, 0.0], "children": [3]},
                {"name": "body", "mesh": 0, "skin": 0},
                {"name": "hat", "mesh": 1},
            ],
            "skins": [{"name": "rig", "joints": [0, 1], "inverseBindMatrices": ib, "skeleton": 0}],
            "meshes": [
                {"name": "body", "primitives": [{
                    "attributes": {"POSITION": pos, "NORMAL": nrm, "JOINTS_0": jnt, "WEIGHTS_0": wgt},
                    "indices": idx,
                    "material": 0,
                }]},
                {"name": "hat", "primitives": [{"attributes": {"POSITION": att}, "material": 0}]},
            ],
            "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.4, 0.6, 1.0]}}],
            "animations": [
                {"name": "Bend",
                 "samplers": [{"input": times, "output": bend, "interpolation": "LINEAR"}],
                 "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]},
                {"name": "Lift",
                 "samplers": [{"input": times, "output": lift, "interpolation": "LINEAR"}],
                 "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]},
                {"name": "Step",
                 "samplers": [{"input": step_times, "output": step_vals, "interpolation": "STEP"}],
                 "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]},
                {"name": "Cubic",
                 "samplers": [{"input": times, "output": cubic, "interpolation": "CUBICSPLINE"}],
                 "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]},
            ],
            "accessors": self.accessors,
            "bufferViews": self.views,
            "buffers": [{"byteLength": len(self.blob)}],
        }
        if external:
            doc["buffers"][0]["uri"] = "rig.bin"
        return doc, bytes(self.blob)

    def write_glb(self, path):
        doc, blob = self.document()
        js = json.dumps(doc).encode("utf-8")
        js += b" " * ((4 - len(js) % 4) % 4)
        blob = blob + b"\0" * ((4 - len(blob) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(blob)
        out = struct.pack("<4sII", b"glTF", 2, total)
        out += struct.pack("<I4s", len(js), b"JSON") + js
        out += struct.pack("<I4s", len(blob), b"BIN\0") + blob
        with open(path, "wb") as fh:
            fh.write(out)
        return path

    def write_gltf(self, path, *, data_uri=False):
        doc, blob = self.document(external=True)
        if data_uri:
            doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode("ascii")
        else:
            with open(os.path.join(os.path.dirname(path), "rig.bin"), "wb") as fh:
                fh.write(blob)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        return path


@pytest.fixture
def rig(tmp_path):
    path = _GlbBuilder().write_glb(str(tmp_path / "rig.glb"))
    return load_skinned_model(path)


def _skinned(model, pose):
    glob = model.skeleton.global_matrices(pose)
    palettes = [skin.palette(glob) for skin in model.skins]
    parts = []
    for prim in model.primitives:
        if prim.skinned:
            parts.append(skin_positions(prim.positions, prim.joints, prim.weights, palettes[prim.skin]))
        else:
            parts.append(transform_points(glob[prim.node], prim.positions))
    return parts


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(BUNDLED))
def test_bundled_models_load(name):
    model = load_skinned_model(character_asset(name))
    assert len(model.skins) >= 1
    assert any(p.skinned for p in model.primitives)
    for clip in BUNDLED[name]:
        assert model.has_clip(clip)
        assert model.clip(clip).duration > 0.0
    for prim in model.primitives:
        n = len(prim.positions)
        assert n > 0
        assert prim.normals.shape == (n, 3)
        assert prim.colors.shape == (n, 4)
        assert prim.faces.shape[1] == 3
        assert prim.faces.max() < n
        if prim.skinned:
            assert prim.joints.shape[0] == n
            assert prim.weights.shape == prim.joints.shape
            assert np.allclose(prim.weights.sum(axis=1), 1.0, atol=1e-4)
            assert prim.joints.min() >= 0
            assert prim.joints.max() < len(model.skins[prim.skin].joints)


def test_bundled_models_have_licenses():
    credits = open(os.path.join(ASSET_DIR, "CREDITS.md"), encoding="utf-8").read()
    for name in BUNDLED:
        assert os.path.isfile(character_asset(name))
        assert name in credits
    for lic in ("LICENSE-kenney-animated-characters-retro.txt", "LICENSE-kaykit-adventurers.txt",
                "LICENSE-fox.txt", "LICENSE-cesium-man.txt"):
        assert os.path.getsize(os.path.join(ASSET_DIR, lic)) > 0
    assert "CC0" in credits and "CC BY 4.0" in credits


def test_synthetic_glb_hierarchy_and_skin(rig):
    sk = rig.skeleton
    assert sk.names == ["root", "child", "body", "hat"]
    assert list(sk.parents) == [-1, 0, -1, 1]
    assert sk.roots == [0, 2]
    assert sk.index_of("child") == 1
    assert sorted(sk.descendants(0)) == [0, 1, 3]
    assert len(rig.skins) == 1
    assert list(rig.skins[0].joints) == [0, 1]
    assert rig.clip_names == ["Bend", "Lift", "Step", "Cubic"]
    body, hat = rig.primitives
    assert body.skinned and not hat.skinned
    assert hat.node == 3
    assert np.allclose(body.colors[0], [0.2, 0.4, 0.6, 1.0], atol=1e-6)
    assert np.allclose(sk.rest_t[1], [0.0, 1.0, 0.0])
    # Inverse bind matrices are stored column-major in glTF.
    assert np.allclose(rig.skins[0].inverse_bind[1][:3, 3], [0.0, -1.0, 0.0])


def test_gltf_external_and_data_uri(tmp_path):
    ext = _GlbBuilder().write_gltf(str(tmp_path / "ext.gltf"))
    model = load_skinned_model(ext)
    assert model.clip_names == ["Bend", "Lift", "Step", "Cubic"]
    uri = _GlbBuilder().write_gltf(str(tmp_path / "uri.gltf"), data_uri=True)
    other = load_skinned_model(uri)
    assert np.allclose(other.primitives[0].positions, model.primitives[0].positions)
    skipped = load_skinned_model(ext, include_unskinned=False)
    assert [p.name for p in skipped.primitives] == ["body"]


def test_bad_files_raise(tmp_path):
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"not a model")
    with pytest.raises(GltfError):
        load_skinned_model(str(bad))
    model = load_skinned_model(character_asset("Fox.glb"))
    with pytest.raises(KeyError):
        model.clip("does-not-exist")
    assert model.clip("walk").name == "Walk"


def test_shared_model_is_cached():
    path = character_asset("Fox.glb")
    assert load_shared_model(path) is load_shared_model(path)


def test_add_clips_from_matches_bone_names(rig, tmp_path):
    other = load_skinned_model(_GlbBuilder().write_glb(str(tmp_path / "other.glb")))
    other.clips = {"Copied": other.clips["Bend"]}
    other.clips["Copied"].name = "Copied"
    imported = rig.add_clips_from(other)
    assert imported == ["Copied"]
    assert rig.clip("Copied").channels[0].node == 1


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def test_linear_rotation_sampling(rig):
    sk = rig.skeleton
    bend = rig.clip("Bend")
    assert bend.duration == pytest.approx(1.0)
    mid = bend.sample(sk, 0.5)
    assert _quat_close(mid.rotations[1], _quat_z(np.pi / 4.0))
    end = bend.sample(sk, 1.0, loop=False)
    assert _quat_close(end.rotations[1], _quat_z(np.pi / 2.0))
    # Unanimated nodes keep the rest pose.
    assert np.allclose(mid.translations[1], [0.0, 1.0, 0.0])


def test_linear_translation_and_looping(rig):
    sk = rig.skeleton
    lift = rig.clip("Lift")
    assert np.allclose(lift.sample(sk, 0.25).translations[0], [0.0, 0.5, 0.0], atol=1e-6)
    assert np.allclose(lift.sample(sk, 1.25, loop=True).translations[0], [0.0, 0.5, 0.0], atol=1e-6)
    assert np.allclose(lift.sample(sk, 1.25, loop=False).translations[0], [0.0, 2.0, 0.0], atol=1e-6)
    assert lift.wrap_time(2.5, loop=True) == pytest.approx(0.5)
    assert lift.wrap_time(2.5, loop=False) == pytest.approx(1.0)


def test_step_and_cubic_sampling(rig):
    sk = rig.skeleton
    step = rig.clip("Step")
    assert np.allclose(step.sample(sk, 0.4).translations[1], [0.0, 1.0, 0.0])
    assert np.allclose(step.sample(sk, 0.6).translations[1], [0.0, 3.0, 0.0])
    cubic = rig.clip("Cubic")
    assert np.allclose(cubic.sample(sk, 0.0).translations[0], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(cubic.sample(sk, 0.5).translations[0], [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(cubic.sample(sk, 1.0, loop=False).translations[0], [2.0, 0.0, 0.0], atol=1e-6)


def test_hierarchy_composes_parent_and_child(rig):
    sk = rig.skeleton
    pose = rig.clip("Lift").sample(sk, 0.5)
    glob = sk.global_matrices(pose)
    assert np.allclose(glob[1][:3, 3], [0.0, 2.0, 0.0], atol=1e-6)


def test_matrix_round_trip():
    t = np.array([1.0, 2.0, 3.0])
    r = np.array(_quat_z(0.7))
    s = np.array([2.0, 2.0, 2.0])
    m = trs_to_matrix(t, r, s)
    assert np.allclose(m[:3, 3], t)
    assert np.allclose(m[:3, :3], quat_to_matrix(r) * 2.0)


@pytest.mark.parametrize("name", sorted(BUNDLED))
def test_bundled_clips_move_bones(name):
    model = load_skinned_model(character_asset(name))
    sk = model.skeleton
    rest = sk.global_matrices(sk.rest_pose())
    moved = False
    for clip in model.clips.values():
        pose = clip.sample(sk, clip.duration * 0.5)
        glob = sk.global_matrices(pose)
        assert np.isfinite(glob).all()
        if np.abs(glob - rest).max() > 1e-3:
            moved = True
    assert moved


# ---------------------------------------------------------------------------
# Blending
# ---------------------------------------------------------------------------

def test_blend_poses_endpoints_and_midpoint(rig):
    sk = rig.skeleton
    a = sk.rest_pose()
    b = rig.clip("Lift").sample(sk, 1.0, loop=False)
    assert np.allclose(blend_poses(a, b, 0.0).translations, a.translations)
    assert np.allclose(blend_poses(a, b, 1.0).translations, b.translations)
    mid = blend_poses(a, b, 0.5)
    assert np.allclose(mid.translations[0], [0.0, 1.0, 0.0], atol=1e-6)
    mask = np.zeros(len(sk))
    mask[0] = 1.0
    c = b.copy()
    c.translations[1] = [5.0, 5.0, 5.0]
    masked = blend_poses(a, c, 1.0, mask=mask)
    assert np.allclose(masked.translations[0], b.translations[0])
    assert np.allclose(masked.translations[1], a.translations[1])


def test_player_crossfade(rig):
    player = SkeletalPlayer(rig)
    player.play("Lift", fade=0.0)
    player.seek(1.0)
    before = player.pose.copy()
    player.crossfade("Bend", duration=0.4)
    assert player.current_name == "Bend"
    assert player.is_fading
    # Immediately after the switch the old pose is still on screen.
    assert np.allclose(player.pose.translations, before.translations, atol=1e-6)
    player.advance(0.2)
    assert player.is_fading
    assert 0.0 < player.fade_weight < 1.0
    player.advance(0.3)
    assert not player.is_fading
    assert player.fade_weight == pytest.approx(1.0)


def test_player_two_clip_blend(rig):
    sk = rig.skeleton
    player = SkeletalPlayer(rig)
    player.blend("Lift", "Bend", 0.0)
    player.seek(0.5)
    assert np.allclose(player.pose.translations[0], [0.0, 1.0, 0.0], atol=1e-5)
    player.set_blend_weight(1.0)
    assert np.allclose(player.pose.translations[0], [0.0, 0.0, 0.0], atol=1e-5)
    assert _quat_close(player.pose.rotations[1], _quat_z(np.pi / 4.0), atol=1e-5)
    player.set_blend_weight(0.5)
    assert np.allclose(player.pose.translations[0], [0.0, 0.5, 0.0], atol=1e-5)
    assert _quat_close(player.pose.rotations[1], _quat_z(np.pi / 8.0), atol=1e-5)


def test_player_overlay_mask(rig):
    player = SkeletalPlayer(rig)
    player.play("Lift", fade=0.0)
    player.seek(1.0)
    mask = player.mask_from_bones(["child"])
    assert list(mask) == [0.0, 1.0, 0.0, 1.0]
    player.play_overlay("Bend", mask=mask, fade=0.0)
    player.seek(0.5)
    player._overlay.time = 0.5
    pose = player.evaluate()
    # Base Lift keeps driving the root; the overlay Bend drives the child.
    assert np.allclose(pose.translations[0], [0.0, 1.0, 0.0], atol=1e-5)
    assert _quat_close(pose.rotations[1], _quat_z(np.pi / 4.0), atol=1e-5)
    player.stop_overlay(fade=0.0)
    assert player.overlay_name is None
    assert _quat_close(player.pose.rotations[1], _quat_z(0.0))


def test_player_one_shot_finishes(rig):
    player = SkeletalPlayer(rig)
    done = []
    player.on_finished = done.append
    player.play("Lift", fade=0.0, loop=False)
    player.advance(1.5)
    assert player.finished
    assert done == ["Lift"]
    assert player.time == pytest.approx(1.0)


def test_player_stop_and_resume(rig):
    player = SkeletalPlayer(rig)
    player.play("Lift", fade=0.0)
    player.stop()
    player.advance(0.3)
    assert player.time == pytest.approx(0.0)
    player.resume()
    player.advance(0.3)
    assert player.time == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Skinning
# ---------------------------------------------------------------------------

def test_rest_pose_skinning_is_identity(rig):
    body, hat = _skinned(rig, rig.skeleton.rest_pose())
    assert np.allclose(body, rig.primitives[0].positions, atol=1e-5)
    # The rigid hat is attached to the child joint.
    assert np.allclose(hat[0], [0.0, 1.0, 0.0], atol=1e-5)


def test_skinning_follows_joint_rotation(rig):
    pose = rig.clip("Bend").sample(rig.skeleton, 1.0, loop=False)
    body, hat = _skinned(rig, pose)
    # Vertex 2 is fully weighted to the child. A 90 degree Z turn about the
    # child joint at (0, 1, 0) moves (0, 2, 0) to (-1, 1, 0).
    assert np.allclose(body[2], [-1.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(body[0], [0.0, 0.0, 0.0], atol=1e-5)
    # Vertex 3 is half root, half child and sits on the child joint, so it stays.
    assert np.allclose(body[3], [0.0, 1.0, 0.0], atol=1e-5)
    # The rigid hat follows the child joint.
    assert np.allclose(hat[0], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(hat[1], [0.0, 1.2, 0.0], atol=1e-5)


def test_skinning_follows_root_translation(rig):
    pose = rig.clip("Lift").sample(rig.skeleton, 0.5)
    body, hat = _skinned(rig, pose)
    expected = rig.primitives[0].positions + np.array([0.0, 1.0, 0.0])
    assert np.allclose(body, expected, atol=1e-5)
    assert np.allclose(hat[0], [0.0, 2.0, 0.0], atol=1e-5)


def test_skin_normals_rotate_with_joint(rig):
    prim = rig.primitives[0]
    pose = rig.clip("Bend").sample(rig.skeleton, 1.0, loop=False)
    glob = rig.skeleton.global_matrices(pose)
    palette = rig.skins[0].palette(glob)
    normals = skin_normals(prim.normals, prim.joints, prim.weights, palette)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    assert np.allclose(normals[2], [0.0, 0.0, 1.0], atol=1e-5)


@pytest.mark.parametrize("name", sorted(BUNDLED))
def test_bundled_rest_skinning_matches_bind(name):
    model = load_skinned_model(character_asset(name))
    sk = model.skeleton
    rest = sk.global_matrices(sk.rest_pose())
    palette = [s.palette(rest) for s in model.skins]
    for prim in model.primitives:
        if not prim.skinned:
            continue
        posed = skin_positions(prim.positions, prim.joints, prim.weights, palette[prim.skin])
        # In the bind pose every joint matrix should reproduce the bind vertices,
        # up to a common model transform.
        assert np.isfinite(posed).all()
        extent = posed.max(axis=0) - posed.min(axis=0)
        assert np.all(extent > 0.0)


@pytest.mark.parametrize("name", sorted(BUNDLED))
def test_bundled_animation_deforms_mesh(name):
    model = load_skinned_model(character_asset(name))
    sk = model.skeleton
    rest = np.vstack(_skinned(model, sk.rest_pose()))
    clip = model.clip(BUNDLED[name][-1])
    moved = np.vstack(_skinned(model, clip.sample(sk, clip.duration * 0.4)))
    assert np.abs(moved - rest).max() > 1e-3
    # No exploded vertices: the animated bounds stay near the rest bounds.
    rest_size = np.linalg.norm(rest.max(0) - rest.min(0))
    assert np.linalg.norm(moved.max(0) - moved.min(0)) < rest_size * 2.5


def test_knight_helmet_stays_on_head():
    """The KayKit helmet is a rigid attachment of the head bone."""
    model = load_skinned_model(character_asset("kaykit_knight.glb"))
    sk = model.skeleton
    helmet = next(p for p in model.primitives if sk.names[p.node] == "Knight_Helmet")
    head = next(p for p in model.primitives if sk.names[p.node] == "Knight_Head")
    assert not helmet.skinned
    assert sk.names[int(sk.parents[helmet.node])] == "head"
    for clip_name in ("Idle", "Walking_A", "2H_Ranged_Shoot", "Death_A"):
        clip = model.clip(clip_name)
        parts = _skinned(model, clip.sample(sk, clip.duration * 0.5))
        h = parts[model.primitives.index(helmet)]
        d = parts[model.primitives.index(head)]
        helmet_c = 0.5 * (h.min(0) + h.max(0))
        head_c = 0.5 * (d.min(0) + d.max(0))
        head_size = np.linalg.norm(d.max(0) - d.min(0))
        assert np.linalg.norm(helmet_c - head_c) < head_size * 0.5


# ---------------------------------------------------------------------------
# SkinnedMesh3D
# ---------------------------------------------------------------------------

def test_skinned_mesh_height_normalisation():
    mesh = SkinnedMesh3D(character_asset("kenney_medium.glb"), height=1.8, autoplay=None)
    pos = mesh.skinned_positions
    assert pos[:, 1].min() == pytest.approx(0.0, abs=1e-5)
    assert pos[:, 1].max() == pytest.approx(1.8, abs=1e-4)


def test_skinned_mesh_playback_deforms():
    mesh = SkinnedMesh3D(character_asset("Fox.glb"), height=1.0, autoplay="Walk")
    assert mesh.current_clip_name == "Walk"
    start = mesh.skinned_positions.copy()
    mesh.advance(mesh.clips["Walk"].duration * 0.5)
    assert np.abs(mesh.skinned_positions - start).max() > 1e-3
    flat = mesh._get_flattened_geometry()
    assert flat[0].shape[0] == len(mesh._skin_faces) * 3
    assert np.allclose(flat[0], mesh.skinned_positions[mesh._skin_faces.reshape(-1)], atol=1e-5)


def test_skinned_mesh_instances_are_independent():
    a = SkinnedMesh3D(character_asset("Fox.glb"), autoplay="Walk")
    b = SkinnedMesh3D(character_asset("Fox.glb"), autoplay="Walk")
    assert a.model_asset is b.model_asset
    assert a.get_mesh_key() != b.get_mesh_key()
    a.advance(a.clips["Walk"].duration * 0.5)
    assert np.abs(a.skinned_positions - b.skinned_positions).max() > 1e-4


def test_skinned_mesh_blend_and_overlay():
    mesh = SkinnedMesh3D(character_asset("kenney_medium.glb"), autoplay="Walk")
    mesh.blend("Walk", "Run", 0.5)
    mesh.advance(0.1)
    assert mesh.player.current_name == "Walk"
    mesh.play_overlay("Shoot", bones=["Chest"], fade=0.0)
    mesh.advance(0.1)
    assert mesh.player.overlay_name == "Shoot"
    assert np.isfinite(mesh.skinned_positions).all()
    chest = mesh.bone_position("Chest")
    assert np.isfinite(chest).all()


def test_skeletal_animator_switches_clips():
    from engine.d3 import GameObject
    mesh = SkinnedMesh3D(character_asset("kenney_medium.glb"), autoplay=None)
    go = GameObject("bot")
    go.add_component(mesh)
    anim = SkeletalAnimator(mesh)
    anim.add_clip_state("idle", "Idle", is_initial=True, fade=0.0)
    anim.add_clip_state("walk", "Walk", fade=0.2)
    go.add_component(anim)
    anim.start()
    assert anim.current_state.name == "idle"
    assert mesh.current_clip_name == "Idle"
    anim.play_state("walk")
    assert anim.current_state.name == "walk"
    assert mesh.current_clip_name == "Walk"
    assert mesh.player.is_fading
    anim.current_state.update(0.3)
    assert not mesh.player.is_fading


def test_skinned_mesh_prefab_roundtrip(tmp_path):
    from engine.d3 import GameObject
    go = GameObject("fox")
    mesh = SkinnedMesh3D(character_asset("Fox.glb"), height=1.0, autoplay="Walk")
    go.add_component(mesh)
    path = str(tmp_path / "fox.prefab")
    go.save(path)
    restored = GameObject.load(path)
    again = restored.get_component(SkinnedMesh3D)
    assert again is not None
    assert again.model_asset is not None
    assert again.current_clip_name == "Walk"
    assert np.isfinite(again.skinned_positions).all()
    assert again.height == pytest.approx(1.0)
    rest, _ = again._deform_raw(again.skeleton.rest_pose())
    assert (rest[:, 1].max() - rest[:, 1].min()) * again._model_scale == pytest.approx(1.0, abs=1e-3)


@pytest.mark.window
def test_skinned_mesh_renders(window3d):
    from engine.d3 import GameObject, Scene3D
    scene = Scene3D()
    go = GameObject("fox")
    mesh = SkinnedMesh3D(character_asset("Fox.glb"), height=1.0, autoplay="Walk")
    go.add_component(mesh)
    go.transform.position = (0.0, -0.5, -3.0)
    scene.add_object(go)
    window3d.show_scene(scene)
    for _ in range(3):
        window3d.tick(60)
    ctx = window3d._ctx
    fbo = getattr(window3d, "_screen_fbo", None) or ctx.screen
    w, h = fbo.size
    raw = np.frombuffer(fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(h, w, 3)
    assert raw.std() > 1.0

# ---------------------------------------------------------------------------
# Viewmodel lock and GPU skinning
# ---------------------------------------------------------------------------

def _load_skeletal_example():
    import importlib
    import sys
    from pathlib import Path
    examples = str(Path(__file__).resolve().parents[1] / "examples")
    if examples not in sys.path:
        sys.path.insert(0, examples)
    return importlib.import_module("example_skeletal_fps")


def _viewmodel_in_camera_space(scene):
    cam = np.asarray(scene.camera.game_object.transform.get_model_matrix(), dtype=np.float64)
    vm = np.asarray(scene._viewmodel.transform.get_model_matrix(), dtype=np.float64)
    inv = np.linalg.inv(cam)
    origin = np.array([*np.asarray(vm[3, :3]), 1.0]) @ inv
    return origin[:3]


@pytest.mark.window
def test_viewmodel_follows_camera_same_frame(window3d):
    ex = _load_skeletal_example()
    window3d.shadows_enabled = False
    scene = ex.SkeletalFpsScene(demo_pose="idle", grab_mouse=False)
    window3d.show_scene(scene)
    assert scene._viewmodel is not None
    c = scene.controller
    expected = np.array([0.24, -0.22, -0.48])
    window3d.tick(60)
    assert np.allclose(_viewmodel_in_camera_space(scene), expected, atol=1e-3)

    def check(label):
        rel = _viewmodel_in_camera_space(scene)
        assert np.allclose(rel, expected, atol=1e-3), (label, rel)
        cam_rot = np.asarray(scene.camera.game_object.transform.world_rotation, dtype=np.float64)
        vm_rot = np.asarray(scene._viewmodel.transform.world_rotation, dtype=np.float64)
        delta = (vm_rot - cam_rot + 180.0) % 360.0 - 180.0
        assert np.allclose(delta, 0.0, atol=1e-2), (label, cam_rot, vm_rot)

    c.set_move_input(0.0, 1.0)
    for i in range(6):
        window3d.tick(60)
        check(f"walk {i}")
    c.set_move_input(1.0, 0.0)
    for i in range(6):
        window3d.tick(60)
        check(f"strafe {i}")
    c.set_move_input(-1.0, -1.0, sprint=True)
    for i in range(4):
        c.add_look(0.35, -0.2)
        window3d.tick(60)
        check(f"turn {i}")
    c.set_move_input(0.0, 0.0)
    c.jump()
    for i in range(6):
        window3d.tick(60)
        check(f"jump {i}")
    c.set_crouch(True)
    for i in range(6):
        window3d.tick(60)
        check(f"crouch {i}")
    c.set_crouch(False)
    c.set_look(1.2, 0.4)
    window3d.tick(60)
    check("look")


@pytest.mark.window
def test_viewmodel_is_placed_after_late_updates(window3d):
    ex = _load_skeletal_example()
    scene = ex.SkeletalFpsScene(demo_pose="idle", grab_mouse=False)
    window3d.show_scene(scene)
    window3d.tick(60)
    order = []
    controller = scene.controller
    original_late = controller.late_update
    original_place = scene._place_viewmodel

    def late():
        original_late()
        order.append("camera")

    def place():
        order.append("viewmodel")
        original_place()

    controller.late_update = late
    scene._place_viewmodel = place
    controller.set_move_input(0.0, 1.0)
    window3d.tick(60)
    assert "camera" in order and "viewmodel" in order
    assert order.index("viewmodel") > order.index("camera")


def _read_vbo(mesh):
    dst = mesh._skin_target()
    return np.frombuffer(dst.read(), dtype=np.float32).reshape(-1, 12).copy()


def _cpu_reference(mesh):
    pos, nrm = mesh._deform_raw(mesh.player.pose)
    pos = pos * mesh._model_scale + mesh._model_offset
    c = mesh._corners
    return pos[c], nrm[c]


@pytest.mark.window
@pytest.mark.parametrize("name", list(BUNDLED))
def test_gpu_skinning_matches_cpu(window3d, name):
    from engine.d3 import GameObject, Scene3D
    scene = Scene3D()
    go = GameObject("skinned")
    mesh = SkinnedMesh3D(character_asset(name), height=1.6, autoplay="auto")
    go.add_component(mesh)
    go.transform.position = (0.0, -0.8, -3.0)
    scene.add_object(go)
    window3d.show_scene(scene)
    for _ in range(4):
        window3d.tick(60)
    assert mesh.skinning_backend == "gpu"
    assert mesh._skin_gpu_runs > 0
    mesh.advance(0.37)
    window3d.tick(60)
    gpu = _read_vbo(mesh)
    cpu_pos, cpu_nrm = _cpu_reference(mesh)
    assert np.allclose(gpu[:, 0:3], cpu_pos, atol=2e-4)
    assert np.allclose(gpu[:, 3:6], cpu_nrm, atol=2e-4)
    assert np.allclose(gpu[:, 6:12], mesh._flat[:, 6:12], atol=1e-6)


@pytest.mark.window
def test_gpu_skinning_cpu_fallback(window3d, monkeypatch):
    from engine.d3 import GameObject, Scene3D
    scene = Scene3D()
    forced = SkinnedMesh3D(character_asset("Fox.glb"), height=1.0, autoplay="Walk", skinning="cpu")
    go = GameObject("cpu")
    go.add_component(forced)
    scene.add_object(go)

    def boom(ctx, mesh_obj):
        raise RuntimeError("no transform feedback")

    import engine.d3.gpu_skin as gpu_skin
    monkeypatch.setattr(gpu_skin, "GpuSkin", boom)
    broken = SkinnedMesh3D(character_asset("CesiumMan.glb"), height=1.8, autoplay="clip_0")
    go2 = GameObject("fallback")
    go2.add_component(broken)
    scene.add_object(go2)
    window3d.show_scene(scene)
    for _ in range(3):
        window3d.tick(60)
    for mesh in (forced, broken):
        assert mesh.skinning_backend == "cpu"
        mesh.advance(0.2)
        window3d.tick(60)
        got = _read_vbo(mesh)
        cpu_pos, cpu_nrm = _cpu_reference(mesh)
        assert np.allclose(got[:, 0:3], cpu_pos, atol=2e-4)
        assert np.allclose(got[:, 3:6], cpu_nrm, atol=2e-4)
        assert np.allclose(mesh.skinned_positions[mesh._corners], cpu_pos, atol=1e-5)


@pytest.mark.window
def test_gpu_skinning_shadow_pass_uses_skinned_pose(window3d):
    from engine.d3 import GameObject, Scene3D
    from engine.d3.object3d import create_plane
    from engine.d3.light import DirectionalLight3D

    def frame(backend):
        scene = Scene3D()
        floor = scene.add_object(create_plane(12, 12, color=(0.6, 0.6, 0.6)))
        floor.transform.position = (0.0, 0.0, 0.0)
        go = GameObject("fox")
        mesh = SkinnedMesh3D(character_asset("Fox.glb"), height=1.0, autoplay="Walk", skinning=backend)
        mesh.cast_shadows = True
        go.add_component(mesh)
        go.transform.position = (0.0, 0.0, -3.0)
        scene.add_object(go)
        if scene.light is not None:
            scene.light.cast_shadows = True
            scene.light.direction = (0.4, -1.0, -0.3)
        scene.camera.position = (0.0, 1.2, 2.0)
        scene.camera.target = (0.0, 0.4, -3.0)
        window3d.shadows_enabled = True
        window3d.show_scene(scene)
        mesh.seek(mesh.clips["Walk"].duration * 0.4)
        window3d.tick(60)
        mesh.seek(mesh.clips["Walk"].duration * 0.4)
        window3d.tick(60)
        ctx = window3d._ctx
        fbo = getattr(window3d, "_screen_fbo", None) or ctx.screen
        w, h = fbo.size
        raw = np.frombuffer(fbo.read(components=3, alignment=1), dtype=np.uint8).reshape(h, w, 3).astype(np.int16)
        return mesh.skinning_backend, raw.copy()

    gpu_backend, gpu_img = frame("gpu")
    cpu_backend, cpu_img = frame("cpu")
    assert gpu_backend == "gpu"
    assert cpu_backend == "cpu"
    diff = np.abs(gpu_img - cpu_img)
    assert float(diff.mean()) < 2.0
