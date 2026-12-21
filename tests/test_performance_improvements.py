"""Tests for scene component caches, 3D collider BVH, and reusable buffers."""
from __future__ import annotations

import os
import random

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import trimesh
from engine.audio import AudioListener, AudioSource
from engine.component import Time
from engine.d3.interactable import Interactable
from engine.d3.object3d import Object3D, create_cube
from engine.d3.physics.bvh import ColliderBVH
from engine.d3.physics.character import (
    CharacterController3D,
    collect_scene_colliders,
    create_character,
    raycast_closest_colliders,
)
from engine.d3.physics.collider import (
    BoxCollider3D,
    CapsuleCollider3D,
    Collider3D,
    SphereCollider3D,
)
from engine.d3.physics.group import ColliderGroup
from engine.d3.physics.raycast import raycast_all, raycast_closest
from engine.d3.physics.types import ColliderType, CollisionMode, CollisionRelation
from engine.d3.scene import Scene3D
from engine.d3.weapon import hitscan
from engine.d3.window import Window3D
from engine.gameobject import GameObject
from engine.physics.world import PhysicsWorld
from engine.rendering.layers import RenderLayer


def _make_box(pos, scale=(1.0, 1.0, 1.0), rot=(0.0, 0.0, 0.0), sphere=False, mode=CollisionMode.NORMAL):
    go = create_cube(1.0, position=pos)
    go.transform.scale = scale
    go.transform.rotation = rot
    col = SphereCollider3D() if sphere else BoxCollider3D()
    col.collision_mode = mode
    go.add_component(col)
    col.update_bounds()
    return go, col


# =========================================================================
# 1. Scene component cache invalidation
# =========================================================================


def test_scene_collider_cache_invalidation():
    scene = Scene3D()
    assert scene.get_colliders_3d() == []

    go1, col1 = _make_box((0, 0, 0))
    scene.add_object(go1)
    cols_a = scene.get_colliders_3d()
    assert cols_a == [col1]
    # Cached list identity stays stable when nothing changes
    assert scene.get_colliders_3d() is cols_a

    # Adding a second collider component invalidates cache
    col2 = SphereCollider3D()
    go1.add_component(col2)
    assert set(scene.get_colliders_3d()) == {col1, col2}

    # Disabling a collider keeps it in the cache (matches legacy behavior)
    col1.enabled = False
    assert set(scene.get_colliders_3d()) == {col1, col2}
    col1.enabled = True

    # Removing component invalidates cache
    go1.remove_component(col2)
    assert scene.get_colliders_3d() == [col1]

    # Removing object invalidates cache
    scene.remove_object(go1)
    assert scene.get_colliders_3d() == []

    # Clearing scene invalidates cache
    go3, col3 = _make_box((2, 0, 0))
    scene.add_object(go3)
    assert scene.get_colliders_3d() == [col3]
    scene.clear_objects()
    assert scene.get_colliders_3d() == []


def test_scene_interactable_collider_cache_invalidation():
    scene = Scene3D()
    go, col = _make_box((0, 0, 0))
    scene.add_object(go)
    assert scene.get_interactable_colliders_3d() == []

    inter = Interactable(prompt="Open")
    go.add_component(inter)
    cached = scene.get_interactable_colliders_3d()
    assert cached == [col]
    assert scene.get_interactable_colliders_3d() is cached

    col.enabled = False
    assert scene.get_interactable_colliders_3d() == [col]
    col.enabled = True

    go.remove_component(inter)
    assert scene.get_interactable_colliders_3d() == []


def test_scene_audio_listener_cache_invalidation():
    scene = Scene3D()
    # Remove default camera listener first
    for obj in list(scene.objects):
        al = obj.get_component(AudioListener)
        if al is not None:
            obj.remove_component(al)

    src_go = GameObject("src")
    src = AudioSource(spatial_blend=1.0)
    src_go.add_component(src)
    scene.add_object(src_go)
    assert src._find_listener() is None

    ear1_go = GameObject("ear1")
    ear1 = AudioListener()
    ear1_go.add_component(ear1)
    scene.add_object(ear1_go)
    assert src._find_listener() is ear1

    ear2_go = GameObject("ear2")
    ear2 = AudioListener()
    ear2_go.add_component(ear2)
    scene.add_object(ear2_go)
    assert src._find_listener() is ear1

    # Disabling first listener still returns it (matches legacy _find_listener)
    ear1.enabled = False
    assert src._find_listener() is ear1
    ear1.enabled = True

    # Removing first listener object switches to second
    scene.remove_object(ear1_go)
    assert src._find_listener() is ear2

    # Removing component clears listener
    ear2_go.remove_component(ear2)
    assert src._find_listener() is None


# =========================================================================
# 2. BVH raycast equivalence vs brute-force & dynamic updates
# =========================================================================


def test_bvh_matches_bruteforce_randomized_scene():
    rng = random.Random(12345)
    scene = Scene3D()
    all_cols = []
    for i in range(250):
        pos = (rng.uniform(-25, 25), rng.uniform(-25, 25), rng.uniform(-25, 25))
        scale = (rng.uniform(0.4, 2.5), rng.uniform(0.4, 2.5), rng.uniform(0.4, 2.5))
        rot = (rng.uniform(0, 360), rng.uniform(0, 360), rng.uniform(0, 360))
        go, col = _make_box(pos, scale=scale, rot=rot, sphere=(i % 3 == 0))
        scene.add_object(go)
        all_cols.append(col)

    bvh = scene.get_collider_bvh()
    assert bvh.build_count == 1

    for _ in range(200):
        origin = np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-30, 30)], dtype=np.float64)
        direction = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)], dtype=np.float64)
        n = np.linalg.norm(direction)
        if n < 1e-6:
            continue
        direction /= n
        max_dist = rng.uniform(5.0, 120.0)

        expected = raycast_closest_colliders(origin, direction, all_cols, max_distance=max_dist)
        actual = bvh.raycast_closest(origin, direction, max_distance=max_dist, include_ignore_mode=False)
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            assert actual.collider is expected.collider
            assert abs(actual.distance - expected.distance) < 1e-5
            assert np.allclose(actual.point, expected.point, atol=1e-4)

        # Also compare raycast_all
        expected_all = raycast_all(origin, direction, all_cols, max_distance=max_dist)
        actual_all = bvh.raycast_all(origin, direction, max_distance=max_dist, include_ignore_mode=True)
        assert len(actual_all) == len(expected_all)
        for h_act, h_exp in zip(actual_all, expected_all):
            assert h_act.collider is h_exp.collider
            assert abs(h_act.distance - h_exp.distance) < 1e-3

    # Static scene: no extra builds or refits during queries
    assert bvh.build_count == 1
    assert bvh.refit_count == 0


def test_bvh_triggers_ignore_layers_and_groups():
    scene = Scene3D()
    # Three colliders lined up along +Z at z=5, z=10, z=15
    g_trig, c_trig = _make_box((0, 0, 5), mode=CollisionMode.TRIGGER)
    g_ign, c_ign = _make_box((0, 0, 8), mode=CollisionMode.IGNORE)
    g_solid, c_solid = _make_box((0, 0, 12), mode=CollisionMode.NORMAL)
    g_solid.render_layer = RenderLayer.WATER
    g_far, c_far = _make_box((0, 0, 18), mode=CollisionMode.NORMAL)
    g_far.render_layer = RenderLayer.UI

    for g in (g_trig, g_ign, g_solid, g_far):
        scene.add_object(g)

    o = (0, 0, 0)
    d = (0, 0, 1)

    # Default include_triggers=True, include_ignore_mode=False -> hits trigger at z=5
    h = scene.raycast_closest(o, d)
    assert h is not None and h.collider is c_trig

    # include_triggers=False skips trigger AND ignore -> hits solid at z=12
    h = scene.raycast_closest(o, d, include_triggers=False)
    assert h is not None and h.collider is c_solid

    # include_ignore_mode=True with include_triggers=False -> hits ignore at z=8
    h = scene.raycast_closest(o, d, include_triggers=False, include_ignore_mode=True)
    assert h is not None and h.collider is c_ign

    # layer_mask filters by GameObject.render_layer
    h = scene.raycast_closest(o, d, layer_mask=RenderLayer.UI)
    assert h is not None and h.collider is c_far

    # ignore set skips specified GameObject
    h = scene.raycast_closest(o, d, include_triggers=False, ignore=(g_solid,))
    assert h is not None and h.collider is c_far

    # ColliderGroup relation filtering
    grp_q = ColliderGroup._registry.get("bvh_test_q") or ColliderGroup("bvh_test_q")
    grp_skip = ColliderGroup._registry.get("bvh_test_skip") or ColliderGroup("bvh_test_skip")
    if grp_skip not in grp_q.ignore:
        grp_q.add_group(grp_skip, CollisionRelation.IGNORE)
    c_solid.group = grp_skip
    h = scene.raycast_closest(o, d, include_triggers=False, query_group=grp_q)
    assert h is not None and h.collider is c_far


def test_bvh_refits_on_move_and_rebuilds_on_structure_change():
    scene = Scene3D()
    objs = []
    for i in range(40):
        go, col = _make_box((i * 3.0, 0.0, 10.0))
        scene.add_object(go)
        objs.append((go, col))

    bvh = scene.get_collider_bvh()
    assert bvh.build_count == 1
    assert bvh.refit_count == 0

    # Hit box 0 at (0, 0, 10)
    h = hitscan((0, 0, 0), (0, 0, 1), scene, max_distance=50.0)
    assert h is not None and h.collider is objs[0][1]

    # Move box 0 out of the way to (0, 50, 10) -> should refit, NOT rebuild
    objs[0][0].transform.position = (0.0, 50.0, 10.0)
    h = hitscan((0, 0, 0), (0, 0, 1), scene, max_distance=50.0)
    assert h is None
    assert bvh.build_count == 1
    assert bvh.refit_count == 1

    # Ray aimed at new position hits box 0, with no further refits
    h = hitscan((0, 50, 0), (0, 0, 1), scene, max_distance=50.0)
    assert h is not None and h.collider is objs[0][1]
    assert bvh.build_count == 1
    assert bvh.refit_count == 1

    # Adding a new object triggers a lazy rebuild on next query
    new_go, new_col = _make_box((0, 0, 5))
    scene.add_object(new_go)
    h = hitscan((0, 0, 0), (0, 0, 1), scene, max_distance=50.0)
    assert h is not None and h.collider is new_col
    assert bvh.build_count == 2

    # Removing it triggers rebuild and ray misses again
    scene.remove_object(new_go)
    h = hitscan((0, 0, 0), (0, 0, 1), scene, max_distance=50.0)
    assert h is None
    assert bvh.build_count == 3


def test_raycast_closest_accepts_scene_and_bvh():
    scene = Scene3D()
    go, col = _make_box((0, 0, 6))
    scene.add_object(go)
    h1 = raycast_closest((0, 0, 0), (0, 0, 1), scene, max_distance=20.0)
    h2 = raycast_closest((0, 0, 0), (0, 0, 1), scene.get_collider_bvh(), max_distance=20.0)
    h3 = raycast_closest((0, 0, 0), (0, 0, 1), scene.objects, max_distance=20.0)
    assert h1 is not None and h2 is not None and h3 is not None
    assert h1.collider is col and h2.collider is col and h3.collider is col
    assert abs(h1.distance - h3.distance) < 1e-5


# =========================================================================
# 3. Reusable buffers in Window3D & CharacterController3D with BVH
# =========================================================================


def test_window3d_reusable_instance_and_cull_buffers():
    w = object.__new__(Window3D)
    b1 = w._get_instance_models_buf(10)
    assert b1.shape == (10, 4, 4) and b1.dtype == np.float32 and b1.flags.c_contiguous
    backing = w._instanced_models_buf
    b2 = w._get_instance_models_buf(20)
    assert b2.shape == (20, 4, 4) and w._instanced_models_buf is backing
    # Exceeding capacity grows cleanly
    b3 = w._get_instance_models_buf(200)
    assert b3.shape == (200, 4, 4) and w._instanced_models_buf.shape[0] >= 200

    c1, r1 = w._get_cull_buffers(12)
    assert c1.shape == (12, 3) and r1.shape == (12,)
    c_back = w._cull_centers_buf
    c2, r2 = w._get_cull_buffers(30)
    assert c2.shape == (30, 3) and w._cull_centers_buf is c_back


def test_process_collisions_reuses_containers_and_fires_events():
    scene = Scene3D()
    g1, c1 = _make_box((0, 0, 0))
    g2, c2 = _make_box((0.2, 0, 0))
    scene.add_object(g1)
    scene.add_object(g2)

    events = []
    c1.OnCollisionEnter = lambda o: events.append(("enter", o))
    c1.OnCollisionStay = lambda o: events.append(("stay", o))
    c1.OnCollisionExit = lambda o: events.append(("exit", o))

    w = object.__new__(Window3D)
    w._current_scene = scene
    w.objects = scene.objects
    w.physics = PhysicsWorld()
    w._active_objects = lambda: scene.objects
    w._resolve_collision = lambda *a, **kw: None

    w._process_collisions()
    rb_cache_id = id(w._coll_rb_cache)
    contacts_id = id(w._coll_solid_contacts)
    w._process_collisions()
    assert id(w._coll_rb_cache) == rb_cache_id
    assert id(w._coll_solid_contacts) == contacts_id

    # Separate g2 so exit fires
    g2.transform.position = (10, 0, 0)
    w._process_collisions()

    kinds = [e[0] for e in events]
    assert kinds == ["enter", "stay", "exit"]


def test_character_controller_grounds_with_bvh_and_dynamic_floor():
    scene = Scene3D()
    floor, fcol = _make_box((0, -0.5, 0), scale=(20, 1, 20))
    scene.add_object(floor)
    player = create_character(position=(0, 0.92, 0))
    scene.add_object(player)
    cc = player.get_component(CharacterController3D)
    Time.delta_time = 1.0 / 60.0
    Time.fixed_delta_time = 1.0 / 60.0
    cc.fixed_update()
    cc.late_update()
    assert cc.is_grounded

    # Moving floor away makes character ungrounded; moving back re-grounds
    floor.transform.position = (0, -20.0, 0)
    cc.fixed_update()
    assert not cc.is_grounded
    floor.transform.position = (0, -0.5, 0)
    cc.fixed_update()
    assert cc.is_grounded

# =========================================================================
# 4. Dynamic shape, mode/group, mesh, and parent-child BVH updates
# =========================================================================


def test_bvh_updates_on_collider_shape_changes():
    # BoxCollider3D: exact repro (size change without transform move)
    scene = Scene3D()
    go = create_cube(1.0, position=(0, 0, -10))
    col = BoxCollider3D()
    go.add_component(col)
    scene.add_object(go)

    # Initial query builds BVH; ray at x=2 misses 1x1x1 cube at x=0
    assert raycast_closest((2, 0, 0), (0, 0, -1), scene) is None
    bvh = scene.get_collider_bvh()
    assert bvh.build_count == 1

    # Grow box via plain attribute assignment -> BVH must refit and hit
    col.size = (6, 6, 6)
    hit = raycast_closest((2, 0, 0), (0, 0, -1), scene)
    expected = raycast_closest((2, 0, 0), (0, 0, -1), scene.objects)
    assert hit is not None and hit.collider is col
    assert expected is not None and abs(hit.distance - expected.distance) < 1e-5
    assert bvh.build_count == 1 and bvh.refit_count >= 1

    # Manual update_bounds() before querying BVH must still refit BVH
    col.size = (10, 10, 10)
    col.update_bounds()
    hit = raycast_closest((4, 0, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is col

    # Shrinking box makes ray miss again
    col.size = (0.5, 0.5, 0.5)
    assert raycast_closest((2, 0, 0), (0, 0, -1), scene) is None

    # Shifting center offset moves hit region
    col.size = (1, 1, 1)
    col.center = (4.0, 0.0, 0.0)
    hit = raycast_closest((2, 0, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is col
    assert raycast_closest((0, 0, 0), (0, 0, -1), scene) is None

    # SphereCollider3D: radius & center changes
    s_go = create_cube(1.0, position=(0, 10, -10))
    s_col = SphereCollider3D(radius=0.5)
    s_go.add_component(s_col)
    scene.add_object(s_go)
    assert raycast_closest((2, 10, 0), (0, 0, -1), scene) is None
    s_col.radius = 4.0
    hit = raycast_closest((2, 10, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is s_col
    s_col.radius = 0.5
    assert raycast_closest((2, 10, 0), (0, 0, -1), scene) is None
    s_col.center = (4.0, 0.0, 0.0)
    hit = raycast_closest((2, 10, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is s_col

    # CapsuleCollider3D: radius, height & center changes
    c_go = create_cube(1.0, position=(0, -10, -10))
    c_col = CapsuleCollider3D(radius=0.5, height=0.5)
    c_go.add_component(c_col)
    scene.add_object(c_go)
    assert raycast_closest((2, -10, 0), (0, 0, -1), scene) is None
    assert raycast_closest((0, -8, 0), (0, 0, -1), scene) is None
    c_col.radius = 5.0
    hit = raycast_closest((2, -10, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is c_col
    c_col.height = 6.0
    hit = raycast_closest((0, -8, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is c_col
    c_col.radius = 0.5
    c_col.height = 0.5
    c_col.center = (4.0, 0.0, 0.0)
    hit = raycast_closest((2, -10, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is c_col


def test_bvh_updates_on_collision_mode_and_group_changes():
    scene = Scene3D()
    go, col = _make_box((0, 0, -10), mode=CollisionMode.NORMAL)
    scene.add_object(go)

    bvh = scene.get_collider_bvh()
    assert hitscan((0, 0, 0), (0, 0, -1), scene) is not None

    # Switch to IGNORE -> hitscan skips immediately without rebuild
    col.collision_mode = CollisionMode.IGNORE
    assert hitscan((0, 0, 0), (0, 0, -1), scene) is None
    assert collect_scene_colliders(scene) == []
    assert bvh.build_count == 1

    # Switch to TRIGGER -> skipped when include_triggers=False, hit when True
    col.collision_mode = CollisionMode.TRIGGER
    assert scene.raycast_closest((0, 0, 0), (0, 0, -1), include_triggers=False) is None
    assert scene.raycast_closest((0, 0, 0), (0, 0, -1), include_triggers=True) is not None

    # Back to NORMAL -> hits again
    col.collision_mode = CollisionMode.NORMAL
    assert hitscan((0, 0, 0), (0, 0, -1), scene) is not None

    # ColliderGroup dynamic changes
    g_query = ColliderGroup._registry.get("dyn_grp_q") or ColliderGroup("dyn_grp_q")
    g_ign = ColliderGroup._registry.get("dyn_grp_ign") or ColliderGroup("dyn_grp_ign")
    g_norm = ColliderGroup._registry.get("dyn_grp_norm") or ColliderGroup("dyn_grp_norm")
    if g_ign not in g_query.ignore:
        g_query.add_group(g_ign, CollisionRelation.IGNORE)

    col.group = g_norm
    assert scene.raycast_closest((0, 0, 0), (0, 0, -1), query_group=g_query) is not None
    col.group = g_ign
    assert scene.raycast_closest((0, 0, 0), (0, 0, -1), query_group=g_query) is None
    col.group = g_norm
    assert scene.raycast_closest((0, 0, 0), (0, 0, -1), query_group=g_query) is not None


def test_bvh_updates_on_mesh_collider_changes():
    scene = Scene3D()
    go = create_cube(1.0, position=(0, 0, -10))
    col = BoxCollider3D()
    col.type = ColliderType.MESH
    go.add_component(col)
    scene.add_object(go)

    # Initial 1x1x1 mesh: center ray hits, x=3 ray misses
    assert raycast_closest((0, 0, 0), (0, 0, -1), scene) is not None
    assert raycast_closest((3, 0, 0), (0, 0, -1), scene) is None

    # Replace Object3D.mesh with a wider 8x2x2 box
    obj3d = go.get_component(Object3D)
    obj3d.mesh = trimesh.creation.box(extents=[8.0, 2.0, 2.0])
    hit = raycast_closest((3, 0, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is col

    # Mutate Object3D.vertices to shrink back to 1x1x1
    small_box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    obj3d.vertices = small_box.vertices.copy()
    assert raycast_closest((3, 0, 0), (0, 0, -1), scene) is None
    assert raycast_closest((0, 0, 0), (0, 0, -1), scene) is not None

    # Base Collider3D(type=MESH) without AABB also reflects mesh_data changes
    m_go = GameObject("raw_mesh")
    m_col = Collider3D()
    m_col.type = ColliderType.MESH
    verts = np.array([[-1, -1, -5], [1, -1, -5], [1, 1, -5], [-1, 1, -5]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    m_col.mesh_data = (verts, faces, np.eye(4, dtype=np.float32))
    m_go.add_component(m_col)
    scene.add_object(m_go)
    assert raycast_closest((5, 0, 0), (0, 0, -1), scene) is None
    shifted = verts + np.array([5.0, 0.0, 0.0], dtype=np.float32)
    m_col.mesh_data = (shifted, faces, np.eye(4, dtype=np.float32))
    hit = raycast_closest((5, 0, 0), (0, 0, -1), scene)
    assert hit is not None and hit.collider is m_col


def test_bvh_updates_child_colliders_when_parent_moves():
    scene = Scene3D()
    parent = GameObject("parent")
    parent.transform.position = (0, 0, -10)
    scene.add_object(parent)

    child, ccol = _make_box((0, 0, 0))
    child.transform.parent = parent.transform
    child.transform.local_position = (0, 0, 0)
    scene.add_object(child)

    grandchild, gcol = _make_box((0, 0, 0))
    grandchild.transform.parent = child.transform
    grandchild.transform.local_position = (0, 3, 0)
    scene.add_object(grandchild)

    # Initial hits at parent=(0, 0, -10)
    h = raycast_closest((0, 0, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is ccol
    h = raycast_closest((0, 3, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is gcol

    bvh = scene.get_collider_bvh()
    assert bvh.build_count == 1

    # Move parent -> both child and grandchild must refit in BVH
    parent.transform.position = (10, 0, -10)
    assert raycast_closest((0, 0, 0), (0, 0, -1), scene) is None
    assert raycast_closest((0, 3, 0), (0, 0, -1), scene) is None
    h = raycast_closest((10, 0, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is ccol
    h = raycast_closest((10, 3, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is gcol
    assert bvh.build_count == 1 and bvh.refit_count >= 1

    # Scale parent -> child collider grows
    parent.transform.scale = (6, 6, 6)
    h = raycast_closest((12, 0, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is ccol

    # Re-parent child to a new parent at (-10, 0, -10)
    other_parent = GameObject("other_parent")
    other_parent.transform.position = (-10, 0, -10)
    scene.add_object(other_parent)
    child.transform.parent = other_parent.transform
    h = raycast_closest((-10, 0, 0), (0, 0, -1), scene)
    assert h is not None and h.collider is ccol
    assert raycast_closest((10, 0, 0), (0, 0, -1), scene) is None


# =========================================================================
# 5. Disabled colliders & audio listeners preserve legacy behavior
# =========================================================================


def test_disabled_colliders_and_listeners_preserve_legacy_behavior():
    scene = Scene3D()
    for obj in list(scene.objects):
        al = obj.get_component(AudioListener)
        if al is not None:
            obj.remove_component(al)

    g1, c1 = _make_box((0, 0, -5))
    g2, c2 = _make_box((0.2, 0, -5))
    c1.enabled = False
    c2.enabled = False
    scene.add_object(g1)
    scene.add_object(g2)

    # Scene cache, collect_scene_colliders, raycast_closest, hitscan all include enabled=False
    assert set(scene.get_colliders_3d()) == {c1, c2}
    assert set(collect_scene_colliders(scene)) == {c1, c2}
    assert raycast_closest((0, 0, 0), (0, 0, -1), scene) is not None
    assert hitscan((0, 0, 0), (0, 0, -1), scene) is not None

    # Window3D._process_collisions still detects collisions on enabled=False colliders
    events = []
    c1.OnCollisionEnter = lambda o: events.append(o)
    w = object.__new__(Window3D)
    w._current_scene = scene
    w.objects = scene.objects
    w.physics = PhysicsWorld()
    w._active_objects = lambda: scene.objects
    w._resolve_collision = lambda *a, **kw: None
    w._process_collisions()
    assert len(events) == 1

    # CharacterController3D still grounds on an enabled=False floor collider
    floor, fcol = _make_box((0, -0.5, 20), scale=(20, 1, 20))
    fcol.enabled = False
    scene.add_object(floor)
    player = create_character(position=(0, 0.92, 20))
    scene.add_object(player)
    cc = player.get_component(CharacterController3D)
    Time.delta_time = 1.0 / 60.0
    Time.fixed_delta_time = 1.0 / 60.0
    cc.fixed_update()
    assert cc.is_grounded

    # AudioSource._find_listener still finds AudioListener when enabled=False
    ear_go = GameObject("ear")
    ear = AudioListener()
    ear.enabled = False
    ear_go.add_component(ear)
    scene.add_object(ear_go)
    src_go = GameObject("src")
    src = AudioSource(spatial_blend=1.0)
    src_go.add_component(src)
    scene.add_object(src_go)
    assert src._find_listener() is ear
