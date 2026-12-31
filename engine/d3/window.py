"""
Window3D - Main application window for 3D rendering.
Extends WindowBase for shared windowing/input/overlay/timing logic.
"""
import os
import time
import math
import pygame
import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, TYPE_CHECKING
from pathlib import Path

import moderngl

from engine.window_base import WindowBase
from engine.log import log_ignored
from engine.gameobject import GameObject
from engine.d3.object3d import Object3D
from engine.graphics import UnlitMaterial, LitMaterial, SpecularMaterial, EmissiveMaterial, TransparentMaterial, PBRMaterial
from engine.graphics.shader_material import ShaderMaterial
from engine.graphics.uniform_cache import UniformCache
from engine.graphics.textures import ModelTexture, load_rgba8
from engine.d3.camera import Camera3D
from engine.d3.light import DirectionalLight3D, PointLight3D
from engine.types import Color, ColorType, Vector3
from engine.input import Input
from engine.component import Script, Time
from engine.physics.world import get_physics_world
from engine.d3.physics import Collider3D, CollisionMode, CollisionRelation
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.physics.collision import get_collision_manifold
from engine.d3.physics.batch_collision import (
    batch_collision_pack_e2e,
    batch_continuous_sweep,
    batch_frustum_cull_spheres,
    batch_narrowphase_bool_3d,
    batch_narrowphase_manifold_3d,
)

from engine.d3.shaders import (
    VERTEX_SHADER,
    VERTEX_SHADER_INSTANCED,
    FRAGMENT_SHADER,
    COLLIDER_VERTEX_SHADER,
    COLLIDER_FRAGMENT_SHADER,
    SHADOW_VERTEX_SHADER,
    SHADOW_VERTEX_SHADER_INSTANCED,
    SHADOW_FRAGMENT_SHADER,
    PARTICLE_VERTEX_SHADER,
    PARTICLE_FRAGMENT_SHADER,
)

if TYPE_CHECKING:
    from .scene import Scene3D


from engine.d3.physics.world_step import _PhysicsStepMixin
from engine.d3.render.mesh_cache import _MeshCacheMixin
from engine.d3.render.sky import _SkyMixin
from engine.d3.render.shadow_pass import _ShadowPassMixin
from engine.d3.render.renderer import _RendererMixin
from engine.d3.render.debug_draw import _DebugDrawMixin
from engine.d3.render.common import (  # noqa: F401
    _material_signature,
    _map_key,
    _EYE3_F32,
    _EYE4_F32,
    _NO_SHADOW_SLOTS_I32,
    _f32_buf,
    _f32_bytes,
    MeshGPU,
    StaticBatch,
)


class Window3D(_PhysicsStepMixin,
              _MeshCacheMixin,
              _SkyMixin,
              _ShadowPassMixin,
              _RendererMixin,
              _DebugDrawMixin,
              WindowBase):
    """
    Main application window for 3D rendering.

    Extends WindowBase (shared ModernGL/Pygame init, event loop, overlay
    drawing, timing).  Only 3-D-specific rendering, shadows, mesh
    management, and editor overlays live here.

    Example:
        class MyGame(Window3D):
            def setup(self):
                self.cube = self.load_object("cube.obj")
                self.cube.position = (0, 0, 0)

            def on_update(self):
                self.cube.rotation_y += Time.delta_time * 30

            def on_key_press(self, key, modifiers):
                if key == Keys.ESCAPE:
                    self.close()

        MyGame(800, 600, "My 3D Game").run()
    """

    # Default pipeline GLSL (see engine.d3.shaders)
    VERTEX_SHADER = VERTEX_SHADER
    VERTEX_SHADER_INSTANCED = VERTEX_SHADER_INSTANCED
    FRAGMENT_SHADER = FRAGMENT_SHADER
    COLLIDER_VERTEX_SHADER = COLLIDER_VERTEX_SHADER
    COLLIDER_FRAGMENT_SHADER = COLLIDER_FRAGMENT_SHADER
    SHADOW_VERTEX_SHADER = SHADOW_VERTEX_SHADER
    SHADOW_VERTEX_SHADER_INSTANCED = SHADOW_VERTEX_SHADER_INSTANCED
    SHADOW_FRAGMENT_SHADER = SHADOW_FRAGMENT_SHADER
    PARTICLE_VERTEX_SHADER = PARTICLE_VERTEX_SHADER
    PARTICLE_FRAGMENT_SHADER = PARTICLE_FRAGMENT_SHADER

    
    # Shader source code

    


    # Shadow pass shaders (depth-only rendering from light's perspective)


    def __init__(self,
                 width: int = 800,
                 height: int = 600,
                 title: str = "3D Engine",
                 resizable: bool = False,
                 project_root: Union[str, Path] = ".",
                 auto_load_scriptable_assets: bool = True,
                 vsync: bool = False,
                 background_color: ColorType = (0.1, 0.1, 0.15),
                 use_pygame_window: bool = True,
                 use_pygame_events: bool = True,
                 manage_gc: Optional[bool] = None,
                 gc_debug: bool = False,
                 splash=None):
        # WindowBase handles: pygame, moderngl context, overlay shader,
        # 2D HUD surface, timing, input, drawing helpers, main loop.
        # It also calls self._init_gpu() at the end.
        super().__init__(
            width, height, title, resizable, project_root,
            auto_load_scriptable_assets, background_color,
            use_pygame_window, use_pygame_events, vsync=vsync,
            manage_gc=manage_gc, gc_debug=gc_debug, splash=splash,
        )

        # -- 3D-specific state (shaders compiled in _init_gpu via super) ------

        # GPU caches / batches
        self._mesh_cache = {}
        # Per-frame draw accounting; replaced at the top of every _render().
        # Defined here so a subclass that overrides _render() cannot trip over
        # a missing attribute.
        self._frame_stats: Dict[str, float] = {
            'total': 0, 'visible': 0, 'culled': 0,
            'instanced_objs': 0, 'instanced_batches': 0, 'single_objs': 0,
            'static_batches': 0, 'cpu_ms': 0.0,
        }
        # id(program) -> UniformCache, see _uniforms()
        self._uniform_caches: Dict[int, UniformCache] = {}
        self._mvp_scratch = np.empty((4, 4), dtype=np.float32)
        self._instanced_models_buf = np.empty((64, 4, 4), dtype=np.float32)
        self._cull_centers_buf = np.empty((64, 3), dtype=np.float64)
        self._cull_radii_buf = np.empty(64, dtype=np.float64)
        self._pl_pos_buf = np.zeros((4, 3), dtype=np.float32)
        self._pl_col_buf = np.zeros((4, 3), dtype=np.float32)
        self._pl_int_buf = np.zeros(4, dtype=np.float32)
        self._pl_range_buf = np.zeros(4, dtype=np.float32)
        self._pl_shadow_slot_buf = np.full(4, -1, dtype=np.int32)
        self._static_batches: List[StaticBatch] = []
        self._static_batches_active = False

        # Render options
        self.enable_instancing = True
        self.instancing_min = 2
        self.instancing_auto = True
        self.instancing_auto_min_objects = 8
        self.enable_culling = True
        self.culling_auto = True
        self.culling_auto_min_objects = 16

        # Fog / post flags (post GPU path optional; shaders support output_hdr)
        self.fog_enabled = False
        self.fog_color = (0.55, 0.65, 0.78)
        self.fog_density = 0.015
        self.fog_start = 20.0
        self.fog_end = 120.0
        self.fog_mode = 0
        self.post_process_enabled = False  # keep off until HDR path is wired; avoids depth issues
        self.bloom_enabled = False
        self.ssao_enabled = False
        self.fxaa_enabled = True
        self.exposure = 1.0

        # Shadow system
        self.shadows_enabled = True
        self._shadow_maps = {}
        self._point_shadow_maps = {}
        self._light_space_matrices = {}
        self._shadow_map_resolutions = {}
        self._point_shadow_params = {}
        self._dummy_shadow_texture = None
        self._dummy_shadow_cubemap = None
        self._point_shadow_atlas = None
        self._point_shadow_slots = {}
        self._texture_cache = {}

        # Uniform state cache
        self._last_base_color = None
        self._last_instanced_base_color = None

        # ShaderMaterial VAO cache: (shader_id, mesh_key) → moderngl.VertexArray
        self._shader_vao_cache: dict = {}

        # Default 3D camera
        self._camera_go = GameObject("Default Camera")
        self.camera = Camera3D()
        self._camera_go.add_component(self.camera)
        self._camera_go.transform.position = (0, 5, 10)
        self._camera_go.transform.look_at((0, 0, 0))

        # Editor overlay options
        self.show_editor_overlays = False
        self.editor_selected_object: Optional[GameObject] = None
        self.editor_selected_objects: List[GameObject] = []
        self.editor_show_camera = True
        self.editor_show_axis = True
        self.editor_show_gizmo = True
        self._editor_gizmo = None
        self.active_camera_override: Optional[Camera3D] = None

    # =========================================================================
    # GPU init / cleanup  (called by WindowBase)
    # =========================================================================

    # Lightweight particle instancing (ParticleSystem use_lightweight=True)


    def _init_gpu(self):
        """Compile 3-D shaders and build debug wireframe VAOs."""
        self._program = self._ctx.program(
            vertex_shader=self.VERTEX_SHADER,
            fragment_shader=self.FRAGMENT_SHADER,
        )
        self._instanced_program = self._ctx.program(
            vertex_shader=self.VERTEX_SHADER_INSTANCED,
            fragment_shader=self.FRAGMENT_SHADER,
        )
        self._collider_program = self._ctx.program(
            vertex_shader=self.COLLIDER_VERTEX_SHADER,
            fragment_shader=self.COLLIDER_FRAGMENT_SHADER,
        )
        self._shadow_program = self._ctx.program(
            vertex_shader=self.SHADOW_VERTEX_SHADER,
            fragment_shader=self.SHADOW_FRAGMENT_SHADER,
        )
        self._shadow_program_instanced = self._ctx.program(
            vertex_shader=self.SHADOW_VERTEX_SHADER_INSTANCED,
            fragment_shader=self.SHADOW_FRAGMENT_SHADER,
        )
        self._particle_program = self._ctx.program(
            vertex_shader=self.PARTICLE_VERTEX_SHADER,
            fragment_shader=self.PARTICLE_FRAGMENT_SHADER,
        )
        self._init_particle_gpu()

        self._cube_vao = self._create_unit_cube_wire()
        self._sphere_vao = self._create_unit_sphere_wire(24)
        self._cylinder_vao = self._create_unit_cylinder_wire(24)


    def _cleanup_gpu(self):
        """Release 3-D GPU resources (called by WindowBase._cleanup)."""
        for name in (
            '_particle_vao', '_particle_inst_vbo', '_particle_cube_vbo',
            '_particle_program',
        ):
            res = getattr(self, name, None)
            if res is not None:
                try:
                    res.release()
                except Exception:
                    log_ignored("window3d: release particle resource")
                setattr(self, name, None)

        for obj in self.objects:
            obj3d = obj.get_component(Object3D)
            if obj3d:
                obj3d._release_gpu()
        if self._current_scene:
            for obj in self._current_scene.objects:
                obj3d = obj.get_component(Object3D)
                if obj3d:
                    obj3d._release_gpu()
        for sm in getattr(self, '_shadow_maps', {}).values():
            sm.release()
        for sm in getattr(self, '_point_shadow_maps', {}).values():
            sm.release()
        if getattr(self, '_point_shadow_atlas', None) is not None:
            self._point_shadow_atlas.release()
            self._point_shadow_atlas = None
            self._point_shadow_maps = {}
            self._point_shadow_slots = {}
        for entry in getattr(self, '_texture_cache', {}).values():
            if entry[1] is not None:
                entry[1].release()
        self._texture_cache = {}
        if getattr(self, '_dummy_shadow_texture', None):
            self._dummy_shadow_texture.release()
            self._dummy_shadow_texture = None
        self._dummy_shadow_cubemap = None
        # Release cached ShaderMaterial VAOs and compiled programs
        for vao in getattr(self, '_shader_vao_cache', {}).values():
            try:
                vao.release()
            except Exception:
                log_ignored("window3d: release shader vao")
        self._shader_vao_cache = {}
        self._program.release()
        self._instanced_program.release()
        self._collider_program.release()
        self._shadow_program.release()
        self._shadow_program_instanced.release()

    # =====================================================================
    # ShaderMaterial helpers
    # =====================================================================


    @property
    def light(self) -> Optional[DirectionalLight3D]:
        """Get the first DirectionalLight3D component in the window, or None if none exists."""
        for obj in self.objects:
            l = obj.get_component(DirectionalLight3D)
            if l:
                return l
        return None

    # =========================================================================
    # Object management
    # =========================================================================
    
    def add_object(self, obj_or_filename, **kwargs) -> GameObject:
        position = kwargs.pop('position', None)
        rotation = kwargs.pop('rotation', None)
        scale = kwargs.pop('scale', None)

        if isinstance(obj_or_filename, GameObject):
            go = obj_or_filename
        elif isinstance(obj_or_filename, Object3D):
            go = GameObject()
            go.add_component(obj_or_filename)
        else:
            go = GameObject()
            obj3d = Object3D(obj_or_filename, **kwargs)
            go.add_component(obj3d)
        
        if position is not None:
            go.transform.position = position
        if rotation is not None:
            go.transform.rotation = rotation
        if scale is not None:
            go.transform.scale = scale
        
        # Initialize GPU resources for the MeshRenderer part
        obj3d_comp = go.get_component(Object3D)
        if obj3d_comp:
            self._ensure_mesh(obj3d_comp)
        self.objects.append(go)
        
        # Note: Scripts should NOT be started here - they should only be started
        # when play mode begins (via start() or manually by the editor)
        
        return go

    def load_object(self, filename: str, **kwargs) -> GameObject:
        """
        Load and add a 3D object from file.
        
        Alias for add_object() with a filename.
        
        Args:
            filename: Path to OBJ file
            **kwargs: position, scale, color, etc.
            
        Returns:
            The loaded Object3D
        """
        return self.add_object(filename, **kwargs)
    
    def remove_object(self, obj: GameObject):
        """Remove object from scene."""
        if obj in self.objects:
            if obj.get_component(Object3D): self._release_mesh(obj.get_component(Object3D))
            self.objects.remove(obj)
    
    def clear_objects(self):
        """Remove all objects from scene."""
        for obj in self.objects:
            if obj.get_component(Object3D): self._release_mesh(obj.get_component(Object3D))
        self.objects.clear()

    def move_object(self, obj: GameObject, delta: Tuple[float, float, float]) -> bool:
        """
        Move an object by delta.
        """
        from engine.d3.physics import Collider3D, CollisionMode
        # Check first collider's mode (IGNORE skips collision)
        coll = obj.get_component(Collider3D)
        if coll and coll.collision_mode == CollisionMode.IGNORE:
            return obj.transform.move(*delta)
        return obj.transform.move(*delta)


    # -- Pure-Python fallback for 3D velocity resolution -------------------


    # Number of sequential-impulse iterations for the contact solver.
    # More iterations let stacked / multi-body contacts converge better
    # (reduces jitter, leftover penetration, wrong velocities) without
    # running extra broadphase / narrow-phase passes.  Keep small to avoid
    # heavy work — 4 is a good balance between quality and performance.
    SOLVER_ITERATIONS: int = 4


    def _update_profiler(self, stats: dict):
        if not self.show_profiler:
            return

        now = time.perf_counter()
        if now - self._last_profiler_time < self.profiler_interval:
            return

        self._last_profiler_time = now
        self._profiler_text = (
            f"objs {stats['visible']}/{stats['total']} "
            f"culled {stats['culled']} "
            f"inst {stats['instanced_objs']}x{stats['instanced_batches']} "
            f"single {stats['single_objs']} "
            f"static {stats['static_batches']} "
            f"{stats['cpu_ms']:.1f}ms"
        )
        self._apply_caption()


    def clear_static_batches(self):
        for batch in self._static_batches:
            batch.vao.release()
            batch.vbo.release()
        self._static_batches = []
        self._static_batches_active = False

    def build_static_batches(self):
        """
        Build GPU batches for static objects in the active scene.
        Call this after creating/moving static objects.
        """
        from engine.d3.physics.rigidbody import Rigidbody3D
        self.clear_static_batches()

        groups = defaultdict(list)
        for obj in self._active_objects():
            o3d = obj.get_component(Object3D)
            rb = getattr(obj, '_rigidbody', None)
            if rb is not None and not isinstance(rb, Rigidbody3D):
                rb = obj.get_component(Rigidbody3D)
            if not o3d or not o3d._visible or not (rb and rb.is_static):
                continue
            key = (o3d.get_mesh_key(), tuple(o3d._color))
            groups[key].append(obj)

        for (_, color), objs in groups.items():
            vertices_list = []
            normals_list = []
            colors_list = []
            uvs_list = []

            for obj in objs:
                flat_vertices, flat_normals, flat_colors, flat_uvs = obj.get_component(Object3D)._get_flattened_geometry()
                
                if flat_vertices is None:
                    continue

                model = obj.transform.get_model_matrix()
                
                ones = np.ones((len(flat_vertices), 1), dtype=np.float32)
                v_h = np.hstack([flat_vertices, ones])
                v_world = v_h @ model

                m3 = model[:3, :3]
                try:
                    normal_mat = np.linalg.inv(m3)
                except np.linalg.LinAlgError:
                    normal_mat = np.eye(3, dtype=np.float32)
                n_world = flat_normals @ normal_mat
                norms = np.linalg.norm(n_world, axis=1, keepdims=True)
                n_world = n_world / np.maximum(norms, 1e-6)

                vertices_list.append(v_world[:, :3])
                normals_list.append(n_world)
                colors_list.append(flat_colors)
                uvs_list.append(flat_uvs)

            if not vertices_list:
                continue

            verts = np.vstack(vertices_list)
            norms = np.vstack(normals_list)
            cols = np.vstack(colors_list)
            uvs = np.vstack(uvs_list)
            
            vertex_data = np.hstack([verts, norms, cols, uvs]).astype(np.float32)

            vbo = self._ctx.buffer(vertex_data.tobytes())
            vao = self._ctx.vertex_array(
                self._program,
                [(vbo, '3f 3f 4f 2f', 'in_position', 'in_normal', 'in_color', 'in_uv')]
            )

            min_v = verts.min(axis=0)
            max_v = verts.max(axis=0)
            center = (min_v + max_v) * 0.5
            radius = float(np.linalg.norm(verts - center, axis=1).max())

            self._static_batches.append(
                StaticBatch(
                    vbo=vbo,
                    vao=vao,
                    vertex_count=len(verts),
                    color=color if len(color) == 4 else (*color, 1.0),
                    center=center,
                    radius=radius,
                )
            )

        self._static_batches_active = bool(self._static_batches)


    # =========================================================================
    # Scene management
    # =========================================================================
    
    def show_scene(self, scene: 'Scene3D', start_components: bool = True):
        """
        Switch to a different scene.
        
        Args:
            scene: The Scene3D to switch to
            start_components: If True, call start_components() on all objects.
                          Set to False when the editor wants to control script lifecycle.
        """
        
        if isinstance(scene, (type, str)) or not hasattr(scene, "_attach_window"):
            tip = (f"Call {scene.__name__}() to create an instance." if isinstance(scene, type)
                   else "Load scene files with SceneManager.load_scene(path)." if isinstance(scene, str)
                   else "Pass a Scene3D instance.")
            raise AttributeError(f"show_scene() needs a scene instance, got {scene!r}. {tip}")

        # Detach current scene
        if self._current_scene:
            self._current_scene._detach_window()

        # Clear static batches when switching scenes
        if self._static_batches_active:
            self.clear_static_batches()
        
        # Attach new scene
        self._current_scene = scene
        scene._attach_window(self)
        
        # Initialize GPU for scene's objects
        for obj in scene.objects:
            obj3d = obj.get_component(Object3D)
            if obj3d and not obj3d._gpu_initialized:
                self._ensure_mesh(obj3d)
        
        scene.on_show()
        self.start(start_components=start_components)
        self._on_scene_gc_ready()
    
    def project_point(self, world_pos: Tuple[float, float, float]) -> Optional[Tuple[float, float, float]]:
        """
        Project a 3D world position to screen space.

        Returns (x, y, depth) in screen pixels, or None if behind camera.
        """
        camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(self.aspect)
        vec = np.array([world_pos[0], world_pos[1], world_pos[2], 1.0], dtype=np.float32)
        clip = vec @ view @ projection
        w = clip[3]
        if w <= 0.0:
            return None
        ndc = clip[:3] / w
        x = (ndc[0] + 1.0) * 0.5 * self.width
        y = (1.0 - ndc[1]) * 0.5 * self.height
        return (x, y, ndc[2])

    def screen_ray(self, x: float, y: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return the world-space (origin, direction) ray through screen pixel (x, y)."""
        camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        return camera.screen_ray(x, y, self.width, self.height)
    
    # =========================================================================
    # Lifecycle overrides
    # =========================================================================

    def setup(self):
        """
        Called once when the application starts.
        Override to set up your scene.
        """
        # Add default directional light
        light_obj = GameObject("Directional Light")
        light_obj.add_component(DirectionalLight3D())
        light_obj.transform.rotation = (-45, 30, 0)
        self.add_object(light_obj)
    


    
    
    


    def draw_collider(self, obj: GameObject, color=(0, 1, 0), line_width=1.0):
        from engine.d3.physics import Collider3D, ColliderType
        camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        if not camera:
            return
        view = camera.get_view_matrix()
        proj = camera.get_projection_matrix(self.aspect)

        # Wireframes after scene draw must ignore depth (and work if depth is stale).
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.depth_mask = False
        try:
            self._ctx.line_width = max(float(line_width), 1.0)
        except Exception:
            log_ignored("window3d: line width")
        c = np.asarray(color[:3], dtype=np.float32)
        if float(np.max(c)) > 1.0:
            c = c / 255.0
        self._collider_program['color'].value = (float(c[0]), float(c[1]), float(c[2]))

        for coll in obj.get_components(Collider3D):
            if not coll:
                continue
            t = coll.type
            model = None
            vao = None

            if t == ColliderType.CUBE:
                bounds = coll.get_world_obb()
                if bounds is None:
                    continue
                center, axes, extents = bounds
                S = np.array([
                    [extents[0], 0, 0, 0],
                    [0, extents[1], 0, 0],
                    [0, 0, extents[2], 0],
                    [0, 0, 0, 1],
                ], dtype=np.float32)
                R4 = np.eye(4, dtype=np.float32)
                # Physics OBB axes are columns of R (world = R @ local).
                # Row-vector model needs R.T — same as Transform.get_model_matrix.
                R4[:3, :3] = np.asarray(axes, dtype=np.float32).T
                T = np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [center[0], center[1], center[2], 1],
                ], dtype=np.float32)
                model = S @ R4 @ T
                vao = self._cube_vao

            elif t == ColliderType.SPHERE:
                bounds = coll.get_world_sphere()
                if bounds is None:
                    continue
                center, radius = bounds
                model = np.array([
                    [radius, 0, 0, 0],
                    [0, radius, 0, 0],
                    [0, 0, radius, 0],
                    [center[0], center[1], center[2], 1],
                ], dtype=np.float32)
                vao = self._sphere_vao

            elif t == ColliderType.CYLINDER:
                bounds = coll.get_world_cylinder()
                if bounds is None:
                    continue
                center, radius, half_h = bounds
                axes = coll.get_world_obb()[1] if coll.get_world_obb() else np.eye(3)
                S = np.array([
                    [radius, 0, 0, 0],
                    [0, half_h, 0, 0],
                    [0, 0, radius, 0],
                    [0, 0, 0, 1],
                ], dtype=np.float32)
                R4 = np.eye(4, dtype=np.float32)
                R4[:3, :3] = np.asarray(axes, dtype=np.float32).T
                T = np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [center[0], center[1], center[2], 1],
                ], dtype=np.float32)
                model = S @ R4 @ T
                vao = self._cylinder_vao

            elif t == ColliderType.MESH:
                bounds = coll.get_world_obb()
                if bounds is None:
                    continue
                center, axes, extents = bounds
                S = np.array([
                    [extents[0], 0, 0, 0],
                    [0, extents[1], 0, 0],
                    [0, 0, extents[2], 0],
                    [0, 0, 0, 1],
                ], dtype=np.float32)
                R4 = np.eye(4, dtype=np.float32)
                R4[:3, :3] = np.asarray(axes, dtype=np.float32).T
                T = np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [center[0], center[1], center[2], 1],
                ], dtype=np.float32)
                model = S @ R4 @ T
                vao = self._cube_vao

            if model is None or vao is None:
                continue

            mvp = model @ view @ proj
            self._collider_program['mvp'].write(_f32_buf(mvp))
            vao.render(moderngl.LINES)

        self._ctx.depth_mask = True
        self._ctx.enable(moderngl.DEPTH_TEST)

    # =========================================================================
    # Shadow Rendering
    # =========================================================================
    
    


    
    
    
    
    

    # =========================================================================
    # Rendering
    # =========================================================================
    

    def _render(self):
        """Render the scene with support for multiple cameras and viewports."""
        # Per-frame draw accounting, surfaced by show_profiler.
        frame_start = time.perf_counter()
        self._frame_stats = {
            'total': 0, 'visible': 0, 'culled': 0,
            'instanced_objs': 0, 'instanced_batches': 0, 'single_objs': 0,
            'static_batches': len(self._static_batches),
            'cpu_ms': 0.0,
        }

        # Use custom screen FBO if set (e.g. for Qt embedding where FBO changes)
        if getattr(self, '_screen_fbo', None):
            self._screen_fbo.use()
        else:
            pass  # Will clear per-viewport

        self.bind_context()

        # Clear 2D overlay surface for new frame (draws happen in on_draw)
        self._2d_surface.fill((0, 0, 0, 0))
        self._2d_dirty = False

        # Determine which cameras to render
        cameras_to_render = self._get_cameras_to_render()
        
        if not cameras_to_render:
            # No cameras to render - just clear the screen and return
            if getattr(self, '_screen_fbo', None):
                self._screen_fbo.clear(0.1, 0.1, 0.15)
            else:
                self._ctx.clear(0.1, 0.1, 0.15)
            return

        # Get scene objects and light
        light, objects, shadow_lights, _ = self._frame_lights()

        if self.shadows_enabled and shadow_lights:
            main_camera = cameras_to_render[0]  # Use first camera for shadow volume
            self._prepare_point_shadow_atlas(shadow_lights)
            
            for shadow_light in shadow_lights:
                if isinstance(shadow_light, DirectionalLight3D):
                    self._render_shadow_pass(shadow_light, main_camera, objects)
                elif isinstance(shadow_light, PointLight3D):
                    self._render_point_shadow_pass(shadow_light, objects)

        # Render each camera in priority order
        for camera in cameras_to_render:
            try:
                self._render_camera(camera)
            except Exception as e:
                import traceback
                print(f"Error rendering camera: {e}")
                traceback.print_exc()
                # Continue to next camera instead of crashing

        # ------------------------------------------------------------
        # Custom draw hooks (called once after all cameras)
        # ------------------------------------------------------------
        if self._current_scene:
            self._current_scene.on_draw()
            draw_scripts = getattr(self._current_scene, "_draw_script_overlays", None)
            if draw_scripts is not None and not getattr(self, "show_editor_overlays", False):
                draw_scripts(self)
        self.on_draw()

        if self.show_editor_overlays:
            self._draw_editor_overlays()

        # Render 2D overlay on top (after all 3D and custom draws)
        self._render_2d_overlay()

        # Clear 2D overlay surface after presenting
        self._2d_surface.fill((0, 0, 0, 0))

        if self._use_pygame_window:
            pygame.display.flip()

        self._frame_stats['cpu_ms'] = (time.perf_counter() - frame_start) * 1000.0
        self._update_profiler(self._frame_stats)
    
    def _get_cameras_to_render(self) -> List[Camera3D]:
        """Get the list of cameras to render, sorted by priority."""
        # Check for override first
        if self.active_camera_override:
            return [self.active_camera_override]
        
        # Get cameras from scene
        if self._current_scene:
            cameras = self._current_scene.get_cameras_sorted()
            if cameras:
                return cameras
        
        # Fallback to window's default camera
        return [self.camera]
    


    
    
    

    


