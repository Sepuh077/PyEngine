"""
Window3D - Main application window for 3D rendering.
Extends WindowBase for shared windowing/input/overlay/timing logic.
"""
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
from engine.gameobject import GameObject
from engine.d3.object3d import Object3D
from engine.graphics import UnlitMaterial, LitMaterial, SpecularMaterial, EmissiveMaterial, TransparentMaterial, PBRMaterial
from engine.graphics.shader_material import ShaderMaterial
from engine.graphics.uniform_cache import UniformCache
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


def _material_signature(mat) -> Tuple:
    """Hashable summary of everything the fragment shader reads from ``mat``.

    Two materials with equal signatures produce identical pixels, so objects
    using them can share one instanced draw even though they are separate
    Material objects.  That distinction matters: Object3D gives every object its
    own Material instance, so grouping by identity would almost never batch.
    """
    cls = type(mat)
    if issubclass(cls, UnlitMaterial):
        mat_type = 0
        extra = ()
    elif issubclass(cls, SpecularMaterial):
        mat_type = 2
        extra = (tuple(mat.specular_vec3), float(mat.shininess))
    elif issubclass(cls, EmissiveMaterial):
        mat_type = 3
        extra = (float(mat.intensity),)
    elif issubclass(cls, PBRMaterial):
        mat_type = 4
        extra = ()
    else:
        mat_type = 1
        extra = ()

    return (
        mat_type,
        mat.color_vec4_tuple,
        float(getattr(mat, 'metallic', 0.0)),
        float(getattr(mat, 'roughness', 0.5)),
        float(getattr(mat, 'ao', 1.0)),
        extra,
    )


_EYE3_F32 = np.eye(3, dtype=np.float32)
_EYE4_F32 = np.eye(4, dtype=np.float32)
_NO_SHADOW_SLOTS_I32 = np.array([-1, -1, -1, -1], dtype=np.int32)


def _f32_buf(arr) -> np.ndarray:
    """Contiguous float32 view of arr for zero-copy ModernGL uniform/buffer writes."""
    if arr.dtype != np.float32 or not arr.flags['C_CONTIGUOUS']:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return arr


def _f32_bytes(arr) -> bytes:
    """Bytes of arr as contiguous float32 (kept for backwards compatibility)."""
    return _f32_buf(arr).tobytes()

@dataclass
class MeshGPU:
    key: object
    vbo: 'moderngl.Buffer'
    vao: 'moderngl.VertexArray'
    vertex_count: int
    ref_count: int = 0
    instance_vbo: Optional['moderngl.Buffer'] = None
    instance_capacity: int = 0
    instanced_vao: Optional['moderngl.VertexArray'] = None
    shadow_vao: Optional['moderngl.VertexArray'] = None  # VAO for shadow pass
    shadow_instanced_vao: Optional['moderngl.VertexArray'] = None


@dataclass
class StaticBatch:
    vbo: 'moderngl.Buffer'
    vao: 'moderngl.VertexArray'
    vertex_count: int
    color: Tuple[float, float, float, float]
    center: np.ndarray
    radius: float


class Window3D(WindowBase):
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
                 gc_debug: bool = False):
        # WindowBase handles: pygame, moderngl context, overlay shader,
        # 2D HUD surface, timing, input, drawing helpers, main loop.
        # It also calls self._init_gpu() at the end.
        super().__init__(
            width, height, title, resizable, project_root,
            auto_load_scriptable_assets, background_color,
            use_pygame_window, use_pygame_events, vsync=vsync,
            manage_gc=manage_gc, gc_debug=gc_debug,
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

    def _init_particle_gpu(self):
        """Unit cube mesh + instanced particle buffers for lightweight systems."""
        # 24 unique verts (per-face) matching create_cube winding, size 1 centered
        s = 0.5
        verts = np.array([
            # +Z
            [-s, -s,  s], [ s, -s,  s], [ s,  s,  s], [-s,  s,  s],
            # -Z
            [-s, -s, -s], [-s,  s, -s], [ s,  s, -s], [ s, -s, -s],
            # +Y
            [-s,  s, -s], [-s,  s,  s], [ s,  s,  s], [ s,  s, -s],
            # -Y
            [-s, -s, -s], [ s, -s, -s], [ s, -s,  s], [-s, -s,  s],
            # +X
            [ s, -s, -s], [ s,  s, -s], [ s,  s,  s], [ s, -s,  s],
            # -X
            [-s, -s, -s], [-s, -s,  s], [-s,  s,  s], [-s,  s, -s],
        ], dtype=np.float32)
        faces = np.array([
            [0, 1, 2], [0, 2, 3],
            [4, 5, 6], [4, 6, 7],
            [8, 9, 10], [8, 10, 11],
            [12, 13, 14], [12, 14, 15],
            [16, 17, 18], [16, 18, 19],
            [20, 21, 22], [20, 22, 23],
        ], dtype=np.int32)
        flat = verts[faces.reshape(-1)]
        self._particle_cube_vbo = self._ctx.buffer(flat.tobytes())
        self._particle_cube_count = len(flat)
        self._particle_inst_capacity = 256
        # 8 floats per instance: pos.xyz, size, rgba
        self._particle_inst_bytes = 8 * 4
        self._particle_inst_vbo = self._ctx.buffer(
            reserve=self._particle_inst_capacity * self._particle_inst_bytes
        )
        self._particle_vao = self._ctx.vertex_array(
            self._particle_program,
            [
                (self._particle_cube_vbo, '3f', 'in_position'),
                (self._particle_inst_vbo, '3f 1f 4f /i',
                 'in_inst_pos', 'in_inst_size', 'in_inst_color'),
            ],
        )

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
                    pass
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
        if getattr(self, '_dummy_shadow_texture', None):
            self._dummy_shadow_texture.release()
            self._dummy_shadow_texture = None
        self._dummy_shadow_cubemap = None
        # Release cached ShaderMaterial VAOs and compiled programs
        for vao in getattr(self, '_shader_vao_cache', {}).values():
            try:
                vao.release()
            except Exception:
                pass
        self._shader_vao_cache = {}
        self._program.release()
        self._instanced_program.release()
        self._collider_program.release()
        self._shadow_program.release()
        self._shadow_program_instanced.release()

    # =====================================================================
    # ShaderMaterial helpers
    # =====================================================================

    def _get_shader_material_program(self, mat: 'ShaderMaterial', obj3d: Object3D):
        """Compile (or return cached) moderngl.Program for a ShaderMaterial."""
        try:
            return mat.shader.compile(self._ctx)
        except Exception as e:
            # Shader compilation failed — fall back to standard pipeline
            import traceback
            traceback.print_exc()
            return None

    def _get_shader_material_vao(self, obj3d: Object3D, mesh, program):
        """Get or create a VAO that binds the mesh VBO to *program*.

        Custom shader programs have different attribute locations than the
        standard program, so each (shader, mesh) pair needs its own VAO.
        """
        shader_id = id(program)
        if mesh is not None:
            mesh_key = mesh.key
            vbo = mesh.vbo
        else:
            mesh_key = id(obj3d)
            vbo = obj3d._vbo

        cache_key = (shader_id, mesh_key)
        vao = self._shader_vao_cache.get(cache_key)
        if vao is not None:
            return vao

        # Build attribute list from what the program actually declares
        fmt_parts = []
        attr_names = []

        # The VBO layout is always: 3f(pos) 3f(normal) 4f(color) 2f(uv)
        member_specs = [
            ('3f', 'in_position'),
            ('3f', 'in_normal'),
            ('4f', 'in_color'),
            ('2f', 'in_uv'),
        ]

        for fmt, name in member_specs:
            if name in program:
                fmt_parts.append(fmt)
                attr_names.append(name)
            else:
                # Pad — attribute not used by the shader but data is still in the VBO
                n_floats = int(fmt[0])
                fmt_parts.append(f'{n_floats}x4')  # skip bytes (x4 = 4 bytes per float)

        format_str = ' '.join(fmt_parts)
        content = [(vbo, format_str, *attr_names)]

        vao = self._ctx.vertex_array(program, content)
        self._shader_vao_cache[cache_key] = vao
        return vao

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

    def _resolve_collision(self, a: GameObject, b: GameObject, manifold,
                            col_a=None, col_b=None, velocity_only=False):
        """Separate overlapping objects and apply impulse-based collision response.

        Uses physics-material properties (bounciness, friction) on the colliders
        together with each rigidbody's mass **and** world-space inertia tensor
        so off-center contacts produce correct spin (rotational response).

        When *velocity_only* is True, skip positional depenetration and sleep
        logic — only re-solve impulses with the current body velocities.  This
        is used by the multi-iteration solver on passes 1…N-1.

        Parameters
        ----------
        a, b : GameObjects involved in the collision.
        manifold : CollisionManifold with *normal* (from B towards A), *depth*,
            and optional *contact_point* / *contact_points*.
        col_a, col_b : The Collider3D instances (optional; looked up if None).
        velocity_only : bool — when True skip depenetration + sleep (iteration passes).
        """
        from engine.d3.physics import Collider3D
        from engine.d3.physics.rigidbody import Rigidbody3D
        from engine.d3.physics.types import PhysicsMaterialCombine
        from engine.d3.physics.response import (
            resolve_contact_3d,
            resolve_contacts_3d_multi,
            body_state_from_rigidbody,
            apply_body_state,
            estimate_contact_point,
            stabilize_contact_point,
            apply_split_positional_correction,
            select_manifold_support,
            _as_np3,
            _face_align_from_rotation,
        )
        from engine.types import Vector3

        depth = getattr(manifold, 'depth', 0.0)
        # First pass needs positive penetration to depenetrate. Velocity-only
        # re-solves (solver iterations) must still run when barely touching
        # (depth ~ 0) so multi-point / stacked contacts can converge.
        if depth <= 0 and not velocity_only:
            return
        normal = manifold.normal

        def _rb_of(go):
            rb = getattr(go, '_rigidbody', None)
            if rb is not None and not isinstance(rb, Rigidbody3D):
                rb = go.get_component(Rigidbody3D)
            if rb is None:
                rb = go.get_component(Rigidbody3D)
            return rb

        rb_a = _rb_of(a)
        rb_b = _rb_of(b)

        def _immovable(rb):
            if rb is None:
                return True
            return bool(getattr(rb, 'is_static', False) or getattr(rb, 'is_kinematic', False))

        a_static = _immovable(rb_a)
        b_static = _immovable(rb_b)

        if a_static and b_static:
            return

        if not velocity_only:
            # Depenetration: full separation against static geometry (CCD sliding
            # tests and visible floor contact). Tiny slop only for two dynamic bodies
            # to reduce jitter in stacks.
            if a_static or b_static:
                push = depth + 1e-6
            else:
                PENETRATION_SLOP = 0.001
                push = max(0.0, depth - PENETRATION_SLOP) * 0.95
                if push > 0.0:
                    push += 1e-6

            # Both asleep: only skip if already fully separated (no visible sink).
            a_sleep = rb_a is not None and getattr(rb_a, 'is_sleeping', False)
            b_sleep = rb_b is not None and getattr(rb_b, 'is_sleeping', False)
            if a_sleep and (b_sleep or b_static) and depth < 0.002:
                return
            if b_sleep and (a_sleep or a_static) and depth < 0.002:
                return
            # Sleeping but still penetrating → wake and finish depenetration
            if depth >= 0.002:
                if a_sleep and not a_static:
                    rb_a.wake()
                    a_sleep = False
                if b_sleep and not b_static:
                    rb_b.wake()
                    b_sleep = False

            # Wake only when something is still moving (true impact), never on
            # resting floor contact — that was making bodies look weightless.
            def _speed(rb):
                if rb is None:
                    return 0.0
                v = rb.velocity
                w = rb.angular_velocity
                return float(
                    (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5
                    + 0.25 * (w.x * w.x + w.y * w.y + w.z * w.z) ** 0.5
                )

            impact = max(_speed(rb_a) if not a_static else 0.0,
                         _speed(rb_b) if not b_static else 0.0) > 0.25
            if impact:
                if a_sleep:
                    rb_a.wake()
                    a_sleep = False
                if b_sleep:
                    rb_b.wake()
                    b_sleep = False

        # --- Material combine (before separation so col_a/col_b are known) ---
        if col_a is None:
            col_a = a.get_component(Collider3D)
        if col_b is None:
            col_b = b.get_component(Collider3D)

        bounciness_a = getattr(col_a, 'bounciness', 0.0) if col_a else 0.0
        bounciness_b = getattr(col_b, 'bounciness', 0.0) if col_b else 0.0
        bm_a = getattr(col_a, 'bounce_combine', PhysicsMaterialCombine.AVERAGE) if col_a else PhysicsMaterialCombine.AVERAGE
        bm_b = getattr(col_b, 'bounce_combine', PhysicsMaterialCombine.AVERAGE) if col_b else PhysicsMaterialCombine.AVERAGE
        restitution = PhysicsMaterialCombine.combine(bounciness_a, bounciness_b, bm_a, bm_b)

        sf_a = getattr(col_a, 'static_friction', 0.6) if col_a else 0.6
        sf_b = getattr(col_b, 'static_friction', 0.6) if col_b else 0.6
        df_a = getattr(col_a, 'dynamic_friction', 0.4) if col_a else 0.4
        df_b = getattr(col_b, 'dynamic_friction', 0.4) if col_b else 0.4
        fc_a = getattr(col_a, 'friction_combine', PhysicsMaterialCombine.AVERAGE) if col_a else PhysicsMaterialCombine.AVERAGE
        fc_b = getattr(col_b, 'friction_combine', PhysicsMaterialCombine.AVERAGE) if col_b else PhysicsMaterialCombine.AVERAGE
        static_fric = PhysicsMaterialCombine.combine(sf_a, sf_b, fc_a, fc_b)
        dynamic_fric = PhysicsMaterialCombine.combine(df_a, df_b, fc_a, fc_b)

        # --- Contact normal + support (face rest vs hanging-off tip) ---
        n_arr = _as_np3(normal)
        n_len = float(np.linalg.norm(n_arr))
        if n_len > 1e-12:
            n_arr = n_arr / n_len
        face_align_a = 0.0 if a_static else _face_align_from_rotation(a, n_arr)
        face_align_b = 0.0 if b_static else _face_align_from_rotation(b, n_arr)

        com_dyn = a.transform.position if not a_static else b.transform.position
        partial = bool(getattr(manifold, 'partial_support', False))
        multi_pts, cp, _cluster_off = select_manifold_support(
            getattr(manifold, 'contact_point', None),
            getattr(manifold, 'contact_points', None),
            com_dyn,
            n_arr,
            face_align_a,
            face_align_b,
            partial_support=partial,
        )
        if cp is None:
            cp = estimate_contact_point(
                a.transform.position, b.transform.position, normal, depth
            )

        if not velocity_only:
            # Positional separation uses the same support point as the impulse
            # so a corner on a stair rotates the body instead of hoisting COM.
            # Rotation is only allowed for a real partial support (hanging).
            if push > 0.0:
                if a_static:
                    apply_split_positional_correction(
                        b.transform, cp if cp is not None else b.transform.position,
                        -n_arr, push, allow_rotation=partial,
                    )
                    if col_b is not None:
                        col_b._transform_dirty = True
                        col_b.update_bounds()
                elif b_static:
                    apply_split_positional_correction(
                        a.transform, cp if cp is not None else a.transform.position,
                        n_arr, push, allow_rotation=partial,
                    )
                    if col_a is not None:
                        col_a._transform_dirty = True
                        col_a.update_bounds()
                else:
                    apply_split_positional_correction(
                        a.transform, cp if cp is not None else a.transform.position,
                        n_arr, push * 0.5, allow_rotation=partial,
                    )
                    apply_split_positional_correction(
                        b.transform, cp if cp is not None else b.transform.position,
                        -n_arr, push * 0.5, allow_rotation=partial,
                    )
                    if col_a is not None:
                        col_a._transform_dirty = True
                        col_a.update_bounds()
                    if col_b is not None:
                        col_b._transform_dirty = True
                        col_b.update_bounds()

        pos_a, vel_a, omega_a, inv_mass_a, i_inv_a = body_state_from_rigidbody(
            rb_a, a, a_static
        )
        pos_b, vel_b, omega_b, inv_mass_b, i_inv_b = body_state_from_rigidbody(
            rb_b, b, b_static
        )

        if multi_pts is not None:
            result = resolve_contacts_3d_multi(
                pos_a=pos_a, vel_a=vel_a, omega_a=omega_a,
                inv_mass_a=inv_mass_a, i_inv_a=i_inv_a,
                pos_b=pos_b, vel_b=vel_b, omega_b=omega_b,
                inv_mass_b=inv_mass_b, i_inv_b=i_inv_b,
                contact_points=multi_pts, normal=normal,
                restitution=restitution,
                static_friction=static_fric,
                dynamic_friction=dynamic_fric,
                face_align_a=face_align_a,
                face_align_b=face_align_b,
            )
        else:
            cp = stabilize_contact_point(
                a.transform.position, b.transform.position, cp, normal, depth,
                face_align_a=face_align_a, face_align_b=face_align_b,
            )
            result = resolve_contact_3d(
                pos_a=pos_a, vel_a=vel_a, omega_a=omega_a,
                inv_mass_a=inv_mass_a, i_inv_a=i_inv_a,
                pos_b=pos_b, vel_b=vel_b, omega_b=omega_b,
                inv_mass_b=inv_mass_b, i_inv_b=i_inv_b,
                contact_point=cp, normal=normal,
                restitution=restitution,
                static_friction=static_fric,
                dynamic_friction=dynamic_fric,
                face_align_a=face_align_a,
                face_align_b=face_align_b,
            )
        new_va, new_oa, new_vb, new_ob, unstable = result

        if rb_a is not None and not a_static:
            apply_body_state(rb_a, new_va, new_oa, allow_sleep=not unstable)
        if rb_b is not None and not b_static:
            apply_body_state(rb_b, new_vb, new_ob, allow_sleep=not unstable)

    # -- Pure-Python fallback for 3D velocity resolution -------------------

    @staticmethod
    def _resolve_velocity_3d_py(vx_a, vy_a, vz_a, vx_b, vy_b, vz_b,
                                 nx, ny, nz, inv_mass_a, inv_mass_b,
                                 restitution, static_fric, dynamic_fric):
        """Pure-Python impulse-based collision response (3D)."""
        import math

        rvx = vx_a - vx_b
        rvy = vy_a - vy_b
        rvz = vz_a - vz_b
        vel_along_normal = rvx * nx + rvy * ny + rvz * nz

        if vel_along_normal > 0:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        inv_mass_sum = inv_mass_a + inv_mass_b
        if inv_mass_sum < 1e-12:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        # Normal impulse
        j = -(1.0 + restitution) * vel_along_normal / inv_mass_sum
        vx_a += j * inv_mass_a * nx
        vy_a += j * inv_mass_a * ny
        vz_a += j * inv_mass_a * nz
        vx_b -= j * inv_mass_b * nx
        vy_b -= j * inv_mass_b * ny
        vz_b -= j * inv_mass_b * nz

        # Friction impulse
        rvx = vx_a - vx_b
        rvy = vy_a - vy_b
        rvz = vz_a - vz_b
        vt = rvx * nx + rvy * ny + rvz * nz
        tx = rvx - vt * nx
        ty = rvy - vt * ny
        tz = rvz - vt * nz
        t_mag = math.sqrt(tx * tx + ty * ty + tz * tz)

        if t_mag < 1e-10:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        tx /= t_mag
        ty /= t_mag
        tz /= t_mag
        jt = -(rvx * tx + rvy * ty + rvz * tz) / inv_mass_sum

        if abs(jt) < j * static_fric:
            vx_a += jt * inv_mass_a * tx
            vy_a += jt * inv_mass_a * ty
            vz_a += jt * inv_mass_a * tz
            vx_b -= jt * inv_mass_b * tx
            vy_b -= jt * inv_mass_b * ty
            vz_b -= jt * inv_mass_b * tz
        else:
            jt_c = -j * dynamic_fric if jt < 0 else j * dynamic_fric
            vx_a += jt_c * inv_mass_a * tx
            vy_a += jt_c * inv_mass_a * ty
            vz_a += jt_c * inv_mass_a * tz
            vx_b -= jt_c * inv_mass_b * tx
            vy_b -= jt_c * inv_mass_b * ty
            vz_b -= jt_c * inv_mass_b * tz

        return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

    # Number of sequential-impulse iterations for the contact solver.
    # More iterations let stacked / multi-body contacts converge better
    # (reduces jitter, leftover penetration, wrong velocities) without
    # running extra broadphase / narrow-phase passes.  Keep small to avoid
    # heavy work — 4 is a good balance between quality and performance.
    SOLVER_ITERATIONS: int = 4

    def _get_instance_models_buf(self, count: int) -> np.ndarray:
        """Return a C-contiguous (count, 4, 4) float32 scratch view (grow-only)."""
        buf = getattr(self, '_instanced_models_buf', None)
        if buf is None or buf.shape[0] < count:
            cap = max(count, (buf.shape[0] * 2) if buf is not None else 64)
            buf = np.empty((cap, 4, 4), dtype=np.float32)
            self._instanced_models_buf = buf
        return buf[:count]

    def _get_cull_buffers(self, count: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return grow-only ((count, 3), (count,)) float64 scratch views."""
        cbuf = getattr(self, '_cull_centers_buf', None)
        rbuf = getattr(self, '_cull_radii_buf', None)
        if cbuf is None or rbuf is None or cbuf.shape[0] < count:
            cap = max(count, (cbuf.shape[0] * 2) if cbuf is not None else 64)
            cbuf = np.empty((cap, 3), dtype=np.float64)
            rbuf = np.empty(cap, dtype=np.float64)
            self._cull_centers_buf = cbuf
            self._cull_radii_buf = rbuf
        return cbuf[:count], rbuf[:count]

    def _process_collisions(self):
        get_physics_world(self).begin_step()

        # Use cached scene colliders when running with a Scene; fall back to
        # scanning window.objects otherwise.
        scene = getattr(self, '_current_scene', None)
        if scene is not None and hasattr(scene, 'get_colliders_3d'):
            all_cols = scene.get_colliders_3d()
        else:
            all_cols = getattr(self, '_coll_all_cols', None)
            if all_cols is None:
                all_cols = []
                self._coll_all_cols = all_cols
            else:
                all_cols.clear()
            for o in self._active_objects():
                all_cols.extend(o.get_components(Collider3D))
        if not all_cols:
            return

        # Reuse working containers across physics steps
        current_collisions = getattr(self, '_coll_current', None)
        if current_collisions is None:
            current_collisions = {}
            self._coll_current = current_collisions
        else:
            current_collisions.clear()

        rb_cache = getattr(self, '_coll_rb_cache', None)
        if rb_cache is None:
            rb_cache = {}
            self._coll_rb_cache = rb_cache
        else:
            rb_cache.clear()

        solid_contacts = getattr(self, '_coll_solid_contacts', None)
        if solid_contacts is None:
            solid_contacts = []
            self._coll_solid_contacts = solid_contacts
        else:
            solid_contacts.clear()

        skip_discrete = getattr(self, '_coll_skip_discrete', None)
        if skip_discrete is None:
            skip_discrete = set()
            self._coll_skip_discrete = skip_discrete
        else:
            skip_discrete.clear()

        solid_pairs = getattr(self, '_coll_solid_pairs', None)
        if solid_pairs is None:
            solid_pairs = []
            self._coll_solid_pairs = solid_pairs
        else:
            solid_pairs.clear()

        trigger_pairs = getattr(self, '_coll_trigger_pairs', None)
        if trigger_pairs is None:
            trigger_pairs = []
            self._coll_trigger_pairs = trigger_pairs
        else:
            trigger_pairs.clear()

        def _record_collision(ca, cb):
            sa = current_collisions.get(ca)
            if sa is None:
                current_collisions[ca] = {cb}
            else:
                sa.add(cb)
            sb = current_collisions.get(cb)
            if sb is None:
                current_collisions[cb] = {ca}
            else:
                sb.add(ca)

        # Ensure all bounds are up to date & check if any continuous mover exists
        has_any_continuous = False
        for c in all_cols:
            c.update_bounds()
            if c.collision_mode == CollisionMode.CONTINUOUS:
                has_any_continuous = True

        def _rb_of(go):
            if go is None:
                return None
            rid = id(go)
            if rid in rb_cache:
                return rb_cache[rid]
            rb = getattr(go, '_rigidbody', None)
            if rb is not None and not isinstance(rb, Rigidbody3D):
                rb = go.get_component(Rigidbody3D)
            rb_cache[rid] = rb
            return rb

        def _is_initiator(c) -> bool:
            """Outer-loop eligibility (matches historical 3D behaviour)."""
            if c.collision_mode == CollisionMode.IGNORE:
                return False
            rb = _rb_of(c.game_object)
            if rb is not None and rb.is_static:
                return False
            if rb is not None and getattr(rb, "is_sleeping", False):
                return False
            return True

        # =============================================================
        # Batch broadphase (Cython pack e2e: SAP + pair types)
        # =============================================================
        raw_pairs, _pair_types = batch_collision_pack_e2e(all_cols)  # (M, 2) i < j
        n_cols = len(all_cols)

        # =============================================================
        # Continuous collision — only allocate & sweep if any CONTINUOUS mover exists
        # =============================================================
        if has_any_continuous:
            bp_neighbors = defaultdict(set)
            for k in range(len(raw_pairs)):
                i = int(raw_pairs[k, 0])
                j = int(raw_pairs[k, 1])
                bp_neighbors[i].add(j)
                bp_neighbors[j].add(i)

            prev_buf = getattr(self, '_coll_prev_pos', None)
            curr_buf = getattr(self, '_coll_curr_pos', None)
            if prev_buf is None or curr_buf is None or prev_buf.shape[0] < n_cols:
                cap = max(n_cols, (prev_buf.shape[0] * 2) if prev_buf is not None else 64)
                prev_buf = np.zeros((cap, 3), dtype=np.float64)
                curr_buf = np.zeros((cap, 3), dtype=np.float64)
                self._coll_prev_pos = prev_buf
                self._coll_curr_pos = curr_buf
            prev_pos = prev_buf[:n_cols]
            curr_pos = curr_buf[:n_cols]
            prev_pos.fill(0.0)
            curr_pos.fill(0.0)
            for i, c in enumerate(all_cols):
                go = c.game_object
                if go is None:
                    continue
                pp = go.transform._prev_position
                cp = go.transform._local_position
                prev_pos[i, 0] = float(pp.x)
                prev_pos[i, 1] = float(pp.y)
                prev_pos[i, 2] = float(pp.z)
                curr_pos[i, 0] = float(cp.x)
                curr_pos[i, 1] = float(cp.y)
                curr_pos[i, 2] = float(cp.z)

            cont_neighbors = defaultdict(set)
            _sw_mins, _sw_maxs, cont_pairs, step_counts = batch_continuous_sweep(
                all_cols, prev_pos, curr_pos, step_size=0.1
            )
            for k in range(len(cont_pairs)):
                i = int(cont_pairs[k, 0])
                j = int(cont_pairs[k, 1])
                cont_neighbors[i].add(j)
                cont_neighbors[j].add(i)

            for idx_a, ca in enumerate(all_cols):
                if not _is_initiator(ca):
                    continue
                a = ca.game_object
                if ca.collision_mode != CollisionMode.CONTINUOUS or a is None:
                    continue

                delta = a.transform._local_position - a.transform._prev_position
                speed = np.linalg.norm(delta)
                if speed <= 1e-6:
                    continue
                steps = max(1, int(step_counts[idx_a]))
                if steps <= 1:
                    steps = max(1, int(speed / 0.1))
                if steps <= 1:
                    continue

                a.transform._local_position = Vector3(a.transform._prev_position)
                a.transform._mark_dirty()
                step = delta / steps
                last_safe = Vector3(a.transform._local_position)

                cont_idxs = list(cont_neighbors.get(idx_a, ()))
                if not cont_idxs:
                    cont_idxs = list(bp_neighbors.get(idx_a, ()))
                if not cont_idxs:
                    cont_idxs = [i for i in range(n_cols) if i != idx_a]

                for _ in range(steps):
                    a.transform._local_position = a.transform._local_position + step
                    a.transform._mark_dirty()
                    ca.update_bounds()
                    hit_solid = False
                    for idx_b in cont_idxs:
                        cb = all_cols[idx_b]
                        if cb is ca or cb.game_object is a:
                            continue
                        relation = ca.group.get_relation(cb.group)
                        if relation == CollisionRelation.IGNORE:
                            continue
                        if ca.check_collision(cb):
                            _record_collision(ca, cb)
                            if relation == CollisionRelation.SOLID:
                                manifold = get_collision_manifold(ca, cb)
                                if manifold:
                                    self._resolve_collision(
                                        a, cb.game_object, manifold, col_a=ca, col_b=cb
                                    )
                                    step_np = np.array(
                                        [float(step[0]), float(step[1]), float(step[2])]
                                    )
                                    dot = float(np.dot(step_np, manifold.normal))
                                    if dot < 0:
                                        step_np -= dot * manifold.normal
                                        step = Vector3(step_np)
                                    solid_contacts.append(
                                        (a, cb.game_object, manifold, ca, cb)
                                    )
                                else:
                                    a.transform._local_position = Vector3(last_safe)
                                    a.transform._mark_dirty()
                                    rb = _rb_of(a)
                                    if rb is not None:
                                        rb.velocity = Vector3.zero()
                                hit_solid = True
                                break
                    if hit_solid:
                        step_np = np.array(
                            [float(step[0]), float(step[1]), float(step[2])]
                        )
                        if np.linalg.norm(step_np) < 1e-6:
                            break
                    last_safe = Vector3(a.transform._local_position)
                else:
                    skip_discrete.add(idx_a)

        # =============================================================
        # Discrete batch narrowphase on broadphase pairs (raw_pairs has i < j)
        # =============================================================
        for k in range(len(raw_pairs)):
            i = int(raw_pairs[k, 0])
            j = int(raw_pairs[k, 1])
            ca, cb = all_cols[i], all_cols[j]
            if ca.game_object is not None and ca.game_object is cb.game_object:
                continue

            init_i = _is_initiator(ca) and (not skip_discrete or i not in skip_discrete)
            init_j = _is_initiator(cb) and (not skip_discrete or j not in skip_discrete)
            if not init_i and not init_j:
                continue

            if init_i and (not init_j or i < j):
                ia, ib = i, j
            elif init_j:
                ia, ib = j, i
            else:
                continue

            ca, cb = all_cols[ia], all_cols[ib]
            relation = ca.group.get_relation(cb.group)
            if relation == CollisionRelation.IGNORE:
                continue
            if relation == CollisionRelation.SOLID:
                solid_pairs.append((ia, ib))
            else:
                trigger_pairs.append((ia, ib))

        if solid_pairs:
            pairs_arr = np.asarray(solid_pairs, dtype=np.int32)
            for ia, ib, manifold in batch_narrowphase_manifold_3d(all_cols, pairs_arr):
                if manifold is None:
                    continue
                ca, cb = all_cols[ia], all_cols[ib]
                _record_collision(ca, cb)
                go_a, go_b = ca.game_object, cb.game_object
                self._resolve_collision(go_a, go_b, manifold, col_a=ca, col_b=cb)
                solid_contacts.append((go_a, go_b, manifold, ca, cb))

        if trigger_pairs:
            pairs_arr = np.asarray(trigger_pairs, dtype=np.int32)
            for ia, ib, hit in batch_narrowphase_bool_3d(all_cols, pairs_arr):
                if not hit:
                    continue
                ca, cb = all_cols[ia], all_cols[ib]
                _record_collision(ca, cb)

        # =====================================================================
        # Multi-iteration sequential-impulse solver (passes 1..N-1)
        # =====================================================================
        n_iters = max(1, int(self.SOLVER_ITERATIONS)) - 1
        if n_iters > 0 and solid_contacts:
            for _iter in range(n_iters):
                for go_a, go_b, manifold, ca, cb in solid_contacts:
                    self._resolve_collision(
                        go_a, go_b, manifold,
                        col_a=ca, col_b=cb,
                        velocity_only=True,
                    )

        # Update collision events (per-collider _current_collisions)
        for c in all_cols:
            prev = c._current_collisions
            now = current_collisions.get(c)
            if not now and not prev:
                continue
            if now is None:
                for oc in prev:
                    c.OnCollisionExit(oc)
                    if c.game_object:
                        for script in c.game_object.get_components(Script):
                            script.on_collision_exit(oc)
                prev.clear()
                continue
            for oc in now - prev:
                c.OnCollisionEnter(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_enter(oc)
            for oc in now & prev:
                c.OnCollisionStay(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_stay(oc)
            for oc in prev - now:
                c.OnCollisionExit(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_exit(oc)
            c._current_collisions = now.copy()

        # Update prev position for continuous collision tracking
        if has_any_continuous:
            for obj in self._active_objects():
                obj.transform._update_prev_position()
        else:
            for c in all_cols:
                go = c.game_object
                if go is not None:
                    go.transform._update_prev_position()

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

    def _get_or_create_mesh(self, obj: Object3D) -> Optional[MeshGPU]:
        key = obj.get_mesh_key()
        if key is None:
            if not obj._gpu_initialized:
                obj._init_gpu(self._ctx, self._program)
            return None

        mesh = self._mesh_cache.get(key)
        if mesh is None:
            flat_vertices, flat_normals, flat_colors, flat_uvs = obj._get_flattened_geometry()
            
            if flat_vertices is None:
                raise RuntimeError("Object has no geometry loaded")

            vertex_data = np.hstack([flat_vertices, flat_normals, flat_colors, flat_uvs]).astype(np.float32)

            vbo = self._ctx.buffer(vertex_data.tobytes())
            vao = self._ctx.vertex_array(
                self._program,
                [(vbo, '3f 3f 4f 2f', 'in_position', 'in_normal', 'in_color', 'in_uv')]
            )

            mesh = MeshGPU(
                key=key,
                vbo=vbo,
                vao=vao,
                vertex_count=len(flat_vertices),
                ref_count=0,
            )
            self._mesh_cache[key] = mesh

        return mesh

    def _ensure_mesh(self, obj: Object3D):
        skinned = getattr(type(obj), "_skinned_dynamic", False)
        if skinned:
            obj._bind_skin_context(self._ctx)
            obj._sync_animation()
            if getattr(obj, "_mesh", None) is not None and getattr(obj._mesh, "key", None) == obj._mesh_key:
                obj._flush_gpu_skin()
                return
        # Fast path: the object already holds the GPU mesh for its current
        # geometry.  Both the shadow pass and the colour pass call this for
        # every object every frame, so skip the key hash + cache lookup.
        bound = obj._mesh
        if bound is not None:
            key = obj._mesh_key
            if key is not None and bound.key == key:
                return

        mesh = self._get_or_create_mesh(obj)
        if mesh is None:
            obj._mesh = None
            obj._gpu_initialized = True
            if skinned:
                obj._flush_gpu_skin()
            return

        if obj._mesh is mesh:
            if skinned:
                obj._flush_gpu_skin()
            return

        if obj._mesh is None and getattr(obj, "_vao", None) is not None:
            obj._release_gpu()

        if obj._mesh is not None:
            self._release_mesh(obj)

        mesh.ref_count += 1
        obj._mesh = mesh
        obj._gpu_initialized = True
        if skinned:
            obj._flush_gpu_skin()

    def _release_mesh(self, obj: Object3D):
        if obj._mesh is None:
            obj._release_gpu()
            return

        mesh = obj._mesh
        obj._mesh = None
        obj._gpu_initialized = False
        mesh.ref_count -= 1

        if mesh.ref_count <= 0:
            if mesh.shadow_vao:
                mesh.shadow_vao.release()
            if mesh.instanced_vao:
                mesh.instanced_vao.release()
            if mesh.shadow_instanced_vao:
                mesh.shadow_instanced_vao.release()
            if mesh.instance_vbo:
                mesh.instance_vbo.release()
            mesh.vao.release()
            mesh.vbo.release()
            self._mesh_cache.pop(mesh.key, None)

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

    def _ensure_object_texture(self, obj3d) -> Optional['moderngl.Texture']:
        """Upload this object's texture to the GPU on first use and return it."""
        tex = getattr(obj3d, '_gl_texture', None)
        if tex is None:
            tex_img = (obj3d._texture_image * 255).astype(np.uint8)
            h, w = tex_img.shape[:2]
            tex = self._ctx.texture((w, h), 4, tex_img.tobytes())
            tex.build_mipmaps()
            obj3d._gl_texture = tex
        return tex

    def _ensure_instance_buffer(self, mesh: MeshGPU, instance_count: int):
        """Grow the per-instance model-matrix buffer to hold ``instance_count``.

        Reallocating invalidates every VAO bound to the old buffer, so the
        instanced draw VAO and the instanced shadow VAO are both dropped here
        and rebuilt lazily by their own helpers.
        """
        if mesh.instance_capacity >= instance_count and mesh.instance_vbo is not None:
            return
        mesh.instance_capacity = max(instance_count, mesh.instance_capacity * 2, 16)
        if mesh.instance_vbo:
            mesh.instance_vbo.release()
        # 16 floats of model matrix per instance.
        mesh.instance_vbo = self._ctx.buffer(reserve=mesh.instance_capacity * 64)
        if mesh.instanced_vao:
            mesh.instanced_vao.release()
            mesh.instanced_vao = None
        if mesh.shadow_instanced_vao:
            mesh.shadow_instanced_vao.release()
            mesh.shadow_instanced_vao = None

    def _ensure_shadow_instanced_vao(self, mesh: MeshGPU, instance_count: int):
        """VAO feeding the instanced shadow program: positions + model matrices."""
        if instance_count <= 0:
            return None
        self._ensure_instance_buffer(mesh, instance_count)
        if mesh.shadow_instanced_vao is None:
            mesh.shadow_instanced_vao = self._ctx.vertex_array(
                self._shadow_program_instanced,
                [
                    # Depth-only: skip the 9 floats of normal/color/uv per vertex.
                    (mesh.vbo, '3f 36x', 'in_position'),
                    (mesh.instance_vbo, '4f 4f 4f 4f /i',
                     'in_model_0', 'in_model_1', 'in_model_2', 'in_model_3'),
                ]
            )
        return mesh.shadow_instanced_vao

    def _ensure_instanced_vao(self, mesh: MeshGPU, instance_count: int):
        if instance_count <= 0:
            return

        self._ensure_instance_buffer(mesh, instance_count)

        if mesh.instanced_vao is None:
            program = self._instanced_program
            # Pad over any vertex attribute this program dropped, exactly as the
            # non-instanced VAO builder does, so the VBO stride still lines up.
            fmt_parts, attr_names = [], []
            for fmt, name in (('3f', 'in_position'), ('3f', 'in_normal'),
                              ('4f', 'in_color'), ('2f', 'in_uv')):
                if name in program:
                    fmt_parts.append(fmt)
                    attr_names.append(name)
                else:
                    fmt_parts.append(f'{int(fmt[0])}x4')
            mesh.instanced_vao = self._ctx.vertex_array(
                program,
                [
                    (mesh.vbo, ' '.join(fmt_parts), *attr_names),
                    (mesh.instance_vbo, '4f 4f 4f 4f /i',
                     'in_model_0', 'in_model_1', 'in_model_2', 'in_model_3'),
                ]
            )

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
    
    @staticmethod
    def _skybox_view_matrix(view) -> np.ndarray:
        """Return a *camera-centered* view matrix (rotation only).

        Engine matrices use the row-vector convention with translation in the
        **bottom row** (``M[3, :3]``). Zeroing that keeps the skybox locked to
        the camera so it behaves as an infinite background regardless of
        camera position.
        """
        v = np.array(view, dtype=np.float32, copy=True)
        # Bottom-row translation (row-vector / engine convention)
        v[3, 0] = 0.0
        v[3, 1] = 0.0
        v[3, 2] = 0.0
        v[3, 3] = 1.0
        # Also clear any accidental column-vector translation
        v[0, 3] = 0.0
        v[1, 3] = 0.0
        v[2, 3] = 0.0
        return v

    def _begin_skybox_pass(self):
        """Depth-off pass so the sky always fills the background (never occludes)."""
        self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.depth_mask = False
        self._ctx.front_face = "cw"  # draw inside of unit/centered sphere

    def _end_skybox_pass(self):
        self._ctx.front_face = "ccw"
        self._ctx.depth_mask = True
        self._ctx.enable(moderngl.DEPTH_TEST)

    def _render_skybox(self, camera, view, projection):
        """Render skybox background using camera's skybox material.

        The skybox is always centered on the camera (infinite distance feel).
        """
        skybox = getattr(camera, 'skybox', None)
        if not skybox:
            return
        
        # Check for gradient skybox
        gradient_colors = None
        if hasattr(skybox, 'get_gradient_colors'):
            gradient_colors = skybox.get_gradient_colors()
        
        if gradient_colors:
            self._render_gradient_skybox(gradient_colors, view, projection)
        elif skybox.has_texture:
            self._render_texture_skybox(skybox, view, projection)
        else:
            # Solid color skybox
            try:
                if hasattr(skybox, 'color_vec4'):
                    color = skybox.color_vec4
                    if color[0] > 1.0 or color[1] > 1.0 or color[2] > 1.0:
                        color = color / 255.0
                    r, g, b = float(color[0]), float(color[1]), float(color[2])
                else:
                    r, g, b = 0.5, 0.7, 1.0
            except Exception:
                r, g, b = 0.5, 0.7, 1.0
            self._ctx.clear(r, g, b)
    
    def _render_texture_skybox(self, skybox, view, projection):
        """Render a texture-based skybox with proper equirectangular UV mapping."""
        try:
            # Load texture to GPU if needed
            if not hasattr(skybox, '_gl_texture') or skybox._gl_texture is None:
                if skybox.texture_path:
                    import os
                    from PIL import Image
                    if os.path.exists(skybox.texture_path):
                        img = Image.open(skybox.texture_path).convert('RGBA')
                        img_data = np.array(img)
                        h, w = img_data.shape[:2]
                        tex = self._ctx.texture((w, h), 4, img_data.tobytes())
                        tex.build_mipmaps()
                        skybox._gl_texture = tex
                    else:
                        self._ctx.clear(1.0, 1.0, 1.0)  # White = missing
                        return
                else:
                    self._ctx.clear(1.0, 1.0, 1.0)
                    return
            
            # Unit-scale sphere is fine: view is camera-centered (infinite sky)
            if not hasattr(self, '_skybox_eq_sphere') or self._skybox_eq_sphere is None:
                self._skybox_eq_sphere = self._create_equirect_skybox_vao(radius=1.0)
            
            if not self._skybox_eq_sphere:
                self._ctx.clear(0.5, 0.6, 1.0)
                return
            
            view_rot = self._skybox_view_matrix(view)
            mvp = view_rot @ np.asarray(projection, dtype=np.float32)
            
            # Set uniforms
            self._program['mvp'].write(_f32_buf(mvp))
            self._program['model'].write(_EYE4_F32)
            if 'normal_matrix' in self._program:
                self._program['normal_matrix'].write(_EYE3_F32)
            self._program['use_texture'].value = True
            self._program['material_type'].value = 0  # Unlit
            self._program['base_color'].value = (1.0, 1.0, 1.0, 1.0)
            if 'output_hdr' in self._program:
                self._program['output_hdr'].value = False
            
            # Bind texture
            skybox._gl_texture.use(location=0)
            self._program['tex'].value = 0
            
            self._begin_skybox_pass()
            try:
                self._skybox_eq_sphere.render(moderngl.TRIANGLES)
            finally:
                self._end_skybox_pass()
            
        except Exception:
            self._ctx.clear(0.5, 0.6, 1.0)
    
    def _create_equirect_skybox_vao(self, radius=100.0, segs=32, rings=16):
        """Create a sphere VAO with proper equirectangular UVs for skybox."""
        verts = []
        idxs = []
        
        for ring in range(rings + 1):
            phi = np.pi * (0.5 - ring / rings)  # -PI/2 to PI/2 (bottom to top)
            y = np.sin(phi) * radius
            r = np.cos(phi) * radius
            
            for seg in range(segs + 1):
                theta = 2 * np.pi * seg / segs
                x = np.cos(theta) * r
                z = np.sin(theta) * r
                # Equirectangular: u=lon (0-1), v=lat (0=top, 1=bottom for OpenGL tex coords)
                u = seg / segs
                v = ring / rings  # OpenGL textures have origin at bottom-left
                verts.extend([x, y, z, u, v])
        
        for ring in range(rings):
            for seg in range(segs):
                i0 = ring * (segs + 1) + seg
                i1 = i0 + 1
                i2 = (ring + 1) * (segs + 1) + seg
                i3 = i2 + 1
                idxs.extend([i0, i2, i1, i1, i2, i3])
        
        # Build interleaved: position(3f) + normal(3f) + color(4f) + texcoord(2f) = 12 floats
        # Color is white since texture provides colors
        # Normals point inward for inside view of skybox sphere
        full_verts = []
        for i in range(0, len(verts), 5):
            x, y, z, u, v = verts[i:i+5]
            # Inward normal (normalized)
            length = np.sqrt(x*x + y*y + z*z)
            nx, ny, nz = -x/length, -y/length, -z/length
            full_verts.extend([x, y, z, nx, ny, nz, 1.0, 1.0, 1.0, 1.0, u, v])
        
        vbo = self._ctx.buffer(np.array(full_verts, dtype='f4').tobytes())
        ibo = self._ctx.buffer(np.array(idxs, dtype='i4').tobytes())
        
        # Layout: position(3f) + normal(3f) + color(4f) + texcoord(2f)
        return self._ctx.vertex_array(
            self._program,
            [(vbo, '3f 3f 4f 2f', 'in_position', 'in_normal', 'in_color', 'in_uv')],
            ibo
        )
    
    def _render_gradient_skybox(self, gradient_colors, view, projection):
        """Render a Unity-like vertical gradient skybox (sphere with vertex colors).

        Top / middle / bottom colors blend by elevation so looking around
        the scene feels like a real sky + ground horizon, not a flat clear.
        """
        try:
            def normalize_color(c):
                if c is None:
                    return (0.5, 0.6, 1.0)
                arr = np.asarray(c, dtype=np.float32).reshape(-1)
                if arr.size < 3:
                    return (0.5, 0.6, 1.0)
                if float(arr[:3].max()) > 1.0:
                    arr = arr / 255.0
                return (float(arr[0]), float(arr[1]), float(arr[2]))

            top = normalize_color(gradient_colors.get("top"))
            mid = normalize_color(gradient_colors.get("middle"))
            bot = normalize_color(gradient_colors.get("bottom"))
            key = (top, mid, bot)

            cache = getattr(self, "_gradient_skybox_cache", None)
            if cache is None or cache[0] != key:
                # Radius is irrelevant for appearance once the view is
                # camera-centered; keep it small so it always fits the frustum.
                vao = self._create_gradient_skybox_vao(top, mid, bot, radius=1.0)
                self._gradient_skybox_cache = (key, vao)
            else:
                vao = cache[1]

            if vao is None:
                self._ctx.clear(*top)
                return

            view_rot = self._skybox_view_matrix(view)
            mvp = view_rot @ np.asarray(projection, dtype=np.float32)

            self._program["mvp"].write(_f32_buf(mvp))
            self._program["model"].write(_EYE4_F32)
            if "normal_matrix" in self._program:
                self._program["normal_matrix"].write(_EYE3_F32)
            self._program["use_texture"].value = False
            self._program["material_type"].value = 0  # Unlit
            self._program["base_color"].value = (1.0, 1.0, 1.0, 1.0)
            if "output_hdr" in self._program:
                self._program["output_hdr"].value = False

            self._begin_skybox_pass()
            try:
                vao.render(moderngl.TRIANGLES)
            finally:
                self._end_skybox_pass()
        except Exception:
            try:
                top = gradient_colors.get("top", (0.35, 0.55, 0.95))
                c = np.asarray(top, dtype=np.float32).reshape(-1)
                if float(c[:3].max()) > 1.0:
                    c = c / 255.0
                self._ctx.clear(float(c[0]), float(c[1]), float(c[2]))
            except Exception:
                self._ctx.clear(0.35, 0.55, 0.95)

    def _create_gradient_skybox_vao(
        self,
        top_color,
        mid_color,
        bot_color,
        radius: float = 50.0,
        segs: int = 32,
        rings: int = 16,
    ):
        """Unit sphere with per-vertex colors blended by elevation (Unity-style sky)."""
        def lerp3(a, b, t):
            return (
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            )

        full_verts = []
        idxs = []

        for ring in range(rings + 1):
            # phi: +PI/2 (top) → -PI/2 (bottom)
            phi = np.pi * (0.5 - ring / rings)
            y = np.sin(phi) * radius
            r = np.cos(phi) * radius
            # Elevation in [0, 1] top→bottom for color blend
            elev = ring / rings  # 0 = top, 1 = bottom
            if elev < 0.5:
                t = elev * 2.0
                col = lerp3(top_color, mid_color, t)
            else:
                t = (elev - 0.5) * 2.0
                col = lerp3(mid_color, bot_color, t)

            for seg in range(segs + 1):
                theta = 2 * np.pi * seg / segs
                x = np.cos(theta) * r
                z = np.sin(theta) * r
                length = float(np.sqrt(x * x + y * y + z * z)) or 1.0
                nx, ny, nz = -x / length, -y / length, -z / length
                u = seg / segs
                v = ring / rings
                full_verts.extend([
                    x, y, z,
                    nx, ny, nz,
                    col[0], col[1], col[2], 1.0,
                    u, v,
                ])

        for ring in range(rings):
            for seg in range(segs):
                i0 = ring * (segs + 1) + seg
                i1 = i0 + 1
                i2 = (ring + 1) * (segs + 1) + seg
                i3 = i2 + 1
                idxs.extend([i0, i2, i1, i1, i2, i3])

        vbo = self._ctx.buffer(np.array(full_verts, dtype=np.float32).tobytes())
        ibo = self._ctx.buffer(np.array(idxs, dtype=np.int32).tobytes())
        return self._ctx.vertex_array(
            self._program,
            [(vbo, "3f 3f 4f 2f", "in_position", "in_normal", "in_color", "in_uv")],
            ibo,
        )

    # =========================================================================
    # Collider debug drawing
    # =========================================================================
    def _create_unit_cube_wire(self):
        v = np.array([
            [-1,-1,-1],[ 1,-1,-1],
            [ 1,-1,-1],[ 1, 1,-1],
            [ 1, 1,-1],[-1, 1,-1],
            [-1, 1,-1],[-1,-1,-1],

            [-1,-1, 1],[ 1,-1, 1],
            [ 1,-1, 1],[ 1, 1, 1],
            [ 1, 1, 1],[-1, 1, 1],
            [-1, 1, 1],[-1,-1, 1],

            [-1,-1,-1],[-1,-1, 1],
            [ 1,-1,-1],[ 1,-1, 1],
            [ 1, 1,-1],[ 1, 1, 1],
            [-1, 1,-1],[-1, 1, 1],
        ], dtype=np.float32)

        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

    def _create_unit_sphere_wire(self, segments):
        verts = []
        angles = np.linspace(0, 2*np.pi, segments, endpoint=False)

        def ring(plane):
            nonlocal verts
            for i, a1 in enumerate(angles):
                a2 = angles[(i+1) % len(angles)]
                if plane == "xy":
                    p1 = (np.cos(a1), np.sin(a1), 0)
                    p2 = (np.cos(a2), np.sin(a2), 0)
                elif plane == "xz":
                    p1 = (np.cos(a1), 0, np.sin(a1))
                    p2 = (np.cos(a2), 0, np.sin(a2))
                else:  # yz
                    p1 = (0, np.cos(a1), np.sin(a1))
                    p2 = (0, np.cos(a2), np.sin(a2))
                verts += [p1, p2]

        ring("xy")
        ring("xz")
        ring("yz")

        v = np.array(verts, dtype=np.float32)
        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

    def _create_unit_cylinder_wire(self, segments):
        verts = []
        angles = np.linspace(0, 2*np.pi, segments, endpoint=False)

        for i, a1 in enumerate(angles):
            a2 = angles[(i+1) % len(angles)]

            x1, z1 = np.cos(a1), np.sin(a1)
            x2, z2 = np.cos(a2), np.sin(a2)

            # top ring (y=1)
            verts += [(x1,1,z1),(x2,1,z2)]
            # bottom ring (y=-1)
            verts += [(x1,-1,z1),(x2,-1,z2)]
            # vertical
            verts += [(x1,-1,z1),(x1,1,z1)]

        v = np.array(verts, dtype=np.float32)
        vbo = self._ctx.buffer(v.tobytes())
        return self._ctx.vertex_array(
            self._collider_program,
            [(vbo, '3f', 'in_position')]
        )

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
            pass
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
    
    def _ensure_shadow_map(self, light: 'DirectionalLight3D'):
        """Create or resize the shadow map for a directional light if needed."""
        from engine.graphics.shadow import ShadowMap
        
        light_id = id(light)
        resolution = light.shadow_resolution
        
        # Check if we need to create or resize
        if light_id not in self._shadow_maps or self._shadow_map_resolutions.get(light_id) != resolution:
            # Release old shadow map if exists
            if light_id in self._shadow_maps:
                self._shadow_maps[light_id].release()
            
            self._shadow_maps[light_id] = ShadowMap(self._ctx, resolution)
            self._shadow_map_resolutions[light_id] = resolution
        
        return self._shadow_maps[light_id]
    
    def _ensure_point_shadow_map(self, light: 'PointLight3D'):
        """Create or resize the omnidirectional shadow map for a point light if needed."""
        from engine.graphics.shadow import OmnidirectionalShadowMap
        
        light_id = id(light)
        resolution = light.shadow_resolution
        near = light.shadow_near
        far = light.shadow_far
        params = (resolution, near, far)
        
        # Check if we need to create or resize
        if light_id not in self._point_shadow_maps or self._point_shadow_params.get(light_id) != params:
            # Release old shadow map if exists
            if light_id in self._point_shadow_maps:
                self._point_shadow_maps[light_id].release()
            
            self._point_shadow_maps[light_id] = OmnidirectionalShadowMap(self._ctx, resolution, near, far)
            self._point_shadow_params[light_id] = params
        
        return self._point_shadow_maps[light_id]
    
    def _get_dummy_shadow_texture(self):
        """Get or create a dummy shadow texture that always returns 'not in shadow'."""
        if self._dummy_shadow_texture is None:
            # Create a small depth texture filled with 1.0 (far plane = not in shadow)
            self._dummy_shadow_texture = self._ctx.depth_texture((16, 16))
            # Clear it to 1.0 (save/restore FBO to avoid leaving wrong render target)
            prev_fbo = self._ctx.detect_framebuffer()
            fb = self._ctx.framebuffer(depth_attachment=self._dummy_shadow_texture)
            fb.use()
            self._ctx.clear(depth=1.0)
            if prev_fbo:
                prev_fbo.use()
            else:
                self._ctx.screen.use()
            # Set comparison function for shadow sampling
            self._dummy_shadow_texture.compare_func = '<='
        return self._dummy_shadow_texture
    
    def _get_dummy_shadow_cubemap(self):
        """Get or create a dummy shadow cubemap that always returns 'not in shadow'.
        
        Note: We use a regular 2D depth texture as a fallback since cubemap depth textures
        require special framebuffer handling. When shadows are disabled, the shader won't
        sample from this anyway.
        """
        if self._dummy_shadow_cubemap is None:
            # Just use the regular dummy texture - when shadows are disabled,
            # the shader won't sample from point shadow maps
            self._dummy_shadow_cubemap = self._get_dummy_shadow_texture()
        return self._dummy_shadow_cubemap
    
    def _calculate_light_space_matrix(self, light: 'DirectionalLight3D', camera: Camera3D) -> np.ndarray:
        """
        Light-space matrix for directional shadows.

        Centers the volume near the camera for density, then snaps the light-space
        XY origin to the shadow-map texel grid so shadows do not swim with camera motion.
        """
        light_dir = np.array(light.direction, dtype=np.float32)
        light_dir = light_dir / (np.linalg.norm(light_dir) + 1e-6)
        shadow_dist = float(light.shadow_distance)

        try:
            cam_pos = np.asarray(camera.position, dtype=np.float32).reshape(3)
            cam_fwd = np.asarray(camera.forward, dtype=np.float32).reshape(3)
            cam_fwd = cam_fwd / (np.linalg.norm(cam_fwd) + 1e-6)
            scene_center = cam_pos + cam_fwd * min(shadow_dist * 0.35, 25.0)
        except Exception:
            scene_center = np.zeros(3, dtype=np.float32)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(light_dir[1])) > 0.9:
            world_up = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        forward = -light_dir
        right = np.cross(forward, world_up)
        right = right / (np.linalg.norm(right) + 1e-6)
        up = np.cross(right, forward)

        resolution = max(int(getattr(light, "shadow_resolution", 2048)), 64)
        ortho_size = shadow_dist * 0.75
        texel = (2.0 * ortho_size) / float(resolution)

        # Snap center in light-space XY (not world axes)
        cx = float(np.dot(scene_center, right))
        cy = float(np.dot(scene_center, up))
        cz = float(np.dot(scene_center, forward))
        cx = math.floor(cx / texel + 0.5) * texel
        cy = math.floor(cy / texel + 0.5) * texel
        scene_center = right * cx + up * cy + forward * cz

        light_pos = scene_center - light_dir * shadow_dist

        view = np.eye(4, dtype=np.float32)
        view[0, :3] = right
        view[1, :3] = up
        view[2, :3] = forward
        view[0, 3] = -float(np.dot(right, light_pos))
        view[1, 3] = -float(np.dot(up, light_pos))
        view[2, 3] = -float(np.dot(forward, light_pos))

        near = 0.1
        far = shadow_dist * 2.5
        proj = np.array([
            [1.0 / ortho_size, 0, 0, 0],
            [0, 1.0 / ortho_size, 0, 0],
            [0, 0, -2.0 / (far - near), -(far + near) / (far - near)],
            [0, 0, 0, 1],
        ], dtype=np.float32)
        return (proj @ view).T
    
    def _render_shadow_pass(self, light: 'DirectionalLight3D', camera: Camera3D, objects: List[GameObject]):
        """
        Render the scene from a directional light's perspective to the shadow map.
        
        Args:
            light: The directional light casting shadows
            camera: The main camera (used to determine shadow volume)
            objects: List of objects to potentially render
        """
        # Ensure shadow map exists with correct resolution
        shadow_map = self._ensure_shadow_map(light)
        
        # Calculate light space matrix
        light_space_matrix = self._calculate_light_space_matrix(light, camera)
        self._light_space_matrices[id(light)] = light_space_matrix
        
        # Begin shadow pass
        shadow_map.begin()
        
        # Set light space matrix uniform
        lsm_bytes = _f32_buf(light_space_matrix)
        self._shadow_program['light_space_matrix'].write(lsm_bytes)
        if 'light_space_matrix' in self._shadow_program_instanced:
            self._shadow_program_instanced['light_space_matrix'].write(lsm_bytes)
        # Directional: use automatic depth
        if 'u_point_shadow' in self._shadow_program:
            self._shadow_program['u_point_shadow'].value = 0
        if 'u_point_shadow' in self._shadow_program_instanced:
            self._shadow_program_instanced['u_point_shadow'].value = 0
        
        # Render all shadow casters
        self._render_shadow_casters(objects)
        
        # End shadow pass
        shadow_map.end()
    
    def _render_point_shadow_pass(self, light: 'PointLight3D', objects: List[GameObject]):
        """
        Render the scene from a point light's perspective to the shadow cubemap.
        
        Args:
            light: The point light casting shadows
            objects: List of objects to potentially render
        """
        # Ensure shadow map exists with correct parameters
        shadow_map = self._ensure_point_shadow_map(light)
        
        # Set light position
        light_pos = np.array(light.position, dtype=np.float32)
        shadow_map.set_light_position(light_pos)
        
        # Store light position for the shader
        self._light_space_matrices[id(light)] = light_pos
        
        # Begin shadow pass
        shadow_map.begin()
        
        # Cull front faces: only back faces write to the shadow map,
        # preventing surfaces from shadowing themselves (shadow acne)
        self._ctx.enable(moderngl.CULL_FACE)
        self._ctx.cull_face = 'front'
        
        # Render all 6 faces
        for face_idx in range(6):
            shadow_map.begin_face(face_idx)
            
            # Set light space matrix for this face
            vp_matrix = shadow_map.get_view_projection_matrix(face_idx)
            vp_bytes = _f32_buf(vp_matrix)
            self._shadow_program['light_space_matrix'].write(vp_bytes)
            if 'light_space_matrix' in self._shadow_program_instanced:
                self._shadow_program_instanced['light_space_matrix'].write(vp_bytes)
            # Point light: write linear depth for correct sampling
            if 'u_point_shadow' in self._shadow_program:
                self._shadow_program['u_point_shadow'].value = 1
            if 'u_light_pos' in self._shadow_program:
                self._shadow_program['u_light_pos'].value = tuple(light_pos)
            if 'u_light_far' in self._shadow_program:
                self._shadow_program['u_light_far'].value = float(light.shadow_far)
            # Also set on instanced shadow program
            if 'u_point_shadow' in self._shadow_program_instanced:
                self._shadow_program_instanced['u_point_shadow'].value = 1
            if 'u_light_pos' in self._shadow_program_instanced:
                self._shadow_program_instanced['u_light_pos'].value = tuple(light_pos)
            if 'u_light_far' in self._shadow_program_instanced:
                self._shadow_program_instanced['u_light_far'].value = float(light.shadow_far)
            
            # Render all shadow casters
            self._render_shadow_casters(objects)
            
            shadow_map.end_face()
        
        # Restore culling state
        self._ctx.cull_face = 'back'
        self._ctx.disable(moderngl.CULL_FACE)
        
        # End shadow pass
        shadow_map.end()
    
    def _render_shadow_casters(self, objects: List[GameObject]):
        """Render all shadow-casting objects to the current shadow map.

        The shadow pass is depth-only, so objects only need to agree on their
        mesh to share a draw — a far looser grouping than the colour pass, and
        it runs once per shadow-casting light (six times for a point light).
        Batching here therefore saves more draw calls than anywhere else.
        """
        casters = []
        for obj in objects:
            obj3d = obj._object3d
            if obj3d is None:
                obj3d = obj.get_component(Object3D)
            if not obj3d or not obj3d._visible:
                continue
            # Check cast_shadows attribute (use getattr for safety)
            if not getattr(obj3d, 'cast_shadows', True):
                continue
            # Ensure mesh is loaded
            self._ensure_mesh(obj3d)
            casters.append((obj, obj3d))

        if not casters:
            return

        leftovers = casters
        if getattr(self, 'enable_instancing', True):
            min_batch = max(2, int(getattr(self, 'instancing_min', 2)))
            groups = {}
            leftovers = []
            for obj, obj3d in casters:
                mesh = obj3d._mesh
                if mesh is None or mesh.vbo is None:
                    leftovers.append((obj, obj3d))
                    continue
                groups.setdefault(id(mesh), []).append((obj, obj3d, mesh))

            for bucket in groups.values():
                if len(bucket) < min_batch:
                    leftovers.extend((o, o3) for o, o3, _m in bucket)
                    continue
                mesh = bucket[0][2]
                count = len(bucket)
                models = self._get_instance_models_buf(count)
                for i, (obj, _o3, _m) in enumerate(bucket):
                    models[i] = obj.transform.get_model_matrix()
                vao = self._ensure_shadow_instanced_vao(mesh, count)
                mesh.instance_vbo.write(_f32_buf(models))
                vao.render(moderngl.TRIANGLES,
                           vertices=mesh.vertex_count, instances=count)

        if not leftovers:
            return

        model_uniform = self._shadow_program['model']
        for obj, obj3d in leftovers:
            model_uniform.write(_f32_buf(obj.transform.get_model_matrix()))

            mesh = obj3d._mesh
            if mesh is not None:
                # Create shadow VAO if needed (uses same VBO but only binds position)
                if mesh.shadow_vao is None:
                    mesh.shadow_vao = self._ctx.vertex_array(
                        self._shadow_program,
                        [(mesh.vbo, '3f 36x', 'in_position')]
                    )
                mesh.shadow_vao.render(moderngl.TRIANGLES, vertices=mesh.vertex_count)
            elif obj3d._vao is not None:
                # For objects without mesh caching, create a temporary shadow VAO
                shadow_vao = self._ctx.vertex_array(
                    self._shadow_program,
                    [(obj3d._vbo, '3f 36x', 'in_position')]
                )
                shadow_vao.render(moderngl.TRIANGLES)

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
        if self._current_scene:
            light = self._current_scene.light
            objects = self._current_scene.objects
            shadow_lights = self._current_scene.get_shadow_casting_lights()
        else:
            light = self.light
            objects = self.objects
            # Get shadow-casting lights from window objects
            shadow_lights = []
            for obj in objects:
                dl = obj.get_component(DirectionalLight3D)
                if dl and getattr(dl, 'cast_shadows', False):
                    shadow_lights.append(dl)
                pl = obj.get_component(PointLight3D)
                if pl and getattr(pl, 'cast_shadows', False):
                    shadow_lights.append(pl)
        
        # ------------------------------------------------------------
        # Shadow Pass (render before main pass for all shadow-casting lights)
        # ------------------------------------------------------------
        if self.shadows_enabled and shadow_lights:
            main_camera = cameras_to_render[0]  # Use first camera for shadow volume
            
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
    
    def _uniforms(self, program) -> 'UniformCache':
        """Cached uniform accessor for ``program`` (see engine.graphics.uniform_cache).

        ModernGL programs have no ``__contains__``, so testing ``'x' in program``
        walks every member.  Routing uniform access through these caches turns
        those scans into dict lookups and drops uniform writes whose value has
        not changed.
        """
        caches = self._uniform_caches
        cache = caches.get(id(program))
        if cache is None or cache.program is not program:
            cache = UniformCache(program)
            caches[id(program)] = cache
        return cache

    def _render_camera(self, camera: Camera3D):
        """
        Render the scene from a single camera's perspective.
        
        Args:
            camera: The camera to render from
        """
        from engine.d3.camera import ClearFlags, Viewport
        
        # Validate camera has a viewport
        viewport = getattr(camera, 'viewport', None)
        if viewport is None:
            print(f"Warning: Camera has no viewport, using default fullscreen")
            viewport = Viewport.full_screen()
            camera.viewport = viewport
        elif isinstance(viewport, str):
            # Handle legacy serialized viewports (shouldn't happen but be safe)
            print(f"Warning: Camera viewport is a string '{viewport}', using default fullscreen")
            viewport = Viewport.full_screen()
            camera.viewport = viewport
        
        # Get viewport in pixels
        try:
            vp_x, vp_y, vp_w, vp_h = viewport.to_pixels(self.width, self.height)
        except Exception as e:
            print(f"Error getting viewport pixels: {e}")
            return
        
        # Skip invalid viewports
        if vp_w <= 0 or vp_h <= 0:
            return
        
        # Set the OpenGL viewport
        self._ctx.viewport = (vp_x, vp_y, vp_w, vp_h)
        
        # Clear based on clear_flags
        self._apply_clear_flags(camera, vp_x, vp_y, vp_w, vp_h)
        
        # Get scene objects
        if self._current_scene:
            light = self._current_scene.light
            objects = self._current_scene.objects
            shadow_lights = self._current_scene.get_shadow_casting_lights()
        else:
            light = self.light
            objects = self.objects
            # Get shadow-casting lights from window objects
            shadow_lights = []
            for obj in objects:
                dl = obj.get_component(DirectionalLight3D)
                if dl and getattr(dl, 'cast_shadows', False):
                    shadow_lights.append(dl)
                pl = obj.get_component(PointLight3D)
                if pl and getattr(pl, 'cast_shadows', False):
                    shadow_lights.append(pl)
        
        # Determine if shadows are active for this camera
        shadows_active = self.shadows_enabled and len(shadow_lights) > 0
        
        # Calculate aspect ratio for this viewport
        viewport_aspect = vp_w / vp_h if vp_h > 0 else self.aspect
        
        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(viewport_aspect)
        # Combined once per camera instead of once per object: the per-object
        # MVP then costs a single 4x4 multiply rather than two.
        view_proj = np.asarray(view, dtype=np.float32) @ np.asarray(projection, dtype=np.float32)

        # ------------------------------------------------------------
        # Light uniforms
        # ------------------------------------------------------------
        if self._current_scene is not None and hasattr(self._current_scene, '_get_point_lights_cached'):
            point_lights = self._current_scene._get_point_lights_cached()
        else:
            point_lights = []
            for obj in objects:
                bucket = obj._components_by_type.get(PointLight3D)
                if bucket:
                    point_lights.extend(bucket)

        num_pl = min(len(point_lights), 4)
        if num_pl > 0:
            pl_pos = self._pl_pos_buf
            pl_col = self._pl_col_buf
            pl_int = self._pl_int_buf
            pl_rng = self._pl_range_buf
            pl_slots = self._pl_shadow_slot_buf
            pl_pos.fill(0.0)
            pl_col.fill(0.0)
            pl_int.fill(0.0)
            pl_rng.fill(0.0)
            pl_slots.fill(-1)
            for i in range(num_pl):
                pl = point_lights[i]
                pos = pl.game_object.transform.world_position if pl.game_object else pl.position
                pl_pos[i, 0], pl_pos[i, 1], pl_pos[i, 2] = pos[0], pos[1], pos[2]
                c = pl.color
                if len(c) >= 3:
                    pl_col[i, 0], pl_col[i, 1], pl_col[i, 2] = c[0], c[1], c[2]
                else:
                    pl_col[i, 0], pl_col[i, 1], pl_col[i, 2] = 1.0, 1.0, 1.0
                pl_int[i] = float(pl.intensity)
                pl_rng[i] = float(pl.range)
                if shadows_active:
                    for j, sl in enumerate(shadow_lights[:4]):
                        if sl is pl:
                            pl_slots[i] = j
                            break

        for program in (self._program, self._instanced_program):
            # Dict-backed uniform lookup; `name in program` would scan every member.
            prog_u = self._uniforms(program)
            program['view_pos'].value = tuple(camera.position)
            # Defaults required by improved forward shader
            if prog_u.has('normal_matrix'):
                program['normal_matrix'].write(_EYE3_F32)
            if prog_u.has('metallic'):
                program['metallic'].value = 0.0
            if prog_u.has('roughness'):
                program['roughness'].value = 0.5
            if prog_u.has('ao'):
                program['ao'].value = 1.0
            if prog_u.has('use_normal_map'):
                program['use_normal_map'].value = False
            if prog_u.has('use_mra_map'):
                program['use_mra_map'].value = False
            if prog_u.has('normal_scale'):
                program['normal_scale'].value = 1.0
            if prog_u.has('output_hdr'):
                program['output_hdr'].value = False
            if prog_u.has('fog_enabled'):
                program['fog_enabled'].value = bool(getattr(self, 'fog_enabled', False))
            if prog_u.has('fog_color'):
                program['fog_color'].value = tuple(getattr(self, 'fog_color', (0.55, 0.65, 0.78))[:3])
            if prog_u.has('fog_density'):
                program['fog_density'].value = float(getattr(self, 'fog_density', 0.015))
            if prog_u.has('fog_start'):
                program['fog_start'].value = float(getattr(self, 'fog_start', 20.0))
            if prog_u.has('fog_end'):
                program['fog_end'].value = float(getattr(self, 'fog_end', 120.0))
            if prog_u.has('fog_mode'):
                program['fog_mode'].value = int(getattr(self, 'fog_mode', 0))
            if light:
                # Multiply by intensity so the intensity property actually works
                l_col = (
                    light.color[0] * light.intensity,
                    light.color[1] * light.intensity,
                    light.color[2] * light.intensity
                )
                program['light_dir'].value = tuple(light.direction)
                program['light_color'].value = l_col
                program['ambient'].value = light.ambient
            else:
                program['light_dir'].value = (0.0, -1.0, 0.0)
                program['light_color'].value = (0.0, 0.0, 0.0)
                program['ambient'].value = 0.0
            
            if prog_u.has('num_point_lights'):
                program['num_point_lights'].value = num_pl
                
                if num_pl > 0:
                    if prog_u.has('point_light_positions'):
                        program['point_light_positions'].write(self._pl_pos_buf)
                    if prog_u.has('point_light_colors'):
                        program['point_light_colors'].write(self._pl_col_buf)
                    if prog_u.has('point_light_intensities'):
                        program['point_light_intensities'].write(self._pl_int_buf)
                    if prog_u.has('point_light_ranges'):
                        program['point_light_ranges'].write(self._pl_range_buf)
                    if prog_u.has('point_light_shadow_slot'):
                        program['point_light_shadow_slot'].write(
                            self._pl_shadow_slot_buf if shadows_active else _NO_SHADOW_SLOTS_I32
                        )
            
            # Shadow uniforms - multi-light support
            if prog_u.has('shadows_enabled'):
                program['shadows_enabled'].value = shadows_active
            
            if prog_u.has('num_shadow_lights'):
                program['num_shadow_lights'].value = len(shadow_lights) if shadows_active else 0
            
            # Set shadow light parameters (individual uniforms for GLSL 330 compatibility)
            if shadows_active:
                # Prepare data for each light slot
                light_types = [0, 0, 0, 0]
                light_positions = [[0.0, 0.0, 0.0]] * 4
                light_dirs = [[0.0, 0.0, 0.0]] * 4
                light_biases = [0.0] * 4
                light_normal_biases = [0.0] * 4
                light_fars = [0.0] * 4
                lsm_data = []
                
                for i in range(4):
                    lsm_data.extend(np.eye(4, dtype=np.float32).flatten())
                
                for i, sl in enumerate(shadow_lights[:4]):
                    if isinstance(sl, DirectionalLight3D):
                        light_types[i] = 0  # Directional
                        light_positions[i] = [0.0, 0.0, 0.0]  # Not used for directional
                        d = sl.direction
                        light_dirs[i] = [float(d.x), float(d.y), float(d.z)]
                        light_biases[i] = float(sl.shadow_bias)
                        light_normal_biases[i] = float(getattr(sl, 'normal_bias', 0.02))
                        light_fars[i] = float(sl.shadow_distance)
                        # Light space matrix
                        lsm = self._light_space_matrices.get(id(sl), np.eye(4, dtype=np.float32))
                        lsm_data[i*16:(i+1)*16] = lsm.flatten()
                    elif isinstance(sl, PointLight3D):
                        light_types[i] = 1  # Point
                        pos = sl.position
                        light_positions[i] = [float(pos.x), float(pos.y), float(pos.z)]
                        light_biases[i] = float(sl.shadow_bias)
                        light_normal_biases[i] = float(getattr(sl, 'normal_bias', 0.02))
                        light_fars[i] = float(sl.shadow_far)
                
                # Set individual uniforms
                for i in range(4):
                    type_name = f'shadow_light_type{i}'
                    pos_name = f'shadow_light_position{i}'
                    dir_name = f'shadow_light_dir{i}'
                    bias_name = f'shadow_bias{i}'
                    far_name = f'shadow_far{i}'
                    
                    if prog_u.has(type_name):
                        program[type_name].value = light_types[i]
                    if prog_u.has(pos_name):
                        program[pos_name].value = tuple(light_positions[i])
                    if prog_u.has(dir_name):
                        program[dir_name].value = tuple(light_dirs[i])
                    if prog_u.has(bias_name):
                        program[bias_name].value = light_biases[i]
                    nb_name = f'shadow_normal_bias{i}'
                    if prog_u.has(nb_name):
                        program[nb_name].value = light_normal_biases[i]
                    if prog_u.has(far_name):
                        program[far_name].value = light_fars[i]
                
                # Light space matrices are still an array (mat4[4])
                if prog_u.has('light_space_matrices'):
                    program['light_space_matrices'].write(np.array(lsm_data, dtype='f4').tobytes())
            
            if prog_u.has('receive_shadows'):
                program['receive_shadows'].value = True  # default; per-object override in draw

        prog_u = self._uniforms(self._program)
        inst_u = self._uniforms(self._instanced_program)
        # Bind shadow map textures
        if shadows_active:
            # Track which texture units are used for which light index
            dir_shadow_units = [5, 6, 7, 8]  # Texture units for directional shadow maps
            # Per-slot face texture units (6 faces per shadow slot, non-overlapping)
            slot_face_units = [
                [16, 17, 18, 19, 20, 21],   # slot 0
                [22, 23, 24, 25, 26, 27],   # slot 1
                [28, 29, 30, 31, 32, 33],   # slot 2
                [34, 35, 36, 37, 38, 39],   # slot 3
            ]
            
            dir_idx = 0
            point_slots_bound = set()
            
            for idx, sl in enumerate(shadow_lights[:4]):
                if isinstance(sl, DirectionalLight3D):
                    shadow_map = self._shadow_maps.get(id(sl))
                    if shadow_map and dir_idx < 4:
                        shadow_map.use(location=dir_shadow_units[dir_idx])
                        sampler_name = f'shadow_map{dir_idx}'
                        if prog_u.has(sampler_name):
                            self._program[sampler_name].value = dir_shadow_units[dir_idx]
                        if inst_u.has(sampler_name):
                            self._instanced_program[sampler_name].value = dir_shadow_units[dir_idx]
                        dir_idx += 1
                elif isinstance(sl, PointLight3D):
                    shadow_map = self._point_shadow_maps.get(id(sl))
                    if shadow_map:
                        units = slot_face_units[idx]
                        for f in range(6):
                            tex = shadow_map.get_depth_texture(f)
                            if tex:
                                tex.use(location=units[f])
                        for f in range(6):
                            fname = f'point_shadow_face{f}' if idx == 0 else f'point_shadow_s{idx}_face{f}'
                            if prog_u.has(fname):
                                self._program[fname].value = units[f]
                            if inst_u.has(fname):
                                self._instanced_program[fname].value = units[f]
                        point_slots_bound.add(idx)
            
            # Bind dummy textures for unused directional slots
            dummy = self._get_dummy_shadow_texture()
            dummy_cubemap = self._get_dummy_shadow_cubemap()
            
            for i in range(dir_idx, 4):
                dummy.use(location=dir_shadow_units[i])
                sampler_name = f'shadow_map{i}'
                if prog_u.has(sampler_name):
                    self._program[sampler_name].value = dir_shadow_units[i]
                if inst_u.has(sampler_name):
                    self._instanced_program[sampler_name].value = dir_shadow_units[i]
            
            # Bind dummy textures for point shadow slots without a bound point light
            for slot in range(4):
                if slot not in point_slots_bound:
                    units = slot_face_units[slot]
                    for f in range(6):
                        dummy_cubemap.use(location=units[f])
                        fname = f'point_shadow_face{f}' if slot == 0 else f'point_shadow_s{slot}_face{f}'
                        if prog_u.has(fname):
                            self._program[fname].value = units[f]
                        if inst_u.has(fname):
                            self._instanced_program[fname].value = units[f]
        else:
            # When shadows are disabled, bind dummy textures
            dummy = self._get_dummy_shadow_texture()
            dummy_cubemap = self._get_dummy_shadow_cubemap()
            
            for i in range(4):
                dummy.use(location=5 + i)
                dir_sampler = f'shadow_map{i}'
                if prog_u.has(dir_sampler):
                    self._program[dir_sampler].value = 5 + i
                if inst_u.has(dir_sampler):
                    self._instanced_program[dir_sampler].value = 5 + i
            
            # Bind dummies for all per-slot point shadow face samplers
            slot_face_units_disabled = [
                [16, 17, 18, 19, 20, 21],
                [22, 23, 24, 25, 26, 27],
                [28, 29, 30, 31, 32, 33],
                [34, 35, 36, 37, 38, 39],
            ]
            for slot in range(4):
                units = slot_face_units_disabled[slot]
                for f in range(6):
                    dummy_cubemap.use(location=units[f])
                    fname = f'point_shadow_face{f}' if slot == 0 else f'point_shadow_s{slot}_face{f}'
                    if prog_u.has(fname):
                        self._program[fname].value = units[f]
                    if inst_u.has(fname):
                        self._instanced_program[fname].value = units[f]

        # ------------------------------------------------------------
        # Visibility + batch frustum culling + Sorting
        # ------------------------------------------------------------
        opaque_objects = []
        transparent_objects = []

        do_cull = bool(getattr(self, 'enable_culling', True))
        n_objs = len(objects)
        if getattr(self, 'culling_auto', True) and n_objs < getattr(self, 'culling_auto_min_objects', 16):
            do_cull = False
        frustum_planes = None
        if do_cull:
            try:
                frustum_planes = camera.extract_frustum_planes(view, projection)
            except Exception:
                frustum_planes = None
                do_cull = False

        # Collect visible candidates first, then batch-cull spheres.
        # RenderLayer is an enum.Flag, so `mask & layer` builds a new Flag per
        # object per frame.  Comparing the underlying ints is equivalent and
        # much cheaper; anything that is not int-backed keeps the enum path.
        render_mask = getattr(camera, 'render_mask', None)
        mask_int = getattr(render_mask, 'value', render_mask)
        if not isinstance(mask_int, int):
            mask_int = None

        candidates = []  # (obj, obj3d)
        for obj in objects:
            # _object3d is the cached ref maintained by add_component; it only
            # covers the exact Object3D class, so subclasses still need lookup.
            obj3d = obj._object3d
            if obj3d is None:
                obj3d = obj.get_component(Object3D)
            if not obj3d or not obj3d._visible:
                continue
            if mask_int is not None:
                layer = getattr(obj, 'render_layer', None)
                if layer is not None:
                    layer_int = getattr(layer, 'value', layer)
                    if isinstance(layer_int, int):
                        if not (mask_int & layer_int):
                            continue
                    elif not (render_mask & layer):
                        continue
            elif render_mask is not None:
                layer = getattr(obj, 'render_layer', None)
                if layer is not None and not (render_mask & layer):
                    continue
            candidates.append((obj, obj3d))

        visible_mask = None
        if do_cull and frustum_planes is not None and candidates:
            try:
                n_c = len(candidates)
                centers, radii = self._get_cull_buffers(n_c)
                for i, (obj, obj3d) in enumerate(candidates):
                    try:
                        center, radius = obj3d.get_world_bounding_sphere()
                        centers[i, 0] = float(center[0])
                        centers[i, 1] = float(center[1])
                        centers[i, 2] = float(center[2])
                        radii[i] = float(radius)
                    except Exception:
                        centers[i] = 0.0
                        radii[i] = 1e10  # fail open: treat as visible
                visible_mask = batch_frustum_cull_spheres(centers, radii, frustum_planes)
            except Exception:
                visible_mask = None

        stats = self._frame_stats
        stats['total'] += len(objects)

        for i, (obj, obj3d) in enumerate(candidates):
            if visible_mask is not None and not bool(visible_mask[i]):
                stats['culled'] += 1
                continue
            stats['visible'] += 1

            self._ensure_mesh(obj3d)

            # Transparency check
            is_transparent = False
            if isinstance(obj3d.material, TransparentMaterial) or obj3d.material.alpha < 0.99:
                is_transparent = True
            elif len(rgba := obj3d.material.color_vec4) == 4 and rgba[3] < 0.99:
                is_transparent = True

            if is_transparent:
                transparent_objects.append((obj, obj3d))
            else:
                opaque_objects.append((obj, obj3d))

        # Group opaque objects by material so the draw loop can skip material
        # uniform uploads within each run.  Opaque geometry is depth-tested, so
        # reordering it is visually identical.  (Transparent objects must keep
        # their back-to-front order and are sorted separately below.)
        if len(opaque_objects) > 1:
            opaque_objects.sort(key=lambda item: id(item[1].material))

        # Sort transparent objects back-to-front
        if transparent_objects:
            cam_pos = camera.position
            transparent_objects.sort(key=lambda item: -np.linalg.norm(item[0].transform.position - cam_pos))

        # ------------------------------------------------------------
        # GPU instancing for opaque objects
        # ------------------------------------------------------------
        def draw_instanced(obj_list):
            """Draw runs of identical mesh+material objects in one call each.

            Returns the objects that were not eligible, for the regular path.

            The instanced vertex shader reads each model matrix from a vertex
            attribute, so a thousand crates become one draw call and one buffer
            upload instead of a thousand Python-side uniform rounds.

            Matrix convention: GLSL reads a mat4 column-major and builds
            ``mat4(c0..c3)`` from columns, so writing the engine's row-vector
            model matrix in C order makes the shader see its transpose — which
            is exactly what ``projection * view * model * v`` needs to match the
            row-vector ``v * mvp`` the non-instanced path uses.
            """
            if not getattr(self, 'enable_instancing', True):
                return obj_list
            if getattr(self, 'instancing_auto', True) and \
                    len(obj_list) < getattr(self, 'instancing_auto_min_objects', 8):
                return obj_list

            min_batch = max(2, int(getattr(self, 'instancing_min', 2)))

            groups = {}
            leftovers = []
            for go, obj3d in obj_list:
                mesh = obj3d._mesh
                mat = obj3d.material
                # Custom-shader objects have their own program; objects without
                # a cached MeshGPU have no shared VBO to instance against.
                if mesh is None or mesh.vbo is None or isinstance(mat, ShaderMaterial):
                    leftovers.append((go, obj3d))
                    continue
                tex_key = 0
                if getattr(obj3d, '_uses_texture', False):
                    tex = self._ensure_object_texture(obj3d)
                    if tex is None:
                        leftovers.append((go, obj3d))
                        continue
                    tex_key = id(tex)
                # Everything the fragment shader reads per object must match
                # within a group, since it comes from shared uniforms.  Grouping
                # on material *content* (not identity) is what lets separately
                # created but identical-looking materials share a draw.
                try:
                    mat_sig = _material_signature(mat)
                except Exception:
                    leftovers.append((go, obj3d))
                    continue
                key = (id(mesh), mat_sig, tex_key,
                       bool(getattr(obj3d, 'receive_shadows', True)))
                bucket = groups.get(key)
                if bucket is None:
                    groups[key] = [(go, obj3d)]
                else:
                    bucket.append((go, obj3d))

            batches = [g for g in groups.values() if len(g) >= min_batch]
            if not batches:
                return obj_list

            for g in groups.values():
                if len(g) < min_batch:
                    leftovers.extend(g)

            program = self._instanced_program
            inst_u = self._uniforms(program)
            inst_u.reset()
            # view/projection are separate uniforms here (the model matrix is
            # per-instance), unlike the combined mvp of the standard program.
            inst_u.write('view', _f32_buf(view))
            inst_u.write('projection', _f32_buf(projection))
            inst_u.set('use_normal_map', False)
            inst_u.set('use_mra_map', False)
            inst_u.set('output_hdr', False)
            inst_u.set('fog_enabled', bool(getattr(self, 'fog_enabled', False)))

            self._frame_stats['instanced_batches'] += len(batches)
            self._frame_stats['instanced_objs'] += sum(len(b) for b in batches)

            for batch in batches:
                _, first = batch[0]
                mesh = first._mesh
                mat = first.material
                count = len(batch)

                models = self._get_instance_models_buf(count)
                for i, (go, _o) in enumerate(batch):
                    models[i] = go.transform.get_model_matrix()

                self._ensure_instanced_vao(mesh, count)
                mesh.instance_vbo.write(_f32_buf(models))

                if getattr(first, '_uses_texture', False):
                    first._gl_texture.use(location=0)
                    inst_u.set('tex', 0)
                    inst_u.set('use_texture', True)
                else:
                    inst_u.set('use_texture', False)

                if isinstance(mat, UnlitMaterial):
                    inst_u.set('material_type', 0)
                elif isinstance(mat, SpecularMaterial):
                    inst_u.set('material_type', 2)
                    inst_u.set('specular_color', tuple(mat.specular_vec3))
                    inst_u.set('shininess', float(mat.shininess))
                elif isinstance(mat, EmissiveMaterial):
                    inst_u.set('material_type', 3)
                    inst_u.set('emissive_intensity', float(mat.intensity))
                elif isinstance(mat, PBRMaterial):
                    inst_u.set('material_type', 4)
                else:
                    inst_u.set('material_type', 1)

                inst_u.set('base_color', mat.color_vec4_tuple)
                inst_u.set('metallic', float(getattr(mat, 'metallic', 0.0)))
                inst_u.set('roughness', float(getattr(mat, 'roughness', 0.5)))
                inst_u.set('ao', float(getattr(mat, 'ao', 1.0)))
                inst_u.set('receive_shadows',
                           bool(getattr(first, 'receive_shadows', True)))

                mesh.instanced_vao.render(
                    moderngl.TRIANGLES,
                    vertices=mesh.vertex_count,
                    instances=count,
                )

            return leftovers

        # ------------------------------------------------------------
        # Draw Helper
        # ------------------------------------------------------------
        def draw_objects(obj_list):
            # Track whether a custom shader program is active so we can
            # restore the standard program when switching back.
            active_custom_program = None

            # The skybox pass and the per-camera setup above write this program
            # directly, so start from "nothing known" before trusting the cache.
            prog_u = self._uniforms(self._program)
            prog_u.reset()

            # These do not vary by object or material, so upload them once for
            # the whole pass rather than testing them 500 times.
            prog_u.set('use_normal_map', False)
            prog_u.set('use_mra_map', False)
            prog_u.set('output_hdr', False)
            prog_u.set('fog_enabled', bool(getattr(self, 'fog_enabled', False)))

            # Material state is sticky in GL: consecutive objects sharing a
            # material need no re-upload at all.
            last_mat = None
            mvp_u = prog_u.get('mvp')
            model_u = prog_u.get('model')
            norm_u = prog_u.get('normal_matrix')
            mvp_scratch = self._mvp_scratch
            matmul = np.matmul

            for go, obj3d in obj_list:
                mesh = obj3d._mesh
                model = go.transform.get_model_matrix()
                if model.dtype == np.float32 and view_proj.dtype == np.float32:
                    matmul(model, view_proj, out=mvp_scratch)
                    mvp = mvp_scratch
                else:
                    mvp = model @ view_proj

                mat = obj3d.material

                # ── Custom ShaderMaterial path ──────────────────────
                if isinstance(mat, ShaderMaterial) and mat.shader is not None:
                    custom_prog = self._get_shader_material_program(mat, obj3d)
                    if custom_prog is not None:
                        # Build a VAO for this mesh+program if needed
                        custom_vao = self._get_shader_material_vao(
                            obj3d, mesh, custom_prog
                        )

                        # Upload standard engine uniforms the shader may use
                        if 'mvp' in custom_prog:
                            custom_prog['mvp'].write(_f32_buf(mvp))
                        if 'model' in custom_prog:
                            custom_prog['model'].write(_f32_buf(model))
                        if 'view_pos' in custom_prog:
                            custom_prog['view_pos'].value = tuple(camera.position)

                        # Texture
                        use_texture = False
                        if getattr(obj3d, "_uses_texture", False):
                            if not hasattr(obj3d, "_gl_texture"):
                                tex_img = (obj3d._texture_image * 255).astype(np.uint8)
                                h, w = tex_img.shape[:2]
                                tex = self._ctx.texture((w, h), 4, tex_img.tobytes())
                                tex.build_mipmaps()
                                obj3d._gl_texture = tex
                            obj3d._gl_texture.use(location=0)
                            if 'tex' in custom_prog:
                                custom_prog['tex'].value = 0
                            use_texture = True
                        if 'use_texture' in custom_prog:
                            custom_prog['use_texture'].value = use_texture

                        # Upload material property uniforms
                        mat.upload_uniforms(custom_prog)

                        vertex_count = mesh.vertex_count if mesh else None
                        if vertex_count:
                            custom_vao.render(moderngl.TRIANGLES, vertices=vertex_count)
                        else:
                            custom_vao.render(moderngl.TRIANGLES)

                        active_custom_program = custom_prog
                        continue
                    # If compilation failed, fall through to standard path

                # ── Standard material path ─────────────────────────
                # mvp/model genuinely differ per object, so these always upload.
                # Everything below goes through prog_u, which skips the write
                # when the value is unchanged since the last object — in a scene
                # sharing one material that removes almost every uniform call.
                if mvp_u is not None:
                    mvp_u.write(_f32_buf(mvp))
                if model_u is not None:
                    model_u.write(_f32_buf(model))
                if norm_u is not None:
                    norm_u.write(_f32_buf(go.transform.get_normal_matrix()))

                use_texture = False
                if getattr(obj3d, "_uses_texture", False):
                    self._ensure_object_texture(obj3d).use(location=0)
                    prog_u.set('tex', 0)
                    use_texture = True

                prog_u.set('use_texture', use_texture)

                # Material uniforms — identical for a run of objects sharing a
                # material, and the draw list is sorted to make such runs long.
                if mat is not last_mat:
                    last_mat = mat
                    if isinstance(mat, UnlitMaterial):
                        prog_u.set('material_type', 0)
                    elif isinstance(mat, SpecularMaterial):
                        prog_u.set('material_type', 2)
                        prog_u.set('specular_color', tuple(mat.specular_vec3))
                        prog_u.set('shininess', float(mat.shininess))
                    elif isinstance(mat, EmissiveMaterial):
                        prog_u.set('material_type', 3)
                        prog_u.set('emissive_intensity', float(mat.intensity))
                    elif isinstance(mat, PBRMaterial):
                        prog_u.set('material_type', 4)
                    elif isinstance(mat, (LitMaterial, TransparentMaterial)):
                        prog_u.set('material_type', 1)
                    else:
                        prog_u.set('material_type', 1)

                    prog_u.set('base_color', mat.color_vec4_tuple)
                    prog_u.set('metallic', float(getattr(mat, 'metallic', 0.0)))
                    prog_u.set('roughness', float(getattr(mat, 'roughness', 0.5)))
                    prog_u.set('ao', float(getattr(mat, 'ao', 1.0)))

                # Per-object receive_shadows support for realistic per-mesh control
                prog_u.set('receive_shadows', bool(getattr(obj3d, 'receive_shadows', True)))

                if mesh is not None:
                    vao = mesh.vao
                    count = mesh.vertex_count
                else:
                    vao = obj3d._vao
                    count = None

                if count:
                    vao.render(moderngl.TRIANGLES, vertices=count)
                else:
                    vao.render(moderngl.TRIANGLES)

        # ------------------------------------------------------------
        # Draw Skybox (before opaque, with rotation-only view, depth disabled)
        # ------------------------------------------------------------
        if camera and getattr(camera, 'skybox', None) is not None and ClearFlags.SKYBOX in camera.clear_flags:
            self._render_skybox(camera, view, projection)

        # ------------------------------------------------------------
        # Draw Opaque (Depth Write ON)
        # ------------------------------------------------------------
        self._ctx.depth_mask = True
        # Instanced batches first; whatever could not be batched falls through
        # to the per-object path unchanged.
        remaining = draw_instanced(opaque_objects)
        self._frame_stats['single_objs'] += len(remaining) + len(transparent_objects)
        draw_objects(remaining)

        # ------------------------------------------------------------
        # Lightweight ParticleSystem (instanced unit cubes — no GameObjects)
        # ------------------------------------------------------------
        self._render_particles_3d(camera, view, projection, light)

        # ------------------------------------------------------------
        # Draw Transparent (Depth Write OFF)
        # ------------------------------------------------------------
        if transparent_objects:
            self._ctx.depth_mask = False
            draw_objects(transparent_objects)
            self._ctx.depth_mask = True  # Restore for next frame
        
        # Draw viewport border for non-fullscreen cameras (editor mode only)
        if self.show_editor_overlays and not self._is_fullscreen_viewport(camera.viewport):
            self._draw_viewport_border(vp_x, vp_y, vp_w, vp_h)

    def _render_particles_3d(self, camera, view, projection, light):
        """Instanced draw of lightweight ParticleSystem pools.

        One draw call per emitter.  Simulation is pure data (Particle3DLight);
        this only packs (pos, size, color) into a GPU buffer.
        """
        prog = getattr(self, '_particle_program', None)
        vao = getattr(self, '_particle_vao', None)
        if prog is None or vao is None:
            return

        from engine.d3.particle import ParticleSystem

        scene = self._current_scene
        if scene is None:
            return

        # Prefer updatables (emitters live there); fall back to full object list
        candidates = getattr(scene, '_updatables', None) or scene.objects

        prog['view'].write(_f32_buf(view))
        prog['projection'].write(_f32_buf(projection))
        if light is not None:
            prog['light_dir'].value = tuple(light.direction)
            prog['light_color'].value = (
                light.color[0] * light.intensity,
                light.color[1] * light.intensity,
                light.color[2] * light.intensity,
            )
            prog['ambient'].value = float(light.ambient)
        else:
            prog['light_dir'].value = (0.3, -1.0, 0.2)
            prog['light_color'].value = (1.0, 1.0, 1.0)
            prog['ambient'].value = 0.35

        for obj in candidates:
            ps = getattr(obj, '_particle_system', None)
            if ps is None or not getattr(ps, 'use_lightweight', False):
                continue
            if not isinstance(ps, ParticleSystem):
                continue

            data = ps.get_render_data()  # (N, 8) float32
            n = len(data)
            if n == 0:
                continue

            if n > self._particle_inst_capacity:
                self._particle_inst_capacity = max(n, self._particle_inst_capacity * 2)
                self._particle_inst_vbo.orphan(
                    self._particle_inst_capacity * self._particle_inst_bytes
                )
                self._particle_vao.release()
                self._particle_vao = self._ctx.vertex_array(
                    self._particle_program,
                    [
                        (self._particle_cube_vbo, '3f', 'in_position'),
                        (self._particle_inst_vbo, '3f 1f 4f /i',
                         'in_inst_pos', 'in_inst_size', 'in_inst_color'),
                    ],
                )
                vao = self._particle_vao

            # moderngl takes the array directly; tobytes() would copy it again.
            self._particle_inst_vbo.write(data)
            vao.render(moderngl.TRIANGLES, vertices=self._particle_cube_count, instances=n)
    
    def _apply_clear_flags(self, camera: Camera3D, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
        """Apply clear flags for a camera's viewport."""
        from engine.d3.camera import ClearFlags
        
        flags = camera.clear_flags
        # Handle case where clear_flags might be an int (from editor combo box)
        if isinstance(flags, int):
            flags = ClearFlags(flags)
        is_fullscreen = self._is_fullscreen_viewport(camera.viewport)
        
        # Get background color
        bg = camera.background_color
        if len(bg) == 3:
            r, g, b = bg
        else:
            r, g, b = bg[:3]
        
        # For fullscreen cameras, clear without scissor
        if is_fullscreen:
            if ClearFlags.DEPTH in flags or ClearFlags.SKYBOX in flags:
                # Clear both color and depth for fullscreen
                if ClearFlags.SKYBOX in flags and not getattr(camera, 'skybox', None):
                    self._ctx.clear(r, g, b, depth=1.0)
                elif ClearFlags.COLOR in flags:
                    self._ctx.clear(r, g, b, depth=1.0)
                else:
                    # Just clear depth
                    self._ctx.clear(depth=1.0)
            elif ClearFlags.COLOR in flags:
                self._ctx.clear(r, g, b)
        else:
            # For non-fullscreen cameras, use scissor to clear only the viewport
            old_scissor = self._ctx.scissor
            self._ctx.scissor = (vp_x, vp_y, vp_w, vp_h)
            
            if ClearFlags.DEPTH in flags:
                self._ctx.clear(depth=1.0)
            
            if ClearFlags.COLOR in flags or (ClearFlags.SKYBOX in flags and not getattr(camera, 'skybox', None)):
                self._ctx.clear(r, g, b)
            
            self._ctx.scissor = old_scissor
    
    def _is_fullscreen_viewport(self, viewport) -> bool:
        """Check if a viewport covers the entire screen."""
        return (abs(viewport.x) < 0.001 and 
                abs(viewport.y) < 0.001 and 
                abs(viewport.width - 1.0) < 0.001 and 
                abs(viewport.height - 1.0) < 0.001)
    
    def _draw_viewport_border(self, vp_x: int, vp_y: int, vp_w: int, vp_h: int):
        """Draw a border around a viewport (for picture-in-picture cameras)."""
        # Draw border on 2D overlay
        border_color = (1.0, 1.0, 1.0)  # White border
        border_width = 2
        
        # Convert from OpenGL coords (bottom-left origin) to pygame coords (top-left origin)
        pygame_y = self.height - vp_y - vp_h
        
        # Draw rectangle border
        self.draw_rectangle(vp_x, pygame_y, vp_w, vp_h, border_color, border_width)

    
    def _draw_editor_overlays(self):
        active_camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        
        if self.editor_show_axis:
            self._draw_editor_axis(active_camera)
            self._draw_view_axis_indicator(active_camera)
            
        if self.editor_show_camera and self._current_scene:
            for obj in self._current_scene.objects:
                for cam in obj.get_components(Camera3D):
                    if cam != active_camera:
                        self._draw_editor_camera(cam)

        self._draw_editor_colliders()

        # Draw translate gizmo on selected objects
        if self.editor_show_gizmo and self._editor_gizmo and self.editor_selected_objects:
            self._editor_gizmo.draw(self, self.editor_selected_objects)

    def _draw_editor_camera(self, camera: Camera3D):
        cam_go = camera.game_object
        if not cam_go:
            return

        cam_pos = cam_go.transform.world_position
        color = (1.0, 1.0, 1.0)

        # Draw camera icon using 2D overlay
        origin = self.project_point(cam_pos)
        if origin:
            self.draw_circle(origin[0], origin[1], 6, color, border_width=2, aa=True)
            self.draw_text("Camera", origin[0] + 8, origin[1] - 12, color, font_size=14)

        # 3D frustum lines
        forward = cam_go.transform.forward
        right = cam_go.transform.right
        up = cam_go.transform.up

        near = camera.near
        far = min(camera.far, 10.0)
        fov_rad = np.radians(camera.fov)
        half_near = np.tan(fov_rad * 0.5) * near
        half_far = np.tan(fov_rad * 0.5) * far

        near_center = cam_pos + forward * near
        far_center = cam_pos + forward * far

        near_corners = [
            near_center + right * half_near + up * half_near,
            near_center - right * half_near + up * half_near,
            near_center - right * half_near - up * half_near,
            near_center + right * half_near - up * half_near,
        ]
        far_corners = [
            far_center + right * half_far + up * half_far,
            far_center - right * half_far + up * half_far,
            far_center - right * half_far - up * half_far,
            far_center + right * half_far - up * half_far,
        ]

        edges = []
        for i in range(4):
            edges.append((near_corners[i], near_corners[(i + 1) % 4]))
            edges.append((far_corners[i], far_corners[(i + 1) % 4]))
            edges.append((near_corners[i], far_corners[i]))

        self._draw_editor_lines_3d(edges, color, line_width=1.5)

    def _draw_editor_lines_3d(self, edges: List[Tuple[np.ndarray, np.ndarray]], color: Tuple[float, float, float], line_width: float = 1.0):
        camera = self.active_camera_override or (self._current_scene.camera if self._current_scene else self.camera)
        if not camera:
            return

        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(self.aspect)
        vp = view @ projection

        self._ctx.line_width = line_width
        self._collider_program['color'].value = tuple(color)

        for start, end in edges:
            verts = np.array([start, end], dtype=np.float32)
            vbo = self._ctx.buffer(verts.tobytes())
            vao = self._ctx.vertex_array(
                self._collider_program,
                [(vbo, '3f', 'in_position')]
            )
            mvp = vp
            self._collider_program['mvp'].write(_f32_buf(mvp))
            vao.render(moderngl.LINES)
            vao.release()
            vbo.release()

        # Restore line width after custom drawing
        self._ctx.line_width = 1.0

    def _draw_editor_axis(self, camera: Camera3D):
        return

    def _draw_editor_colliders(self):
        """Draw collider wireframes for the selected objects only."""
        from engine.d3.physics import Collider3D
        selected = getattr(self, "editor_selected_objects", None) or ()
        if not selected:
            return
        active = {id(obj) for obj in self._active_objects()}
        for obj in selected:
            if obj is None or id(obj) not in active:
                continue
            if obj.get_components(Collider3D):
                self.draw_collider(obj, color=(1.0, 0.0, 0.0), line_width=1.5)

    def _draw_editor_gizmo(self, obj: GameObject):
        origin = self.project_point(tuple(obj.transform.world_position))
        if not origin:
            return
        gizmo_length = 1.0
        axes = {
            "X": obj.transform.right,
            "Y": obj.transform.up,
            "Z": obj.transform.forward,
        }
        colors = {
            "X": (1.0, 0.2, 0.2),
            "Y": (0.2, 1.0, 0.2),
            "Z": (0.2, 0.6, 1.0),
        }
        for axis, direction in axes.items():
            endpoint = obj.transform.world_position + direction * gizmo_length
            end_screen = self.project_point(tuple(endpoint))
            if not end_screen:
                continue
            self.draw_line(origin[:2], end_screen[:2], colors[axis], width=3, aa=True)
            self.draw_circle(end_screen[0], end_screen[1], 4, colors[axis], border_width=0, aa=True)
            self.draw_text(axis, end_screen[0] + 6, end_screen[1] + 4, colors[axis], font_size=12)

    def _draw_view_axis_indicator(self, camera: Camera3D):
        if not camera or not camera.game_object:
            return

        origin_px = np.array([60.0, self.height - 60.0], dtype=np.float32)
        axis_len = 28.0
        colors = {
            "X": (1.0, 0.3, 0.3),
            "Y": (0.3, 1.0, 0.3),
            "Z": (0.3, 0.3, 1.0),
        }

        view = camera.get_view_matrix()
        rot = view[:3, :3].T

        basis = {
            "X": rot[:, 0],
            "Y": rot[:, 1],
            "Z": rot[:, 2],
        }

        for axis, direction in basis.items():
            end_px = origin_px + np.array([direction[0], -direction[1]]) * axis_len
            self.draw_line(tuple(origin_px), tuple(end_px), colors[axis], width=2, aa=True)
            self.draw_text(axis, int(end_px[0] + 4), int(end_px[1] - 4), colors[axis], font_size=12)


