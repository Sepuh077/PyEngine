"""Shadow map rendering and binding.

Mixed into Window3D; methods use the window's state.
"""
import math
import numpy as np
from typing import List
import moderngl
from engine.gameobject import GameObject
from engine.d3.object3d import Object3D
from engine.d3.camera import Camera3D
from engine.d3.light import DirectionalLight3D, PointLight3D
from engine.d3.render.common import _EYE4_F32, _f32_buf


class _ShadowPassMixin:
    """Shadow map rendering and binding."""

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

    def _prepare_point_shadow_atlas(self, shadow_lights):
        """Size the shared point shadow atlas for this frame's lights."""
        from engine.graphics.shadow import PointShadowAtlas
        lights = [sl for sl in shadow_lights[:4] if isinstance(sl, PointLight3D)]
        self._point_shadow_slots = {id(sl): i for i, sl in enumerate(lights)}
        if not lights:
            return
        resolution = max(int(sl.shadow_resolution) for sl in lights)
        atlas = getattr(self, '_point_shadow_atlas', None)
        if atlas is None or not atlas.fits(resolution, len(lights)):
            if atlas is not None:
                atlas.release()
            self._point_shadow_atlas = PointShadowAtlas(self._ctx, resolution, len(lights))
            self._point_shadow_maps = {}
            self._point_shadow_params = {}

    def _ensure_point_shadow_map(self, light: 'PointLight3D'):
        """Return this light's region of the shared point shadow atlas."""
        from engine.graphics.shadow import AtlasPointShadowMap

        light_id = id(light)
        if light_id not in getattr(self, '_point_shadow_slots', {}):
            self._prepare_point_shadow_atlas([light])
        slot = self._point_shadow_slots[light_id]
        near = light.shadow_near
        far = light.shadow_far
        params = (slot, near, far)
        if light_id not in self._point_shadow_maps or self._point_shadow_params.get(light_id) != params:
            self._point_shadow_maps[light_id] = AtlasPointShadowMap(self._point_shadow_atlas, slot, near, far)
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

    def _gather_shadow_uniforms(self, shadow_lights):
        """Per-slot shadow uniforms and the packed light-space matrices."""
        per_slot = []
        matrices = np.tile(_EYE4_F32, (4, 1, 1))
        rects = np.zeros((4, 4), dtype=np.float32)
        atlas = getattr(self, '_point_shadow_atlas', None)
        for i, sl in enumerate(shadow_lights):
            per_slot.append((f'shadow_bias{i}', float(sl.shadow_bias)))
            if isinstance(sl, DirectionalLight3D):
                per_slot.append((f'shadow_normal_bias{i}', float(getattr(sl, 'normal_bias', 0.02))))
                lsm = self._light_space_matrices.get(id(sl))
                if lsm is not None:
                    matrices[i] = lsm
            elif isinstance(sl, PointLight3D):
                pos = sl.position
                per_slot.append((f'shadow_light_position{i}', (float(pos.x), float(pos.y), float(pos.z))))
                per_slot.append((f'shadow_far{i}', float(sl.shadow_far)))
                sm = self._point_shadow_maps.get(id(sl))
                if sm is not None and atlas is not None:
                    rects[i] = atlas.tile_rect(sm.slot)
        return per_slot, matrices.tobytes(), rects.tobytes()

    def _bind_shadow_maps(self, shadow_lights):
        """Bind shadow maps to units 5-9, inside the 16 units OpenGL 3.3 guarantees."""
        dummy = self._get_dummy_shadow_texture()
        caches = (self._uniforms(self._program), self._uniforms(self._instanced_program))
        atlas = None
        for i in range(4):
            tex = dummy
            if i < len(shadow_lights):
                sl = shadow_lights[i]
                if isinstance(sl, DirectionalLight3D):
                    sm = self._shadow_maps.get(id(sl))
                    if sm:
                        tex = sm.depth_texture
                elif isinstance(sl, PointLight3D):
                    atlas = getattr(self, '_point_shadow_atlas', None)
            tex.use(location=5 + i)
            for u in caches:
                u.set_always(f'shadow_map{i}', 5 + i)
        (atlas.depth_texture if atlas is not None else dummy).use(location=9)
        for u in caches:
            u.set_always('point_shadow_atlas', 9)
