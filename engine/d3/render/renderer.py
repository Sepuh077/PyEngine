"""Forward rendering: lights, culling, draw submission and particles.

Mixed into Window3D; methods use the window's state.
"""
import time
import numpy as np
import moderngl
from engine.d3.object3d import Object3D
from engine.graphics import UnlitMaterial, LitMaterial, SpecularMaterial, EmissiveMaterial, TransparentMaterial, PBRMaterial
from engine.graphics.shader_material import ShaderMaterial
from engine.graphics.uniform_cache import UniformCache
from engine.d3.camera import Camera3D
from engine.d3.light import DirectionalLight3D, PointLight3D
from engine.d3.physics.batch_collision import batch_frustum_cull_spheres
from engine.d3.render.common import _material_signature, _EYE3_F32, _NO_SHADOW_SLOTS_I32, _f32_buf, MeshGPU


class _RendererMixin:
    """Forward rendering: lights, culling, draw submission and particles."""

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

    def _frame_lights(self):
        """(primary light, objects, shadow lights, directional lights) for this frame."""
        scene = self._current_scene
        if scene:
            light = scene.light
            objects = scene.objects
            shadow_lights = scene.get_shadow_casting_lights()
            if hasattr(scene, '_ensure_light_cache'):
                scene._ensure_light_cache()
                dir_lights = scene._cached_directional_lights
            else:
                dir_lights = [light] if light else []
        else:
            light = self.light
            objects = self.objects
            shadow_lights = []
            dir_lights = []
            for obj in objects:
                dl = obj.get_component(DirectionalLight3D)
                if dl:
                    dir_lights.append(dl)
                    if getattr(dl, 'cast_shadows', False):
                        shadow_lights.append(dl)
                pl = obj.get_component(PointLight3D)
                if pl and getattr(pl, 'cast_shadows', False):
                    shadow_lights.append(pl)
        if light is not None and (not dir_lights or dir_lights[0] is not light):
            dir_lights = [light] + [d for d in dir_lights if d is not light]
        if len(dir_lights) > 4:
            if not getattr(self, '_warned_dir_lights', False):
                self._warned_dir_lights = True
                from engine.log import get_logger
                get_logger("window").warning(
                    "%d directional lights in the scene; only the first 4 are used.", len(dir_lights))
            extra = dir_lights[4:]
            dir_lights = dir_lights[:4]
            shadow_lights = [sl for sl in shadow_lights if not any(sl is e for e in extra)]
        return light, objects, list(shadow_lights[:4]), dir_lights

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
        light, objects, shadow_lights, dir_lights = self._frame_lights()
        shadows_active = bool(self.shadows_enabled) and len(shadow_lights) > 0

        viewport_aspect = vp_w / vp_h if vp_h > 0 else self.aspect
        view = camera.get_view_matrix()
        projection = camera.get_projection_matrix(viewport_aspect)
        view_proj = np.asarray(view, dtype=np.float32) @ np.asarray(projection, dtype=np.float32)

        self._upload_frame_uniforms(camera, light, dir_lights, objects,
                                    shadow_lights if shadows_active else [])
        self._bind_shadow_maps(shadow_lights if shadows_active else [])
        opaque_objects, transparent_objects = self._collect_visible(camera, objects, view, projection)

        if camera and getattr(camera, 'skybox', None) is not None and ClearFlags.SKYBOX in camera.clear_flags:
            self._render_skybox(camera, view, projection)

        # ------------------------------------------------------------
        # Draw Opaque (Depth Write ON)
        # ------------------------------------------------------------
        self._ctx.depth_mask = True
        # Instanced batches first; whatever could not be batched falls through
        # to the per-object path unchanged.
        remaining = self._draw_instanced(opaque_objects, view, projection)
        self._frame_stats['single_objs'] += len(remaining) + len(transparent_objects)
        self._draw_objects(remaining, camera, view_proj)

        # ------------------------------------------------------------
        # Lightweight ParticleSystem (instanced unit cubes — no GameObjects)
        # ------------------------------------------------------------
        self._render_particles_3d(camera, view, projection, light)

        # ------------------------------------------------------------
        # Draw Transparent (Depth Write OFF)
        # ------------------------------------------------------------
        if transparent_objects:
            self._ctx.depth_mask = False
            self._draw_objects(transparent_objects, camera, view_proj)
            self._ctx.depth_mask = True  # Restore for next frame
        
        # Draw viewport border for non-fullscreen cameras (editor mode only)
        if self.show_editor_overlays and not self._is_fullscreen_viewport(camera.viewport):
            self._draw_viewport_border(vp_x, vp_y, vp_w, vp_h)

    def _gather_point_lights(self, objects, slots):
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
            self._pl_pos_buf.fill(0.0)
            self._pl_col_buf.fill(0.0)
            self._pl_int_buf.fill(0.0)
            self._pl_range_buf.fill(0.0)
            self._pl_shadow_slot_buf.fill(-1)
            for i in range(num_pl):
                pl = point_lights[i]
                pos = pl.game_object.transform.world_position if pl.game_object else pl.position
                self._pl_pos_buf[i] = (pos[0], pos[1], pos[2])
                c = pl.color
                self._pl_col_buf[i] = (c[0], c[1], c[2]) if len(c) >= 3 else (1.0, 1.0, 1.0)
                self._pl_int_buf[i] = float(pl.intensity)
                self._pl_range_buf[i] = float(pl.range)
                self._pl_shadow_slot_buf[i] = slots.get(id(pl), -1)
        return num_pl

    def _upload_frame_uniforms(self, camera, light, dir_lights, objects, shadow_lights):
        """Set the per-camera lighting, fog and shadow uniforms on both forward programs."""
        shadows_active = len(shadow_lights) > 0
        slots = {id(sl): i for i, sl in enumerate(shadow_lights)}
        num_pl = self._gather_point_lights(objects, slots)

        extra = dir_lights[1:4]
        if extra:
            ex_dirs = np.tile(np.array([0.0, -1.0, 0.0], np.float32), (3, 1))
            ex_cols = np.zeros((3, 3), dtype=np.float32)
            ex_slots = np.full(3, -1, dtype=np.int32)
            for i, dl in enumerate(extra):
                ex_dirs[i] = tuple(dl.direction)
                ex_cols[i] = [dl.color[k] * dl.intensity for k in range(3)]
                ex_slots[i] = slots.get(id(dl), -1)
        if shadows_active:
            per_slot, matrices, rects = self._gather_shadow_uniforms(shadow_lights)
        if light:
            l_dir = tuple(light.direction)
            l_col = (light.color[0] * light.intensity, light.color[1] * light.intensity,
                     light.color[2] * light.intensity)

        for program in (self._program, self._instanced_program):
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
                program['light_dir'].value = l_dir
                program['light_color'].value = l_col
                program['ambient'].value = light.ambient
            else:
                program['light_dir'].value = (0.0, -1.0, 0.0)
                program['light_color'].value = (0.0, 0.0, 0.0)
                program['ambient'].value = 0.0
            prog_u.set_always('light_shadow_slot', slots.get(id(light), -1) if light else -1)
            prog_u.set_always('num_extra_dir_lights', len(extra))
            if extra:
                prog_u.write('extra_dir_dirs', ex_dirs)
                prog_u.write('extra_dir_colors', ex_cols)
                prog_u.write('extra_dir_shadow_slot', ex_slots)

            if prog_u.set_always('num_point_lights', num_pl) and num_pl > 0:
                prog_u.write('point_light_positions', self._pl_pos_buf)
                prog_u.write('point_light_colors', self._pl_col_buf)
                prog_u.write('point_light_intensities', self._pl_int_buf)
                prog_u.write('point_light_ranges', self._pl_range_buf)
                prog_u.write('point_light_shadow_slot',
                             self._pl_shadow_slot_buf if shadows_active else _NO_SHADOW_SLOTS_I32)

            prog_u.set_always('shadows_enabled', shadows_active)
            prog_u.set_always('num_shadow_lights', len(shadow_lights))
            if shadows_active:
                for name, value in per_slot:
                    prog_u.set_always(name, value)
                prog_u.write('light_space_matrices', matrices)
                prog_u.write('point_shadow_rect', rects)
            prog_u.set_always('receive_shadows', True)

    def _collect_visible(self, camera, objects, view, projection):
        """Cull and sort the objects this camera draws."""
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
        return opaque_objects, transparent_objects

    def _draw_instanced(self, obj_list, view, projection):
        """Draw repeated meshes in instanced batches. Returns the objects left over."""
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
            tex = self._color_texture(obj3d, mat)
            tex_key = id(tex) if tex is not None else 0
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

            tex = self._color_texture(first, mat)
            if tex is not None:
                tex.use(location=0)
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

            self._bind_material_maps(inst_u, mat)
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

    def _draw_objects(self, obj_list, camera, view_proj):
        """Draw objects one at a time, including custom shader materials."""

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
                    tex = self._color_texture(obj3d, mat)
                    if tex is not None:
                        tex.use(location=0)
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
            tex = self._color_texture(obj3d, mat)
            if tex is not None:
                tex.use(location=0)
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

                self._bind_material_maps(prog_u, mat)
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
