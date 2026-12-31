"""GPU mesh and texture caches, instancing buffers and custom shader VAOs.

Mixed into Window3D; methods use the window's state.
"""
import os
import numpy as np
from typing import Optional, Tuple
import moderngl
from engine.d3.object3d import Object3D
from engine.graphics.shader_material import ShaderMaterial
from engine.graphics.textures import ModelTexture, load_rgba8
from engine.d3.render.common import MeshGPU


class _MeshCacheMixin:
    """GPU mesh and texture caches, instancing buffers and custom shader VAOs."""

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

    def _upload_texture(self, pixels: np.ndarray):
        h, w = pixels.shape[:2]
        tex = self._ctx.texture((w, h), 4, np.ascontiguousarray(pixels, dtype=np.uint8).tobytes())
        tex.build_mipmaps()
        return tex

    def _ensure_object_texture(self, obj3d) -> Optional['moderngl.Texture']:
        """GPU texture for an object's own texture. Identical model textures are shared."""
        tex = getattr(obj3d, '_gl_texture', None)
        if tex is None:
            image = obj3d._texture_image
            key = getattr(image, 'key', None) if isinstance(image, ModelTexture) else None
            if key is not None:
                entry = self._texture_cache.get(key)
                if entry is None:
                    pixels = np.clip(np.rint(np.asarray(image) * 255.0), 0, 255).astype(np.uint8)
                    entry = self._texture_cache[key] = (None, self._upload_texture(pixels))
                tex = entry[1]
            else:
                tex = self._upload_texture((image * 255).astype(np.uint8))
            obj3d._gl_texture = tex
        return tex

    def _material_texture(self, source):
        """GPU texture for a material map (path, PIL image or array), or None if it can't load."""
        if isinstance(source, (str, os.PathLike)):
            key = ('path', os.fspath(source))
            source_ref = None
        else:
            key = ('obj', id(source))
            source_ref = source  # keep alive so the id stays unique
        entry = self._texture_cache.get(key)
        if entry is None:
            try:
                pixels = load_rgba8(source, (getattr(self, 'project_root', None),))
                tex = self._upload_texture(pixels[::-1])
            except (OSError, ValueError) as exc:
                from engine.log import get_logger
                get_logger("window").warning("Could not load material texture: %s", exc)
                tex = None
            entry = self._texture_cache[key] = (source_ref, tex)
        return entry[1]

    def _color_texture(self, obj3d, mat):
        cmap = getattr(mat, 'color_map', None)
        if cmap is not None:
            tex = self._material_texture(cmap)
            if tex is not None:
                return tex
        if getattr(obj3d, '_uses_texture', False):
            return self._ensure_object_texture(obj3d)
        return None

    def _bind_material_maps(self, u, mat):
        nmap = getattr(mat, 'normal_map', None)
        ntex = self._material_texture(nmap) if nmap is not None else None
        if ntex is not None:
            ntex.use(location=1)
            u.set('normal_map', 1)
            u.set('normal_scale', float(getattr(mat, 'normal_scale', 1.0)))
        u.set('use_normal_map', ntex is not None)
        mmap = getattr(mat, 'mra_map', None)
        mtex = self._material_texture(mmap) if mmap is not None else None
        if mtex is not None:
            mtex.use(location=2)
            u.set('mra_map', 2)
        u.set('use_mra_map', mtex is not None)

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
