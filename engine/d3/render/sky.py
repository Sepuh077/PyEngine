"""Skybox rendering.

Mixed into Window3D; methods use the window's state.
"""
import os
import numpy as np
import moderngl
from engine.types import Color
from engine.d3.render.common import _EYE3_F32, _EYE4_F32, _f32_buf


class _SkyMixin:
    """Skybox rendering."""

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
