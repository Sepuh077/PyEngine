"""GPU compositing of HTML documents with partial texture uploads."""
from __future__ import annotations

import pygame

_VS = """
#version 330 core
in vec2 in_pos;
in vec2 in_tex;
out vec2 uv;
void main() { gl_Position = vec4(in_pos, 0.0, 1.0); uv = in_tex; }
"""
_FS = """
#version 330 core
in vec2 uv;
uniform sampler2D tex;
uniform float swizzle;
out vec4 color;
void main() {
    vec4 c = texture(tex, uv);
    color = swizzle > 0.5 ? c.bgra : c;
}
"""


class HtmlOverlay:
    def __init__(self, window):
        import moderngl
        self.gl = moderngl
        self.ctx = window._ctx
        self.prog = self.ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        self.prog["tex"].value = 0
        self.vao = self.ctx.vertex_array(self.prog, [(window._2d_vbo, "2f 2f", "in_pos", "in_tex")])
        self.textures = {}
        self.uploaded_bytes = 0

    def draw(self, docs, width, height):
        gl, ctx = self.gl, self.ctx
        live = set()
        ctx.disable(gl.DEPTH_TEST)
        ctx.enable(gl.BLEND)
        prev = (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)  # engine default
        ctx.blend_func = (gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
        try:
            for doc in docs:
                live.add(doc)
                if not doc.visible:
                    continue
                doc.resize(width, height)
                surf = doc.render()
                tex = self.textures.get(doc)
                masks = surf.get_masks()
                raw = surf.get_bytesize() == 4 and masks[3] == 0xFF000000 and masks[0] in (0xFF0000, 0xFF) \
                    and surf.get_pitch() == width * 4
                if tex is None or tex.size != (width, height):
                    if tex is not None:
                        tex.release()
                    tex = self.textures[doc] = ctx.texture((width, height), 4)
                    tex.filter = (gl.NEAREST, gl.NEAREST)
                    tex.repeat_x = tex.repeat_y = False
                    doc.uploads = [surf.get_rect()]
                for r in doc.uploads:
                    if r.w == width and r.h == height:
                        part = surf
                    else:
                        part = surf.subsurface(r)
                        if raw:
                            part = part.copy()
                    data = part.get_buffer().raw if raw else pygame.image.tobytes(part, "RGBA")
                    tex.write(data, viewport=(r.x, r.y, r.w, r.h))
                    self.uploaded_bytes += len(data)
                doc.uploads = []
                if doc.bounds is not None:
                    bx, by, bw, bh = doc.bounds
                    ctx.scissor = (bx, height - by - bh, bw, bh)
                    self.prog["swizzle"].value = 1.0 if raw and masks[0] == 0xFF0000 else 0.0
                    tex.use(location=0)
                    self.vao.render(gl.TRIANGLES)
        finally:
            ctx.scissor = None
            ctx.blend_func = prev
            ctx.enable(gl.DEPTH_TEST)
        if len(self.textures) > len(live):
            for d in [d for d in self.textures if d not in live]:
                self.textures.pop(d).release()

    def release(self):
        for t in self.textures.values():
            t.release()
        self.textures.clear()
        self.vao.release()
        self.prog.release()
