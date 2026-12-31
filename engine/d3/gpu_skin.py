"""GPU linear-blend skinning through transform feedback.

The skinned result is written back into the object's ordinary interleaved
vertex buffer, so the colour and shadow passes draw skinned meshes exactly as
before. When transform feedback is unavailable the caller falls back to CPU
skinning.
"""

from __future__ import annotations

import os
import weakref

import moderngl
import numpy as np

from engine.log import log_ignored

_SKIN_VERTEX = """
#version 330 core
in vec3 in_position;
in vec3 in_normal;
in vec4 in_color;
in vec2 in_uv;
in vec4 in_joints;
in vec4 in_weights;

uniform sampler2D bones;
uniform int bone_width;

out vec3 o_pos;
out vec3 o_nrm;
out vec4 o_col;
out vec2 o_uv;

void main() {
    vec3 p = vec3(0.0);
    vec3 n = vec3(0.0);
    vec4 v = vec4(in_position, 1.0);
    for (int k = 0; k < 4; k++) {
        float w = in_weights[k];
        int j = int(in_joints[k] + 0.5);
        int x = (j * 3) % bone_width;
        int y = (j * 3) / bone_width;
        vec4 r0 = texelFetch(bones, ivec2(x, y), 0);
        vec4 r1 = texelFetch(bones, ivec2(x + 1, y), 0);
        vec4 r2 = texelFetch(bones, ivec2(x + 2, y), 0);
        p += w * vec3(dot(r0, v), dot(r1, v), dot(r2, v));
        n += w * vec3(dot(r0.xyz, in_normal), dot(r1.xyz, in_normal), dot(r2.xyz, in_normal));
    }
    float len_n = length(n);
    o_pos = p;
    o_nrm = len_n > 1e-12 ? n / len_n : n;
    o_col = in_color;
    o_uv = in_uv;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
"""

_PROGRAMS = weakref.WeakKeyDictionary()
_UNSUPPORTED = weakref.WeakKeyDictionary()

# Texture unit used for the bone palette. Kept away from unit 0 so the
# colour pass's usual material textures are not disturbed.
_BONE_UNIT = 7


def _env_backend() -> str:
    value = os.environ.get("PYENGINE_SKINNING", "auto").strip().lower()
    if value in ("cpu", "gpu", "auto"):
        return value
    return "auto"


_DEFAULT_BACKEND = [_env_backend()]


def set_default_skinning(backend: str) -> None:
    """Choose the default skinning backend: "auto", "gpu" or "cpu"."""
    backend = str(backend).strip().lower()
    if backend not in ("auto", "gpu", "cpu"):
        raise ValueError(f"Unknown skinning backend {backend!r}")
    _DEFAULT_BACKEND[0] = backend


def default_skinning() -> str:
    return _DEFAULT_BACKEND[0]


def gpu_skinning_supported(ctx) -> bool:
    """True when *ctx* can run the transform-feedback skinning pass."""
    if ctx is None:
        return False
    if ctx in _UNSUPPORTED:
        return False
    try:
        if int(getattr(ctx, "version_code", 0)) < 330:
            _UNSUPPORTED[ctx] = True
            return False
        skin_program(ctx)
        return True
    except Exception:
        try:
            _UNSUPPORTED[ctx] = True
        except TypeError:
            pass
        return False


def skin_program(ctx):
    prog = _PROGRAMS.get(ctx)
    if prog is None:
        prog = ctx.program(
            vertex_shader=_SKIN_VERTEX,
            varyings=("o_pos", "o_nrm", "o_col", "o_uv"),
            varyings_capture_mode="interleaved",
        )
        _PROGRAMS[ctx] = prog
    return prog


def pack_palette(matrices: np.ndarray) -> np.ndarray:
    """(B, 4, 4) column-vector matrices -> (B, 3, 4) rows for the bone texture."""
    m = np.asarray(matrices, dtype=np.float32)
    return np.ascontiguousarray(m[:, :3, :4])


class GpuSkin:
    """Per-instance GPU skinning resources."""

    def __init__(self, ctx, mesh_obj):
        self.ctx = ctx
        self.prog = skin_program(ctx)
        corners = mesh_obj._corners
        n = len(corners)
        src = np.zeros((n, 20), dtype=np.float32)
        src[:, 0:3] = mesh_obj._skin_bind_pos[corners]
        src[:, 3:6] = mesh_obj._skin_bind_nrm[corners]
        src[:, 6:10] = mesh_obj._skin_colors[corners]
        src[:, 10:12] = mesh_obj._skin_uvs[corners]
        src[:, 12:16] = mesh_obj._skin_joints[corners]
        src[:, 16:20] = mesh_obj._skin_weights[corners]
        self.src = ctx.buffer(src.tobytes())
        self.vao = ctx.vertex_array(
            self.prog,
            [(self.src, "3f 3f 4f 2f 4f 4f", "in_position", "in_normal", "in_color", "in_uv", "in_joints", "in_weights")],
        )
        self.count = n
        bones = int(mesh_obj._skin_bone_count)
        # Three RGBA texels per bone, packed across a row of width 3 * bones_per_row.
        per_row = 64
        rows = max(1, (bones + per_row - 1) // per_row)
        self.width = per_row * 3
        self.rows = rows
        self.palette = np.zeros((rows, per_row * 3, 4), dtype=np.float32)
        self.tex = ctx.texture((self.width, rows), 4, dtype="f4")
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.bones = bones
        self.per_row = per_row
        self.runs = 0

    def run(self, palette_rows: np.ndarray, dst) -> None:
        pal = self.palette
        pal.fill(0.0)
        flat = pal.reshape(-1, 3, 4)
        count = min(len(palette_rows), len(flat))
        flat[:count] = palette_rows[:count]
        self.tex.write(pal.tobytes())
        prog = self.prog
        prog["bones"].value = _BONE_UNIT
        prog["bone_width"].value = self.width
        self.tex.use(_BONE_UNIT)
        self.vao.transform(dst, mode=moderngl.POINTS, vertices=self.count)
        self.runs += 1

    def release(self) -> None:
        for name in ("vao", "src", "tex"):
            obj = getattr(self, name, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    log_ignored("gpu_skin: release")
                setattr(self, name, None)
