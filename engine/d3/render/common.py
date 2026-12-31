"""Shared renderer data types and helpers."""
import os
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
import moderngl
from engine.d3.object3d import Object3D
from engine.graphics import UnlitMaterial, SpecularMaterial, EmissiveMaterial, PBRMaterial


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
        _map_key(getattr(mat, 'normal_map', None)),
        _map_key(getattr(mat, 'mra_map', None)),
        float(getattr(mat, 'normal_scale', 1.0)),
    )


def _map_key(source):
    if source is None:
        return None
    return os.fspath(source) if isinstance(source, (str, os.PathLike)) else id(source)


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
