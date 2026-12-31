"""Helpers for base color textures: decoding, model atlases and generated UVs."""
import hashlib
import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

MAX_ATLAS_SIZE = 4096
_PAD = 8


def image_key(arr) -> str:
    a = np.ascontiguousarray(np.asarray(arr))
    h = hashlib.blake2b(digest_size=12)
    h.update(repr((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


class ModelTexture(np.ndarray):
    """RGBA float texture loaded from a model file.

    Rows are stored bottom-up, matching OpenGL UVs (v = 0 at the bottom).
    tint holds the per-vertex colors the GPU multiplies with the texture.
    The mesh itself keeps colors baked from the texture for CPU-side users.
    """

    def __new__(cls, pixels, tint=None, key=None):
        obj = np.ascontiguousarray(pixels, dtype=np.float32).view(cls)
        obj.tint = tint
        obj.key = key or image_key(obj)
        return obj

    def __array_finalize__(self, obj):
        self.tint = getattr(obj, "tint", None)
        self.key = getattr(obj, "key", None)

    def __reduce__(self):
        state = np.ndarray.__reduce__(self)
        return state[0], state[1], state[2] + (self.tint, self.key)

    def __setstate__(self, state):
        self.tint, self.key = state[-2], state[-1]
        np.ndarray.__setstate__(self, state[:-2])


def to_rgba8(image) -> np.ndarray:
    """Convert a PIL image or array (gray, RGB, RGBA; uint8 or 0..1 float) to HxWx4 uint8."""
    if hasattr(image, "convert") and hasattr(image, "mode"):
        return np.array(image.convert("RGBA"), dtype=np.uint8)
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or a.size == 0:
        raise ValueError(f"Texture image must be HxW, HxWx3 or HxWx4, got shape {np.shape(image)}.")
    if a.dtype != np.uint8:
        f = a.astype(np.float32)
        if np.issubdtype(a.dtype, np.floating) and f.max() <= 1.0:
            f = f * 255.0
        a = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    c = a.shape[2]
    if c == 4:
        return a
    out = np.full(a.shape[:2] + (4,), 255, dtype=np.uint8)
    if c == 3:
        out[..., :3] = a
    else:
        out[..., :3] = a[..., :1]
        if c == 2:
            out[..., 3] = a[..., 1]
    return out


def resolve_texture_path(path, roots: Sequence = ()) -> str:
    path = os.fspath(path)
    if os.path.isabs(path) or os.path.exists(path):
        return path
    candidates = [os.path.join(str(r), path) for r in roots if r]
    norm = path.replace(os.sep, "/")
    try:
        from engine.resources import Resources
        assets = str(Resources.get_assets_path())
        candidates.append(os.path.join(os.path.dirname(assets), path))
        candidates.append(os.path.join(assets, norm[7:] if norm.startswith("assets/") else path))
    except Exception:
        from engine.log import log_ignored
        log_ignored("textures: asset path lookup failed")
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return path


def load_rgba8(source, roots: Sequence = ()) -> np.ndarray:
    """Load a texture from a file path, PIL image or array. Row 0 is the top."""
    if isinstance(source, (str, os.PathLike)):
        from PIL import Image
        path = resolve_texture_path(source, roots)
        if not os.path.exists(path):
            raise FileNotFoundError(2, f"Texture file not found: {source}", str(source))
        with Image.open(path) as im:
            return to_rgba8(im)
    return to_rgba8(source)


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    return np.array(Image.fromarray(img).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def build_model_texture(parts: List[Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]]):
    """Combine per-part textures into one texture for a single draw call.

    Each part is (image HxWx4 uint8 top-down or None, uvs Nx2 bottom-up or None,
    colors Nx4 float). Returns (ModelTexture, uvs Nx2) or None when the parts
    have no texture or can't share an atlas (tiled UVs with several textures).
    """
    images, keys, index = [], {}, []
    for img, uv, _ in parts:
        if img is None or uv is None:
            index.append(None)
            continue
        k = image_key(img)
        if k not in keys:
            keys[k] = len(images)
            images.append(img)
        index.append(keys[k])
    if not images:
        return None
    tints = np.vstack([np.asarray(c, dtype=np.float32) for _, _, c in parts])

    if len(images) == 1 and all(i is not None for i in index):
        pixels = images[0][::-1].astype(np.float32) / 255.0
        return ModelTexture(pixels, tints), np.vstack([uv for _, uv, _ in parts]).astype(np.float32)

    for (img, uv, _), i in zip(parts, index):
        if i is not None and len(uv) and (uv.min() < -0.01 or uv.max() > 1.01):
            return None
    white = len(images)
    count = white + (1 if any(i is None for i in index) else 0)
    grid = int(math.ceil(math.sqrt(count)))
    biggest = max(max(im.shape[:2]) for im in images)
    cell = int(min(max(biggest, 16), MAX_ATLAS_SIZE // grid - 2 * _PAD))
    step = cell + 2 * _PAD
    size = step * grid
    atlas = np.full((size, size, 4), 255, dtype=np.uint8)
    origins = []
    for n in range(count):
        x, y = (n % grid) * step, (n // grid) * step
        origins.append((x + _PAD, y + _PAD))
        if n < white:
            tile = _resize(images[n], cell)[::-1]
            atlas[y:y + step, x:x + step] = np.pad(tile, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode="edge")
    uvs = []
    for (img, uv, c), i in zip(parts, index):
        if i is None:
            ox, oy = origins[white]
            uvs.append(np.tile([(ox + cell / 2) / size, (oy + cell / 2) / size], (len(c), 1)))
        else:
            ox, oy = origins[i]
            uvs.append((np.clip(uv, 0.0, 1.0) * cell + (ox, oy)) / size)
    return ModelTexture(atlas.astype(np.float32) / 255.0, tints), np.vstack(uvs).astype(np.float32)


def generate_uvs(flat_vertices, flat_normals, spherical: bool = False) -> np.ndarray:
    """UVs for flattened triangles of a mesh that has none."""
    v = np.asarray(flat_vertices, dtype=np.float32)
    if len(v) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if spherical:
        d = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        u = np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi) + 0.5
        w = np.arcsin(np.clip(d[:, 1], -1, 1)) / np.pi + 0.5
        tri = u.reshape(-1, 3)
        seam = (tri.max(axis=1) - tri.min(axis=1)) > 0.5
        tri[seam] = np.where(tri[seam] < 0.5, tri[seam] + 1.0, tri[seam])
        return np.stack([tri.reshape(-1), w], axis=1).astype(np.float32)
    lo, hi = v.min(axis=0), v.max(axis=0)
    p = (v - lo) / np.maximum(hi - lo, 1e-8)
    n = np.asarray(flat_normals, dtype=np.float32)
    axis = np.abs(n).argmax(axis=1)
    uv = np.empty((len(v), 2), dtype=np.float32)
    x, y, z = axis == 0, axis == 1, axis == 2
    uv[x] = np.stack([np.where(n[x, 0] > 0, 1 - p[x, 2], p[x, 2]), p[x, 1]], axis=1)
    uv[y] = np.stack([p[y, 0], np.where(n[y, 1] > 0, 1 - p[y, 2], p[y, 2])], axis=1)
    uv[z] = np.stack([np.where(n[z, 2] > 0, p[z, 0], 1 - p[z, 0]), p[z, 1]], axis=1)
    return uv
