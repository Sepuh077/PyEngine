
"""Loader for skinned glTF 2.0 / GLB models.

Reads the node hierarchy, skins (joints + inverse bind matrices), mesh
primitives with JOINTS_0 / WEIGHTS_0 and animation clips.  The result is a
SkinnedModel, a read-only asset shared by any number of
engine.d3.skinned.SkinnedMesh3D instances.

Only numpy and the standard library are required; Pillow is used to
decode embedded textures when available.
"""

from __future__ import annotations

import base64
import io
import json
import os
import struct
from typing import Dict, List, Optional, Tuple
from urllib.parse import unquote

import numpy as np

from .skeleton import (
    AnimationChannel,
    SkeletalClip,
    Skeleton,
    Skin,
    SkinnedPrimitive,
    matrix_to_trs,
)

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942


class GltfError(ValueError):
    """Raised when a glTF / GLB file cannot be read."""


class _Document:
    """Raw glTF document: JSON plus binary buffers."""

    def __init__(self, path: str):
        self.path = path
        from engine.errors import open_hinted
        with open_hinted(path, "Model file", (".glb", ".gltf"), mode="rb") as fh:
            data = fh.read()
        base_dir = os.path.dirname(os.path.abspath(path))
        bin_chunk = None
        if data[:4] == _GLB_MAGIC:
            if len(data) < 12:
                raise GltfError(f"{path}: truncated GLB header")
            _magic, version, length = struct.unpack_from("<4sII", data, 0)
            if version != 2:
                raise GltfError(f"{path}: only glTF 2.0 is supported (got {version})")
            offset = 12
            js = None
            while offset + 8 <= min(length, len(data)):
                clen, ctype = struct.unpack_from("<II", data, offset)
                chunk = data[offset + 8: offset + 8 + clen]
                if ctype == _CHUNK_JSON:
                    js = json.loads(chunk.decode("utf-8"))
                elif ctype == _CHUNK_BIN and bin_chunk is None:
                    bin_chunk = chunk
                offset += 8 + clen
            if js is None:
                raise GltfError(f"{path}: GLB has no JSON chunk")
            self.json = js
        else:
            try:
                self.json = json.loads(data.decode("utf-8"))
            except Exception as exc:
                raise GltfError(f"{path}: not a glTF or GLB file") from exc

        self.buffers: List[bytes] = []
        for i, buf in enumerate(self.json.get("buffers", [])):
            uri = buf.get("uri")
            if uri is None:
                if bin_chunk is None:
                    raise GltfError(f"{path}: buffer {i} has no data")
                self.buffers.append(bin_chunk)
            else:
                self.buffers.append(self._read_uri(uri, base_dir))
        self.base_dir = base_dir
        self._accessor_cache: Dict[int, np.ndarray] = {}
        self._image_cache: Dict[int, Optional[np.ndarray]] = {}

    def _read_uri(self, uri: str, base_dir: str) -> bytes:
        if uri.startswith("data:"):
            header, _, payload = uri.partition(",")
            if ";base64" in header:
                return base64.b64decode(payload)
            return unquote(payload).encode("latin-1")
        full = os.path.join(base_dir, unquote(uri))
        with open(full, "rb") as fh:
            return fh.read()

    def buffer_view_bytes(self, index: int) -> bytes:
        view = self.json["bufferViews"][index]
        buf = self.buffers[view.get("buffer", 0)]
        start = view.get("byteOffset", 0)
        return buf[start: start + view["byteLength"]]

    def accessor(self, index: int) -> np.ndarray:
        cached = self._accessor_cache.get(index)
        if cached is not None:
            return cached
        acc = self.json["accessors"][index]
        dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]]).newbyteorder("<")
        ncomp = _TYPE_COUNTS[acc["type"]]
        count = int(acc["count"])
        normalized = bool(acc.get("normalized", False))
        item = dtype.itemsize * ncomp

        if "bufferView" in acc:
            view = self.json["bufferViews"][acc["bufferView"]]
            buf = self.buffers[view.get("buffer", 0)]
            offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = view.get("byteStride", 0) or item
            if stride == item:
                arr = np.frombuffer(buf, dtype=dtype, count=count * ncomp, offset=offset).reshape(count, ncomp)
            else:
                raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (count - 1) + item, offset=offset)
                rows = np.lib.stride_tricks.as_strided(raw, shape=(count, item), strides=(stride, 1))
                arr = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=dtype).reshape(count, ncomp)
            arr = np.array(arr)
        else:
            arr = np.zeros((count, ncomp), dtype=dtype)

        sparse = acc.get("sparse")
        if sparse:
            arr = arr.copy()
            idx_info = sparse["indices"]
            val_info = sparse["values"]
            n = int(sparse["count"])
            idx_dt = np.dtype(_COMPONENT_DTYPES[idx_info["componentType"]]).newbyteorder("<")
            iv = self.json["bufferViews"][idx_info["bufferView"]]
            idx = np.frombuffer(self.buffers[iv.get("buffer", 0)], dtype=idx_dt, count=n,
                                offset=iv.get("byteOffset", 0) + idx_info.get("byteOffset", 0))
            vv = self.json["bufferViews"][val_info["bufferView"]]
            vals = np.frombuffer(self.buffers[vv.get("buffer", 0)], dtype=dtype, count=n * ncomp,
                                 offset=vv.get("byteOffset", 0) + val_info.get("byteOffset", 0)).reshape(n, ncomp)
            arr[idx.astype(np.intp)] = vals

        if normalized:
            if dtype.kind == "u":
                arr = arr.astype(np.float64) / float(np.iinfo(dtype).max)
            elif dtype.kind == "i":
                arr = np.maximum(arr.astype(np.float64) / float(np.iinfo(dtype).max), -1.0)
        self._accessor_cache[index] = arr
        return arr

    def image(self, index: int) -> Optional[np.ndarray]:
        if index in self._image_cache:
            return self._image_cache[index]
        img = self.json["images"][index]
        result = None
        try:
            from PIL import Image
            if "bufferView" in img:
                raw = self.buffer_view_bytes(img["bufferView"])
            else:
                raw = self._read_uri(img["uri"], self.base_dir)
            with Image.open(io.BytesIO(raw)) as im:
                result = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
        except Exception:
            result = None
        self._image_cache[index] = result
        return result

    def material_color(self, index: Optional[int]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        factor = np.ones(4, dtype=np.float32)
        texture = None
        if index is None:
            return factor, texture
        mat = self.json.get("materials", [])[index]
        pbr = mat.get("pbrMetallicRoughness", {})
        if "baseColorFactor" in pbr:
            factor = np.asarray(pbr["baseColorFactor"], dtype=np.float32)
        tex = pbr.get("baseColorTexture")
        if tex is not None:
            textures = self.json.get("textures", [])
            src = textures[tex["index"]].get("source")
            if src is not None:
                texture = self.image(src)
        return factor, texture


class SkinnedModel:
    """A loaded skinned glTF model: skeleton, skins, primitives and clips.

    Attributes:
        skeleton: The node hierarchy (Skeleton).
        skins: List of Skin.
        primitives: List of SkinnedPrimitive.
        clips: {name: SkeletalClip} in file order.
    """

    def __init__(self, skeleton: Skeleton, skins: List[Skin], primitives: List[SkinnedPrimitive],
                 clips: Dict[str, SkeletalClip], source: str = ""):
        self.skeleton = skeleton
        self.skins = skins
        self.primitives = primitives
        self.clips = clips
        self.source = source

    @property
    def clip_names(self) -> List[str]:
        return list(self.clips.keys())

    def clip(self, name: str) -> SkeletalClip:
        try:
            return self.clips[name]
        except KeyError:
            lowered = {k.lower(): k for k in self.clips}
            key = lowered.get(str(name).lower())
            if key is None:
                from engine.errors import LookupMessage, did_you_mean
                raise LookupMessage(f"No clip named {name!r}.{did_you_mean(name, self.clips)} "
                                    f"Available: {', '.join(self.clips) or '(this model has no clips)'}") from None
            return self.clips[key]

    def has_clip(self, name: str) -> bool:
        try:
            self.clip(name)
            return True
        except KeyError:
            return False

    def add_clips_from(self, other: "SkinnedModel", rename: Optional[Dict[str, str]] = None,
                       overwrite: bool = True) -> List[str]:
        """Import clips from another model, matching channels by node name.

        Returns the names of the imported clips.
        """
        imported = []
        for name, clip in other.clips.items():
            target_name = (rename or {}).get(name, name)
            if target_name in self.clips and not overwrite:
                continue
            channels = []
            for ch in clip.channels:
                node = self.skeleton.index_of(other.skeleton.names[ch.node])
                if node is None:
                    continue
                channels.append(AnimationChannel(node, ch.path, ch.times, ch.values, ch.interpolation))
            if not channels:
                continue
            self.clips[target_name] = SkeletalClip(target_name, channels, clip.duration)
            imported.append(target_name)
        return imported

    @classmethod
    def from_file(cls, path: str, *, include_unskinned: bool = True) -> "SkinnedModel":
        return load_skinned_model(path, include_unskinned=include_unskinned)


def _node_trs(node: dict):
    if "matrix" in node:
        m = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T  # column-major -> row-major
        return matrix_to_trs(m)
    t = np.asarray(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    r = np.asarray(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.asarray(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    return t, r, s


def _sample_texture(texture: np.ndarray, uv: np.ndarray) -> np.ndarray:
    h, w = texture.shape[:2]
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    xs = np.clip((u * w).astype(np.intp), 0, w - 1)
    ys = np.clip((v * h).astype(np.intp), 0, h - 1)
    return texture[ys, xs]


def load_skinned_model(path: str, *, include_unskinned: bool = True) -> SkinnedModel:
    """Load a glTF / GLB file containing a skeleton and skinned meshes."""
    doc = _Document(str(path))
    js = doc.json
    nodes = js.get("nodes", [])
    n = len(nodes)
    names = [str(nd.get("name", f"node_{i}")) for i, nd in enumerate(nodes)]
    parents = [-1] * n
    for i, nd in enumerate(nodes):
        for child in nd.get("children", []):
            parents[child] = i
    rest_t = np.zeros((n, 3))
    rest_r = np.zeros((n, 4))
    rest_s = np.ones((n, 3))
    for i, nd in enumerate(nodes):
        t, r, s = _node_trs(nd)
        rest_t[i] = t
        rest_r[i] = r
        rest_s[i] = s
    skeleton = Skeleton(names, parents, rest_t, rest_r, rest_s)

    skins: List[Skin] = []
    for si, sk in enumerate(js.get("skins", [])):
        joints = np.asarray(sk.get("joints", []), dtype=np.int32)
        if "inverseBindMatrices" in sk:
            ibm = doc.accessor(sk["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4)
            ibm = np.transpose(ibm, (0, 2, 1)).copy()
        else:
            ibm = np.tile(np.eye(4), (len(joints), 1, 1))
        skins.append(Skin(name=str(sk.get("name", f"skin_{si}")), joints=joints, inverse_bind=ibm,
                          skeleton_root=sk.get("skeleton")))

    scenes = js.get("scenes", [])
    if scenes:
        roots = list(scenes[js.get("scene", 0)].get("nodes", []))
    else:
        roots = [i for i in range(n) if parents[i] < 0]
    skeleton.roots = roots

    primitives: List[SkinnedPrimitive] = []
    prepared: dict = {}
    meshes = js.get("meshes", [])
    for ni, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        skin_index = nd.get("skin")
        if skin_index is None and not include_unskinned:
            continue
        mesh = meshes[nd["mesh"]]
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            positions = doc.accessor(attrs["POSITION"]).astype(np.float64)
            count = len(positions)
            normals = doc.accessor(attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
            uvs = doc.accessor(attrs["TEXCOORD_0"]).astype(np.float64) if "TEXCOORD_0" in attrs else None
            if "indices" in prim:
                indices = doc.accessor(prim["indices"]).astype(np.int64).reshape(-1)
            else:
                indices = np.arange(count, dtype=np.int64)
            faces = indices[: (len(indices) // 3) * 3].reshape(-1, 3)

            factor, texture = doc.material_color(prim.get("material"))
            colors = np.tile(factor, (count, 1)).astype(np.float64)
            if "COLOR_0" in attrs:
                c0 = doc.accessor(attrs["COLOR_0"]).astype(np.float64)
                if c0.shape[1] == 3:
                    c0 = np.hstack([c0, np.ones((count, 1))])
                colors *= c0
            base_colors = None
            if texture is not None and uvs is not None:
                base_colors = colors.astype(np.float32)
                colors *= _sample_texture(texture, uvs)

            joints = None
            weights = None
            if skin_index is not None and "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                joints = doc.accessor(attrs["JOINTS_0"]).astype(np.int64)
                weights = doc.accessor(attrs["WEIGHTS_0"]).astype(np.float64)
                if "JOINTS_1" in attrs and "WEIGHTS_1" in attrs:
                    joints = np.hstack([joints, doc.accessor(attrs["JOINTS_1"]).astype(np.int64)])
                    weights = np.hstack([weights, doc.accessor(attrs["WEIGHTS_1"]).astype(np.float64)])
                total = weights.sum(axis=1, keepdims=True)
                weights = np.where(total > 1e-8, weights / np.maximum(total, 1e-8), 0.0)
                # Unweighted vertices fall back to joint 0.
                zero = total[:, 0] <= 1e-8
                weights[zero, 0] = 1.0
            else:
                skin_index = None

            if normals is None:
                normals = _face_normals(positions, faces)

            primitives.append(SkinnedPrimitive(
                name=str(mesh.get("name", names[ni])),
                node=ni,
                skin=skin_index,
                positions=positions,
                normals=normals,
                uvs=uvs if uvs is not None else np.zeros((count, 2)),
                colors=colors.astype(np.float32),
                faces=faces.astype(np.int64),
                joints=joints,
                weights=weights,
            ))
            if base_colors is not None:
                mat = js["materials"][prim["material"]]
                mode = str(mat.get("alphaMode", "OPAQUE")).upper()
                key = (id(texture), mode, mat.get("alphaCutoff", 0.5))
                if key not in prepared:
                    img = np.clip(np.rint(texture * 255.0), 0, 255).astype(np.uint8)
                    if mode == "MASK":
                        img[..., 3] = np.where(img[..., 3] >= float(key[2]) * 255.0, 255, 0)
                    elif mode != "BLEND":
                        img[..., 3] = 255
                    prepared[key] = img
                primitives[-1].texture = prepared[key]
                primitives[-1].base_colors = base_colors

    clips: Dict[str, SkeletalClip] = {}
    for ai, anim in enumerate(js.get("animations", [])):
        name = str(anim.get("name") or f"clip_{ai}")
        if name in clips:
            name = f"{name}_{ai}"
        channels: List[AnimationChannel] = []
        duration = 0.0
        samplers = anim.get("samplers", [])
        for ch in anim.get("channels", []):
            target = ch.get("target", {})
            path_name = target.get("path")
            if "node" not in target or path_name not in ("translation", "rotation", "scale"):
                continue
            sampler = samplers[ch["sampler"]]
            times = doc.accessor(sampler["input"]).astype(np.float64).reshape(-1)
            values = doc.accessor(sampler["output"]).astype(np.float64)
            interp = str(sampler.get("interpolation", "LINEAR")).upper()
            if len(times) == 0:
                continue
            duration = max(duration, float(times[-1]))
            channels.append(AnimationChannel(int(target["node"]), path_name, times, values, interp))
        if channels:
            clips[name] = SkeletalClip(name, channels, duration)

    return SkinnedModel(skeleton, skins, primitives, clips, source=str(path))


def _face_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions)
    if len(faces):
        a, b, c = positions[faces[:, 0]], positions[faces[:, 1]], positions[faces[:, 2]]
        fn = np.cross(b - a, c - a)
        for k in range(3):
            np.add.at(normals, faces[:, k], fn)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-12)


__all__ = ["SkinnedModel", "load_skinned_model", "GltfError"]
