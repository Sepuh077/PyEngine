"""Skinned mesh component for skeletal animation."""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import numpy as np
import trimesh

from engine.component import Time
from engine.d3.object3d import Object3D, _resolve_model_path
from engine.animation.gltf_skinned import SkinnedModel, load_skinned_model
from engine.animation.skeleton import SkeletalPlayer, skin_normals, skin_positions, transform_points
from engine.log import log_ignored

_MODEL_CACHE: Dict[str, SkinnedModel] = {}
_INSTANCE_COUNTER = [0]

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "characters")


def load_shared_model(path: str) -> SkinnedModel:
    """Load a skinned model once and share it between instances."""
    resolved = os.path.abspath(_resolve_model_path(str(path)))
    model = _MODEL_CACHE.get(resolved)
    if model is None:
        model = load_skinned_model(resolved)
        _MODEL_CACHE[resolved] = model
    return model


def character_asset(name: str) -> str:
    """Path of a bundled skinned character model."""
    path = os.path.join(ASSET_DIR, name)
    if not os.path.exists(path) and os.path.isdir(ASSET_DIR):
        from engine import errors as _err
        models = sorted(f for f in os.listdir(ASSET_DIR) if f.lower().endswith((".glb", ".gltf")))
        _err.warn(_err.unknown("bundled character", name, models), "assets")
    return path


def _model_texture(model):
    """Shared GPU texture and UVs for a skinned model, or None."""
    if hasattr(model, "_gpu_texture"):
        return model._gpu_texture
    from engine.graphics.textures import build_model_texture
    parts = []
    for prim in model.primitives:
        tex = getattr(prim, "texture", None)
        if tex is None:
            parts.append((None, None, prim.colors))
        else:
            uv = np.array(prim.uvs, dtype=np.float32)
            uv[:, 1] = 1.0 - uv[:, 1]  # glTF v points down
            parts.append((tex, uv, prim.base_colors))
    model._gpu_texture = build_model_texture(parts) if parts else None
    return model._gpu_texture


class SkinnedMesh3D(Object3D):
    """A renderable skinned mesh with skeletal clip playback.

    Geometry is deformed with linear-blend skinning on the GPU through
    transform feedback when the renderer has a capable context, and on the
    CPU otherwise. The result goes into this instance's own vertex buffer, so
    every instance can show a different pose and the colour and shadow passes
    draw the skinned pose.

    Args:
        filename: glTF / GLB file with a skin and animation clips.
        model: An already loaded SkinnedModel.
        height: If given, the model is scaled so its rest-pose height is
            this many units and its feet sit on y = 0.
        autoplay: Clip to start with. "auto" picks Idle when present,
            otherwise the first clip. None keeps the rest pose.
        fade: Default crossfade time in seconds.
    """

    _skinned_dynamic = True

    def __init__(
        self,
        filename: Optional[str] = None,
        *,
        model: Optional[SkinnedModel] = None,
        height: Optional[float] = None,
        autoplay: Optional[str] = "auto",
        fade: float = 0.2,
        color=None,
        cast_shadows: bool = True,
        receive_shadows: bool = True,
        skinning: str = "auto",
    ):
        super().__init__(None, color=color, cast_shadows=cast_shadows, receive_shadows=True)
        self.cast_shadows = cast_shadows
        self.receive_shadows = receive_shadows
        self.height = height
        self.default_fade = float(fade)
        self.autoplay = autoplay
        self.animation_speed = 1.0
        self.model_asset = None
        self.player = None
        self._skin_ready = False
        self._last_clock = None
        self._animator_driver = None
        self._skin_version = 0
        self._uploaded_version = -1
        self.skinning = skinning
        self._skin_ctx = None
        self._gpu_skin = None
        self._gpu_skin_failed = False
        self._gpu_skin_version = -1
        self._gpu_skin_dst = None
        self._cpu_version = -1
        self._skin_backend = "cpu"
        self._skin_gpu_runs = 0
        _INSTANCE_COUNTER[0] += 1
        self._instance_id = _INSTANCE_COUNTER[0]
        if model is not None:
            self.set_model(model)
        elif filename:
            self.load(filename)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def load(self, filename: str):
        path = _resolve_model_path(str(filename))
        model = load_shared_model(path)
        self._source_type = "file"
        self._source_path = str(filename)
        self._primitive_type = None
        self._primitive_params = {}
        self.set_model(model)

    def set_model(self, model: SkinnedModel) -> None:
        self.model_asset = model
        self.player = SkeletalPlayer(model)
        self._build_geometry()
        clip = self.autoplay
        if clip == "auto":
            names = model.clip_names
            clip = None
            for candidate in ("Idle", "idle", "Survey", "Walk"):
                if model.has_clip(candidate):
                    clip = model.clip(candidate).name
                    break
            if clip is None and names:
                clip = names[0]
        if clip:
            self.player.play(clip, fade=0.0)
        self._skin_version += 1
        self._deform()
        self._source_type = "skinned"

    def _after_deserialize(self) -> None:
        super()._after_deserialize()
        path = getattr(self, "_source_path", None)
        if path and getattr(self, "model_asset", None) is None:
            if not hasattr(self, "height"):
                self.height = None
            self.load(path)

    def _build_geometry(self) -> None:
        model = self.model_asset
        positions, normals, colors, uvs, faces = [], [], [], [], []
        offset = 0
        self._parts = []
        for prim in model.primitives:
            n = len(prim.positions)
            self._parts.append((offset, n, prim))
            positions.append(prim.positions)
            normals.append(prim.normals)
            colors.append(prim.colors)
            uvs.append(prim.uvs)
            faces.append(prim.faces + offset)
            offset += n
        if not positions:
            raise ValueError(f"{model.source}: model has no triangle geometry")
        self._bind_positions = np.vstack(positions).astype(np.float64)
        self._bind_normals = np.vstack(normals).astype(np.float64)
        self._skin_colors = np.vstack(colors).astype(np.float32)
        self._skin_uvs = np.vstack(uvs).astype(np.float32)
        self._skin_faces = np.vstack(faces).astype(np.int64)
        self._corners = self._skin_faces.reshape(-1)

        # Model-space normalisation: feet on y = 0, centred, optional height.
        rest = self._deform_raw(model.skeleton.rest_pose())[0]
        lo = rest.min(axis=0)
        hi = rest.max(axis=0)
        scale = 1.0
        if self.height is not None and (hi[1] - lo[1]) > 1e-8:
            scale = float(self.height) / float(hi[1] - lo[1])
        center = np.array([(lo[0] + hi[0]) * 0.5, lo[1], (lo[2] + hi[2]) * 0.5])
        self._model_scale = scale
        self._model_offset = -center * scale
        self._skin_ready = True

        pos, nrm = self._deform_model()
        mesh = trimesh.Trimesh(vertices=pos, faces=self._skin_faces, vertex_normals=nrm, process=False)
        try:
            mesh.visual.vertex_colors = self._skin_colors
        except Exception:
            log_ignored("skinned: vertex colors")
        self._trimesh = mesh
        self._local_min = pos.min(axis=0)
        self._local_max = pos.max(axis=0)
        self._local_radius = float(np.linalg.norm(pos, axis=1).max()) * 1.35
        self._bounds_cache = None
        self._transform_dirty = True
        self._mesh_key = ("skinned", self._instance_id, os.path.basename(model.source))
        self._uses_texture = False
        self._texture_image = None
        self._gl_texture = None
        built = _model_texture(model)
        if built is not None:
            self._texture_image, self._skin_uvs = built
            self._skin_colors = built[0].tint
            self._uses_texture = True
        self._flat = np.zeros((len(self._corners), 12), dtype=np.float32)
        self._flat[:, 6:10] = self._skin_colors[self._corners]
        self._flat[:, 10:12] = self._skin_uvs[self._corners]
        self._write_flat(pos, nrm)
        self._cpu_version = self._skin_version
        self._build_gpu_layout()
        self._release_gpu_skin()
        self._expand_bounds()
        self._globals = model.skeleton.global_matrices(self.player.pose)

    def _deform_raw(self, pose):
        model = self.model_asset
        glob = model.skeleton.global_matrices(pose)
        palettes = [skin.palette(glob) for skin in model.skins]
        pos = np.empty_like(self._bind_positions)
        nrm = np.empty_like(self._bind_normals)
        for start, n, prim in self._parts:
            sl = slice(start, start + n)
            if prim.skinned:
                pal = palettes[prim.skin]
                pos[sl] = skin_positions(prim.positions, prim.joints, prim.weights, pal)
                nrm[sl] = skin_normals(prim.normals, prim.joints, prim.weights, pal)
            else:
                m = glob[prim.node]
                pos[sl] = transform_points(m, prim.positions)
                nn = prim.normals @ m[:3, :3].T
                ln = np.linalg.norm(nn, axis=1, keepdims=True)
                nrm[sl] = nn / np.maximum(ln, 1e-12)
        self._globals = glob
        return pos, nrm

    def _deform_model(self):
        pos, nrm = self._deform_raw(self.player.pose)
        s = self._model_scale
        pos = pos * s + self._model_offset
        self._skinned_positions = pos
        self._skinned_normals = nrm
        self._cpu_version = self._skin_version
        return pos, nrm

    def _build_gpu_layout(self) -> None:
        """Per-vertex joints and weights into one combined bone palette."""
        model = self.model_asset
        total = len(self._bind_positions)
        joints = np.zeros((total, 4), dtype=np.float32)
        weights = np.zeros((total, 4), dtype=np.float32)
        skin_offsets = []
        cursor = 0
        for skin in model.skins:
            skin_offsets.append(cursor)
            cursor += len(skin.joints)
        rigid = {}
        ok = True
        for start, n, prim in self._parts:
            sl = slice(start, start + n)
            if prim.skinned:
                pj = np.asarray(prim.joints)
                pw = np.asarray(prim.weights, dtype=np.float32)
                k = pj.shape[1] if pj.ndim == 2 else 0
                if k > 4:
                    ok = False
                    break
                joints[sl, :k] = pj + skin_offsets[int(prim.skin)]
                weights[sl, :k] = pw
            else:
                node = int(prim.node)
                slot = rigid.get(node)
                if slot is None:
                    slot = cursor
                    rigid[node] = slot
                    cursor += 1
                joints[sl, 0] = slot
                weights[sl, 0] = 1.0
        self._skin_bind_pos = self._bind_positions.astype(np.float32)
        self._skin_bind_nrm = self._bind_normals.astype(np.float32)
        self._skin_joints = joints
        self._skin_weights = weights
        self._skin_offsets = skin_offsets
        self._skin_rigid = sorted(rigid.items(), key=lambda kv: kv[1])
        self._skin_bone_count = max(1, cursor)
        self._skin_gpu_layout_ok = ok
        pal = np.zeros((self._skin_bone_count, 4, 4), dtype=np.float64)
        pal[:, 0, 0] = 1.0
        pal[:, 1, 1] = 1.0
        pal[:, 2, 2] = 1.0
        pal[:, 3, 3] = 1.0
        self._skin_palette = pal

    def _requested_backend(self) -> str:
        want = str(getattr(self, "skinning", "auto") or "auto").lower()
        if want == "auto":
            from engine.d3.gpu_skin import default_skinning
            want = default_skinning()
        return want

    @property
    def skinning_backend(self) -> str:
        """Backend that last deformed this mesh: "gpu" or "cpu"."""
        return getattr(self, "_skin_backend", "cpu")

    def _bind_skin_context(self, ctx) -> None:
        """Attach the renderer's GL context and prepare GPU skinning when possible."""
        if not getattr(self, "_skin_ready", False):
            return
        if getattr(self, "_skin_ctx", None) is ctx and (self._gpu_skin is not None or self._gpu_skin_failed):
            return
        if getattr(self, "_skin_ctx", None) is not ctx:
            self._release_gpu_skin()
            self._gpu_skin_failed = False
        self._skin_ctx = ctx
        if self._requested_backend() == "cpu" or not getattr(self, "_skin_gpu_layout_ok", False):
            self._gpu_skin_failed = True
            return
        try:
            from engine.d3.gpu_skin import GpuSkin, gpu_skinning_supported
            if not gpu_skinning_supported(ctx):
                self._gpu_skin_failed = True
                return
            self._gpu_skin = GpuSkin(ctx, self)
            self._gpu_skin_version = -1
            self._gpu_skin_dst = None
        except Exception:
            self._release_gpu_skin()
            self._gpu_skin_failed = True

    def _gpu_skin_enabled(self) -> bool:
        gpu = getattr(self, "_gpu_skin", None)
        return gpu is not None and self._requested_backend() != "cpu"

    def _release_gpu_skin(self) -> None:
        gpu = getattr(self, "_gpu_skin", None)
        if gpu is not None:
            gpu.release()
        self._gpu_skin = None
        self._gpu_skin_version = -1
        self._gpu_skin_dst = None

    def _skin_target(self):
        mesh = getattr(self, "_mesh", None)
        if mesh is not None and getattr(mesh, "vbo", None) is not None:
            return mesh.vbo
        return getattr(self, "_vbo", None)

    def _palette_matrix(self) -> np.ndarray:
        model = self.model_asset
        glob = model.skeleton.global_matrices(self.player.pose)
        self._globals = glob
        pal = self._skin_palette
        for skin, off in zip(model.skins, self._skin_offsets):
            pal[off: off + len(skin.joints)] = skin.palette(glob)
        for node, slot in self._skin_rigid:
            pal[slot] = glob[node]
        s = self._model_scale
        out = pal.copy()
        out[:, :3, :] *= s
        out[:, :3, 3] += self._model_offset[None, :]
        return out

    def _flush_gpu_skin(self) -> bool:
        """Deform this mesh on the GPU into its vertex buffer. Returns True if done."""
        if not getattr(self, "_skin_ready", False) or not self._gpu_skin_enabled():
            return False
        dst = self._skin_target()
        if dst is None:
            return False
        if self._gpu_skin_version == self._skin_version and self._gpu_skin_dst is dst:
            return True
        try:
            from engine.d3.gpu_skin import pack_palette
            self._gpu_skin.run(pack_palette(self._palette_matrix()), dst)
            self._gpu_skin_version = self._skin_version
            self._gpu_skin_dst = dst
            self._uploaded_version = self._skin_version
            self._skin_backend = "gpu"
            self._skin_gpu_runs += 1
            return True
        except Exception:
            self._release_gpu_skin()
            self._gpu_skin_failed = True
            self._skin_backend = "cpu"
            self._cpu_version = -1
            self._cpu_deform()
            return False

    def _release_gpu(self):
        self._release_gpu_skin()
        self._skin_ctx = None
        self._gpu_skin_failed = False
        super()._release_gpu()

    @property
    def skinned_positions(self) -> np.ndarray:
        """Current model-space skinned positions, computed on the CPU on demand."""
        if getattr(self, "_skin_ready", False) and getattr(self, "_cpu_version", -1) != self._skin_version:
            self._deform_model()
        return self._skinned_positions

    @skinned_positions.setter
    def skinned_positions(self, value):
        self._skinned_positions = value

    @property
    def skinned_normals(self) -> np.ndarray:
        if getattr(self, "_skin_ready", False) and getattr(self, "_cpu_version", -1) != self._skin_version:
            self._deform_model()
        return self._skinned_normals

    @skinned_normals.setter
    def skinned_normals(self, value):
        self._skinned_normals = value


    def _expand_bounds(self) -> None:
        model = self.model_asset
        radius = float(self._local_radius or 1.0)
        lo = np.array(self._local_min, dtype=np.float64)
        hi = np.array(self._local_max, dtype=np.float64)
        for clip in model.clips.values():
            for f in (0.0, 0.5):
                pose = clip.sample(model.skeleton, clip.duration * f, loop=False)
                p, _ = self._deform_raw(pose)
                p = p * self._model_scale + self._model_offset
                lo = np.minimum(lo, p.min(axis=0))
                hi = np.maximum(hi, p.min(axis=0) * 0 + p.max(axis=0))
                radius = max(radius, float(np.linalg.norm(p, axis=1).max()) * 1.15)
        self._local_min = lo
        self._local_max = hi
        self._local_radius = radius
        self._bounds_cache = None

    def _write_flat(self, pos, nrm) -> None:
        c = self._corners
        self._flat[:, 0:3] = pos[c]
        self._flat[:, 3:6] = nrm[c]

    def _deform(self) -> None:
        if not self._skin_ready:
            return
        if self._gpu_skin_enabled():
            # The renderer skins on the GPU before the colour and shadow passes.
            self._globals = self.model_asset.skeleton.global_matrices(self.player.pose)
            return
        self._cpu_deform()

    def _cpu_deform(self) -> None:
        if not self._skin_ready:
            return
        if getattr(self, "_cpu_version", -1) == self._skin_version and self._uploaded_version == self._skin_version:
            return
        pos, nrm = self._deform_model()
        self._write_flat(pos, nrm)
        self._skin_backend = "cpu"
        self._gpu_skin_version = -1
        mesh = getattr(self, "_mesh", None)
        if mesh is not None:
            mesh.vbo.write(self._flat.tobytes())
            self._uploaded_version = self._skin_version
        elif getattr(self, "_vbo", None) is not None:
            self._vbo.write(self._flat.tobytes())
            self._uploaded_version = self._skin_version

    def _get_flattened_geometry(self):
        if not getattr(self, "_skin_ready", False):
            return super()._get_flattened_geometry()
        if self._gpu_skin_enabled():
            if self._cpu_version != self._skin_version:
                pos, nrm = self._deform_model()
                self._write_flat(pos, nrm)
            f = self._flat
            return f[:, 0:3], f[:, 3:6], f[:, 6:10], f[:, 10:12]
        self._deform()
        f = self._flat
        return f[:, 0:3], f[:, 3:6], f[:, 6:10], f[:, 10:12]

    def get_mesh_key(self):
        if not getattr(self, "_skin_ready", False):
            return super().get_mesh_key()
        return self._mesh_key

    def _sync_animation(self) -> None:
        """Advance playback once per frame and upload the deformed mesh."""
        if not getattr(self, "_skin_ready", False) or not self.enabled:
            return
        now = float(Time.time)
        last = self._last_clock
        if last is None:
            dt = 0.0
        else:
            dt = now - last
        if last is not None and dt == 0.0 and self._uploaded_version == self._skin_version:
            return
        self._last_clock = now
        if dt > 0.0 and self._animator_driver is None:
            self.player.advance(dt * self.animation_speed)
            self._skin_version += 1
        if self._uploaded_version != self._skin_version or last is None:
            self._skin_version += 0
            self._deform()

    def update(self):
        self._sync_animation()

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    @property
    def skeleton(self):
        return self.model_asset.skeleton

    @property
    def clips(self):
        return self.model_asset.clips

    @property
    def clip_names(self):
        return self.model_asset.clip_names

    @property
    def current_clip_name(self):
        return self.player.current_name

    def play(self, clip, *, fade: Optional[float] = None, loop: Optional[bool] = None,
             speed: float = 1.0, restart: bool = False) -> None:
        """Play a clip on the base layer."""
        fade = self.default_fade if fade is None else float(fade)
        self.player.play(clip, fade=fade, loop=loop, speed=speed, restart=restart)
        self._touch()

    def crossfade(self, clip, duration: Optional[float] = None, *, loop: Optional[bool] = None,
                  speed: float = 1.0) -> None:
        """Crossfade into a clip on the base layer."""
        duration = self.default_fade if duration is None else float(duration)
        self.player.crossfade(clip, duration, loop=loop, speed=speed)
        self._touch()

    def blend(self, clip_a, clip_b, weight: float, *, fade: float = 0.0, speed: float = 1.0) -> None:
        """Blend two clips on the base layer."""
        self.player.blend(clip_a, clip_b, weight, fade=fade, speed=speed)
        self._touch()

    def set_blend_weight(self, weight: float) -> None:
        self.player.set_blend_weight(weight)
        self._touch()

    def play_overlay(self, clip, *, bones: Optional[Sequence[str]] = None, weight: float = 1.0,
                     fade: float = 0.15, loop: Optional[bool] = None, speed: float = 1.0) -> None:
        """Play a clip on top of the base layer, optionally only on bones."""
        mask = None if bones is None else self.player.mask_from_bones(bones)
        self.player.play_overlay(clip, mask=mask, weight=weight, fade=fade, loop=loop, speed=speed)
        self._touch()

    def stop_overlay(self, fade: float = 0.15) -> None:
        self.player.stop_overlay(fade)
        self._touch()

    def seek(self, time: float) -> None:
        self.player.seek(time)
        self._touch()

    def advance(self, dt: float) -> None:
        """Advance playback by dt seconds and re-skin."""
        self.player.advance(float(dt) * float(self.animation_speed))
        self._touch()

    def _touch(self) -> None:
        self._skin_version += 1
        self._deform()

    def bone_matrix(self, bone) -> np.ndarray:
        """Model-space 4x4 matrix of a bone (after normalisation)."""
        idx = bone if isinstance(bone, (int, np.integer)) else self.skeleton.index_of(bone)
        if idx is None:
            from engine.errors import LookupMessage, hint
            raise LookupMessage(f"No bone named {bone!r}." + hint(bone, self.skeleton.names, "Bones"))
        m = self._globals[int(idx)].copy()
        m[:3, :3] *= self._model_scale
        m[:3, 3] = m[:3, 3] * self._model_scale + self._model_offset
        return m

    def bone_position(self, bone) -> np.ndarray:
        return self.bone_matrix(bone)[:3, 3].copy()

    # ------------------------------------------------------------------
    # Animator integration
    # ------------------------------------------------------------------
    def bind_animator_driver(self, driver) -> None:
        """Hand playback timing to an Animator-driven skeletal state."""
        self._animator_driver = driver

    def _animator_enter(self, adapter) -> None:
        self._animator_driver = adapter
        self.player.play(adapter.clip_name, fade=adapter.fade, loop=adapter.loop, speed=adapter.speed, restart=True)
        self._touch()

    def _animator_advance(self, adapter, dt: float) -> None:
        self._animator_driver = adapter
        self.player.advance(float(dt) * float(self.animation_speed))
        self._touch()

    def animator_state(self, name: str, clip: str, *, fade: Optional[float] = None,
                       loop: Optional[bool] = None, speed: float = 1.0):
        """Create an AnimatorState that plays clip on this mesh."""
        from engine.animation.animator import SkeletalAnimatorState
        fade = self.default_fade if fade is None else float(fade)
        return SkeletalAnimatorState(name, self, clip, fade=fade, loop=loop, speed=speed)

    def __repr__(self):
        return f"SkinnedMesh3D(clip={self.current_clip_name!r})"
