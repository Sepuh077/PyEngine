"""Bone hierarchy, poses, skeletal clips and linear-blend skinning.

Conventions follow glTF 2.0: quaternions are (x, y, z, w), matrices are
4x4 column-vector matrices (v' = M @ v), and the model is Y-up.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Quaternion / matrix helpers
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.sqrt(np.einsum("...i,...i->...", q, q))[..., None]
    out = q / np.maximum(n, 1e-12)
    if q.ndim == 1:
        if n[0] <= 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0])
        return out
    bad = n[..., 0] <= 1e-12
    if bad.any():
        out = out.copy()
        out[bad] = (0.0, 0.0, 0.0, 1.0)
    return out


def quat_slerp(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    """Shortest-arc spherical interpolation between (..., 4) quaternions."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    if t.ndim == a.ndim - 1:
        t = t[..., None]
    d = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(d < 0.0, -b, b)
    d = np.abs(d)
    d = np.clip(d, -1.0, 1.0)
    theta = np.arccos(d)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    safe_sin = np.where(small, 1.0, sin_t)
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / safe_sin)
    wb = np.where(small, t, np.sin(t * theta) / safe_sin)
    return quat_normalize(wa * a + wb * b)


def _slerp_rows(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Shortest-arc slerp of (N, 4) quaternions with per-row weights (N,)."""
    d = np.einsum("ij,ij->i", a, b)
    sign = np.where(d < 0.0, -1.0, 1.0)
    d = np.minimum(np.abs(d), 1.0)
    theta = np.arccos(d)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    safe_sin = np.where(small, 1.0, sin_t)
    wa = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / safe_sin)
    wb = np.where(small, t, np.sin(t * theta) / safe_sin) * sign
    out = a * wa[:, None] + b * wb[:, None]
    n = np.sqrt(np.einsum("ij,ij->i", out, out))
    out /= np.maximum(n, 1e-12)[:, None]
    return out


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw quaternions -> (..., 3, 3) rotation matrices."""
    q = quat_normalize(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - z * w)
    m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w)
    m[..., 2, 1] = 2 * (y * z + x * w)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices -> (..., 4) xyzw quaternions."""
    m = np.asarray(m, dtype=np.float64)
    shape = m.shape[:-2]
    flat = m.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for i, r in enumerate(flat):
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            q = ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s)
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            q = (0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s)
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            q = ((r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s)
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            q = ((r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s)
        out[i] = q
    return quat_normalize(out).reshape(shape + (4,))


def trs_to_matrix(t: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Compose (..., 4, 4) matrices from translations, xyzw quaternions and scales."""
    t = np.asarray(t, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    rot = quat_to_matrix(r)
    m = np.zeros(t.shape[:-1] + (4, 4))
    m[..., :3, :3] = rot * s[..., None, :]
    m[..., :3, 3] = t
    m[..., 3, 3] = 1.0
    return m


def matrix_to_trs(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose a 4x4 matrix into translation, xyzw quaternion and scale."""
    m = np.asarray(m, dtype=np.float64)
    t = m[:3, 3].copy()
    basis = m[:3, :3]
    s = np.linalg.norm(basis, axis=0)
    if np.linalg.det(basis) < 0.0:
        s[0] = -s[0]
    safe = np.where(np.abs(s) > 1e-12, s, 1.0)
    rot = basis / safe[None, :]
    q = matrix_to_quat(rot)
    return t, q, s


# ---------------------------------------------------------------------------
# Skeleton
# ---------------------------------------------------------------------------

class Skeleton:
    """Node hierarchy of a skinned model.

    Every glTF node is a skeleton node; joints are the subset referenced by
    skins.  Rest-pose local transforms are kept as translation, rotation
    (xyzw) and scale arrays.
    """

    def __init__(self, names: Sequence[str], parents: Sequence[int],
                 rest_t: np.ndarray, rest_r: np.ndarray, rest_s: np.ndarray):
        self.names: List[str] = [str(x) for x in names]
        self.parents = np.asarray(parents, dtype=np.int64)
        self.rest_t = np.asarray(rest_t, dtype=np.float64).reshape(-1, 3).copy()
        self.rest_r = quat_normalize(np.asarray(rest_r, dtype=np.float64).reshape(-1, 4))
        self.rest_s = np.asarray(rest_s, dtype=np.float64).reshape(-1, 3).copy()
        self.roots: List[int] = [i for i in range(len(self.names)) if self.parents[i] < 0]
        self._by_name: Dict[str, int] = {}
        for i, name in enumerate(self.names):
            self._by_name.setdefault(name, i)
        self.order = self._topological_order()
        self._levels = None

    def __len__(self) -> int:
        return len(self.names)

    def index_of(self, name: str) -> Optional[int]:
        return self._by_name.get(name)

    def _topological_order(self) -> np.ndarray:
        n = len(self.names)
        order: List[int] = []
        state = [0] * n  # 0 unseen, 1 visiting, 2 done
        for start in range(n):
            chain = []
            i = start
            while i >= 0 and state[i] == 0:
                state[i] = 1
                chain.append(i)
                i = int(self.parents[i])
            if i >= 0 and state[i] == 1:
                raise ValueError("Skeleton hierarchy contains a cycle")
            for j in reversed(chain):
                state[j] = 2
                order.append(j)
        return np.asarray(order, dtype=np.int64)

    def rest_pose(self) -> "Pose":
        return Pose(self.rest_t.copy(), self.rest_r.copy(), self.rest_s.copy())

    def descendants(self, root: int) -> List[int]:
        children: Dict[int, List[int]] = {}
        for i, p in enumerate(self.parents):
            children.setdefault(int(p), []).append(i)
        out = []
        stack = [int(root)]
        while stack:
            i = stack.pop()
            out.append(i)
            stack.extend(children.get(i, []))
        return out

    def global_matrices(self, pose: "Pose") -> np.ndarray:
        """(N, 4, 4) model-space matrices for every node of *pose*."""
        local = trs_to_matrix(pose.translations, pose.rotations, pose.scales)
        glob = local.copy()
        levels = self._levels
        if levels is None:
            levels = self._levels = self._build_levels()
        for nodes, parents in levels:
            glob[nodes] = glob[parents] @ local[nodes]
        return glob

    def _build_levels(self):
        """Nodes grouped by depth so each level is one batched product."""
        parents = self.parents
        n = len(parents)
        depth = [0] * n
        levels: Dict[int, List[int]] = {}
        for i in self.order.tolist():
            p = int(parents[i])
            if p < 0:
                depth[i] = 0
                continue
            d = depth[p] + 1
            depth[i] = d
            levels.setdefault(d, []).append(i)
        out = []
        for d in sorted(levels):
            nodes = np.asarray(levels[d], dtype=np.intp)
            out.append((nodes, parents[nodes].astype(np.intp)))
        return out


class Pose:
    """Local translation / rotation / scale for every skeleton node."""

    __slots__ = ("translations", "rotations", "scales")

    def __init__(self, translations: np.ndarray, rotations: np.ndarray, scales: np.ndarray):
        self.translations = np.asarray(translations, dtype=np.float64)
        self.rotations = np.asarray(rotations, dtype=np.float64)
        self.scales = np.asarray(scales, dtype=np.float64)

    def copy(self) -> "Pose":
        return Pose(self.translations.copy(), self.rotations.copy(), self.scales.copy())

    def __len__(self) -> int:
        return len(self.translations)


def blend_poses(a: Pose, b: Pose, weight: float, mask: Optional[np.ndarray] = None) -> Pose:
    """Blend pose *a* toward pose *b* by *weight* in [0, 1].

    *mask* is an optional per-node weight in [0, 1]; nodes with mask 0 keep
    pose *a*.
    """
    w = float(np.clip(weight, 0.0, 1.0))
    if mask is None:
        if w <= 0.0:
            return a.copy()
        if w >= 1.0:
            return b.copy()
        wt = np.full((len(a), 1), w)
    else:
        wt = np.asarray(mask, dtype=np.float64).reshape(-1, 1) * w
    t = a.translations + (b.translations - a.translations) * wt
    s = a.scales + (b.scales - a.scales) * wt
    r = quat_slerp(a.rotations, b.rotations, wt)
    return Pose(t, r, s)


class Skin:
    """Joint list and inverse bind matrices for one glTF skin."""

    def __init__(self, name: str, joints: np.ndarray, inverse_bind: np.ndarray, skeleton_root=None):
        self.name = name
        self.joints = np.asarray(joints, dtype=np.int64)
        self.inverse_bind = np.asarray(inverse_bind, dtype=np.float64)
        self.skeleton_root = skeleton_root

    def palette(self, global_matrices: np.ndarray) -> np.ndarray:
        """Skinning matrices: global joint matrix @ inverse bind matrix."""
        return global_matrices[self.joints] @ self.inverse_bind


class SkinnedPrimitive:
    """One triangle primitive of a skinned model."""

    def __init__(self, name, node, skin, positions, normals, uvs, colors, faces, joints=None, weights=None):
        self.name = name
        self.node = int(node)
        self.skin = skin
        self.positions = np.asarray(positions, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.uvs = np.asarray(uvs, dtype=np.float64)
        self.colors = np.asarray(colors, dtype=np.float32)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.joints = None if joints is None else np.asarray(joints, dtype=np.int64)
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        # Base color texture and the vertex colors without it; colors keeps the baked result.
        self.texture = None
        self.base_colors = None

    @property
    def skinned(self) -> bool:
        return self.skin is not None and self.joints is not None



_PATH_CODE = {"translation": 0, "rotation": 1, "scale": 2}


class _ChannelGroup:
    """Channels of one interpolation kind packed into dense arrays."""

    __slots__ = ("kind", "times", "v0", "vin", "vout", "nodes", "ar", "const_nodes", "const_vals",
                 "shared_times", "last", "width")

    def __init__(self, kind, sel, width):
        self.kind = kind
        self.width = width
        C = len(sel)
        K = max(len(c.times) for c in sel)
        times = np.full((C, K), np.inf)
        v0 = np.zeros((C, K, width))
        vin = np.zeros((C, K, width)) if kind == "CUBICSPLINE" else None
        vout = np.zeros((C, K, width)) if kind == "CUBICSPLINE" else None
        nodes = np.empty(C, dtype=np.intp)
        last = np.empty(C, dtype=np.intp)
        same = True
        ref = None
        for i, c in enumerate(sel):
            n = len(c.times)
            times[i, :n] = c.times
            last[i] = n - 1
            nodes[i] = c.node
            if kind == "CUBICSPLINE":
                vin[i, :n] = c.values[:, 0, :width]
                v0[i, :n] = c.values[:, 1, :width]
                vout[i, :n] = c.values[:, 2, :width]
                vin[i, n:] = vin[i, n - 1]
                vout[i, n:] = vout[i, n - 1]
            else:
                v0[i, :n] = c.values[:, :width]
            v0[i, n:] = v0[i, n - 1]
            if ref is None:
                ref = c.times
            elif len(c.times) != len(ref) or not np.array_equal(c.times, ref):
                same = False
        self.times = times
        self.v0 = v0
        self.vin = vin
        self.vout = vout
        self.nodes = nodes
        self.last = last
        self.ar = np.arange(C)
        self.shared_times = np.asarray(ref, dtype=np.float64) if same else None
        # Constant channels never change with time.
        const = np.all(np.abs(v0 - v0[:, :1]) <= 0.0, axis=(1, 2))
        if kind == "CUBICSPLINE":
            const &= np.all(np.abs(vin) <= 0.0, axis=(1, 2)) & np.all(np.abs(vout) <= 0.0, axis=(1, 2))
        self.const_nodes = nodes[const]
        self.const_vals = v0[const, 0].copy()
        anim = ~const
        if const.any() and anim.any():
            self.times = times[anim]
            self.v0 = v0[anim]
            if vin is not None:
                self.vin = vin[anim]
                self.vout = vout[anim]
            self.nodes = nodes[anim]
            self.last = last[anim]
            self.ar = np.arange(int(anim.sum()))
        elif const.any():
            self.times = times[:0]
            self.v0 = v0[:0]
            if vin is not None:
                self.vin = vin[:0]
                self.vout = vout[:0]
            self.nodes = nodes[:0]
            self.last = last[:0]
            self.ar = np.arange(0)


class _CompiledClip:
    def __init__(self, groups):
        self.groups = groups

    def apply(self, t, T, R, S):
        dest = (T, R, S)
        for g, path in self.groups:
            target = dest[path]
            if len(g.const_nodes):
                target[g.const_nodes] = g.const_vals
            if not len(g.nodes):
                continue
            ar = g.ar
            times = g.times
            if g.shared_times is not None:
                st = g.shared_times
                if t <= st[0]:
                    idx = np.zeros(len(ar), dtype=np.intp)
                elif t >= st[-1]:
                    idx = g.last
                else:
                    idx = np.full(len(ar), int(np.searchsorted(st, t, side="right") - 1), dtype=np.intp)
            else:
                idx = (times <= t).sum(axis=1) - 1
                np.maximum(idx, 0, out=idx)
            v0 = g.v0[ar, idx]
            if g.kind == "STEP":
                out = v0
            else:
                K = times.shape[1]
                idx1 = np.minimum(idx + 1, K - 1)
                t0 = times[ar, idx]
                t1 = times[ar, idx1]
                dt = t1 - t0
                ok = np.isfinite(dt) & (dt > 0.0) & (t > t0) & (idx < g.last)
                u = np.where(ok, (t - t0) / np.where(ok, dt, 1.0), 0.0)
                v1 = g.v0[ar, idx1]
                if g.kind == "CUBICSPLINE":
                    dt_s = np.where(ok, dt, 0.0)
                    u2 = u * u
                    u3 = u2 * u
                    h00 = (2 * u3 - 3 * u2 + 1)[:, None]
                    h10 = ((u3 - 2 * u2 + u) * dt_s)[:, None]
                    h01 = (-2 * u3 + 3 * u2)[:, None]
                    h11 = ((u3 - u2) * dt_s)[:, None]
                    out = h00 * v0 + h10 * g.vout[ar, idx] + h01 * v1 + h11 * g.vin[ar, idx1]
                    # Before the first key or after the last key the channel holds the end key.
                    edge = ~ok
                    if edge.any():
                        out[edge] = v0[edge]
                    if path == 1:
                        out = _normalize_rows(out)
                elif path == 1:
                    out = _slerp_rows(v0, v1, u)
                    edge = ~ok
                    if edge.any():
                        out[edge] = v0[edge]
                else:
                    out = v0 + (v1 - v0) * u[:, None]
            target[g.nodes] = out


def _normalize_rows(q):
    n = np.sqrt(np.einsum("ij,ij->i", q, q))
    out = q / np.maximum(n, 1e-12)[:, None]
    bad = n <= 1e-12
    if bad.any():
        out[bad] = (0.0, 0.0, 0.0, 1.0)
    return out


def _compile_clip(clip, skeleton):
    n_nodes = len(skeleton)
    seen = set()
    buckets = {}
    for ch in clip.channels:
        path = _PATH_CODE.get(ch.path)
        if path is None:
            continue
        if ch.node < 0 or ch.node >= n_nodes or len(ch.times) == 0:
            return None
        key = (ch.node, path)
        if key in seen:
            return None
        seen.add(key)
        kind = ch.interpolation if ch.interpolation in ("STEP", "CUBICSPLINE") else "LINEAR"
        width = 4 if path == 1 else 3
        if ch.values.shape[-1] < width:
            return None
        buckets.setdefault((kind, path), []).append(ch)
    groups = []
    for (kind, path), sel in buckets.items():
        width = 4 if path == 1 else 3
        groups.append((_ChannelGroup(kind, sel, width), path))
    return _CompiledClip(groups)


class AnimationChannel:
    """Keyframes for one node property (translation, rotation or scale)."""

    __slots__ = ("node", "path", "times", "values", "interpolation")

    def __init__(self, node: int, path: str, times: np.ndarray, values: np.ndarray, interpolation: str = "LINEAR"):
        self.node = int(node)
        self.path = path
        self.times = np.asarray(times, dtype=np.float64).reshape(-1)
        values = np.asarray(values, dtype=np.float64)
        interp = interpolation.upper()
        if interp == "CUBICSPLINE":
            values = values.reshape(len(self.times), 3, -1)
        else:
            values = values.reshape(len(self.times), -1)
            if path == "rotation":
                values = quat_normalize(values)
        self.values = values
        self.interpolation = interp

    def sample(self, time: float) -> np.ndarray:
        times = self.times
        if len(times) == 1 or time <= times[0]:
            return self._value(0)
        if time >= times[-1]:
            return self._value(len(times) - 1)
        i = int(np.searchsorted(times, time, side="right") - 1)
        i = max(0, min(i, len(times) - 2))
        t0, t1 = times[i], times[i + 1]
        dt = t1 - t0
        u = 0.0 if dt <= 0.0 else (time - t0) / dt
        if self.interpolation == "STEP":
            return self._value(i)
        if self.interpolation == "CUBICSPLINE":
            v0 = self.values[i, 1]
            b0 = self.values[i, 2]
            a1 = self.values[i + 1, 0]
            v1 = self.values[i + 1, 1]
            u2 = u * u
            u3 = u2 * u
            out = ((2 * u3 - 3 * u2 + 1) * v0 + (u3 - 2 * u2 + u) * dt * b0
                   + (-2 * u3 + 3 * u2) * v1 + (u3 - u2) * dt * a1)
            if self.path == "rotation":
                return quat_normalize(out)
            return out
        v0 = self.values[i]
        v1 = self.values[i + 1]
        if self.path == "rotation":
            return quat_slerp(v0, v1, u)
        return v0 + (v1 - v0) * u

    def _value(self, i: int) -> np.ndarray:
        if self.interpolation == "CUBICSPLINE":
            return self.values[i, 1].copy()
        return self.values[i].copy()


class SkeletalClip:
    """A named skeletal animation clip made of per-node channels."""

    def __init__(self, name: str, channels: Iterable[AnimationChannel], duration: float, loop: bool = True):
        self.name = name
        self.channels = list(channels)
        self.duration = float(duration)
        self.loop = bool(loop)

    def wrap_time(self, time: float, loop: Optional[bool] = None) -> float:
        loop = self.loop if loop is None else loop
        d = self.duration
        if d <= 0.0:
            return 0.0
        if loop:
            return float(time) % d
        return float(min(max(time, 0.0), d))

    def _compiled(self, skeleton: Skeleton):
        key = (id(skeleton), len(skeleton), id(self.channels), len(self.channels))
        cached = self.__dict__.get("_batch")
        if cached is not None and cached[0] == key:
            return cached[1]
        batch = _compile_clip(self, skeleton)
        self.__dict__["_batch"] = (key, batch)
        return batch

    def sample(self, skeleton: Skeleton, time: float, loop: Optional[bool] = None, base: Optional[Pose] = None) -> Pose:
        """Return the pose of this clip at *time* seconds.

        Nodes without a channel keep the *base* pose (the rest pose by default).
        """
        batch = self._compiled(skeleton)
        if batch is None:
            return self._sample_channels(skeleton, time, loop, base)
        src = base if base is not None else None
        if src is None:
            T = skeleton.rest_t.copy()
            R = skeleton.rest_r.copy()
            S = skeleton.rest_s.copy()
        else:
            T = np.array(src.translations, dtype=np.float64, copy=True)
            R = np.array(src.rotations, dtype=np.float64, copy=True)
            S = np.array(src.scales, dtype=np.float64, copy=True)
        t = self.wrap_time(time, loop)
        batch.apply(t, T, R, S)
        return Pose(T, R, S)

    def _sample_channels(self, skeleton: Skeleton, time: float, loop: Optional[bool] = None, base: Optional[Pose] = None) -> Pose:
        pose = (base if base is not None else skeleton.rest_pose()).copy()
        t = self.wrap_time(time, loop)
        for ch in self.channels:
            v = ch.sample(t)
            if ch.path == "translation":
                pose.translations[ch.node] = v[:3]
            elif ch.path == "rotation":
                pose.rotations[ch.node] = quat_normalize(v[:4])
            elif ch.path == "scale":
                pose.scales[ch.node] = v[:3]
        return pose

    def __repr__(self):
        return f"SkeletalClip({self.name!r}, duration={self.duration:.3f}, channels={len(self.channels)})"


class _Track:
    """Playback state of one clip inside a SkeletalPlayer layer."""

    __slots__ = ("clip", "time", "speed", "loop", "finished")

    def __init__(self, clip: "SkeletalClip", time: float = 0.0, speed: float = 1.0, loop: bool = True):
        self.clip = clip
        self.time = float(time)
        self.speed = float(speed)
        self.loop = bool(loop)
        self.finished = False

    def advance(self, dt: float) -> bool:
        """Advance the track. Returns True on the frame a one-shot clip ends."""
        if self.finished:
            return False
        self.time += dt * self.speed
        d = self.clip.duration
        if not self.loop and d > 0.0 and self.time >= d:
            self.time = d
            self.finished = True
            return True
        if self.loop and d > 0.0 and self.time >= d:
            self.time = self.time % d
        return False

    def pose(self, skeleton: "Skeleton", base: Optional["Pose"] = None) -> "Pose":
        return self.clip.sample(skeleton, self.time, loop=self.loop, base=base)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class SkeletalPlayer:
    """Clip playback, crossfades and layered blending for one skeleton.

    The base layer plays one clip. Switching clips crossfades from the
    pose that was on screen when the switch happened. A second, masked
    overlay layer can drive part of the skeleton (for example the upper
    body) on top of the base layer.

    advance(dt) moves time forward and returns the evaluated pose.
    """

    def __init__(self, model):
        self.model = model
        self.skeleton = model.skeleton
        self.speed = 1.0
        self.playing = True
        self.pose = self.skeleton.rest_pose()
        self._base = None
        self._blend = None
        self._blend_weight = 0.0
        self._fade_from = None
        self._fade_elapsed = 0.0
        self._fade_duration = 0.0
        self._overlay = None
        self._overlay_mask = None
        self._overlay_weight = 0.0
        self._overlay_target = 0.0
        self._overlay_fade = 0.15
        self.on_finished = None
        self.on_overlay_finished = None

    @property
    def current_clip(self):
        return None if self._base is None else self._base.clip

    @property
    def current_name(self):
        return None if self._base is None else self._base.clip.name

    @property
    def time(self) -> float:
        return 0.0 if self._base is None else self._base.time

    @property
    def normalized_time(self) -> float:
        if self._base is None or self._base.clip.duration <= 0.0:
            return 0.0
        return self._base.clip.wrap_time(self._base.time, self._base.loop) / self._base.clip.duration

    @property
    def is_fading(self) -> bool:
        return self._fade_from is not None

    @property
    def fade_weight(self) -> float:
        """Weight of the incoming clip during a crossfade (1 when not fading)."""
        if self._fade_from is None or self._fade_duration <= 0.0:
            return 1.0
        return _smooth(self._fade_elapsed / self._fade_duration)

    @property
    def finished(self) -> bool:
        return self._base is not None and self._base.finished

    @property
    def overlay_name(self):
        return None if self._overlay is None else self._overlay.clip.name

    @property
    def overlay_weight(self) -> float:
        return 0.0 if self._overlay is None else self._overlay_weight

    def _clip(self, clip):
        if isinstance(clip, SkeletalClip):
            return clip
        return self.model.clip(clip)

    def play(self, clip, *, fade: float = 0.2, loop: Optional[bool] = None, speed: float = 1.0,
             restart: bool = False, start_time: float = 0.0) -> None:
        """Play clip on the base layer, crossfading over fade seconds."""
        c = self._clip(clip)
        loop = c.loop if loop is None else bool(loop)
        if self._base is not None and self._base.clip is c and not restart and self._blend is None:
            self._base.speed = float(speed)
            self._base.loop = loop
            self.playing = True
            return
        if fade > 0.0 and self._base is not None:
            self._fade_from = self.pose.copy()
            self._fade_elapsed = 0.0
            self._fade_duration = float(fade)
        else:
            self._fade_from = None
            self._fade_duration = 0.0
        self._base = _Track(c, start_time, speed, loop)
        self._blend = None
        self._blend_weight = 0.0
        self.playing = True
        self._evaluate()

    def crossfade(self, clip, duration: float = 0.25, *, loop: Optional[bool] = None, speed: float = 1.0) -> None:
        """Crossfade from the current pose into clip over duration seconds."""
        self.play(clip, fade=max(float(duration), 1e-6), loop=loop, speed=speed, restart=True)

    def blend(self, clip_a, clip_b, weight: float, *, fade: float = 0.0, speed: float = 1.0) -> None:
        """Play a phase-synced two-clip blend on the base layer.

        weight 0 is clip_a and 1 is clip_b.
        """
        a = self._clip(clip_a)
        b = self._clip(clip_b)
        w = float(np.clip(weight, 0.0, 1.0))
        same = (self._base is not None and self._blend is not None
                and self._base.clip is a and self._blend.clip is b)
        if same:
            self._blend_weight = w
            self._base.speed = float(speed)
            self._blend.speed = float(speed)
            self._evaluate()
            return
        phase = self.normalized_time if self._base is not None else 0.0
        if fade > 0.0 and self._base is not None:
            self._fade_from = self.pose.copy()
            self._fade_elapsed = 0.0
            self._fade_duration = float(fade)
        else:
            self._fade_from = None
            self._fade_duration = 0.0
        self._base = _Track(a, phase * a.duration, speed, True)
        self._blend = _Track(b, phase * b.duration, speed, True)
        self._blend_weight = w
        self.playing = True
        self._evaluate()

    def set_blend_weight(self, weight: float) -> None:
        self._blend_weight = float(np.clip(weight, 0.0, 1.0))
        self._evaluate()

    def stop(self) -> None:
        self.playing = False

    def resume(self) -> None:
        self.playing = True

    def seek(self, time: float) -> None:
        if self._base is not None:
            self._base.time = float(time)
            self._base.finished = False
            if self._blend is not None and self._base.clip.duration > 0.0:
                phase = self._base.clip.wrap_time(self._base.time, self._base.loop) / self._base.clip.duration
                self._blend.time = phase * self._blend.clip.duration
            self._evaluate()

    def mask_from_bones(self, roots) -> np.ndarray:
        """Per-node mask that is 1 on the named bones and their descendants."""
        mask = np.zeros(len(self.skeleton))
        for name in roots:
            idx = self.skeleton.index_of(name)
            if idx is None:
                from engine.errors import LookupMessage, hint
                raise LookupMessage(f"No bone named {name!r}." + hint(name, self.skeleton.names, "Bones"))
            mask[self.skeleton.descendants(idx)] = 1.0
        return mask

    def play_overlay(self, clip, *, mask=None, weight: float = 1.0,
                     fade: float = 0.15, loop: Optional[bool] = None, speed: float = 1.0) -> None:
        """Play clip on the overlay layer, optionally limited by a per-node mask."""
        c = self._clip(clip)
        loop = c.loop if loop is None else bool(loop)
        self._overlay = _Track(c, 0.0, speed, loop)
        self._overlay_mask = None if mask is None else np.asarray(mask, dtype=np.float64).reshape(-1)
        self._overlay_target = float(np.clip(weight, 0.0, 1.0))
        self._overlay_fade = max(float(fade), 0.0)
        if fade <= 0.0:
            self._overlay_weight = self._overlay_target
        self._evaluate()

    def stop_overlay(self, fade: float = 0.15) -> None:
        if self._overlay is None:
            return
        self._overlay_target = 0.0
        self._overlay_fade = max(float(fade), 0.0)
        if fade <= 0.0:
            self._overlay = None
            self._overlay_weight = 0.0
        self._evaluate()

    def advance(self, dt: float):
        dt = float(dt) * float(self.speed)
        if not self.playing:
            return self.pose
        if self._base is not None:
            if self._base.advance(dt) and callable(self.on_finished):
                cb = self.on_finished
                cb(self._base.clip.name)
            if self._blend is not None:
                a = self._base
                b = self._blend
                if a.clip.duration > 0.0:
                    b.time = (a.time / a.clip.duration) * b.clip.duration
                else:
                    b.advance(dt)
        if self._fade_from is not None:
            self._fade_elapsed += dt
            if self._fade_elapsed >= self._fade_duration:
                self._fade_from = None
                self._fade_duration = 0.0
        if self._overlay is not None:
            ended = self._overlay.advance(dt)
            if self._overlay_fade <= 0.0:
                self._overlay_weight = self._overlay_target
            else:
                step = dt / self._overlay_fade
                if self._overlay_weight < self._overlay_target:
                    self._overlay_weight = min(self._overlay_target, self._overlay_weight + step)
                elif self._overlay_weight > self._overlay_target:
                    self._overlay_weight = max(self._overlay_target, self._overlay_weight - step)
            if ended and callable(self.on_overlay_finished):
                self.on_overlay_finished(self._overlay.clip.name)
            if self._overlay_target <= 0.0 and self._overlay_weight <= 0.0:
                self._overlay = None
        return self._evaluate()

    def _evaluate(self):
        sk = self.skeleton
        if self._base is None:
            pose = sk.rest_pose()
        else:
            pose = self._base.pose(sk)
            if self._blend is not None and self._blend_weight > 0.0:
                pose = blend_poses(pose, self._blend.pose(sk), self._blend_weight)
        if self._fade_from is not None and self._fade_duration > 0.0:
            pose = blend_poses(self._fade_from, pose, _smooth(self._fade_elapsed / self._fade_duration))
        if self._overlay is not None and self._overlay_weight > 0.0:
            over = self._overlay.pose(sk, base=pose)
            pose = blend_poses(pose, over, self._overlay_weight, self._overlay_mask)
        self.pose = pose
        return pose

    def evaluate(self):
        return self._evaluate()



def skin_positions(positions: np.ndarray, joints: np.ndarray, weights: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Linear blend skinning of (V, 3) positions with (V, K) joints/weights."""
    positions = np.asarray(positions, dtype=np.float64)
    joints = np.asarray(joints)
    weights = np.asarray(weights, dtype=np.float64)
    palette = np.asarray(palette, dtype=np.float64)
    out = np.zeros_like(positions)
    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]
    for k in range(joints.shape[1]):
        mats = palette[joints[:, k]]
        w = weights[:, k]
        out[:, 0] += w * (mats[:, 0, 0] * x + mats[:, 0, 1] * y + mats[:, 0, 2] * z + mats[:, 0, 3])
        out[:, 1] += w * (mats[:, 1, 0] * x + mats[:, 1, 1] * y + mats[:, 1, 2] * z + mats[:, 1, 3])
        out[:, 2] += w * (mats[:, 2, 0] * x + mats[:, 2, 1] * y + mats[:, 2, 2] * z + mats[:, 2, 3])
    return out


def skin_normals(normals: np.ndarray, joints: np.ndarray, weights: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Linear blend skinning of (V, 3) normals, renormalised."""
    normals = np.asarray(normals, dtype=np.float64)
    joints = np.asarray(joints)
    weights = np.asarray(weights, dtype=np.float64)
    palette = np.asarray(palette, dtype=np.float64)
    out = np.zeros_like(normals)
    x = normals[:, 0]
    y = normals[:, 1]
    z = normals[:, 2]
    for k in range(joints.shape[1]):
        mats = palette[joints[:, k]]
        w = weights[:, k]
        out[:, 0] += w * (mats[:, 0, 0] * x + mats[:, 0, 1] * y + mats[:, 0, 2] * z)
        out[:, 1] += w * (mats[:, 1, 0] * x + mats[:, 1, 1] * y + mats[:, 1, 2] * z)
        out[:, 2] += w * (mats[:, 2, 0] * x + mats[:, 2, 1] * y + mats[:, 2, 2] * z)
    length = np.sqrt(np.einsum("ij,ij->i", out, out))[:, None]
    return out / np.maximum(length, 1e-12)


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


__all__ = [
    "Skeleton", "Pose", "Skin", "SkinnedPrimitive", "AnimationChannel", "SkeletalClip",
    "blend_poses", "SkeletalPlayer", "skin_positions", "skin_normals", "transform_points",
    "quat_normalize", "quat_slerp", "quat_to_matrix", "matrix_to_quat",
    "trs_to_matrix", "matrix_to_trs",
]
