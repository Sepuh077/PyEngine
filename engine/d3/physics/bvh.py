"""Dynamic Bounding Volume Hierarchy (BVH) for 3D collider raycasts.

Accelerates scene-wide raycasts (ground probes, step-up, interaction focus,
hitscan weapons, and general ``raycast_closest`` / ``raycast_all`` queries)
from O(N) to O(log N) while producing the exact same hits as brute-force
traversal — including triggers, ``CollisionMode.IGNORE``, render layers,
collider groups, ignore sets, moved colliders (incremental refit), and
added/removed colliders (lazy rebuild), and shape/mesh edits (refit).
"""
from __future__ import annotations

from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.d3.physics.collider import Collider3D
from engine.d3.physics.raycast import Ray, RaycastHit, raycast
from engine.d3.physics.types import CollisionMode, CollisionRelation

_INF = float("inf")
_AABB_EPS = 1e-5
_LEAF_SIZE = 4


def _collider_world_aabb6(
    col: Collider3D,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Return ``(min_x, min_y, min_z, max_x, max_y, max_z)`` or ``None``."""
    aabb = col.get_world_aabb()
    if aabb is None:
        return None
    mn, mx = aabb
    return (
        float(mn[0]), float(mn[1]), float(mn[2]),
        float(mx[0]), float(mx[1]), float(mx[2]),
    )


def _passes_filters(
    col: Collider3D,
    ignore_set: Optional[set],
    include_triggers: bool,
    include_ignore_mode: bool,
    layer_mask: Optional[int],
    query_group: Any,
    predicate: Optional[Callable[[Collider3D], bool]],
) -> bool:
    go = getattr(col, "game_object", None)
    if ignore_set is not None:
        if col in ignore_set or (go is not None and go in ignore_set):
            return False
    mode = int(getattr(col, "collision_mode", CollisionMode.NORMAL))
    if not include_ignore_mode and mode == int(CollisionMode.IGNORE):
        return False
    if not include_triggers and mode == int(CollisionMode.TRIGGER):
        return False
    if layer_mask is not None and go is not None:
        layer = getattr(go, "render_layer", None)
        if layer is not None:
            lv = layer.value if hasattr(layer, "value") else int(layer)
            mv = layer_mask.value if hasattr(layer_mask, "value") else int(layer_mask)
            if not (lv & mv):
                return False
    if query_group is not None:
        col_group = getattr(col, "group", None)
        if col_group is not None:
            rel = query_group.get_relation(col_group)
            if rel == CollisionRelation.IGNORE:
                return False
            if not include_triggers and rel == CollisionRelation.TRIGGER:
                return False
    if predicate is not None and not predicate(col):
        return False
    return True


def _ray_aabb_entry(
    ox: float, oy: float, oz: float,
    inv_dx: float, inv_dy: float, inv_dz: float,
    dx_zero: bool, dy_zero: bool, dz_zero: bool,
    min_x: float, min_y: float, min_z: float,
    max_x: float, max_y: float, max_z: float,
    max_t: float,
) -> float:
    """Slab test returning entry distance ``>= 0.0`` or ``-1.0`` on miss.

    Uses a small epsilon pad around the AABB so grazing rays never false-reject
    relative to the narrowphase collider intersection test.
    """
    tmin = 0.0
    tmax = max_t + _AABB_EPS

    bmin = min_x - _AABB_EPS
    bmax = max_x + _AABB_EPS
    if dx_zero:
        if ox < bmin or ox > bmax:
            return -1.0
    else:
        t1 = (bmin - ox) * inv_dx
        t2 = (bmax - ox) * inv_dx
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return -1.0

    bmin = min_y - _AABB_EPS
    bmax = max_y + _AABB_EPS
    if dy_zero:
        if oy < bmin or oy > bmax:
            return -1.0
    else:
        t1 = (bmin - oy) * inv_dy
        t2 = (bmax - oy) * inv_dy
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return -1.0

    bmin = min_z - _AABB_EPS
    bmax = max_z + _AABB_EPS
    if dz_zero:
        if oz < bmin or oz > bmax:
            return -1.0
    else:
        t1 = (bmin - oz) * inv_dz
        t2 = (bmax - oz) * inv_dz
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return -1.0

    return tmin


class ColliderBVH:
    """Flat-array BVH over 3D colliders with incremental refit and lazy rebuild."""

    def __init__(self, colliders: Optional[Sequence[Collider3D]] = None):
        self._colliders: List[Collider3D] = []
        self._col_to_entry: Dict[int, int] = {}
        self._entry_leaf: List[int] = []
        self._entry_aabb: List[Tuple[float, float, float, float, float, float]] = []
        self._entry_aabb_ref: List[Any] = []
        self._entry_version: List[int] = []
        self._no_aabb_colliders: List[Collider3D] = []

        self._min_x: List[float] = []
        self._min_y: List[float] = []
        self._min_z: List[float] = []
        self._max_x: List[float] = []
        self._max_y: List[float] = []
        self._max_z: List[float] = []
        self._left: List[int] = []
        self._right: List[int] = []
        self._parent: List[int] = []
        self._leaf_items: List[Optional[List[int]]] = []
        self._root: int = -1

        self.build_count: int = 0
        self.refit_count: int = 0

        if colliders is not None:
            self.rebuild(colliders)

    @property
    def size(self) -> int:
        return len(self._colliders) + len(self._no_aabb_colliders)

    def clear(self) -> None:
        self._colliders.clear()
        self._col_to_entry.clear()
        self._entry_leaf.clear()
        self._entry_aabb.clear()
        self._entry_aabb_ref.clear()
        self._entry_version.clear()
        self._no_aabb_colliders.clear()
        self._min_x.clear()
        self._min_y.clear()
        self._min_z.clear()
        self._max_x.clear()
        self._max_y.clear()
        self._max_z.clear()
        self._left.clear()
        self._right.clear()
        self._parent.clear()
        self._leaf_items.clear()
        self._root = -1

    def rebuild(self, colliders: Sequence[Collider3D]) -> None:
        """Build the BVH from scratch over *colliders*."""
        self.clear()
        self.build_count += 1

        entries_aabb: List[Tuple[float, float, float, float, float, float]] = []
        centroids_x: List[float] = []
        centroids_y: List[float] = []
        centroids_z: List[float] = []

        for col in colliders:
            box = _collider_world_aabb6(col)
            if box is None:
                self._no_aabb_colliders.append(col)
                continue
            idx = len(self._colliders)
            self._colliders.append(col)
            self._col_to_entry[id(col)] = idx
            entries_aabb.append(box)
            self._entry_aabb_ref.append(col.aabb)
            go = getattr(col, "game_object", None)
            self._entry_version.append(
                go.transform._version if go is not None else -1
            )
            centroids_x.append(0.5 * (box[0] + box[3]))
            centroids_y.append(0.5 * (box[1] + box[4]))
            centroids_z.append(0.5 * (box[2] + box[5]))

        self._entry_aabb = entries_aabb
        n = len(self._colliders)
        if n == 0:
            return
        self._entry_leaf = [-1] * n

        indices = list(range(n))
        self._root = self._build_node(
            indices, 0, n, -1, entries_aabb, centroids_x, centroids_y, centroids_z
        )

    def _alloc_node(
        self,
        mnx: float, mny: float, mnz: float,
        mxx: float, mxy: float, mxz: float,
        parent: int,
    ) -> int:
        nid = len(self._min_x)
        self._min_x.append(mnx)
        self._min_y.append(mny)
        self._min_z.append(mnz)
        self._max_x.append(mxx)
        self._max_y.append(mxy)
        self._max_z.append(mxz)
        self._left.append(-1)
        self._right.append(-1)
        self._parent.append(parent)
        self._leaf_items.append(None)
        return nid

    def _build_node(
        self,
        indices: List[int],
        start: int,
        end: int,
        parent: int,
        aabbs: List[Tuple[float, float, float, float, float, float]],
        cx: List[float],
        cy: List[float],
        cz: List[float],
    ) -> int:
        mnx = mny = mnz = _INF
        mxx = mxy = mxz = -_INF
        c_mnx = c_mny = c_mnz = _INF
        c_mxx = c_mxy = c_mxz = -_INF

        for pos in range(start, end):
            idx = indices[pos]
            b = aabbs[idx]
            if b[0] < mnx:
                mnx = b[0]
            if b[1] < mny:
                mny = b[1]
            if b[2] < mnz:
                mnz = b[2]
            if b[3] > mxx:
                mxx = b[3]
            if b[4] > mxy:
                mxy = b[4]
            if b[5] > mxz:
                mxz = b[5]
            x = cx[idx]
            y = cy[idx]
            z = cz[idx]
            if x < c_mnx:
                c_mnx = x
            if x > c_mxx:
                c_mxx = x
            if y < c_mny:
                c_mny = y
            if y > c_mxy:
                c_mxy = y
            if z < c_mnz:
                c_mnz = z
            if z > c_mxz:
                c_mxz = z

        nid = self._alloc_node(mnx, mny, mnz, mxx, mxy, mxz, parent)
        count = end - start
        if count <= _LEAF_SIZE:
            items = indices[start:end]
            self._leaf_items[nid] = items
            entry_leaf = self._entry_leaf
            for idx in items:
                entry_leaf[idx] = nid
            return nid

        ex = c_mxx - c_mnx
        ey = c_mxy - c_mny
        ez = c_mxz - c_mnz
        if ex >= ey and ex >= ez:
            axis_c = cx
        elif ey >= ez:
            axis_c = cy
        else:
            axis_c = cz

        sub = indices[start:end]
        sub.sort(key=axis_c.__getitem__)
        indices[start:end] = sub
        mid = start + (count >> 1)

        left = self._build_node(indices, start, mid, nid, aabbs, cx, cy, cz)
        right = self._build_node(indices, mid, end, nid, aabbs, cx, cy, cz)
        self._left[nid] = left
        self._right[nid] = right
        return nid

    def _refit_entry(self, idx: int) -> bool:
        """Update AABB for entry *idx* and refit ancestors.

        Returns False if the collider lost its AABB (caller should rebuild).
        """
        col = self._colliders[idx]
        box = _collider_world_aabb6(col)
        if box is None:
            return False
        self._entry_aabb[idx] = box
        self._entry_aabb_ref[idx] = col.aabb
        go = getattr(col, "game_object", None)
        self._entry_version[idx] = go.transform._version if go is not None else -1

        leaf = self._entry_leaf[idx]
        if leaf < 0:
            return False

        mnx = mny = mnz = _INF
        mxx = mxy = mxz = -_INF
        aabbs = self._entry_aabb
        for item_idx in self._leaf_items[leaf]:
            b = aabbs[item_idx]
            if b[0] < mnx:
                mnx = b[0]
            if b[1] < mny:
                mny = b[1]
            if b[2] < mnz:
                mnz = b[2]
            if b[3] > mxx:
                mxx = b[3]
            if b[4] > mxy:
                mxy = b[4]
            if b[5] > mxz:
                mxz = b[5]

        self._min_x[leaf] = mnx
        self._min_y[leaf] = mny
        self._min_z[leaf] = mnz
        self._max_x[leaf] = mxx
        self._max_y[leaf] = mxy
        self._max_z[leaf] = mxz

        nid = self._parent[leaf]
        while nid >= 0:
            left = self._left[nid]
            right = self._right[nid]
            n_mnx = self._min_x[left] if self._min_x[left] < self._min_x[right] else self._min_x[right]
            n_mny = self._min_y[left] if self._min_y[left] < self._min_y[right] else self._min_y[right]
            n_mnz = self._min_z[left] if self._min_z[left] < self._min_z[right] else self._min_z[right]
            n_mxx = self._max_x[left] if self._max_x[left] > self._max_x[right] else self._max_x[right]
            n_mxy = self._max_y[left] if self._max_y[left] > self._max_y[right] else self._max_y[right]
            n_mxz = self._max_z[left] if self._max_z[left] > self._max_z[right] else self._max_z[right]
            if (
                n_mnx == self._min_x[nid]
                and n_mny == self._min_y[nid]
                and n_mnz == self._min_z[nid]
                and n_mxx == self._max_x[nid]
                and n_mxy == self._max_y[nid]
                and n_mxz == self._max_z[nid]
            ):
                break
            self._min_x[nid] = n_mnx
            self._min_y[nid] = n_mny
            self._min_z[nid] = n_mnz
            self._max_x[nid] = n_mxx
            self._max_y[nid] = n_mxy
            self._max_z[nid] = n_mxz
            nid = self._parent[nid]
        return True

    def refit_colliders(self, colliders: Collection[Collider3D]) -> bool:
        """Incrementally refit only *colliders*.

        Returns True if all refitted in-place, or False if a full rebuild is
        required (e.g. a collider gained/lost its AABB or is not indexed).
        """
        any_refit = False
        col_to_entry = self._col_to_entry
        for col in colliders:
            idx = col_to_entry.get(id(col))
            if idx is None:
                return False
            if not self._refit_entry(idx):
                return False
            any_refit = True
        if any_refit:
            self.refit_count += 1
        return True

    def sync(self) -> None:
        """Detect any moved or bounds-changed colliders and refit/rebuild."""
        dirty_indices: List[int] = []
        for idx, col in enumerate(self._colliders):
            go = getattr(col, "game_object", None)
            ver = go.transform._version if go is not None else -1
            if (
                getattr(col, "_transform_dirty", False)
                or ver != self._entry_version[idx]
                or col.aabb is not self._entry_aabb_ref[idx]
            ):
                dirty_indices.append(idx)

        if self._no_aabb_colliders:
            for col in self._no_aabb_colliders:
                if col.get_world_aabb() is not None:
                    all_cols = list(self._colliders) + list(self._no_aabb_colliders)
                    self.rebuild(all_cols)
                    return

        if not dirty_indices:
            return
        if len(dirty_indices) > max(32, len(self._colliders) // 4):
            all_cols = list(self._colliders) + list(self._no_aabb_colliders)
            self.rebuild(all_cols)
            return
        for idx in dirty_indices:
            if not self._refit_entry(idx):
                all_cols = list(self._colliders) + list(self._no_aabb_colliders)
                self.rebuild(all_cols)
                return
        self.refit_count += 1

    # -- Raycast queries -----------------------------------------------------

    def raycast_closest(
        self,
        origin,
        direction,
        max_distance: float = _INF,
        *,
        ignore: Optional[Collection] = None,
        include_triggers: bool = True,
        include_ignore_mode: bool = False,
        layer_mask: Optional[int] = None,
        query_group: Any = None,
        predicate: Optional[Callable[[Collider3D], bool]] = None,
    ) -> Optional[RaycastHit]:
        """Return the closest hit along the ray, matching brute-force results."""
        orig_arr = np.asarray(origin, dtype=np.float64).reshape(3)
        dir_arr = np.asarray(direction, dtype=np.float64).reshape(3)
        ray = Ray(orig_arr, dir_arr)
        d = ray.direction
        ox = float(ray.origin[0])
        oy = float(ray.origin[1])
        oz = float(ray.origin[2])
        dx = float(d[0])
        dy = float(d[1])
        dz = float(d[2])
        dx_zero = abs(dx) < 1e-12
        dy_zero = abs(dy) < 1e-12
        dz_zero = abs(dz) < 1e-12
        inv_dx = 0.0 if dx_zero else (1.0 / dx)
        inv_dy = 0.0 if dy_zero else (1.0 / dy)
        inv_dz = 0.0 if dz_zero else (1.0 / dz)

        ignore_set = set(ignore) if ignore else None
        best_hit: Optional[RaycastHit] = None
        best_dist = float(max_distance)
        best_order = _INF

        if self._root >= 0:
            min_x = self._min_x
            min_y = self._min_y
            min_z = self._min_z
            max_x = self._max_x
            max_y = self._max_y
            max_z = self._max_z
            left_arr = self._left
            right_arr = self._right
            leaf_items = self._leaf_items
            colliders = self._colliders

            root = self._root
            root_t = _ray_aabb_entry(
                ox, oy, oz, inv_dx, inv_dy, inv_dz,
                dx_zero, dy_zero, dz_zero,
                min_x[root], min_y[root], min_z[root],
                max_x[root], max_y[root], max_z[root],
                best_dist,
            )
            if root_t >= 0.0:
                stack: List[Tuple[int, float]] = [(root, root_t)]
                while stack:
                    nid, entry_t = stack.pop()
                    if entry_t > best_dist + _AABB_EPS:
                        continue
                    items = leaf_items[nid]
                    if items is not None:
                        for idx in items:
                            col = colliders[idx]
                            if not _passes_filters(
                                col, ignore_set, include_triggers,
                                include_ignore_mode, layer_mask, query_group, predicate,
                            ):
                                continue
                            hit = raycast(ray, col)
                            if hit is None or hit.distance < 0.0 or hit.distance > best_dist:
                                continue
                            if (
                                best_hit is None
                                or hit.distance < best_dist
                                or (hit.distance == best_dist and idx < best_order)
                            ):
                                best_hit = hit
                                best_dist = float(hit.distance)
                                best_order = idx
                    else:
                        left = left_arr[nid]
                        right = right_arr[nid]
                        tl = _ray_aabb_entry(
                            ox, oy, oz, inv_dx, inv_dy, inv_dz,
                            dx_zero, dy_zero, dz_zero,
                            min_x[left], min_y[left], min_z[left],
                            max_x[left], max_y[left], max_z[left],
                            best_dist,
                        )
                        tr = _ray_aabb_entry(
                            ox, oy, oz, inv_dx, inv_dy, inv_dz,
                            dx_zero, dy_zero, dz_zero,
                            min_x[right], min_y[right], min_z[right],
                            max_x[right], max_y[right], max_z[right],
                            best_dist,
                        )
                        if tl >= 0.0 and tr >= 0.0:
                            if tl <= tr:
                                stack.append((right, tr))
                                stack.append((left, tl))
                            else:
                                stack.append((left, tl))
                                stack.append((right, tr))
                        elif tl >= 0.0:
                            stack.append((left, tl))
                        elif tr >= 0.0:
                            stack.append((right, tr))

        if self._no_aabb_colliders:
            base = len(self._colliders)
            for off, col in enumerate(self._no_aabb_colliders):
                if not _passes_filters(
                    col, ignore_set, include_triggers,
                    include_ignore_mode, layer_mask, query_group, predicate,
                ):
                    continue
                hit = raycast(ray, col)
                if hit is None or hit.distance < 0.0 or hit.distance > best_dist:
                    continue
                order = base + off
                if (
                    best_hit is None
                    or hit.distance < best_dist
                    or (hit.distance == best_dist and order < best_order)
                ):
                    best_hit = hit
                    best_dist = float(hit.distance)
                    best_order = order

        return best_hit

    def raycast_all(
        self,
        origin,
        direction,
        max_distance: float = _INF,
        *,
        ignore: Optional[Collection] = None,
        include_triggers: bool = True,
        include_ignore_mode: bool = False,
        layer_mask: Optional[int] = None,
        query_group: Any = None,
        predicate: Optional[Callable[[Collider3D], bool]] = None,
    ) -> List[RaycastHit]:
        """Return all hits along the ray within *max_distance*, sorted by distance."""
        orig_arr = np.asarray(origin, dtype=np.float64).reshape(3)
        dir_arr = np.asarray(direction, dtype=np.float64).reshape(3)
        ray = Ray(orig_arr, dir_arr)
        d = ray.direction
        ox = float(ray.origin[0])
        oy = float(ray.origin[1])
        oz = float(ray.origin[2])
        dx = float(d[0])
        dy = float(d[1])
        dz = float(d[2])
        dx_zero = abs(dx) < 1e-12
        dy_zero = abs(dy) < 1e-12
        dz_zero = abs(dz) < 1e-12
        inv_dx = 0.0 if dx_zero else (1.0 / dx)
        inv_dy = 0.0 if dy_zero else (1.0 / dy)
        inv_dz = 0.0 if dz_zero else (1.0 / dz)

        ignore_set = set(ignore) if ignore else None
        max_d = float(max_distance)
        hits: List[RaycastHit] = []

        if self._root >= 0:
            min_x = self._min_x
            min_y = self._min_y
            min_z = self._min_z
            max_x = self._max_x
            max_y = self._max_y
            max_z = self._max_z
            left_arr = self._left
            right_arr = self._right
            leaf_items = self._leaf_items
            colliders = self._colliders

            root = self._root
            if _ray_aabb_entry(
                ox, oy, oz, inv_dx, inv_dy, inv_dz,
                dx_zero, dy_zero, dz_zero,
                min_x[root], min_y[root], min_z[root],
                max_x[root], max_y[root], max_z[root],
                max_d,
            ) >= 0.0:
                stack: List[int] = [root]
                while stack:
                    nid = stack.pop()
                    items = leaf_items[nid]
                    if items is not None:
                        for idx in items:
                            col = colliders[idx]
                            if not _passes_filters(
                                col, ignore_set, include_triggers,
                                include_ignore_mode, layer_mask, query_group, predicate,
                            ):
                                continue
                            hit = raycast(ray, col)
                            if hit is not None and 0.0 <= hit.distance <= max_d:
                                hits.append(hit)
                    else:
                        left = left_arr[nid]
                        right = right_arr[nid]
                        if _ray_aabb_entry(
                            ox, oy, oz, inv_dx, inv_dy, inv_dz,
                            dx_zero, dy_zero, dz_zero,
                            min_x[left], min_y[left], min_z[left],
                            max_x[left], max_y[left], max_z[left],
                            max_d,
                        ) >= 0.0:
                            stack.append(left)
                        if _ray_aabb_entry(
                            ox, oy, oz, inv_dx, inv_dy, inv_dz,
                            dx_zero, dy_zero, dz_zero,
                            min_x[right], min_y[right], min_z[right],
                            max_x[right], max_y[right], max_z[right],
                            max_d,
                        ) >= 0.0:
                            stack.append(right)

        if self._no_aabb_colliders:
            for col in self._no_aabb_colliders:
                if not _passes_filters(
                    col, ignore_set, include_triggers,
                    include_ignore_mode, layer_mask, query_group, predicate,
                ):
                    continue
                hit = raycast(ray, col)
                if hit is not None and 0.0 <= hit.distance <= max_d:
                    hits.append(hit)

        hits.sort(key=lambda h: h.distance)
        return hits
