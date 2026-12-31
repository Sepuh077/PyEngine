"""Collision detection and response for the 3D world.

Mixed into Window3D; methods use the window's state.
"""
import math
import numpy as np
from collections import defaultdict
from engine.gameobject import GameObject
from engine.types import Vector3
from engine.component import Script
from engine.physics.world import get_physics_world
from engine.d3.physics import Collider3D, CollisionMode, CollisionRelation
from engine.d3.physics.rigidbody import Rigidbody3D
from engine.d3.physics.collision import get_collision_manifold
from engine.d3.physics.batch_collision import batch_collision_pack_e2e, batch_continuous_sweep, batch_narrowphase_bool_3d, batch_narrowphase_manifold_3d


class _PhysicsStepMixin:
    """Collision detection and response for the 3D world."""

    def _resolve_collision(self, a: GameObject, b: GameObject, manifold,
                            col_a=None, col_b=None, velocity_only=False):
        """Separate overlapping objects and apply impulse-based collision response.

        Uses physics-material properties (bounciness, friction) on the colliders
        together with each rigidbody's mass **and** world-space inertia tensor
        so off-center contacts produce correct spin (rotational response).

        When *velocity_only* is True, skip positional depenetration and sleep
        logic — only re-solve impulses with the current body velocities.  This
        is used by the multi-iteration solver on passes 1…N-1.

        Parameters
        ----------
        a, b : GameObjects involved in the collision.
        manifold : CollisionManifold with *normal* (from B towards A), *depth*,
            and optional *contact_point* / *contact_points*.
        col_a, col_b : The Collider3D instances (optional; looked up if None).
        velocity_only : bool — when True skip depenetration + sleep (iteration passes).
        """
        from engine.d3.physics import Collider3D
        from engine.d3.physics.rigidbody import Rigidbody3D
        from engine.d3.physics.types import PhysicsMaterialCombine
        from engine.d3.physics.response import (
            resolve_contact_3d,
            resolve_contacts_3d_multi,
            body_state_from_rigidbody,
            apply_body_state,
            estimate_contact_point,
            stabilize_contact_point,
            apply_split_positional_correction,
            select_manifold_support,
            _as_np3,
            _face_align_from_rotation,
        )
        from engine.types import Vector3

        depth = getattr(manifold, 'depth', 0.0)
        # First pass needs positive penetration to depenetrate. Velocity-only
        # re-solves (solver iterations) must still run when barely touching
        # (depth ~ 0) so multi-point / stacked contacts can converge.
        if depth <= 0 and not velocity_only:
            return
        normal = manifold.normal

        def _rb_of(go):
            rb = getattr(go, '_rigidbody', None)
            if rb is not None and not isinstance(rb, Rigidbody3D):
                rb = go.get_component(Rigidbody3D)
            if rb is None:
                rb = go.get_component(Rigidbody3D)
            return rb

        rb_a = _rb_of(a)
        rb_b = _rb_of(b)

        def _immovable(rb):
            if rb is None:
                return True
            return bool(getattr(rb, 'is_static', False) or getattr(rb, 'is_kinematic', False))

        a_static = _immovable(rb_a)
        b_static = _immovable(rb_b)

        if a_static and b_static:
            return

        if not velocity_only:
            # Depenetration: full separation against static geometry (CCD sliding
            # tests and visible floor contact). Tiny slop only for two dynamic bodies
            # to reduce jitter in stacks.
            if a_static or b_static:
                push = depth + 1e-6
            else:
                PENETRATION_SLOP = 0.001
                push = max(0.0, depth - PENETRATION_SLOP) * 0.95
                if push > 0.0:
                    push += 1e-6

            # Both asleep: only skip if already fully separated (no visible sink).
            a_sleep = rb_a is not None and getattr(rb_a, 'is_sleeping', False)
            b_sleep = rb_b is not None and getattr(rb_b, 'is_sleeping', False)
            if a_sleep and (b_sleep or b_static) and depth < 0.002:
                return
            if b_sleep and (a_sleep or a_static) and depth < 0.002:
                return
            # Sleeping but still penetrating → wake and finish depenetration
            if depth >= 0.002:
                if a_sleep and not a_static:
                    rb_a.wake()
                    a_sleep = False
                if b_sleep and not b_static:
                    rb_b.wake()
                    b_sleep = False

            # Wake only when something is still moving (true impact), never on
            # resting floor contact — that was making bodies look weightless.
            def _speed(rb):
                if rb is None:
                    return 0.0
                v = rb.velocity
                w = rb.angular_velocity
                return float(
                    (v.x * v.x + v.y * v.y + v.z * v.z) ** 0.5
                    + 0.25 * (w.x * w.x + w.y * w.y + w.z * w.z) ** 0.5
                )

            impact = max(_speed(rb_a) if not a_static else 0.0,
                         _speed(rb_b) if not b_static else 0.0) > 0.25
            if impact:
                if a_sleep:
                    rb_a.wake()
                    a_sleep = False
                if b_sleep:
                    rb_b.wake()
                    b_sleep = False

        # --- Material combine (before separation so col_a/col_b are known) ---
        if col_a is None:
            col_a = a.get_component(Collider3D)
        if col_b is None:
            col_b = b.get_component(Collider3D)

        bounciness_a = getattr(col_a, 'bounciness', 0.0) if col_a else 0.0
        bounciness_b = getattr(col_b, 'bounciness', 0.0) if col_b else 0.0
        bm_a = getattr(col_a, 'bounce_combine', PhysicsMaterialCombine.AVERAGE) if col_a else PhysicsMaterialCombine.AVERAGE
        bm_b = getattr(col_b, 'bounce_combine', PhysicsMaterialCombine.AVERAGE) if col_b else PhysicsMaterialCombine.AVERAGE
        restitution = PhysicsMaterialCombine.combine(bounciness_a, bounciness_b, bm_a, bm_b)

        sf_a = getattr(col_a, 'static_friction', 0.6) if col_a else 0.6
        sf_b = getattr(col_b, 'static_friction', 0.6) if col_b else 0.6
        df_a = getattr(col_a, 'dynamic_friction', 0.4) if col_a else 0.4
        df_b = getattr(col_b, 'dynamic_friction', 0.4) if col_b else 0.4
        fc_a = getattr(col_a, 'friction_combine', PhysicsMaterialCombine.AVERAGE) if col_a else PhysicsMaterialCombine.AVERAGE
        fc_b = getattr(col_b, 'friction_combine', PhysicsMaterialCombine.AVERAGE) if col_b else PhysicsMaterialCombine.AVERAGE
        static_fric = PhysicsMaterialCombine.combine(sf_a, sf_b, fc_a, fc_b)
        dynamic_fric = PhysicsMaterialCombine.combine(df_a, df_b, fc_a, fc_b)

        # --- Contact normal + support (face rest vs hanging-off tip) ---
        n_arr = _as_np3(normal)
        n_len = float(np.linalg.norm(n_arr))
        if n_len > 1e-12:
            n_arr = n_arr / n_len
        face_align_a = 0.0 if a_static else _face_align_from_rotation(a, n_arr)
        face_align_b = 0.0 if b_static else _face_align_from_rotation(b, n_arr)

        com_dyn = a.transform.position if not a_static else b.transform.position
        partial = bool(getattr(manifold, 'partial_support', False))
        multi_pts, cp, _cluster_off = select_manifold_support(
            getattr(manifold, 'contact_point', None),
            getattr(manifold, 'contact_points', None),
            com_dyn,
            n_arr,
            face_align_a,
            face_align_b,
            partial_support=partial,
        )
        if cp is None:
            cp = estimate_contact_point(
                a.transform.position, b.transform.position, normal, depth
            )

        if not velocity_only:
            # Positional separation uses the same support point as the impulse
            # so a corner on a stair rotates the body instead of hoisting COM.
            # Rotation is only allowed for a real partial support (hanging).
            if push > 0.0:
                if a_static:
                    apply_split_positional_correction(
                        b.transform, cp if cp is not None else b.transform.position,
                        -n_arr, push, allow_rotation=partial,
                    )
                    if col_b is not None:
                        col_b._transform_dirty = True
                        col_b.update_bounds()
                elif b_static:
                    apply_split_positional_correction(
                        a.transform, cp if cp is not None else a.transform.position,
                        n_arr, push, allow_rotation=partial,
                    )
                    if col_a is not None:
                        col_a._transform_dirty = True
                        col_a.update_bounds()
                else:
                    apply_split_positional_correction(
                        a.transform, cp if cp is not None else a.transform.position,
                        n_arr, push * 0.5, allow_rotation=partial,
                    )
                    apply_split_positional_correction(
                        b.transform, cp if cp is not None else b.transform.position,
                        -n_arr, push * 0.5, allow_rotation=partial,
                    )
                    if col_a is not None:
                        col_a._transform_dirty = True
                        col_a.update_bounds()
                    if col_b is not None:
                        col_b._transform_dirty = True
                        col_b.update_bounds()

        pos_a, vel_a, omega_a, inv_mass_a, i_inv_a = body_state_from_rigidbody(
            rb_a, a, a_static
        )
        pos_b, vel_b, omega_b, inv_mass_b, i_inv_b = body_state_from_rigidbody(
            rb_b, b, b_static
        )

        if multi_pts is not None:
            result = resolve_contacts_3d_multi(
                pos_a=pos_a, vel_a=vel_a, omega_a=omega_a,
                inv_mass_a=inv_mass_a, i_inv_a=i_inv_a,
                pos_b=pos_b, vel_b=vel_b, omega_b=omega_b,
                inv_mass_b=inv_mass_b, i_inv_b=i_inv_b,
                contact_points=multi_pts, normal=normal,
                restitution=restitution,
                static_friction=static_fric,
                dynamic_friction=dynamic_fric,
                face_align_a=face_align_a,
                face_align_b=face_align_b,
            )
        else:
            cp = stabilize_contact_point(
                a.transform.position, b.transform.position, cp, normal, depth,
                face_align_a=face_align_a, face_align_b=face_align_b,
            )
            result = resolve_contact_3d(
                pos_a=pos_a, vel_a=vel_a, omega_a=omega_a,
                inv_mass_a=inv_mass_a, i_inv_a=i_inv_a,
                pos_b=pos_b, vel_b=vel_b, omega_b=omega_b,
                inv_mass_b=inv_mass_b, i_inv_b=i_inv_b,
                contact_point=cp, normal=normal,
                restitution=restitution,
                static_friction=static_fric,
                dynamic_friction=dynamic_fric,
                face_align_a=face_align_a,
                face_align_b=face_align_b,
            )
        new_va, new_oa, new_vb, new_ob, unstable = result

        if rb_a is not None and not a_static:
            apply_body_state(rb_a, new_va, new_oa, allow_sleep=not unstable)
        if rb_b is not None and not b_static:
            apply_body_state(rb_b, new_vb, new_ob, allow_sleep=not unstable)

    @staticmethod
    def _resolve_velocity_3d_py(vx_a, vy_a, vz_a, vx_b, vy_b, vz_b,
                                 nx, ny, nz, inv_mass_a, inv_mass_b,
                                 restitution, static_fric, dynamic_fric):
        """Pure-Python impulse-based collision response (3D)."""
        import math

        rvx = vx_a - vx_b
        rvy = vy_a - vy_b
        rvz = vz_a - vz_b
        vel_along_normal = rvx * nx + rvy * ny + rvz * nz

        if vel_along_normal > 0:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        inv_mass_sum = inv_mass_a + inv_mass_b
        if inv_mass_sum < 1e-12:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        # Normal impulse
        j = -(1.0 + restitution) * vel_along_normal / inv_mass_sum
        vx_a += j * inv_mass_a * nx
        vy_a += j * inv_mass_a * ny
        vz_a += j * inv_mass_a * nz
        vx_b -= j * inv_mass_b * nx
        vy_b -= j * inv_mass_b * ny
        vz_b -= j * inv_mass_b * nz

        # Friction impulse
        rvx = vx_a - vx_b
        rvy = vy_a - vy_b
        rvz = vz_a - vz_b
        vt = rvx * nx + rvy * ny + rvz * nz
        tx = rvx - vt * nx
        ty = rvy - vt * ny
        tz = rvz - vt * nz
        t_mag = math.sqrt(tx * tx + ty * ty + tz * tz)

        if t_mag < 1e-10:
            return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

        tx /= t_mag
        ty /= t_mag
        tz /= t_mag
        jt = -(rvx * tx + rvy * ty + rvz * tz) / inv_mass_sum

        if abs(jt) < j * static_fric:
            vx_a += jt * inv_mass_a * tx
            vy_a += jt * inv_mass_a * ty
            vz_a += jt * inv_mass_a * tz
            vx_b -= jt * inv_mass_b * tx
            vy_b -= jt * inv_mass_b * ty
            vz_b -= jt * inv_mass_b * tz
        else:
            jt_c = -j * dynamic_fric if jt < 0 else j * dynamic_fric
            vx_a += jt_c * inv_mass_a * tx
            vy_a += jt_c * inv_mass_a * ty
            vz_a += jt_c * inv_mass_a * tz
            vx_b -= jt_c * inv_mass_b * tx
            vy_b -= jt_c * inv_mass_b * ty
            vz_b -= jt_c * inv_mass_b * tz

        return (vx_a, vy_a, vz_a, vx_b, vy_b, vz_b)

    def _process_collisions(self):
        get_physics_world(self).begin_step()

        # Use cached scene colliders when running with a Scene; fall back to
        # scanning window.objects otherwise.
        scene = getattr(self, '_current_scene', None)
        if scene is not None and hasattr(scene, 'get_colliders_3d'):
            all_cols = scene.get_colliders_3d()
        else:
            all_cols = getattr(self, '_coll_all_cols', None)
            if all_cols is None:
                all_cols = []
                self._coll_all_cols = all_cols
            else:
                all_cols.clear()
            for o in self._active_objects():
                all_cols.extend(o.get_components(Collider3D))
        if not all_cols:
            return

        # Reuse working containers across physics steps
        current_collisions = getattr(self, '_coll_current', None)
        if current_collisions is None:
            current_collisions = {}
            self._coll_current = current_collisions
        else:
            current_collisions.clear()

        rb_cache = getattr(self, '_coll_rb_cache', None)
        if rb_cache is None:
            rb_cache = {}
            self._coll_rb_cache = rb_cache
        else:
            rb_cache.clear()

        solid_contacts = getattr(self, '_coll_solid_contacts', None)
        if solid_contacts is None:
            solid_contacts = []
            self._coll_solid_contacts = solid_contacts
        else:
            solid_contacts.clear()

        skip_discrete = getattr(self, '_coll_skip_discrete', None)
        if skip_discrete is None:
            skip_discrete = set()
            self._coll_skip_discrete = skip_discrete
        else:
            skip_discrete.clear()

        solid_pairs = getattr(self, '_coll_solid_pairs', None)
        if solid_pairs is None:
            solid_pairs = []
            self._coll_solid_pairs = solid_pairs
        else:
            solid_pairs.clear()

        trigger_pairs = getattr(self, '_coll_trigger_pairs', None)
        if trigger_pairs is None:
            trigger_pairs = []
            self._coll_trigger_pairs = trigger_pairs
        else:
            trigger_pairs.clear()

        def _record_collision(ca, cb):
            sa = current_collisions.get(ca)
            if sa is None:
                current_collisions[ca] = {cb}
            else:
                sa.add(cb)
            sb = current_collisions.get(cb)
            if sb is None:
                current_collisions[cb] = {ca}
            else:
                sb.add(ca)

        # Ensure all bounds are up to date & check if any continuous mover exists
        has_any_continuous = False
        for c in all_cols:
            c.update_bounds()
            if c.collision_mode == CollisionMode.CONTINUOUS:
                has_any_continuous = True

        def _rb_of(go):
            if go is None:
                return None
            rid = id(go)
            if rid in rb_cache:
                return rb_cache[rid]
            rb = getattr(go, '_rigidbody', None)
            if rb is not None and not isinstance(rb, Rigidbody3D):
                rb = go.get_component(Rigidbody3D)
            rb_cache[rid] = rb
            return rb

        def _is_initiator(c) -> bool:
            """Outer-loop eligibility (matches historical 3D behaviour)."""
            if c.collision_mode == CollisionMode.IGNORE:
                return False
            rb = _rb_of(c.game_object)
            if rb is not None and rb.is_static:
                return False
            if rb is not None and getattr(rb, "is_sleeping", False):
                return False
            return True

        # =============================================================
        # Batch broadphase (Cython pack e2e: SAP + pair types)
        # =============================================================
        raw_pairs, _pair_types = batch_collision_pack_e2e(all_cols)  # (M, 2) i < j
        n_cols = len(all_cols)

        # =============================================================
        # Continuous collision — only allocate & sweep if any CONTINUOUS mover exists
        # =============================================================
        if has_any_continuous:
            bp_neighbors = defaultdict(set)
            for k in range(len(raw_pairs)):
                i = int(raw_pairs[k, 0])
                j = int(raw_pairs[k, 1])
                bp_neighbors[i].add(j)
                bp_neighbors[j].add(i)

            prev_buf = getattr(self, '_coll_prev_pos', None)
            curr_buf = getattr(self, '_coll_curr_pos', None)
            if prev_buf is None or curr_buf is None or prev_buf.shape[0] < n_cols:
                cap = max(n_cols, (prev_buf.shape[0] * 2) if prev_buf is not None else 64)
                prev_buf = np.zeros((cap, 3), dtype=np.float64)
                curr_buf = np.zeros((cap, 3), dtype=np.float64)
                self._coll_prev_pos = prev_buf
                self._coll_curr_pos = curr_buf
            prev_pos = prev_buf[:n_cols]
            curr_pos = curr_buf[:n_cols]
            prev_pos.fill(0.0)
            curr_pos.fill(0.0)
            for i, c in enumerate(all_cols):
                go = c.game_object
                if go is None:
                    continue
                pp = go.transform._prev_position
                cp = go.transform._local_position
                prev_pos[i, 0] = float(pp.x)
                prev_pos[i, 1] = float(pp.y)
                prev_pos[i, 2] = float(pp.z)
                curr_pos[i, 0] = float(cp.x)
                curr_pos[i, 1] = float(cp.y)
                curr_pos[i, 2] = float(cp.z)

            cont_neighbors = defaultdict(set)
            _sw_mins, _sw_maxs, cont_pairs, step_counts = batch_continuous_sweep(
                all_cols, prev_pos, curr_pos, step_size=0.1
            )
            for k in range(len(cont_pairs)):
                i = int(cont_pairs[k, 0])
                j = int(cont_pairs[k, 1])
                cont_neighbors[i].add(j)
                cont_neighbors[j].add(i)

            for idx_a, ca in enumerate(all_cols):
                if not _is_initiator(ca):
                    continue
                a = ca.game_object
                if ca.collision_mode != CollisionMode.CONTINUOUS or a is None:
                    continue

                delta = a.transform._local_position - a.transform._prev_position
                speed = np.linalg.norm(delta)
                if speed <= 1e-6:
                    continue
                steps = max(1, int(step_counts[idx_a]))
                if steps <= 1:
                    steps = max(1, int(speed / 0.1))
                if steps <= 1:
                    continue

                a.transform._local_position = Vector3(a.transform._prev_position)
                a.transform._mark_dirty()
                step = delta / steps
                last_safe = Vector3(a.transform._local_position)

                cont_idxs = list(cont_neighbors.get(idx_a, ()))
                if not cont_idxs:
                    cont_idxs = list(bp_neighbors.get(idx_a, ()))
                if not cont_idxs:
                    cont_idxs = [i for i in range(n_cols) if i != idx_a]

                for _ in range(steps):
                    a.transform._local_position = a.transform._local_position + step
                    a.transform._mark_dirty()
                    ca.update_bounds()
                    hit_solid = False
                    for idx_b in cont_idxs:
                        cb = all_cols[idx_b]
                        if cb is ca or cb.game_object is a:
                            continue
                        relation = ca.group.get_relation(cb.group)
                        if relation == CollisionRelation.IGNORE:
                            continue
                        if ca.check_collision(cb):
                            _record_collision(ca, cb)
                            if relation == CollisionRelation.SOLID:
                                manifold = get_collision_manifold(ca, cb)
                                if manifold:
                                    self._resolve_collision(
                                        a, cb.game_object, manifold, col_a=ca, col_b=cb
                                    )
                                    step_np = np.array(
                                        [float(step[0]), float(step[1]), float(step[2])]
                                    )
                                    dot = float(np.dot(step_np, manifold.normal))
                                    if dot < 0:
                                        step_np -= dot * manifold.normal
                                        step = Vector3(step_np)
                                    solid_contacts.append(
                                        (a, cb.game_object, manifold, ca, cb)
                                    )
                                else:
                                    a.transform._local_position = Vector3(last_safe)
                                    a.transform._mark_dirty()
                                    rb = _rb_of(a)
                                    if rb is not None:
                                        rb.velocity = Vector3.zero()
                                hit_solid = True
                                break
                    if hit_solid:
                        step_np = np.array(
                            [float(step[0]), float(step[1]), float(step[2])]
                        )
                        if np.linalg.norm(step_np) < 1e-6:
                            break
                    last_safe = Vector3(a.transform._local_position)
                else:
                    skip_discrete.add(idx_a)

        # =============================================================
        # Discrete batch narrowphase on broadphase pairs (raw_pairs has i < j)
        # =============================================================
        for k in range(len(raw_pairs)):
            i = int(raw_pairs[k, 0])
            j = int(raw_pairs[k, 1])
            ca, cb = all_cols[i], all_cols[j]
            if ca.game_object is not None and ca.game_object is cb.game_object:
                continue

            init_i = _is_initiator(ca) and (not skip_discrete or i not in skip_discrete)
            init_j = _is_initiator(cb) and (not skip_discrete or j not in skip_discrete)
            if not init_i and not init_j:
                continue

            if init_i and (not init_j or i < j):
                ia, ib = i, j
            elif init_j:
                ia, ib = j, i
            else:
                continue

            ca, cb = all_cols[ia], all_cols[ib]
            relation = ca.group.get_relation(cb.group)
            if relation == CollisionRelation.IGNORE:
                continue
            if relation == CollisionRelation.SOLID:
                solid_pairs.append((ia, ib))
            else:
                trigger_pairs.append((ia, ib))

        if solid_pairs:
            pairs_arr = np.asarray(solid_pairs, dtype=np.int32)
            for ia, ib, manifold in batch_narrowphase_manifold_3d(all_cols, pairs_arr):
                if manifold is None:
                    continue
                ca, cb = all_cols[ia], all_cols[ib]
                _record_collision(ca, cb)
                go_a, go_b = ca.game_object, cb.game_object
                self._resolve_collision(go_a, go_b, manifold, col_a=ca, col_b=cb)
                solid_contacts.append((go_a, go_b, manifold, ca, cb))

        if trigger_pairs:
            pairs_arr = np.asarray(trigger_pairs, dtype=np.int32)
            for ia, ib, hit in batch_narrowphase_bool_3d(all_cols, pairs_arr):
                if not hit:
                    continue
                ca, cb = all_cols[ia], all_cols[ib]
                _record_collision(ca, cb)

        # =====================================================================
        # Multi-iteration sequential-impulse solver (passes 1..N-1)
        # =====================================================================
        n_iters = max(1, int(self.SOLVER_ITERATIONS)) - 1
        if n_iters > 0 and solid_contacts:
            for _iter in range(n_iters):
                for go_a, go_b, manifold, ca, cb in solid_contacts:
                    self._resolve_collision(
                        go_a, go_b, manifold,
                        col_a=ca, col_b=cb,
                        velocity_only=True,
                    )

        # Update collision events (per-collider _current_collisions)
        for c in all_cols:
            prev = c._current_collisions
            now = current_collisions.get(c)
            if not now and not prev:
                continue
            if now is None:
                for oc in prev:
                    c.OnCollisionExit(oc)
                    if c.game_object:
                        for script in c.game_object.get_components(Script):
                            script.on_collision_exit(oc)
                prev.clear()
                continue
            for oc in now - prev:
                c.OnCollisionEnter(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_enter(oc)
            for oc in now & prev:
                c.OnCollisionStay(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_stay(oc)
            for oc in prev - now:
                c.OnCollisionExit(oc)
                if c.game_object:
                    for script in c.game_object.get_components(Script):
                        script.on_collision_exit(oc)
            c._current_collisions = now.copy()

        # Update prev position for continuous collision tracking
        if has_any_continuous:
            for obj in self._active_objects():
                obj.transform._update_prev_position()
        else:
            for c in all_cols:
                go = c.game_object
                if go is not None:
                    go.transform._update_prev_position()
