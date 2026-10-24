"""Headless benchmark for the lightweight 3D particle system.

Separates the two costs that scale with particle count: the simulation tick
(`_update_lightweight`) and packing the instance buffer (`get_render_data`).

Run:
    python benchmarks/bench_particles.py [MAX_PARTICLES] [FRAMES] [curves|plain] [3d|2d]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_system_2d(n, curves):
    from engine.d2.particle import ParticleBurst2D, ParticleSystem2D

    kwargs = dict(
        max_particles=n,
        particle_life=3.0,
        speed=4.0,
        size=0.2,
        burst=ParticleBurst2D(count=max(1, n // 10), interval=0.016),
        loop=True,
        play_on_awake=False,
    )
    if curves:
        kwargs.update(
            size_over_lifetime=lambda t: 0.2 * (1.0 - t),
            color_over_lifetime=lambda t: (1.0, 1.0 - t, 0.0, 1.0 - t),
        )
    return ParticleSystem2D(**kwargs)


def make_system(n, curves):
    from engine.d3.particle import ParticleBurst, ParticleSystem

    kwargs = dict(
        max_particles=n,
        particle_life=3.0,
        speed=4.0,
        size=0.2,
        # Emit the whole pool quickly so the steady state is "mostly active".
        burst=ParticleBurst(count=max(1, n // 10), interval=0.016),
        loop=True,
        use_lightweight=True,
    )
    if curves:
        kwargs.update(
            size_over_lifetime=lambda t: 0.2 * (1.0 - t),
            color_over_lifetime=lambda t: (1.0, 1.0 - t, 0.0, 1.0 - t),
        )
    return ParticleSystem(**kwargs)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    curves = (sys.argv[3] if len(sys.argv) > 3 else "plain") == "curves"
    dim = sys.argv[4] if len(sys.argv) > 4 else "3d"

    from engine.component import Time
    from engine.gameobject import GameObject

    dt = 1.0 / 60.0
    Time.delta_time = dt

    if dim == "2d":
        ps = make_system_2d(n, curves)
        host = GameObject()
        host.add_component(ps)
        ps.play()
        tick = ps.update

        def count():
            # Works against both the pooled and the pre-pool implementations.
            pool = getattr(ps, "_light_pool", None)
            if pool is not None:
                return int(pool.active.sum())
            return sum(1 for p in ps._particles if p.active)

    else:
        ps = make_system(n, curves)
        host = GameObject()
        host.add_component(ps)
        ps.play()
        tick = lambda: ps._update_lightweight(dt)
        count = ps.active_count

    # Warm up and fill the pool.
    for _ in range(240):
        tick()

    active = count()

    t0 = time.perf_counter()
    for _ in range(frames):
        tick()
    sim = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(frames):
        ps.get_render_data()
    pack = time.perf_counter() - t0

    total_ms = (sim + pack) / frames * 1000.0
    print(f"[{dim}] pool={n} active={active} curves={curves}")
    print(f"  simulate   / frame: {sim / frames * 1000.0:8.3f} ms")
    print(f"  pack data  / frame: {pack / frames * 1000.0:8.3f} ms")
    print(f"  TOTAL      / frame: {total_ms:8.3f} ms"
          f"   ({1000.0 / total_ms if total_ms else 0:8.1f} fps budget)")
    if active:
        print(f"  per active particle: {(sim + pack) / frames / active * 1e9:8.1f} ns")


if __name__ == "__main__":
    main()
