"""Check the pooled particle system reproduces the previous implementation.

Runs a fixed-seed emitter for a number of frames and prints a digest of the
render data.  Run it on this revision and on an older one; identical digests
mean the NumPy pool simulates exactly what the per-object loop did.

    python benchmarks/verify_particles.py [3d|2d] [FRAMES]
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


def build(dim, curves):
    from engine.component import Time
    from engine.gameobject import GameObject

    Time.delta_time = 1.0 / 60.0

    kwargs = dict(
        max_particles=64,
        particle_life=0.9,
        speed=3.0,
        size=0.5,
        gravity_scale=1.0,
        loop=True,
        play_on_awake=False,
        color=(0.9, 0.4, 0.1),
    )
    if curves:
        kwargs.update(
            size_over_lifetime=lambda t: 0.5 * (1.0 - t),
            color_over_lifetime=lambda t: (1.0, 1.0 - t, 0.0, 1.0 - t),
        )

    if dim == "2d":
        from engine.d2.particle import ParticleBurst2D, ParticleSystem2D
        ps = ParticleSystem2D(burst=ParticleBurst2D(count=7, interval=0.05), **kwargs)
        tick = ps.update
    else:
        from engine.d3.particle import ParticleBurst, ParticleSystem
        ps = ParticleSystem(burst=ParticleBurst(count=7, interval=0.05),
                            use_lightweight=True, **kwargs)
        tick = lambda: ps._update_lightweight(1.0 / 60.0)

    host = GameObject()
    host.add_component(ps)
    # Fixed seed so spawn positions/directions are reproducible.
    ps._rng = random.Random(1234)
    ps.play()
    return ps, tick


def main():
    dim = sys.argv[1] if len(sys.argv) > 1 else "3d"
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 90

    for curves in (False, True):
        ps, tick = build(dim, curves)
        for _ in range(frames):
            tick()
        data = ps.get_render_data()
        # Order-independent digest: the pool may hand out slots in any order.
        if data.size:
            order = np.lexsort(data.T[::-1])
            data = data[order]
        checksum = float(np.abs(data).sum())
        print(f"{dim} curves={int(curves)} rows={data.shape[0]:3d} "
              f"checksum={checksum:.5f} "
              f"first={np.round(data[0], 5).tolist() if data.size else []}")


if __name__ == "__main__":
    main()
