"""Headless benchmark for the update path: scripts, transforms and physics.

Complements bench_frame.py, which measures draw submission.  Here every object
carries a Script that moves it, so the cost is the game loop plus transform and
physics work rather than rendering.

Run:
    python benchmarks/bench_update.py [N] [FRAMES]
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

import math


def build_scene(n):
    from engine.component import Script
    from engine.d3 import Scene3D, Time, create_cube

    class Spin(Script):
        def start(self):
            self.t = 0.0

        def update(self):
            self.t += Time.delta_time
            tr = self.game_object.transform
            tr.position = (tr.position.x, math.sin(self.t) * 2.0, tr.position.z)
            tr.rotation = (0.0, self.t * 40.0, 0.0)

    class BenchScene(Scene3D):
        def setup(self):
            super().setup()
            side = max(1, int(n ** 0.5))
            for i in range(n):
                row, col = divmod(i, side)
                obj = create_cube(
                    position=((col - side / 2) * 3.0, 0.0, (row - side / 2) * 3.0),
                )
                obj.add_component(Spin())
                self.add_object(obj)
            self.camera.position = (0, 40, 70)
            self.camera.look_at((0, 0, 0))

    return BenchScene()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 60

    from tests.window_support import make_window3d

    window = make_window3d(96, 72, "bench-update")
    scene = build_scene(n)
    window.show_scene(scene)

    render_t = [0.0]
    real_render = window._render

    def timed_render():
        t = time.perf_counter()
        real_render()
        render_t[0] += time.perf_counter() - t

    window._render = timed_render

    for _ in range(15):
        window.tick(0)
    render_t[0] = 0.0

    t0 = time.perf_counter()
    for _ in range(frames):
        window.tick(0)
    total = time.perf_counter() - t0

    per = total / frames * 1000.0
    rnd = render_t[0] / frames * 1000.0
    print(f"objects (all scripted): {len(scene.objects)}")
    print(f"update  / frame: {per - rnd:8.3f} ms")
    print(f"render  / frame: {rnd:8.3f} ms")
    print(f"TOTAL   / frame: {per:8.3f} ms   ({1000.0 / per:7.1f} FPS)")


if __name__ == "__main__":
    main()
