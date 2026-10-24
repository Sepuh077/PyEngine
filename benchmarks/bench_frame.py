"""Headless frame-time benchmark for the 3D update + render path.

Measures CPU time per frame for a scene of N cubes, split into the phases that
dominate a Python engine's frame budget (scene/script update vs draw submission).

Run:
    python benchmarks/bench_frame.py [N] [FRAMES]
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


def build_scene(n, shared_material=True):
    """Grid of n cubes.

    ``shared_material`` models the common case where many objects reuse one
    material (instanceable).  The unique-material case gives every cube its own
    material, which defeats batching and exercises the per-object path.
    """
    from engine.d3 import Scene3D, create_cube
    from engine.d3.object3d import Object3D
    from engine.graphics import LitMaterial
    from engine.types import Color

    class BenchScene(Scene3D):
        def setup(self):
            super().setup()
            side = max(1, int(n ** 0.5))
            shared = LitMaterial(color=(0.8, 0.4, 0.2))
            for i in range(n):
                row, col = divmod(i, side)
                obj = create_cube(
                    position=((col - side / 2) * 3.0, 0.0, (row - side / 2) * 3.0),
                    color=Color.random_bright(),
                )
                if shared_material:
                    obj.get_component(Object3D).material = shared
                self.add_object(obj)
            self.camera.position = (0, 40, 70)
            self.camera.look_at((0, 0, 0))

    return BenchScene()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    shared = (sys.argv[3] if len(sys.argv) > 3 else "shared") == "shared"
    instancing = (sys.argv[4] if len(sys.argv) > 4 else "on") == "on"

    from tests.window_support import make_window3d

    res = int(os.environ.get("BENCH_RES", "640"))
    window = make_window3d(res, max(1, res * 3 // 4), "bench")
    window.enable_instancing = instancing
    scene = build_scene(n, shared_material=shared)
    window.show_scene(scene)
    print(f"objects: {len(scene.objects)}  material={'shared' if shared else 'unique'}  "
          f"instancing={'on' if instancing else 'off'}")

    # Time the render phase separately by wrapping _render.
    render_t = [0.0]
    real_render = window._render

    def timed_render():
        t = time.perf_counter()
        real_render()
        render_t[0] += time.perf_counter() - t

    window._render = timed_render

    # Warm up: compile shaders, upload meshes, prime caches.
    for _ in range(15):
        window.tick(0)
    render_t[0] = 0.0

    t0 = time.perf_counter()
    for _ in range(frames):
        window.tick(0)
    total = time.perf_counter() - t0

    per = total / frames * 1000.0
    rnd = render_t[0] / frames * 1000.0
    print(f"frames         : {frames}")
    print(f"render  / frame: {rnd:8.3f} ms")
    print(f"other   / frame: {per - rnd:8.3f} ms")
    print(f"TOTAL   / frame: {per:8.3f} ms   ({1000.0 / per:7.1f} FPS)")
    print(f"per-object draw: {render_t[0] / frames / max(1, len(scene.objects)) * 1e6:8.2f} us")


if __name__ == "__main__":
    main()
