"""Verify the instanced draw path renders identically to the per-object path.

Renders the same scene twice (enable_instancing False/True) and compares the
framebuffer, so a matrix-convention or state-ordering mistake shows up as a
pixel difference rather than a subtly wrong-looking scene.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np


def grab(window):
    window._render()
    fbo = window._ctx.screen
    data = fbo.read(components=3, dtype='f1')
    return np.frombuffer(data, dtype=np.uint8).astype(np.int16)


def run(shadows, textured, mixed_materials):
    from engine.d3 import Scene3D, create_cube, create_sphere
    from engine.graphics import LitMaterial
    from engine.types import Color
    from tests.window_support import make_window3d

    shared = LitMaterial(color=(0.8, 0.3, 0.2))

    class S(Scene3D):
        def setup(self):
            super().setup()
            for i in range(60):
                row, col = divmod(i, 10)
                mk = create_sphere if (mixed_materials and i % 7 == 0) else create_cube
                o = mk(position=((col - 5) * 2.5, (i % 3) * 0.7, (row - 3) * 2.5))
                o3d = o.get_component(__import__(
                    'engine.d3.object3d', fromlist=['Object3D']).Object3D)
                if mixed_materials and i % 5 == 0:
                    o3d.material = LitMaterial(color=Color.random_bright())
                else:
                    o3d.material = shared
                self.add_object(o)
            self.camera.position = (0, 14, 26)
            self.camera.look_at((0, 0, 0))

    win = make_window3d(320, 240, "verify")
    win.shadows_enabled = shadows
    scene = S()
    win.show_scene(scene)

    win.enable_instancing = False
    for _ in range(3):
        win._render()
    ref = grab(win)

    win.enable_instancing = True
    for _ in range(3):
        win._render()
    got = grab(win)

    diff = np.abs(ref - got)
    label = f"shadows={shadows} textured={textured} mixed={mixed_materials}"
    nonzero = int((diff > 1).sum())
    print(f"{label:46s} maxdiff={int(diff.max()):4d}  pixels>1={nonzero:7d} / {diff.size}")
    try:
        win.close()
    except Exception:
        pass
    return int(diff.max()), nonzero


if __name__ == "__main__":
    # One GL context per process: this driver cannot create a second window
    # after the first is closed, so each configuration runs standalone.
    if len(sys.argv) > 1:
        shadows = sys.argv[1] == "1"
        mixed = sys.argv[2] == "1"
        maxdiff, nonzero = run(shadows, False, mixed)
        sys.exit(0 if maxdiff <= 1 else 1)

    import subprocess
    ok = True
    for shadows in ("0", "1"):
        for mixed in ("0", "1"):
            r = subprocess.run([sys.executable, __file__, shadows, mixed],
                               capture_output=True, text=True)
            out = [ln for ln in r.stdout.splitlines() if "maxdiff" in ln]
            print(out[0] if out else f"shadows={shadows} mixed={mixed}: ERROR\n{r.stderr[-800:]}")
            ok = ok and r.returncode == 0
    print()
    print("PASS" if ok else "FAIL - instanced output differs")
