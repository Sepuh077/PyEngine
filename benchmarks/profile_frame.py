import cProfile
import importlib.util
import io
import os
import pstats
import sys
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("bf", Path(__file__).parent / "bench_frame.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

from tests.window_support import make_window3d

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 40

win = make_window3d(640, 480, "prof")
scene = bf.build_scene(N, shared_material=True)
win.show_scene(scene)
for _ in range(10):
    win.tick(0)

pr = cProfile.Profile()
pr.enable()
for _ in range(FRAMES):
    win.tick(0)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(35)
print(s.getvalue())
