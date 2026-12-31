"""Smoke-run every example for a second of game time, without rendering."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
FRAMES = 60
TIMEOUT = 180  # seconds for the whole batch

# Scripts that only print to the console, with a line proving they finished.
CONSOLE = {
    "example_resources": "Demo completed!",
    "example_scriptable_object": "Example completed successfully!",
    "example_serializable": "Serialization: PASSED",
}

# Host on loopback with a free port: no LAN traffic and no firewall prompt.
ARGS = {
    "example_lan_shooter": ["--host", "--bind", "127.0.0.1", "--port", "0", "--no-discovery"],
}

# Examples that write into the working directory run in a temporary one.
# The others run from the repository root, where their asset paths resolve.
WRITES_TO_CWD = {"example_scene_loading"}

# Extra input for examples whose main behavior needs a key press.
INPUT = {
    "example_many_objects": [{"frame": 5, "key": "right", "hold": 10}, {"frame": 30, "key": "r"}],
    "example_audio": [{"frame": 5, "key": "m"}, {"frame": 10, "key": "c"},
                      {"frame": 15, "key": "space"}, {"frame": 20, "key": "p"}],
}

# Slowest first, so they do not end up last in the queue.
SLOW_FIRST = ["example_scene_loading", "example_lan_shooter", "example_weapon_shooter",
              "example_html_ui", "example_skeletal_fps"]

NAMES = sorted(p.stem for p in EXAMPLES.glob("example_*.py"))

# One worker runs several examples, which saves most of the import time.
# Workers claim jobs by creating a marker file, so the load balances itself.
WORKER = r"""
import contextlib, io, json, os, runpy, sys, time, traceback
from pathlib import Path

jobs_file, out_dir = sys.argv[1], Path(sys.argv[2])
jobs = json.loads(Path(jobs_file).read_text(encoding="utf-8"))
from engine import testing


def wait_for_scene(harness, frames=1, _step=testing.GameHarness.step):
    # Async loading runs on a real thread; give it time before the frames run out.
    deadline = time.monotonic() + 30
    while getattr(harness.window, "is_loading", False) and time.monotonic() < deadline:
        _step(harness, 1)
        frames -= 1
        time.sleep(0.01)
    return _step(harness, max(frames, 0))


def run_console(path):
    out = io.StringIO()
    sys.argv = [path]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return {"ok": False, "error": f"exit code {exc.code}", "output": out.getvalue()[-3000:]}
    return {"ok": True, "output": out.getvalue()[-3000:]}


def run_windowed(job):
    step = testing.GameHarness.step
    if job["wait_for_scene"]:
        testing.GameHarness.step = wait_for_scene
    try:
        rep = testing.run_game(job["path"], frames=job["frames"], render=False,
                               args=job["args"], input=job["input"], output_dir=str(out_dir))
    finally:
        testing.GameHarness.step = step
    errors = [f"frame {e.get('frame')}: {e['type']}: {e['message']}\n{e.get('traceback', '')}"
              for e in rep.get("errors", [])]
    scene = rep.get("scene") or {}
    return {"ok": rep["ok"], "frames": rep["frames"], "rendered": rep["rendered"],
            "scene": scene.get("type"), "objects": scene.get("object_count", 0),
            "error": "\n".join(errors), "output": rep.get("output", "")[-3000:]}


for job in jobs:
    try:
        os.close(os.open(str(out_dir / (job["name"] + ".claim")), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        continue
    try:
        os.chdir(job["cwd"])
        result = run_console(job["path"]) if job["console"] else run_windowed(job)
    except BaseException:
        result = {"ok": False, "error": traceback.format_exc(), "output": ""}
    tmp = out_dir / (job["name"] + ".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, out_dir / (job["name"] + ".json"))

# Skip interpreter teardown; a leftover thread must not keep the worker alive.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
"""


def _run_all(names, work):
    out_dir = work / "results"
    out_dir.mkdir()
    scratch = work / "tmp"
    scratch.mkdir()
    jobs = []
    for name in sorted(names, key=lambda n: (n not in SLOW_FIRST, n)):
        cwd = ROOT
        if name in WRITES_TO_CWD:
            cwd = work / name
            cwd.mkdir()
        jobs.append({"name": name, "path": str(EXAMPLES / f"{name}.py"), "cwd": str(cwd),
                     "console": name in CONSOLE, "frames": FRAMES, "args": ARGS.get(name, []),
                     "input": INPUT.get(name), "wait_for_scene": name == "example_scene_loading"})
    jobs_file = work / "jobs.json"
    jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
    worker = work / "worker.py"
    worker.write_text(WORKER, encoding="utf-8")

    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT), PYGAME_HIDE_SUPPORT_PROMPT="1", PYTHONIOENCODING="utf-8",
               SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    count = max(1, min(4, os.cpu_count() or 1, len(jobs)))
    procs = []
    for i in range(count):
        log = open(work / f"worker{i}.log", "wb")
        procs.append((subprocess.Popen([sys.executable, str(worker), str(jobs_file), str(out_dir)],
                                       cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT), log))
    deadline = time.monotonic() + TIMEOUT
    try:
        for proc, _ in procs:
            try:
                proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
    finally:
        for proc, log in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()

    logs = "\n".join((work / f"worker{i}.log").read_text(encoding="utf-8", errors="replace")[-2000:]
                     for i in range(count))
    results = {}
    for name in names:
        path = out_dir / f"{name}.json"
        if path.exists():
            results[name] = json.loads(path.read_text(encoding="utf-8"))
        else:
            results[name] = {"ok": False, "output": logs,
                             "error": "no result: the worker crashed or timed out"}
    return results


@pytest.fixture(scope="module")
def results(request, tmp_path_factory):
    # Run only the examples selected on the command line (e.g. with -k).
    selected = [item.callspec.params["name"] for item in request.session.items
                if getattr(item, "module", None) is request.module and hasattr(item, "callspec")]
    return _run_all(selected or NAMES, tmp_path_factory.mktemp("examples"))


def test_examples_found():
    assert len(NAMES) >= 30
    assert set(CONSOLE) | set(ARGS) | WRITES_TO_CWD | set(INPUT) <= set(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_example_runs(name, results):
    res = results[name]
    detail = f"{name} failed:\n{res.get('error', '')}\n--- output ---\n{res.get('output', '')}"
    assert res["ok"], detail
    if name in CONSOLE:
        assert CONSOLE[name] in res["output"], detail
        return
    assert not res["rendered"]
    assert res["frames"] == FRAMES, detail
    if name == "example_scene_loading":
        assert res["scene"] is not None, detail
    if name == "example_many_objects":
        assert res["objects"] >= 500, detail
