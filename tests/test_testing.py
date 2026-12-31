import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from engine import events as ev
from engine import testing, window_base
from engine.component import Script, Time
from engine.d3 import Scene3D, create_cube
from engine.d3.physics import BoxCollider3D, CharacterController3D, Rigidbody3D
from engine.d3.weapon import create_shooter, create_target
from engine.input import Input, Keys, actions
from engine.testing import GameHarness, run_game
from engine.ui.html import Stats

ROOT = Path(__file__).resolve().parents[1]


class Arena(Scene3D):
    def setup(self):
        super().setup()
        floor = self.add_object(create_cube(1.0))
        floor.transform.position = (0, -0.5, 0)
        floor.transform.scale_xyz = (60, 1, 60)
        floor.add_component(Rigidbody3D(is_static=True, use_gravity=False))
        floor.add_component(BoxCollider3D())
        actions.use_preset("fps")
        self.player = self.add_object(create_shooter((0, 1, 0), weapons=("shotgun", "rifle"), use_actions=True))
        self.player.get_component(CharacterController3D).attach_camera(self.camera)
        self.add_object(create_target((0, 1.5, -6), health=500, size=2.0))
        self.score, self.keys, self.wheel, self.drawn = 0, [], 0, 0
        self.stats = Stats(score=0)
        self.ui = self.canvas.add_html('<button id="bonus">Bonus</button>', stats=self.stats)
        self.ui.on("#bonus", "click", self.bonus)

    def bonus(self, n=5):
        self.score += n
        self.stats["score"] = self.score

    def on_key_press(self, key, mods):
        self.keys.append(key)
        if key == Keys.Q:
            self.window.close()

    def on_mouse_scroll(self, x, y, sx, sy):
        self.wheel += sy

    def on_draw(self):
        self.drawn += 1
        self.draw_text("hi", 10, 10)

    def test_state(self):
        return {"score": self.score, "pos": self.player.transform.position}


GAME = textwrap.dedent('''
    import sys
    from engine.d3 import Scene3D, Window3D, create_cube
    from engine.input import Keys
    from engine.testing import expose, is_testing

    class G(Scene3D):
        def setup(self):
            super().setup()
            self.n = 0
            self.cube = self.add_object(create_cube(color=(1, 0, 0)))
            expose("testing", is_testing)
        def on_key_press(self, key, mods):
            if key == Keys.SPACE:
                self.n += 1
            if key == Keys.X:
                raise ValueError("boom")
        def test_state(self):
            return {"n": self.n, "args": sys.argv[1:]}

    if __name__ == "__main__":
        print("hello from game")
        w = Window3D(320, 240, "g")
        w.show_scene(G())
        w.run()
''')


@pytest.fixture
def game_file(tmp_path):
    f = tmp_path / "game.py"
    f.write_text(GAME, encoding="utf-8")
    return f


def harness(**kw):
    kw.setdefault("size", (320, 240))
    return GameHarness(Arena(), render=False, **kw)


def test_harness_drives_player_and_reports():
    with harness() as g:
        g.step(20)
        z0 = g.report()["player"]["position"][2]
        g.hold("w", frames=20)
        assert g.report()["player"]["position"][2] < z0 - 0.5
        g.tap_action("jump")
        g.step(5)
        assert g.event_counts.get("jump") == 1
        g.hold_action("move", (1, 0), frames=20)
        assert g.report()["player"]["position"][0] > 0.05
        g.look(100, 0).step()
        assert g.report()["player"]["yaw"] != 0
        g.tap_action("weapon_2")
        g.click("left", frames=20)
        rep = g.report()
        assert rep["player"]["weapon"] == "Rifle" and rep["player"]["ammo"] < 30
        assert rep["events"]["counts"]["fire"] >= 1
        g.scroll(1).step()
        assert g.scene.wheel == 1
        g.click_ui("#bonus")
        assert g.state["score"] == 5 and g.report()["stats"]["score"] == 5
        assert g.scene.drawn == g.frame
        assert g.find("Target") is not None and g.find_all("Player")
        assert rep["timing"]["fps"] > 0 and not rep["rendered"]
        json.dumps(rep)


def test_fixed_timestep_and_cleanup():
    Time.time = 123.0
    before = os.environ.get("SDL_VIDEODRIVER")
    with harness(fps=30) as g:
        assert testing.is_testing()
        g.step(15)
        assert Time.time == pytest.approx(0.5)
        assert g.report()["sim_time"] == 0.5
        with pytest.raises(RuntimeError):
            GameHarness(Arena(), render=False)
    assert Time.time == 123.0
    Time.time = 0.0
    assert not testing.is_testing() and window_base._test_session is None
    assert os.environ.get("SDL_VIDEODRIVER") == before
    assert "*" not in ev.listening and not actions.contexts
    assert not Input._keys_pressed


def _play(seed):
    with harness(seed=seed) as g:
        g.step(10)
        g.tap_action("fire")
        g.step(5)
        return g.report()


def test_runs_are_deterministic():
    a, b, c = _play(1), _play(1), _play(2)
    assert a["events"] == b["events"] and a["player"] == b["player"]
    assert a["events"]["log"] != c["events"]["log"]


def test_script_steps_and_expectations():
    script = {"frames": 60, "steps": [
        {"frame": 10, "action": "jump"},
        {"time": 0.5, "call": "bonus", "args": [7]},
        {"frame": 35, "emit": "custom", "data": {"a": 1}},
        {"frame": 40, "snapshot": "mid"},
        {"frame": 41, "expect": {"state.score": 7, "events.custom": 1, "events.death": 0}},
        {"frame": 45, "screenshot": "x.png"},
    ], "expect": {"events.jump": {">=": 1}, "player.position.1": {">": 0}, "objects.Target.health": 500}}
    with harness() as g:
        g.play(script)
        rep = g.report()
        assert rep["ok"], rep["checks"]
        assert rep["snapshots"]["mid"]["state"]["score"] == 7
        assert any("skipped" in w for w in rep["warnings"])
        assert not g.expect({"state.scroe": 1})
        assert "score" in g.checks[-1]["error"]
        assert not g.report()["ok"]
        with pytest.raises(LookupError, match="bonus"):
            g.click_ui("#bonsu")


@pytest.mark.parametrize("bad,match", [
    ([{"frame": 1, "kye": "w"}], "key"),
    ([{"frame": 1}], "exactly one"),
    ({"stpes": []}, "steps"),
    ({"expect": {"a": {"=>": 1}}}, "comparison"),
    ("[nope", "JSON"),
])
def test_bad_scripts(bad, match):
    with pytest.raises(ValueError, match=match):
        testing.load_script(bad)


def test_early_exit_and_script_state():
    class Counter(Script):
        def test_state(self):
            return {"from_script": 1}

    with harness() as g:
        g.scene.instantiate(create_cube()).add_component(Counter())
        g.step(2)
        assert g.state["from_script"] == 1
        g.tap("q")
        g.step(10)
        assert g.frame == 3 and g.report()["exited_early"]


def test_run_game_file(game_file, tmp_path):
    out = tmp_path / "sub" / "r.json"
    rep = run_game(game_file, frames=20, input=[{"frame": 3, "key": "space"}], report=out,
                   args=["--x"], expect={"state.n": 1})
    assert rep["ok"], rep["errors"]
    assert rep["state"] == {"n": 1, "args": ["--x"], "testing": True}
    assert "hello from game" in rep["output"]
    assert json.loads(out.read_text(encoding="utf-8"))["frames"] == 20


def test_run_game_captures_errors(game_file, tmp_path):
    rep = run_game(game_file, frames=20, input=[{"frame": 3, "key": "x"}])
    assert not rep["ok"] and rep["errors"][0]["type"] == "ValueError" and rep["errors"][0]["frame"] == 3
    bad = tmp_path / "bad.py"
    bad.write_text("def (:\n", encoding="utf-8")
    assert run_game(bad)["errors"][0]["type"] == "SyntaxError"
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n", encoding="utf-8")
    assert "without creating a window" in run_game(empty)["errors"][0]["message"]
    with pytest.raises(FileNotFoundError, match="game.py"):
        run_game(tmp_path / "gmae.py")


def test_swallowed_script_errors_are_reported():
    class Broken(Script):
        def update(self):
            pass

        def on_draw(self, window):
            raise RuntimeError("draw broke")

    def make():
        s = Scene3D()
        s.add_object(create_cube()).add_component(Broken())
        return s
    rep = run_game(make, frames=5, size=(160, 120))
    assert not rep["ok"] and rep["errors"][0]["message"] == "draw broke"
    assert rep["errors"][0]["count"] == 5


def test_no_display_degrades(game_file, tmp_path, monkeypatch):
    monkeypatch.setenv("PYENGINE_SKIP_WINDOW_TESTS", "1")
    rep = run_game(game_file, frames=3, screenshot=tmp_path / "s.png")
    assert rep["ok"] and not rep["rendered"] and rep["screenshots"] == []
    assert any("Rendering unavailable" in w for w in rep["warnings"])


@pytest.mark.parametrize("kw", [{}, {"use_2d": True}, {"fps": True}])
def test_generated_projects_run(tmp_path, kw):
    from engine import cli
    proj = cli.create_project("P", target_dir=tmp_path, create_venv=False, **kw)
    steps = [{"frame": 5, "key": "w", "hold": 10}, {"frame": 10, "click": "left"}]
    rep = run_game(proj, frames=30, input=steps, size=(320, 240))
    assert rep["ok"], rep["errors"]
    assert rep["frames"] == 30


def test_cli(game_file, tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    cmd = [sys.executable, "-m", "engine.cli", "test-run", str(game_file), "--frames", "5"]
    script = tmp_path / "s.json"
    script.write_text(json.dumps({"steps": [{"frame": 1, "key": "space"}], "expect": {"state.n": 2}}))
    r = subprocess.run(cmd + ["--input", str(script), "--report", "-", "--", "--lvl", "2"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 1, r.stdout + r.stderr
    rep = json.loads(r.stdout)
    assert rep["state"]["args"] == ["--lvl", "2"] and rep["checks"][0]["actual"] == 1
    assert testing.main([str(tmp_path / "missing.py")]) == 2


@pytest.mark.window
def test_screenshot(game_file, tmp_path):
    from tests.window_support import prepare_for_gl_window, require_display, skip_or_fail
    prepare_for_gl_window()
    require_display()
    shot = tmp_path / "shot.png"
    rep = run_game(game_file, frames=5, screenshot=shot)
    if not rep["rendered"]:
        skip_or_fail("no display")
    assert rep["ok"], rep["errors"]
    from PIL import Image
    img = Image.open(shot).convert("RGB")
    assert img.size == (320, 240)
    assert img.getpixel((160, 120)) != img.getpixel((2, 2))
