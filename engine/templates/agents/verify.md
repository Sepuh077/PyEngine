## Run and verify

Don't open an interactive window to check a change. Use the test runner, which plays a fixed number of frames with a fixed timestep and writes a JSON report:

```bash
pyengine test-run . --frames 300 --report .pyengine-test/report.json
pyengine test-run . --input smoke.json --screenshot .pyengine-test/shot.png
pyengine test-run . --no-render          # simulation only, fastest
```

`python -m engine.cli test-run ...` works when `pyengine` is not on PATH. The exit code is 0 on success and 1 on an error or failed expectation. Exit code 2 means a bad command or input script. The game renders only when a screenshot is requested (or with `--render`); without a display it simulates and skips screenshots. Pass game arguments after `--`.

An input script is a JSON list of steps, or an object with `frames`, `steps` and `expect`:

```json
{
  "frames": 240,
  "steps": [
    {"frame": 10, "key": "w", "hold": 60},
    {"frame": 20, "action": "jump"},
    {"frame": 40, "action": "move", "value": [1, 0], "hold": 30},
    {"frame": 80, "look": [120, 0]},
    {"frame": 90, "click": "left", "hold": 30},
    {"frame": 130, "click_ui": "#resume"},
    {"frame": 140, "call": "spawn_wave", "args": [2]},
    {"frame": 150, "screenshot": "mid.png"},
    {"frame": 200, "expect": {"state.score": {">=": 10}}}
  ],
  "expect": {"events.jump": {">=": 1}}
}
```

Other step fields: `time` and `seconds` instead of `frame` and `hold`, `move_to: [x, y]`, `at: [x, y]` with `click`, `scroll`, `emit` with `data`, `snapshot`. `look` is pixels per frame. `expect` paths can also use `player.*`, `stats.*`, `objects.<name>.*`, `scene.*` and `timing.*`, with `==`, `!=`, `>`, `>=`, `<`, `<=`, `in`, `contains`, `approx`.

Expose game state for the report by defining `test_state()` on the scene, window or a script, or by calling `engine.testing.expose(name, fn)`:

```python
def test_state(self):
    return {"score": self.score, "enemies": len(self.enemies)}
```

The report always includes errors, frame timing, object positions and event counts. `player` holds the position, health and ammo of the player when the scene has one, and `stats` holds HTML UI stats when they are used. From Python:

```python
from engine.testing import GameHarness

with GameHarness(MyScene(), render=False) as game:
    game.hold("w", frames=60)
    game.tap_action("jump")
    game.step(30)
    assert game.state["score"] == 0
```

`run_game(target, frames=..., input=...)` returns the same report as the command. `is_testing()` tells game code that a test run is active. Test runs never show the startup splash screen.

The "Powered by PyEngine" splash screen appears when the window is created and covers loading. Change `enabled`, `duration`, `fade`, `background` or `skippable` under `[tool.pyengine.splash]` in `pyproject.toml`, or pass `splash=False` or `splash=4` (seconds) to the window. Create the window before loading heavy content so the splash covers it.
