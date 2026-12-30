"""The example game and the guides stay working."""
import importlib.util
import re
from pathlib import Path

import pytest

from engine.d3 import Health
from engine.testing import GameHarness, run_game

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "examples" / "example_drone_arena.py"


@pytest.fixture(scope="module")
def arena():
    spec = importlib.util.spec_from_file_location("example_drone_arena", GAME)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripted_playthrough():
    rep = run_game(GAME, input=ROOT / "examples" / "drone_arena" / "smoke.json", render=False)
    assert rep["ok"], (rep["errors"], [c for c in rep["checks"] if not c["passed"]])
    assert not rep["warnings"]


def test_drones_attack_and_restart(arena):
    with GameHarness(arena.Arena, render=False) as game:
        scene = game.scene
        game.wait(1.2)
        drone = game.find("Drone 1-1")
        z = drone.transform.z
        game.wait(2.0)
        assert drone.transform.z > z + 3
        # The collider follows the drone, so it can still be shot.
        hit = scene.raycast_closest((0, 1.5, 7), (0, 0, -1), max_distance=50, ignore=[scene.player])
        assert hit is not None and hit.collider.game_object is drone
        game.wait(7.0)
        assert scene.health.current < 100
        scene.health.apply_damage(1000)
        game.step(20)
        assert game.state["mode"] == "lost"
        game.click_ui("#restart")
        game.step(5)
        assert game.state["mode"] == "play" and game.state["wave"] == 0
        assert scene.player.get_component(Health).current == 100
        assert not game.find_all("Enemy")


@pytest.mark.parametrize("name", ["core-workflow", "weapons-combat", "html-ui"])
def test_guide_links(name):
    doc = ROOT / "docs" / f"{name}.md"
    for link in re.findall(r"\]\(([^)#\s]+)", doc.read_text(encoding="utf-8")):
        if "://" not in link:
            assert (doc.parent / link).exists(), link
    assert f"docs/{name}.md" in (ROOT / "README.md").read_text(encoding="utf-8")
