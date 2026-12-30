"""Tests for CSS transitions and @keyframes animations in the HTML UI."""
import os
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pytest

from engine.component import Time
from engine.input import Input
from engine.ui.html import HtmlDocument, Stats
from engine.ui.html.anim import parse_easing, parse_time
from engine.ui.html.fonts import clear_font_cache
from engine.ui.html.render import clear_render_cache
from engine.ui.manager import UIManager

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BOX = "#a { position: absolute; left: 100px; top: 100px; width: 100px; height: 50px; background: #ff0000 } "
FADE = "@keyframes fade { from { opacity: 0 } to { opacity: 1 } } "


@pytest.fixture(autouse=True)
def _clean():
    clear_font_cache()
    clear_render_cache()
    saved = Input._cursor_locked
    Input._cursor_locked = False
    yield
    Input._cursor_locked = saved
    Time.scale = 1.0
    clear_font_cache()
    clear_render_cache()


def doc(css, html="<div id=a></div>", **kw):
    d = HtmlDocument(html, BOX + css, size=(400, 300), **kw)
    d.flush()
    return d


def val(d, prop="opacity", sel="#a"):
    return d[sel].computed_style[prop]


def approx(x):
    return pytest.approx(x, abs=0.01)


def test_easing_and_time():
    assert parse_time("250ms") == 0.25 and parse_time(".5s") == 0.5 and parse_time("3") is None
    assert parse_easing("linear")(0.3) == approx(0.3)
    assert parse_easing("ease")(0.5) == approx(0.8024)
    assert parse_easing("ease-in")(0.5) < 0.4 < 0.6 < parse_easing("ease-out")(0.5)
    assert parse_easing("ease-in-out")(0.5) == approx(0.5)
    assert parse_easing("cubic-bezier(0.2, 0.9, 0.3, 1.4)")(0.6) > 1.0
    assert parse_easing("steps(4)")(0.3) == 0.25
    assert parse_easing("steps(4, start)")(0.3) == 0.5
    assert parse_easing("cubic-bezier(2, 0, 0, 1)") is None and parse_easing("wobble") is None


def test_transition_on_class_change_and_end_event():
    d = doc("#a { transition: opacity 1s linear } #a.off { opacity: 0 }")
    ended = []
    d.on("#a", "transitionend", lambda e: ended.append((e.property_name, e.elapsed_time)))
    assert not d.animating
    d["#a"].add_class("off")
    d.update(0.25)
    assert d.animating and val(d) == approx(0.75)
    d.update(1.0)
    assert val(d) == 0 and not d.animating and ended == [("opacity", 1.0)]
    d.update(1.0)
    assert len(ended) == 1


def test_longhands_lists_and_delay():
    d = doc("#a { transition-property: opacity, width; transition-duration: 1s, 2s;"
            " transition-timing-function: linear; transition-delay: 0s, 1s }"
            "#a.b { opacity: 0; width: 200px }")
    d["#a"].add_class("b")
    d.advance(0.5)
    assert val(d) == approx(0.5) and d["#a"].rect[2] == 100
    d.advance(1.5)
    assert val(d) == 0 and d["#a"].rect[2] == approx(150)


def test_comma_shorthand_colors():
    d = doc("#a { border: 2px solid #000000; color: #000000;"
            " transition: background-color 1s linear, border-color 1s linear, color 2s linear }"
            "#a.b { background: #0000ff; border-color: #ffffff; color: #ffffff }",
            "<div id=a><span id=c>x</span></div>")
    d["#a"].add_class("b")
    d.advance(0.5)
    r, g, b, _ = val(d, "background-color")
    assert abs(r - 128) <= 2 and abs(b - 128) <= 2
    assert abs(val(d, "border-left-color")[0] - 128) <= 2
    assert abs(val(d, "color")[0] - 64) <= 2 and val(d, "color", "#c") == val(d, "color")
    d.advance(5)
    assert val(d, "color", "#c") == (255, 255, 255, 255)


def test_interruption_starts_from_current_value():
    d = doc("#a { transition: opacity 1s linear } #a.off { opacity: 0 }")
    d["#a"].add_class("off")
    d.advance(0.6)
    d["#a"].remove_class("off")
    assert val(d) == approx(0.4)
    d.advance(0.5)
    assert val(d) == approx(0.7)


def test_hover_active_inline_and_binding_triggers():
    d = doc("#a { transition: all 1s linear } #a:hover { opacity: 0.5 } #a:active { opacity: 0 }",
            "<button id=a></button>")
    d.mouse_move(150, 125)
    d.advance(0.5)
    assert val(d) == approx(0.75)
    d.mouse_down(150, 125)
    d.advance(0.5)
    assert val(d) == approx(0.375)

    d = doc("#a { transition: margin-left 1s linear, left 1s linear }")
    d["#a"].style.left = 200
    d["#a"].style.margin_left = 20
    d.advance(0.5)
    assert d["#a"].rect[0] == approx(160)

    s = Stats(w=100, low=False)
    d = doc("#a { transition: width 1s linear, opacity 1s linear } #a.low { opacity: 0 }",
            "<div id=a data-style-width='w' data-class-low='low'></div>", stats=s)
    s.update(w=300, low=True)
    d.update(0.5)
    assert d["#a"].rect[2] == approx(200) and val(d) == approx(0.5)


def test_keyframes_and_animationend():
    got = []
    d = doc("@keyframes k { 0% { opacity: 0 } 50% { opacity: 1 } to { opacity: 0.5 } }"
            "#a { animation: k 1s linear }", "<div id=a data-on-animationend='done'></div>",
            handlers={"done": lambda e: got.append(e.animation_name)})
    assert val(d) == 0
    assert d.hit_test(150, 125) is None
    d.advance(0.25)
    assert val(d) == approx(0.5)
    d.advance(0.5)
    assert val(d) == approx(0.75)
    d.advance(0.5)
    assert val(d) == 1 and got == ["k"] and not d.animating


@pytest.mark.parametrize("spec,t,expected", [
    ("fade 1s linear 1s", 0.5, 0.9),
    ("fade 1s linear 1s backwards", 0.5, 0.0),
    ("fade 1s linear", 2.0, 0.9),
    ("fade 1s linear forwards", 2.0, 1.0),
    ("fade 1s linear 1s both", 0.5, 0.0),
    ("fade 1s linear reverse", 0.25, 0.75),
    ("fade 1s linear 3", 2.25, 0.25),
    ("fade 1s linear infinite", 100.25, 0.25),
    ("fade 1s linear infinite alternate", 1.25, 0.75),
    ("fade 1s linear 2 alternate-reverse", 0.25, 0.75),
    ("fade 1s linear 2 alternate forwards", 5.0, 0.0),
    ("fade 1s linear -0.5s", 0.25, 0.75),
    ("fade 0s linear infinite forwards", 0.1, 1.0),
])
def test_animation_options(spec, t, expected):
    d = doc(FADE + f"#a {{ opacity: 0.9; animation: {spec} }}")
    d.advance(t)
    assert val(d) == approx(expected)


def test_animation_longhands_and_play_state():
    d = doc(FADE + "#a { animation-name: fade; animation-duration: 1s; animation-timing-function: linear;"
            " animation-iteration-count: 2; animation-direction: alternate; animation-fill-mode: both;"
            " animation-delay: 0s } #a.hold { animation-play-state: paused }")
    d.advance(0.25)
    d["#a"].add_class("hold")
    d.advance(0.5)
    assert val(d) == approx(0.25) and not d.animating
    d["#a"].remove_class("hold")
    d.advance(1.0)
    assert val(d) == approx(0.75)
    d.advance(5)
    assert val(d) == 0


def test_animation_restarts_when_shown():
    d = doc(FADE + "#a { animation: fade 1s linear }")
    d.advance(2)
    d.hide()
    d.show()
    d.advance(0.5)
    assert val(d) == approx(0.5)
    d["#a"].hide()
    d.flush()
    d["#a"].computed_style
    d["#a"].show()
    d.advance(0.25)
    assert val(d) == approx(0.25)


def test_opacity_and_transform_skip_layout():
    d = doc("@keyframes m { from { opacity: 0.2; transform: translateX(0) }"
            " to { opacity: 1; transform: translateX(100px) } } #a { animation: m 1s linear }")
    d.render()
    layouts = d.layout_count
    d.advance(0.5)
    surf = d.render()
    assert d.layout_count == layouts
    assert d["#a"].rect[0] == approx(150)
    assert surf.get_at((120, 120))[3] == 0
    assert 140 <= surf.get_at((200, 120))[3] <= 165


def test_scale_and_rotate_render_and_hit():
    d = doc("#a { transform: scale(2) }", "<button id=a></button>")
    surf = d.render()
    assert surf.get_at((60, 125))[3] == 255 and d.hit_test(60, 125) is d["#a"]
    d = doc("#a { transform: rotate(90deg) }")
    surf = d.render()
    assert surf.get_at((150, 85))[3] == 255 and surf.get_at((110, 125))[3] == 0


def test_idle_document_does_no_work():
    d = doc(FADE + "#a { animation: fade 0.1s; transition: all 1s }")
    d.advance(1)
    d.render()
    counts = (d.layout_count, d.paint_count)
    for _ in range(10):
        d.update(0.016)
        assert not d._paint_dirty
        d.render()
    assert (d.layout_count, d.paint_count) == counts


def test_keyed_rows_keep_identity():
    s = Stats(rows=[{"id": 1}, {"id": 2}])
    d = doc(FADE + ".r { animation: fade 1s linear }",
            "<div><p class=r data-each='r in rows' data-key='r.id'>{{r.id}}</p></div>", stats=s)
    d.advance(2)
    one, two = d.query_all(".r")
    s["rows"] = [{"id": 3}, {"id": 1}, {"id": 2}]
    rows = d.query_all(".r")
    assert [r.text for r in rows] == ["3", "1", "2"] and rows[1] is one and rows[2] is two
    assert rows[0].computed_style["opacity"] == 0 and one.computed_style["opacity"] == 1
    s["rows"] = [{"id": 2}, {"id": 1}]
    assert d.query_all(".r") == [two, one]


def test_runs_while_time_is_paused():
    canvas = UIManager(None)
    d = canvas.add_html("<div id=a></div>", FADE + "#a { animation: fade 10s linear }")
    Time.scale = 0.0
    canvas.update(0.0)
    canvas._html_clock = time.perf_counter() - 0.05
    canvas.update(0.0)
    assert val(d) > 0.004


@pytest.mark.window
def test_window_animates_while_paused(window3d):
    from engine.d3 import Scene3D
    scene = Scene3D()
    window3d.show_scene(scene)
    d = scene.canvas.add_html("<div id=a></div>", FADE + "#a { animation: fade 10s linear }")
    Time.scale = 0.0
    window3d.tick(60, simulate=True)
    scene.canvas._html_clock = time.perf_counter() - 0.05
    window3d.tick(60, simulate=True)
    assert val(d) > 0.004


def test_example_animations():
    s = Stats(health=20, max_health=100, health_pct=20, ammo=10, magazine=30, reserve=90, weapon="Rifle",
              score=0, kills=0, deaths=0, accuracy=0.0, time=0, fps=60, hit=False, hurt=False,
              feed=[{"id": 1, "text": "x", "points": "+1", "bad": False}])
    hud = HtmlDocument.load(EXAMPLES / "html_ui" / "hud.html", stats=s)
    hud.advance(0.45)
    assert 0.55 < val(hud, sel="#vitals") < 1.0
    s["hit"] = True
    hud.advance(0.05)
    assert val(hud, "transform", "#crosshair")[2] > 1.3
    menu = HtmlDocument.load(EXAMPLES / "html_ui" / "menu.html", stats=s)
    menu.advance(0.1)
    assert 0 < val(menu, sel=".screen") < 1
    menu.advance(1)
    assert val(menu, sel=".screen") == 1 and not menu.animating

def test_fading_backdrop_and_content():
    d = doc("@keyframes f { from { opacity: 0 } to { opacity: 1 } }"
            "#s { position: absolute; inset: 0; background: #0000ff; animation: f 1s linear } #a { border-radius: 4px }",
            "<div id=s><div id=a></div></div>")
    d.advance(0.5)
    surf = d.render()
    r, g, b, al = surf.get_at((10, 10))
    assert r == 0 and 120 <= b <= 135 and 120 <= al <= 135
    r, g, b, al = surf.get_at((150, 125))
    assert 120 <= r <= 135 and 55 <= b <= 72 and al > 180
