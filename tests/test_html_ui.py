"""Tests for the HTML/CSS in-game UI and stats binding."""
import logging
import os
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import pytest

from engine.input import Input
from engine.ui.html import HtmlDocument, Stats, track_shooter
from engine.ui.html import css as cssmod
from engine.ui.html.binding import format_value, register_format
from engine.ui.html.fonts import clear_font_cache
from engine.ui.html.render import clear_render_cache
from engine.ui.manager import UIManager

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def _clean():
    clear_font_cache()
    clear_render_cache()
    saved = (Input._cursor_locked, set(Input._mouse_buttons))
    Input._cursor_locked = False
    Input._mouse_buttons.clear()
    yield
    Input._cursor_locked = saved[0]
    Input._mouse_buttons.clear()
    Input._mouse_buttons.update(saved[1])
    clear_font_cache()
    clear_render_cache()


def doc(html, css="", **kw):
    kw.setdefault("size", (800, 600))
    return HtmlDocument(html, css, **kw)


def center(el):
    x, y, w, h = el.rect
    return x + w / 2, y + h / 2


def click(d, el):
    x, y = center(el)
    d.mouse_move(x, y)
    a = d.mouse_down(x, y)
    b = d.mouse_up(x, y)
    return a and b


# -- parsing ---------------------------------------------------------------

def test_parse_tree_and_entities():
    d = doc("<html><body><div id='a' class='x y'><p>Tom &amp; Jerry</p><br><img src=''></div></body></html>")
    a = d.query("#a")
    assert a.tag == "div" and list(a.classes) == ["x", "y"]
    assert a.text == "Tom & Jerry"
    assert [c.tag for c in a.children] == ["p", "br", "img"]
    assert d.body.parent is d.root


def test_fragment_and_unclosed_tags():
    d = doc("<ul><li>one<li>two</ul><p>a<p>b")
    assert [li.text for li in d.query_all("li")] == ["one", "two"]
    assert len(d.body.children) == 3


def test_load_files_and_link(tmp_path):
    (tmp_path / "s.css").write_text("#a { color: #ff0000; }", encoding="utf-8")
    (tmp_path / "ui.html").write_text(
        "<head><link rel='stylesheet' href='s.css'><style>#a { width: 50px }</style></head>"
        "<body><div id='a' style='height: 20px'>x</div></body>", encoding="utf-8")
    d = HtmlDocument.load(tmp_path / "ui.html")
    a = d["#a"]
    assert a.computed_style["color"] == (255, 0, 0, 255)
    assert a.rect[2:] == (50, 20)
    with pytest.raises(FileNotFoundError):
        HtmlDocument.load(tmp_path / "missing.html")


def test_css_parser_comments_and_colors():
    rules = cssmod.parse_stylesheet("/* c */ a, .b { margin: 1px 2px; color: red !important }")
    assert len(rules) == 2
    assert ("margin-left", "2px", False) in rules[0].decls
    assert ("color", "red", True) in rules[0].decls
    assert cssmod.parse_color("#0f08") == (0, 255, 0, 136)
    assert cssmod.parse_color("rgba(10, 20, 30, 0.5)") == (10, 20, 30, 128)
    assert cssmod.parse_color("hsl(0, 100%, 50%)") == (255, 0, 0, 255)
    assert cssmod.parse_color("nonsense") is None


def test_unsupported_css_is_ignored(caplog):
    cssmod._warned.clear()
    with caplog.at_level(logging.WARNING, logger="pyengine"):
        d = doc("<div id=a>x</div>", """
            @keyframes spin { from { opacity: 0 } to { opacity: 1 } }
            a::before { color: red }
            #a { float: left; float: left; width: banana; color: notacolor; transform: rotate(4deg);
                 filter: blur(2px); background: wat; height: 30px }
            broken {""")
        d.render()
    assert d["#a"].rect[3] == 30
    assert sum("'float'" in r.getMessage() for r in caplog.records) == 1


# -- selectors and cascade -------------------------------------------------

TREE = "<div id=root class=panel><p class=item>1</p><p class='item on' data-k=v>2</p><section><span>3</span></section></div>"


def test_selectors():
    d = doc(TREE)
    assert len(d.query_all("p")) == 2
    assert d.query(".item.on").text == "2"
    assert d.query("#root span").text == "3"
    assert d.query("#root > span") is None
    assert d.query("p:first-child").text == "1"
    assert d.query("p:nth-child(2)").text == "2"
    assert d.query("[data-k=v]").text == "2"
    assert d.query("p + p").text == "2"
    assert len(d.query_all("span, .on")) == 2
    assert d.query("span").closest(".panel").id == "root"


def test_cascade_specificity_and_order():
    d = doc("<div id=a class=c style='opacity: .5'>x</div><div id=b class=c>y</div>", """
        #a { color: #010101; opacity: 1 }
        .c { color: #020202; width: 10px }
        div { color: #030303; width: 99px }
        .c { width: 20px }
        #b { color: #040404 }
        div { height: 7px !important } #b { height: 50px }""")
    a, b = d["#a"].computed_style, d["#b"].computed_style
    assert a["color"] == (1, 1, 1, 255) and a["opacity"] == 0.5
    assert a["width"].px == 20
    assert b["color"] == (4, 4, 4, 255) and b["height"].px == 7


def test_inheritance_and_variables():
    d = doc("<div id=p><span id=c>x</span></div>",
            ":root { --main: #00ff00 } #p { color: var(--main); font-size: 20px; text-align: center; padding: 5px }"
            "#c { font-size: 1.5em }")
    c = d["#c"].computed_style
    assert c["color"] == (0, 255, 0, 255)
    assert c["font-size"] == 30 and c["text-align"] == "center"
    assert c["padding-top"].px == 0


# -- layout ----------------------------------------------------------------

def test_block_layout_margin_padding_percent():
    d = doc("<div id=a></div><div id=b></div>",
            "#a { width: 50%; height: 100px; margin: 10px 0 5px 20px; padding: 8px; border: 2px solid red }"
            "#b { height: 10%; }")
    assert d["#a"].rect == (20, 10, 400, 100)
    assert d["#b"].rect == (0, 115, 800, 60)


def test_absolute_positioning():
    d = doc("<div id=a></div><div id=p><div id=c></div></div><div id=f></div>", """
        #a { position: absolute; right: 10px; bottom: 20px; width: 100px; height: 50px }
        #p { position: relative; margin: 100px; width: 200px; height: 200px }
        #c { position: absolute; left: 50%; top: 50%; width: 40px; height: 20px; transform: translate(-50%, -50%) }
        #f { position: absolute; left: 10px; right: 10px; top: 0; height: 5px }""")
    assert d["#a"].rect == (690, 530, 100, 50)
    assert d["#c"].rect == (180, 190, 40, 20)
    assert d["#f"].rect == (10, 0, 780, 5)


def test_flex_row():
    d = doc("<div id=f><div id=a></div><div id=b></div><div id=c></div></div>", """
        #f { display: flex; width: 400px; height: 100px; gap: 10px; align-items: center }
        #a, #c { width: 90px; height: 20px } #b { flex-grow: 1; height: 40px }""")
    assert d["#a"].rect == (0, 40, 90, 20)
    assert d["#b"].rect == (100, 30, 200, 40)
    assert d["#c"].rect == (310, 40, 90, 20)


@pytest.mark.parametrize("just,expected", [("flex-start", (0, 100)), ("center", (100, 200)),
                                           ("flex-end", (200, 300)), ("space-between", (0, 300))])
def test_flex_justify(just, expected):
    d = doc("<div id=f><i id=a></i><i id=b></i></div>",
            f"#f {{ display: flex; width: 400px; justify-content: {just} }} i {{ width: 100px; height: 10px }}")
    assert (d["#a"].rect[0], d["#b"].rect[0]) == expected


def test_flex_column_and_stretch():
    d = doc("<div id=f><div id=a></div><div id=b></div></div>",
            "#f { display: flex; flex-direction: column; width: 200px; height: 300px; gap: 20px }"
            "#a { height: 80px } #b { flex: 1 }")
    assert d["#a"].rect == (0, 0, 200, 80)
    assert d["#b"].rect == (0, 100, 200, 200)


def test_display_none_and_text_wrap():
    d = doc("<div id=a>gone</div><div id=b>" + "word " * 40 + "</div>",
            "#a { display: none } #b { width: 100px; font-size: 20px; line-height: 1 }")
    assert d["#a"].rect is None
    x, y, w, h = d["#b"].rect
    assert y == 0 and h >= 100


def test_resize_relayouts():
    d = doc("<div id=a></div>", "#a { width: 50%; height: 10px }")
    assert d["#a"].rect[2] == 400
    d.resize(1000, 500)
    assert d["#a"].rect[2] == 500


# -- python api ------------------------------------------------------------

def test_python_api():
    d = doc("<div id=ammo>0</div>", ".low { color: #ff0000 }")
    el = d.query("#ammo")
    el.text = "30 / 90"
    assert el.text == "30 / 90"
    el.classes.add("low")
    assert el.computed_style["color"] == (255, 0, 0, 255)
    assert el.classes.toggle("low") is False
    el.style.color = "#00ff00"
    el.style["width"] = 120
    el.style.background_color = "blue"
    assert el.computed_style["color"] == (0, 255, 0, 255) and el.rect[2] == 120
    el.hide()
    assert not el.visible and el.rect is None
    el.show()
    child = el.append("<span id=s>hi</span>")
    assert d.query("#s") is child
    child.remove()
    assert d.query("#s") is None


# -- events ----------------------------------------------------------------

def test_click_hover_active():
    d = doc("<button id=b><span>Go</span></button>",
            "button { background: #111111 } button:hover { background: #222222 } button:active { background: #333333 }")
    b = d["#b"]
    got = []
    b.on("click", lambda e: got.append(e.type))
    b.on_click(lambda: got.append("noarg"))
    x, y = center(b)
    d.mouse_move(x, y)
    assert b.computed_style["background-color"] == (0x22, 0x22, 0x22, 255)
    assert d.mouse_down(x, y)
    assert b.computed_style["background-color"] == (0x33, 0x33, 0x33, 255)
    assert d.mouse_up(x, y)
    assert got == ["click", "noarg"]
    b.disabled = True
    click(d, b)
    assert len(got) == 2


def test_named_handlers_and_bubbling():
    got = []
    d = doc("<div id=o><button id=b data-on-click='go'>Go</button></div>", handlers={"go": lambda: got.append(1)})
    d.on("#o", "click", lambda e: got.append(e.target.id))
    click(d, d["#b"])
    assert got == [1, "b"]


def test_checkbox_and_range():
    s = Stats(on=False, vol=0)
    d = doc("<input id=c type=checkbox data-bind=on><input id=r type=range min=0 max=10 step=1 data-bind=vol>", stats=s)
    changes = []
    d.on("#c", "change", lambda e: changes.append(e.value))
    d.on("#r", "change", lambda e: changes.append(e.value))
    click(d, d["#c"])
    assert d["#c"].checked and s["on"] is True
    x, y, w, h = d["#r"].rect
    d.mouse_down(x + 2, y + h / 2)
    d.mouse_move(x + w + 50, y + h / 2)
    d.mouse_up(x + w + 50, y + h / 2)
    assert s["vol"] == 10 and changes == [True, 10]


def _ev(kind, pos):
    return pygame.event.Event(kind, pos=pos, button=1)


def test_canvas_routing_keeps_clicks_from_game():
    canvas = UIManager(None)
    hud = canvas.add_html("<div style='width:800px;height:600px;background:#000'>HUD</div>")
    assert not canvas.process_pygame_event(_ev(pygame.MOUSEBUTTONDOWN, (50, 50)))
    assert 1 in Input._mouse_buttons
    canvas.process_pygame_event(_ev(pygame.MOUSEBUTTONUP, (50, 50)))
    menu = canvas.add_html("<button id=b>Resume</button>", modal=True, layer=1)
    menu.on("#b", "click", menu.hide)
    pos = center(menu["#b"])
    assert canvas.html_captures_input
    assert canvas.process_pygame_event(_ev(pygame.MOUSEBUTTONDOWN, pos))
    assert not Input.get_mouse_button(1)
    assert canvas.process_pygame_event(_ev(pygame.MOUSEBUTTONUP, pos))
    assert not menu.visible and not canvas.html_captures_input
    canvas.remove_html(hud)
    assert canvas.html_documents == [menu]


def test_locked_cursor_ignores_ui():
    canvas = UIManager(None)
    d = canvas.add_html("<button id=b>X</button>")
    x, y = center(d["#b"])
    Input._cursor_locked = True
    assert not canvas.html_event("down", x, y)


# -- binding ---------------------------------------------------------------

def test_stats_store():
    s = Stats(score=0)
    seen = []
    s.subscribe(seen.append)
    s["score"] = 0
    s.update(score=0)
    assert seen == []
    s.add("score", 5)
    s.health = 50
    assert s.score == 5 and seen == ["score", "health"]
    s.compute("double", lambda st: st.score * 2, deps=["score"])
    s.score = 7
    assert s.double == 14
    for i in range(4):
        s.push("feed", i, limit=3)
    assert s.feed == [1, 2, 3]


def test_formats():
    assert format_value(3.14159, ".2f") == "3.14"
    assert format_value(12345, ",") == "12,345"
    assert format_value(7, "03d") == "007"
    assert format_value(125, "time") == "2:05"
    assert format_value(0.256, "percent") == "26%"
    assert format_value(1500, "compact") == "1.5K"
    assert format_value(None, ".1f") == ""
    register_format("hp", lambda v: f"{v} HP")
    assert format_value(5, "hp") == "5 HP"


def test_text_attr_class_and_visibility_bindings():
    s = Stats(health=80, max=100, acc=12.345, reloading=False, player={"name": "Ann"})
    d = doc("""<div id=v data-class-low="health < 30">{{health}} / {{max}}</div>
        <span id=a data-bind="acc" data-format=".1f"></span>
        <span id=n>{{player.name}} {{health / max * 100:.0f}}%</span>
        <progress id=p data-bind="health" max="{{max}}"></progress>
        <div id=r data-show="reloading">R</div>
        <div id=w data-style-width="pct(health, max) + '%'"></div>""", stats=s)
    assert d["#v"].text == "80 / 100" and d["#a"].text == "12.3"
    assert d["#n"].text == "Ann 80%"
    assert d["#p"].fraction == pytest.approx(0.8)
    assert d["#r"].rect is None and d["#w"].rect[2] == 640
    s.update(health=20, reloading=True)
    assert d["#v"].has_class("low") and d["#p"].fraction == pytest.approx(0.2)
    assert d["#r"].rect is not None and d["#w"].rect[2] == 160


def test_repeated_rows():
    s = Stats(rows=[{"n": "a", "k": 1}, {"n": "b", "k": 5}])
    d = doc("<ul><li data-each='(r, i) in rows' data-class-top='r.k > 3'>{{i}}:{{r.n}}={{r.k}}</li></ul>", stats=s)
    rows = d.query_all("li")
    assert [r.text for r in rows] == ["0:a=1", "1:b=5"]
    assert rows[1].has_class("top") and rows[1].data["n"] == "b"
    s["rows"][0]["k"] = 9
    s.touch("rows")
    assert d.query_all("li")[0] is rows[0] and rows[0].text == "0:a=9" and rows[0].has_class("top")
    s["rows"] = [{"n": "z", "k": 0}]
    assert [r.text for r in d.query_all("li")] == ["0:z=0"]


def test_bindings_only_touch_dom_on_change():
    s = Stats(a=1, b=2)
    d = doc("<div>{{a}}</div><div data-bind=b></div>", stats=s)
    d.render()
    n, layouts, paints = d.binding_updates, d.layout_count, d.paint_count
    for _ in range(5):
        s.update(a=1, b=2, other=_)
        d.update(0.016)
        d.render()
    assert (d.binding_updates, d.layout_count, d.paint_count) == (n, layouts, paints)
    s.a = 3
    d.update()
    assert d.binding_updates == n + 1


def test_bad_expressions_are_safe():
    d = doc("<div id=a>{{__import__('os')}}</div><div id=b>{{missing + 1}}</div><div id=c>{{1 +}}</div>")
    assert d["#a"].text == "" and d["#b"].text == "" and d["#c"].text == ""


def test_shooter_stats():
    from engine.d3.health import Health
    from engine.d3.weapon import Shooter, Weapon
    from engine.gameobject import GameObject
    go = GameObject("p")
    hp = Health(max_health=100, team=1)
    gun = Weapon.rifle()
    sh = Shooter()
    for c in (hp, gun, sh):
        go.add_component(c)
    t = track_shooter(go, points_per_kill=50)
    try:
        s = t.stats
        assert (s.health, s.ammo, s.reserve, s.weapon) == (100, 30, 90, "Rifle")
        enemy = Health(max_health=10, team=2)
        enemy.apply_damage(50, source=sh)
        assert s.kills == 1 and s.score == 50 and s.damage == 10
        gun.ammo = 12
        hp.apply_damage(30)
        t.update(0.1)
        assert s.ammo == 12 and s.health == 70 and s.health_pct == 70
        from engine.d3 import weapon as wm
        from engine.d3.weapon import FireResult
        for fn in wm._fire_observers:
            fn(gun, sh, FireResult(fired=True, damage=5))
            fn(gun, sh, FireResult(fired=True))
        assert s.shots == 2 and s.accuracy == 50
        hp.kill()
        assert s.deaths == 1
    finally:
        t.detach()


# -- rendering -------------------------------------------------------------

def test_software_render_and_dirty_rects():
    s = Stats(v=50)
    d = doc("<div id=a></div><progress id=p data-bind=v max=100></progress>",
            "#a { width: 100px; height: 50px; background: #ff0000; border: 4px solid #0000ff }"
            "#p { position: absolute; left: 400px; top: 400px; width: 100px; height: 10px; accent-color: #00ff00; border-radius: 0 }",
            stats=s)
    surf = d.render()
    assert tuple(surf.get_at((50, 25))) == (255, 0, 0, 255)
    assert tuple(surf.get_at((1, 25))) == (0, 0, 255, 255)
    assert surf.get_at((300, 300))[3] == 0
    assert tuple(surf.get_at((420, 405))) == (0, 255, 0, 255)
    d.uploads = []
    layouts = d.layout_count
    s.v = 90
    d.render()
    assert d.layout_count == layouts
    assert len(d.uploads) == 1 and d.uploads[0].w <= 110
    assert tuple(surf.get_at((480, 405))) == (0, 255, 0, 255)


def test_opacity_radius_image_and_text():
    d = doc("<div id=a></div><img src='pic'><p>Hello</p>",
            "#a { width: 40px; height: 40px; background: white; opacity: .5; border-radius: 12px }")
    img = pygame.Surface((16, 8), pygame.SRCALPHA)
    img.fill((0, 0, 255, 255))
    d.set_image("pic", img)
    surf = d.render()
    assert 120 <= surf.get_at((20, 20))[3] <= 135
    assert surf.get_at((0, 0))[3] == 0
    assert d.query("img").rect[2:] == (16, 8)
    assert tuple(surf.get_at((5, 44))) == (0, 0, 255, 255)


def test_example_documents_load_cleanly(caplog):
    cssmod._warned.clear()
    s = Stats(health=50, max_health=100, health_pct=50, ammo=10, magazine=30, reserve=90, weapon="Rifle",
              score=1200, kills=3, deaths=1, accuracy=40.0, time=61, fps=60, shots=10, hits=4, damage=300,
              kd=3.0, feed=[{"text": "x", "points": "+1", "bad": False}],
              board=[{"name": "You", "kills": 3, "deaths": 1, "score": 1200, "me": True, "alive": True}],
              sensitivity=1.0, show_fps=True, hostile=True)
    with caplog.at_level(logging.WARNING, logger="pyengine.ui.html"):
        for name in ("hud", "scoreboard", "menu"):
            d = HtmlDocument.load(EXAMPLES / "html_ui" / f"{name}.html", stats=s)
            d.advance(1.0)
            d.render()
            assert d._cmds
    assert not [r for r in caplog.records if r.name.startswith("pyengine.ui")]


def test_build_includes_ui_files(tmp_path):
    from engine.build import BuildSystem
    for rel in ("ui/hud.html", "ui/hud.css", "assets/a.html", "main.css", ".venv/x.html", "dist/y.html"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    assert sorted(BuildSystem(tmp_path).ui_assets()) == ["main.css", "ui/hud.css", "ui/hud.html"]


@pytest.mark.window
def test_html_ui_renders_in_window(window3d):
    from engine.d3 import Scene3D
    scene = Scene3D()
    window3d.show_scene(scene)
    d = scene.canvas.add_html("<div id=a></div>",
                              "#a { position: absolute; left: 0; top: 0; width: 100px; height: 60px; background: #ff0000 }")
    frames = []
    original = window3d._render_2d_overlay

    def grab():
        original()
        fbo = getattr(window3d, "_screen_fbo", None) or window3d._ctx.screen
        w, h = fbo.size
        raw = np.frombuffer(fbo.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)
        frames.append(raw[::-1].copy())

    window3d._render_2d_overlay = grab
    window3d.tick(60)
    assert tuple(frames[-1][30, 50]) == (255, 0, 0)
    before = window3d._html_overlay.uploaded_bytes
    window3d.tick(60)
    assert window3d._html_overlay.uploaded_bytes == before
    d["#a"].style.background = "#0000ff"
    window3d.tick(60)
    assert tuple(frames[-1][30, 50]) == (0, 0, 255)
    assert 0 < window3d._html_overlay.uploaded_bytes - before < 320 * 240 * 4
