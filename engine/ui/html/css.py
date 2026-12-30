"""CSS subset parser, selectors, values and computed styles."""
from __future__ import annotations

import colorsys
import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from engine.log import get_logger

_log = get_logger("ui.html")
_warned: set = set()


def warn_once(message: str) -> None:
    """Log a warning the first time *message* is seen."""
    if message in _warned:
        return
    _warned.add(message)
    _log.warning("HTML UI: %s", message)


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

_NAMED = {
    "black": "000000", "white": "ffffff", "red": "ff0000", "green": "008000",
    "blue": "0000ff", "yellow": "ffff00", "orange": "ffa500", "purple": "800080",
    "gray": "808080", "grey": "808080", "silver": "c0c0c0", "maroon": "800000",
    "olive": "808000", "lime": "00ff00", "aqua": "00ffff", "cyan": "00ffff",
    "teal": "008080", "navy": "000080", "fuchsia": "ff00ff", "magenta": "ff00ff",
    "pink": "ffc0cb", "gold": "ffd700", "crimson": "dc143c", "tomato": "ff6347",
    "coral": "ff7f50", "salmon": "fa8072", "orangered": "ff4500",
    "darkred": "8b0000", "darkgreen": "006400", "darkblue": "00008b",
    "darkgray": "a9a9a9", "darkgrey": "a9a9a9", "dimgray": "696969",
    "dimgrey": "696969", "lightgray": "d3d3d3", "lightgrey": "d3d3d3",
    "whitesmoke": "f5f5f5", "gainsboro": "dcdcdc", "limegreen": "32cd32",
    "forestgreen": "228b22", "seagreen": "2e8b57", "springgreen": "00ff7f",
    "dodgerblue": "1e90ff", "deepskyblue": "00bfff", "skyblue": "87ceeb",
    "steelblue": "4682b4", "royalblue": "4169e1", "lightblue": "add8e6",
    "slategray": "708090", "slategrey": "708090", "darkslategray": "2f4f4f",
    "turquoise": "40e0d0", "violet": "ee82ee", "indigo": "4b0082",
    "hotpink": "ff69b4", "brown": "a52a2a", "tan": "d2b48c", "khaki": "f0e68c",
    "beige": "f5f5dc", "ivory": "fffff0", "chartreuse": "7fff00",
    "yellowgreen": "9acd32", "firebrick": "b22222", "indianred": "cd5c5c",
    "lightgreen": "90ee90", "darkorange": "ff8c00", "goldenrod": "daa520",
    "midnightblue": "191970", "rebeccapurple": "663399", "lightyellow": "ffffe0",
}

TRANSPARENT = (0, 0, 0, 0)


def _byte(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _channel(tok: str) -> float:
    return float(tok[:-1]) * 2.55 if tok.endswith("%") else float(tok)


def _alpha(tok: str) -> float:
    v = float(tok[:-1]) / 100.0 if tok.endswith("%") else float(tok)
    return max(0.0, min(1.0, v))


def _func_args(body: str) -> List[str]:
    return [t for t in re.split(r"[\s,/]+", body.strip()) if t]


@lru_cache(maxsize=1024)
def _parse_color(value: str):
    v = value.strip().lower()
    if v == "transparent" or v == "none":
        return TRANSPARENT
    if v == "currentcolor":
        return "current"
    if v in _NAMED:
        v = "#" + _NAMED[v]
    try:
        if v.startswith("#"):
            h = v[1:]
            if len(h) in (3, 4):
                h = "".join(c * 2 for c in h)
            if len(h) == 6:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
            if len(h) == 8:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
            return None
        m = re.fullmatch(r"(rgba?|hsla?)\((.*)\)", v)
        if not m:
            return None
        args = _func_args(m.group(2))
        if len(args) not in (3, 4):
            return None
        a = _byte(_alpha(args[3]) * 255) if len(args) == 4 else 255
        if m.group(1).startswith("rgb"):
            return (_byte(_channel(args[0])), _byte(_channel(args[1])), _byte(_channel(args[2])), a)
        hue = float(args[0].replace("deg", "")) % 360 / 360.0
        sat = _alpha(args[1]) if args[1].endswith("%") else float(args[1]) / 100.0
        lig = _alpha(args[2]) if args[2].endswith("%") else float(args[2]) / 100.0
        r, g, b = colorsys.hls_to_rgb(hue, lig, sat)
        return (_byte(r * 255), _byte(g * 255), _byte(b * 255), a)
    except ValueError:
        return None


def parse_color(value) -> Optional[Tuple[int, int, int, int]]:
    """Parse a CSS color into an (r, g, b, a) tuple of 0-255 ints."""
    if isinstance(value, (tuple, list)):
        vals = list(value)
        if len(vals) not in (3, 4):
            return None
        if any(isinstance(c, float) for c in vals[:3]) and all(c <= 1.0 for c in vals[:3]):
            rgb = tuple(_byte(c * 255) for c in vals[:3])
            a = 255 if len(vals) == 3 else _byte(vals[3] * 255 if vals[3] <= 1.0 else vals[3])
            return rgb + (a,)
        return tuple(_byte(c) for c in vals[:3]) + ((_byte(vals[3]) if len(vals) == 4 else 255),)
    return _parse_color(str(value))


# ---------------------------------------------------------------------------
# Lengths
# ---------------------------------------------------------------------------

class Length:
    """A resolved length: px + pct * base."""
    __slots__ = ("px", "pct")

    def __init__(self, px: float = 0.0, pct: float = 0.0):
        self.px = float(px)
        self.pct = float(pct)

    def resolve(self, base: Optional[float], default: float = 0.0) -> float:
        if self.pct:
            if base is None:
                return default
            return self.px + self.pct * base
        return self.px

    def __eq__(self, other):
        return isinstance(other, Length) and self.px == other.px and self.pct == other.pct

    def __hash__(self):
        return hash((self.px, self.pct))

    def __repr__(self):
        if self.pct and self.px:
            return f"calc({self.pct * 100:g}% + {self.px:g}px)"
        return f"{self.pct * 100:g}%" if self.pct else f"{self.px:g}px"


AUTO = "auto"
ZERO = Length(0.0)
_LEN_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(px|%|em|rem|vw|vh|vmin|vmax|pt)?$")


class Ctx:
    """Units context used while computing a style."""
    __slots__ = ("em", "rem", "vw", "vh")

    def __init__(self, em=16.0, rem=16.0, vw=1280.0, vh=720.0):
        self.em, self.rem, self.vw, self.vh = em, rem, vw, vh


def _simple_length(v: str, ctx: Ctx) -> Optional[Length]:
    m = _LEN_RE.match(v)
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2)
    if unit is None or unit == "px":
        return Length(n)
    if unit == "%":
        return Length(0.0, n / 100.0)
    if unit == "em":
        return Length(n * ctx.em)
    if unit == "rem":
        return Length(n * ctx.rem)
    if unit == "vw":
        return Length(n * ctx.vw / 100.0)
    if unit == "vh":
        return Length(n * ctx.vh / 100.0)
    if unit == "vmin":
        return Length(n * min(ctx.vw, ctx.vh) / 100.0)
    if unit == "vmax":
        return Length(n * max(ctx.vw, ctx.vh) / 100.0)
    return Length(n * 4.0 / 3.0)  # pt


def parse_length(value: str, ctx: Ctx) -> Optional[Length]:
    v = value.strip().lower()
    if v.startswith("calc(") and v.endswith(")"):
        return _parse_calc(v[5:-1], ctx)
    return _simple_length(v, ctx)


def _parse_calc(body: str, ctx: Ctx) -> Optional[Length]:
    """Additive calc() with simple * and / factors, e.g. calc(100% - 20px)."""
    toks = body.replace("(", " ").replace(")", " ").split()
    if not toks:
        return None
    px = pct = 0.0
    sign = 1.0
    i = 0
    try:
        while i < len(toks):
            term = _simple_length(toks[i], ctx)
            if term is None:
                return None
            tpx, tpct = term.px, term.pct
            i += 1
            while i + 1 < len(toks) and toks[i] in ("*", "/"):
                f = float(toks[i + 1])
                f = f if toks[i] == "*" else 1.0 / f
                tpx, tpct = tpx * f, tpct * f
                i += 2
            px += sign * tpx
            pct += sign * tpct
            if i < len(toks):
                if toks[i] not in ("+", "-"):
                    return None
                sign = 1.0 if toks[i] == "+" else -1.0
                i += 1
    except (ValueError, ZeroDivisionError):
        return None
    return Length(px, pct)


def split_ws(value: str) -> List[str]:
    """Split on whitespace outside parentheses and quotes."""
    out, cur, depth, quote = [], [], 0, ""
    for ch in value:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch.isspace() and depth == 0:
            if cur:
                out.append("".join(cur))
                cur = []
            continue
        cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def split_top(value: str, sep: str) -> List[str]:
    out, cur, depth, quote = [], [], 0, ""
    for ch in value:
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    out.append("".join(cur))
    return out


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------

_PSEUDOS = {"hover", "active", "checked", "disabled", "enabled", "root",
            "first-child", "last-child", "only-child", "nth-child", "empty"}
_SIMPLE_RE = re.compile(
    r"(?P<tag>\*|[A-Za-z][\w-]*)"
    r"|#(?P<id>[\w-]+)"
    r"|\.(?P<cls>[\w-]+)"
    r"|\[(?P<attr>[^\]]+)\]"
    r"|:(?P<pseudo>[\w-]+)(?:\((?P<arg>[^)]*)\))?"
)
_ATTR_RE = re.compile(r"""^\s*([\w:-]+)\s*(?:([~|^$*]?=)\s*["']?([^"']*)["']?\s*)?$""")


class Compound:
    __slots__ = ("tag", "id", "classes", "attrs", "pseudos")

    def __init__(self):
        self.tag = None
        self.id = None
        self.classes = []
        self.attrs = []
        self.pseudos = []


def _nth(arg: str):
    a = arg.replace(" ", "").lower()
    if a == "odd":
        return (2, 1)
    if a == "even":
        return (2, 0)
    if a.lstrip("+-").isdigit():
        return (0, int(a))
    m = re.fullmatch(r"([+-]?\d*)n([+-]\d+)?", a)
    if not m:
        return None
    k = m.group(1)
    step = 1 if k in ("", "+") else -1 if k == "-" else int(k)
    return (step, int(m.group(2) or 0))


def _parse_compound(text: str) -> Optional[Compound]:
    c = Compound()
    pos = 0
    if not text:
        return None
    while pos < len(text):
        m = _SIMPLE_RE.match(text, pos)
        if not m:
            return None
        pos = m.end()
        if m.group("tag"):
            if m.start() != 0:
                return None
            if m.group("tag") != "*":
                c.tag = m.group("tag").lower()
        elif m.group("id"):
            c.id = m.group("id")
        elif m.group("cls"):
            c.classes.append(m.group("cls"))
        elif m.group("attr"):
            am = _ATTR_RE.match(m.group("attr"))
            if not am:
                return None
            c.attrs.append((am.group(1).lower(), am.group(2), am.group(3)))
        else:
            name = m.group("pseudo").lower()
            if name not in _PSEUDOS:
                return None
            arg = None
            if name == "nth-child":
                arg = _nth(m.group("arg") or "")
                if arg is None:
                    return None
            c.pseudos.append((name, arg))
    return c


def _attr_match(el, name, op, val) -> bool:
    if name == "class":
        cur = " ".join(el._classes) if el._classes else el.attrs.get("class")
    elif name == "checked":
        cur = "" if el._checked else None
    else:
        cur = el.attrs.get(name)
    if cur is None:
        return False
    if op is None:
        return True
    if op == "=":
        return cur == val
    if op == "~=":
        return val in cur.split()
    if op == "^=":
        return bool(val) and cur.startswith(val)
    if op == "$=":
        return bool(val) and cur.endswith(val)
    if op == "*=":
        return bool(val) and val in cur
    return cur == val or cur.startswith(val + "-")


def _pseudo_match(el, name, arg) -> bool:
    if name == "hover":
        return el._hover
    if name == "active":
        return el._active
    if name == "checked":
        return el._checked
    if name == "disabled":
        return "disabled" in el.attrs
    if name == "enabled":
        return "disabled" not in el.attrs
    if name == "root":
        return el.parent is None
    if name == "empty":
        return not el._nodes
    sibs = el.parent.children if el.parent is not None else [el]
    if name == "first-child":
        return sibs[0] is el
    if name == "last-child":
        return sibs[-1] is el
    if name == "only-child":
        return len(sibs) == 1
    step, off = arg
    idx = sibs.index(el) + 1
    if step == 0:
        return idx == off
    d = idx - off
    return d % step == 0 and d // step >= 0


def _match_compound(c: Compound, el) -> bool:
    if c.tag is not None and el.tag != c.tag:
        return False
    if c.id is not None and el.id != c.id:
        return False
    for cls in c.classes:
        if cls not in el._classes:
            return False
    for name, op, val in c.attrs:
        if not _attr_match(el, name, op, val):
            return False
    for name, arg in c.pseudos:
        if not _pseudo_match(el, name, arg):
            return False
    return True


class Selector:
    __slots__ = ("parts", "specificity", "text", "key", "pseudos", "has_attrs")

    def __init__(self, parts, text):
        self.parts = parts  # [(combinator_before, Compound)] left to right
        self.text = text
        a = b = c = 0
        pseudos = set()
        self.has_attrs = False
        for _, comp in parts:
            a += 1 if comp.id else 0
            b += len(comp.classes) + len(comp.attrs) + len(comp.pseudos)
            c += 1 if comp.tag else 0
            pseudos.update(p for p, _ in comp.pseudos)
            if comp.attrs:
                self.has_attrs = True
        self.specificity = (a, b, c)
        self.pseudos = pseudos
        last = parts[-1][1]
        if last.id:
            self.key = "#" + last.id
        elif last.classes:
            self.key = "." + last.classes[0]
        else:
            self.key = last.tag or "*"

    def matches(self, el) -> bool:
        return self._match(len(self.parts) - 1, el)

    def _match(self, i, el) -> bool:
        comb, comp = self.parts[i]
        if not _match_compound(comp, el):
            return False
        if i == 0:
            return True
        parent = el.parent
        if comb == ">":
            return parent is not None and self._match(i - 1, parent)
        if comb == " ":
            while parent is not None:
                if self._match(i - 1, parent):
                    return True
                parent = parent.parent
            return False
        if parent is None:
            return False
        sibs = parent.children
        idx = sibs.index(el)
        if comb == "+":
            return idx > 0 and self._match(i - 1, sibs[idx - 1])
        return any(self._match(i - 1, s) for s in sibs[:idx])


def parse_selector(text: str) -> Optional[Selector]:
    src = text.strip()
    if not src:
        return None
    tokens = re.findall(r"\s*[>+~]\s*|\s+|(?:\[[^\]]*\]|\([^)]*\)|[^\s>+~\[(])+", src)
    if "".join(tokens) != src:
        return None
    parts = []
    comb = " "
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if t in (">", "+", "~"):
            if not parts or comb != " ":
                return None
            comb = t
            continue
        comp = _parse_compound(t)
        if comp is None:
            return None
        parts.append((comb, comp))
        comb = " "
    if not parts or comb != " ":
        return None
    return Selector(parts, src)


@lru_cache(maxsize=512)
def parse_selector_list(text: str) -> Tuple[Selector, ...]:
    out = []
    for piece in split_top(text, ","):
        sel = parse_selector(piece)
        if sel is None:
            warn_once(f"unsupported selector '{piece.strip()}'")
        else:
            out.append(sel)
    return tuple(out)


# ---------------------------------------------------------------------------
# Declarations and shorthands
# ---------------------------------------------------------------------------

SIDES = ("top", "right", "bottom", "left")

INHERITED = ("color", "font-size", "font-weight", "font-style", "font-family",
             "text-align", "line-height", "text-transform", "letter-spacing",
             "white-space", "text-shadow", "visibility", "pointer-events",
             "accent-color", "cursor")

LAYOUT_PROPS = {
    "display", "position", "top", "right", "bottom", "left", "width", "height",
    "min-width", "min-height", "max-width", "max-height", "box-sizing",
    "flex-direction", "flex-wrap", "justify-content", "align-items", "align-self",
    "row-gap", "column-gap", "flex-grow", "flex-shrink", "flex-basis",
    "font-size", "font-weight", "font-style", "font-family", "text-align",
    "line-height", "text-transform", "letter-spacing", "white-space",
    "overflow",
}
for _s in SIDES:
    LAYOUT_PROPS.update((f"margin-{_s}", f"padding-{_s}", f"border-{_s}-width"))

PAINT_PROPS = {
    "color", "background-color", "background-image", "border-radius", "opacity",
    "visibility", "z-index", "box-shadow", "text-shadow", "accent-color",
    "object-fit", "pointer-events", "cursor", "text-decoration", "tint",
    "transform",
}
MOTION_PROPS = {"transition-property", "transition-duration", "transition-timing-function",
                "transition-delay", "animation-name", "animation-duration",
                "animation-timing-function", "animation-delay", "animation-iteration-count",
                "animation-direction", "animation-fill-mode", "animation-play-state"}
PAINT_PROPS |= MOTION_PROPS
for _s in SIDES:
    PAINT_PROPS.add(f"border-{_s}-color")

KNOWN = LAYOUT_PROPS | PAINT_PROPS
# Accepted silently: harmless on a game UI.
_IGNORED = {"user-select", "outline", "will-change", "transform-origin", "backface-visibility", "list-style",
            "list-style-type", "text-rendering", "-webkit-font-smoothing",
            "appearance", "resize", "vertical-align", "border-collapse",
            "font-variant-numeric", "align-content"}

_BORDER_STYLES = {"none", "solid", "dashed", "dotted", "double", "hidden", "groove",
                  "ridge", "inset", "outset"}
_BORDER_WIDTHS = {"thin": "1px", "medium": "3px", "thick": "5px"}


def _four(vals):
    n = len(vals)
    if n == 1:
        return vals * 4
    if n == 2:
        return [vals[0], vals[1], vals[0], vals[1]]
    if n == 3:
        return [vals[0], vals[1], vals[2], vals[1]]
    return vals[:4] if n == 4 else None


def _border_parts(value):
    width, color, style = "3px", "currentcolor", "none"
    for tok in split_ws(value):
        low = tok.lower()
        if low in _BORDER_STYLES:
            style = low
        elif low in _BORDER_WIDTHS:
            width = _BORDER_WIDTHS[low]
        elif _LEN_RE.match(low) or low.startswith("calc("):
            width = low
        else:
            color = tok
    if style in ("none", "hidden"):
        width = "0"
    return width, color


def _expand(name: str, value: str) -> List[Tuple[str, str]]:
    if name in KNOWN or name.startswith("--"):
        return [(name, value)]
    if name in ("margin", "padding", "inset"):
        four = _four(split_ws(value))
        if four is None:
            warn_once(f"invalid value '{value}' for {name}")
            return []
        pre = "" if name == "inset" else name + "-"
        return [(pre + s, v) for s, v in zip(SIDES, four)]
    if name in ("border-width", "border-color"):
        four = _four(split_ws(value))
        if four is None:
            warn_once(f"invalid value '{value}' for {name}")
            return []
        kind = name.split("-")[1]
        return [(f"border-{s}-{kind}", _BORDER_WIDTHS.get(v, v)) for s, v in zip(SIDES, four)]
    if name == "border-style":
        return [(f"border-{s}-width", "0") for s in SIDES] if value.strip() == "none" else []
    if name == "border" or (name.startswith("border-") and name[7:] in SIDES):
        sides = SIDES if name == "border" else (name[7:],)
        w, c = _border_parts(value)
        out = []
        for s in sides:
            out += [(f"border-{s}-width", w), (f"border-{s}-color", c)]
        return out
    if name == "background":
        v = value.strip()
        if "gradient(" in v or "url(" in v:
            return [("background-image", v), ("background-color", "transparent")]
        if _parse_color(v) is not None or v.startswith("var("):
            return [("background-color", v), ("background-image", "none")]
        for tok in split_ws(v):
            if _parse_color(tok) is not None:
                return [("background-color", tok), ("background-image", "none")]
        warn_once(f"unsupported background '{v}'")
        return []
    if name == "gap" or name == "grid-gap":
        vals = split_ws(value)
        if not vals:
            return []
        return [("row-gap", vals[0]), ("column-gap", vals[-1])]
    if name == "flex":
        v = value.strip().lower()
        if v == "none":
            return [("flex-grow", "0"), ("flex-shrink", "0"), ("flex-basis", "auto")]
        if v == "auto":
            return [("flex-grow", "1"), ("flex-shrink", "1"), ("flex-basis", "auto")]
        grow, shrink, basis = "1", "1", "0%"
        nums = []
        for tok in split_ws(v):
            try:
                float(tok)
                nums.append(tok)
            except ValueError:
                basis = tok
        if nums:
            grow = nums[0]
        if len(nums) > 1:
            shrink = nums[1]
        return [("flex-grow", grow), ("flex-shrink", shrink), ("flex-basis", basis)]
    if name == "flex-flow":
        out = []
        for tok in split_ws(value):
            out.append(("flex-wrap" if "wrap" in tok else "flex-direction", tok))
        return out
    if name == "place-items":
        return [("align-items", split_ws(value)[0] if value.strip() else "stretch")]
    if name == "translate":
        return [("transform", value)]
    if name in ("scale", "rotate"):
        if value.strip().lower() == "none":
            return [("transform", "none")]
        return [("transform", f"{name}({', '.join(split_ws(value))})")]
    if name in ("transition", "animation"):
        from .anim import expand
        return expand(name, value)
    if name in ("overflow-x", "overflow-y"):
        return [("overflow", value)]
    if name == "text-decoration-line":
        return [("text-decoration", value)]
    if name in _IGNORED or name.startswith("-webkit"):
        return []
    msg = f"unsupported property '{name}'"
    if msg not in _warned:
        from engine.errors import did_you_mean
        tip = did_you_mean(name, sorted(KNOWN | {"margin", "padding", "border", "background",
                                                 "transition", "animation", "inset", "flex"}))
        warn_once(msg + ("." + tip if tip else ""))
        _warned.add(msg)
    return []


def parse_declarations(text: str) -> List[Tuple[str, str, bool]]:
    """Return [(longhand, value, important)]."""
    out = []
    for chunk in split_top(text, ";"):
        if ":" not in chunk:
            continue
        name, value = chunk.split(":", 1)
        name, value = name.strip(), value.strip()
        if not name.startswith("--"):
            name = name.lower()
        important = False
        if value.lower().endswith("!important"):
            important = True
            value = value[:-10].strip()
        if not name or not value:
            continue
        if "var(" in value and name not in KNOWN and not name.startswith("--"):
            out.append(("@" + name, value, important))
            continue
        for n, v in _expand(name, value):
            out.append((n, v, important))
    return out


class Rule:
    __slots__ = ("selector", "decls", "order", "media")

    def __init__(self, selector, decls, order, media=None):
        self.selector, self.decls, self.order, self.media = selector, decls, order, media


_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)


def _block_end(text: str, start: int) -> int:
    depth = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def _parse_media(cond: str):
    tests = []
    for kind, axis, val in re.findall(r"\(\s*(min|max)-(width|height)\s*:\s*([^)]+)\)", cond):
        ln = parse_length(val, Ctx())
        if ln is None:
            return None
        tests.append((kind, axis, ln.px))
    if not tests:
        return None if "(" in cond else ()
    return tuple(tests)


def media_matches(media, w, h) -> bool:
    for kind, axis, val in media:
        cur = w if axis == "width" else h
        if (kind == "min" and cur < val) or (kind == "max" and cur > val):
            return False
    return True


class RuleList(list):
    """Rules of a stylesheet plus its @keyframes."""

    def __init__(self):
        super().__init__()
        self.keyframes: Dict[str, list] = {}


def parse_stylesheet(text: str, order_start: int = 0, media=None) -> List[Rule]:
    text = _COMMENT_RE.sub("", text)
    rules = RuleList()
    pos = 0
    order = order_start
    n = len(text)
    while pos < n:
        brace = text.find("{", pos)
        if brace < 0:
            break
        head = text[pos:brace].strip()
        while head.startswith("@") and ";" in head:
            stmt, head = head.split(";", 1)
            if not stmt.strip().startswith("@charset"):
                warn_once(f"unsupported at-rule '{stmt.split()[0]}'")
            head = head.strip()
        end = _block_end(text, brace)
        body = text[brace + 1:end]
        pos = end + 1
        if head.startswith("@"):
            if head.startswith("@media"):
                m = _parse_media(head[6:])
                if m is None:
                    warn_once(f"unsupported media query '{head}'")
                    continue
                sub = parse_stylesheet(body, order, m or None)
                rules.extend(sub)
                rules.keyframes.update(sub.keyframes)
                order += len(sub) + 1
            elif re.match(r"@(-webkit-)?keyframes\s", head):
                from .anim import parse_keyframes
                kname = head.split(None, 1)[1].strip().strip("'\"")
                rules.keyframes[kname] = parse_keyframes(body)
            else:
                warn_once(f"unsupported at-rule '{head.split()[0]}'")
            continue
        decls = parse_declarations(body)
        for sel in parse_selector_list(head):
            rules.append(Rule(sel, decls, order, media))
        order += 1
    return rules


_VAR_RE = re.compile(r"var\(\s*(--[\w-]+)\s*(?:,\s*((?:[^()]|\([^()]*\))*))?\)")


def substitute_vars(value: str, variables: Dict[str, str]) -> str:
    for _ in range(8):
        if "var(" not in value:
            break
        value = _VAR_RE.sub(lambda m: variables.get(m.group(1), (m.group(2) or "").strip()), value)
    return value


def expand_deferred(name: str, value: str, variables) -> List[Tuple[str, str]]:
    return _expand(name[1:], substitute_vars(value, variables))


# ---------------------------------------------------------------------------
# Computed style
# ---------------------------------------------------------------------------

DEFAULTS: Dict[str, Any] = {
    "display": "inline", "position": "static",
    "top": AUTO, "right": AUTO, "bottom": AUTO, "left": AUTO,
    "width": AUTO, "height": AUTO, "min-width": ZERO, "min-height": ZERO,
    "max-width": None, "max-height": None, "box-sizing": "border-box",
    "flex-direction": "row", "flex-wrap": "nowrap", "justify-content": "flex-start",
    "align-items": "stretch", "align-self": "auto", "row-gap": ZERO, "column-gap": ZERO,
    "flex-grow": 0.0, "flex-shrink": 1.0, "flex-basis": AUTO,
    "color": (255, 255, 255, 255), "background-color": TRANSPARENT,
    "background-image": None, "border-radius": ZERO, "opacity": 1.0,
    "visibility": "visible", "z-index": 0, "box-shadow": None, "text-shadow": None,
    "accent-color": None, "object-fit": "fill", "pointer-events": None,
    "cursor": "auto", "text-decoration": "none", "tint": None,
    "font-size": 16.0, "font-weight": False, "font-style": False, "font-family": None,
    "text-align": "left", "line-height": 1.25, "text-transform": "none",
    "letter-spacing": 0.0, "white-space": "normal", "transform": None,
    "overflow": "visible",
}
for _s in SIDES:
    DEFAULTS[f"margin-{_s}"] = ZERO
    DEFAULTS[f"padding-{_s}"] = ZERO
    DEFAULTS[f"border-{_s}-width"] = 0.0
    DEFAULTS[f"border-{_s}-color"] = "current"

_ALIGN = {"start": "flex-start", "end": "flex-end", "normal": "stretch",
          "left": "flex-start", "right": "flex-end", "self-start": "flex-start",
          "self-end": "flex-end", "baseline": "flex-start"}
_ENUMS = {
    "display": {"block", "flex", "none", "inline", "inline-block", "inline-flex"},
    "position": {"static", "relative", "absolute", "fixed"},
    "box-sizing": {"border-box", "content-box"},
    "flex-direction": {"row", "column", "row-reverse", "column-reverse"},
    "flex-wrap": {"nowrap", "wrap"},
    "justify-content": {"flex-start", "flex-end", "center", "space-between",
                        "space-around", "space-evenly"},
    "align-items": {"stretch", "flex-start", "flex-end", "center"},
    "align-self": {"auto", "stretch", "flex-start", "flex-end", "center"},
    "text-align": {"left", "center", "right"},
    "text-transform": {"none", "uppercase", "lowercase", "capitalize"},
    "white-space": {"normal", "nowrap", "pre", "pre-wrap", "pre-line"},
    "visibility": {"visible", "hidden"},
    "overflow": {"visible", "hidden"},
    "object-fit": {"fill", "contain", "cover", "none"},
    "pointer-events": {"auto", "none"},
}
_ENUM_ALIAS = {
    ("display", "grid"): "block", ("display", "inline-grid"): "inline-block",
    ("display", "list-item"): "block", ("display", "table"): "block",
    ("display", "table-row"): "flex", ("display", "table-cell"): "block",
    ("display", "flow-root"): "block", ("position", "sticky"): "relative",
    ("text-align", "start"): "left", ("text-align", "end"): "right",
    ("text-align", "justify"): "left", ("overflow", "auto"): "hidden",
    ("overflow", "scroll"): "hidden", ("overflow", "clip"): "hidden",
    ("visibility", "collapse"): "hidden", ("object-fit", "scale-down"): "contain",
    ("justify-content", "normal"): "flex-start",
    ("justify-content", "stretch"): "flex-start",
}
_FONT_KW = {"xx-small": 9, "x-small": 10, "small": 13, "medium": 16, "large": 18,
            "x-large": 24, "xx-large": 32, "xxx-large": 48}
_BAD = object()


def _num(v):
    try:
        f = float(v)
    except ValueError:
        return _BAD
    return f if math.isfinite(f) else _BAD


def _shadow(v, ctx):
    if v.strip().lower() == "none":
        return None
    first = split_top(v, ",")[0]
    nums, color = [], (0, 0, 0, 160)
    for tok in split_ws(first):
        if tok.lower() == "inset":
            return _BAD
        ln = parse_length(tok, ctx)
        if ln is not None:
            nums.append(ln.px)
            continue
        c = _parse_color(tok)
        if c is None or c == "current":
            return _BAD
        color = c
    if len(nums) < 2:
        return _BAD
    nums += [0.0] * (4 - len(nums))
    return (nums[0], nums[1], max(0.0, nums[2]), nums[3], color)


def _gradient(v, ctx):
    s = v.strip()
    if s.lower() == "none":
        return None
    m = re.fullmatch(r"url\(\s*['\"]?([^'\")]+)['\"]?\s*\)", s)
    if m:
        return ("url", m.group(1))
    m = re.fullmatch(r"linear-gradient\((.*)\)", s, re.S)
    if not m:
        return _BAD
    args = [a.strip() for a in split_top(m.group(1), ",")]
    angle = 180.0
    head = args[0].lower()
    dirs = {"to top": 0, "to right": 90, "to bottom": 180, "to left": 270,
            "to top right": 45, "to bottom right": 135, "to bottom left": 225,
            "to top left": 315}
    if head in dirs:
        angle = float(dirs[head])
        args = args[1:]
    elif head.endswith("deg") and _num(head[:-3]) is not _BAD:
        angle = float(head[:-3])
        args = args[1:]
    stops = []
    for a in args:
        toks = split_ws(a)
        if not toks:
            return _BAD
        c = _parse_color(toks[0])
        if c is None or c == "current":
            return _BAD
        at = None
        if len(toks) > 1 and toks[1].endswith("%"):
            at = _num(toks[1][:-1])
            at = None if at is _BAD else at / 100.0
        stops.append([c, at])
    if len(stops) < 2:
        return _BAD
    if stops[0][1] is None:
        stops[0][1] = 0.0
    if stops[-1][1] is None:
        stops[-1][1] = 1.0
    i = 0
    while i < len(stops) - 1:
        j = i + 1
        while stops[j][1] is None:
            j += 1
        for k in range(i + 1, j):
            stops[k][1] = stops[i][1] + (stops[j][1] - stops[i][1]) * (k - i) / (j - i)
        i = j
    return ("linear", angle, tuple((c, at) for c, at in stops))


IDENTITY = (ZERO, ZERO, 1.0, 1.0, 0.0)


def _angle(v):
    m = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+))(deg|rad|turn|grad)?", v.strip())
    if not m:
        return None
    n = float(m.group(1))
    unit = m.group(2)
    if unit is None:
        return 0.0 if n == 0 else None
    return {"deg": n, "rad": math.degrees(n), "turn": n * 360.0, "grad": n * 0.9}[unit]


def _factor(v):
    v = v.strip()
    try:
        return float(v[:-1]) / 100.0 if v.endswith("%") else float(v)
    except ValueError:
        return None


def _translate(v, ctx):
    """transform -> (tx, ty, sx, sy, degrees) or None."""
    s = v.strip().lower()
    if s == "none":
        return None
    funcs = re.findall(r"([\w]+)\(([^()]*(?:\([^()]*\)[^()]*)*)\)", s)
    if not funcs:
        toks = split_ws(s)
        funcs = [("translate", ",".join(toks))]
    x, y, sx, sy, rot = IDENTITY
    for fn, body in funcs:
        raw = [a for a in re.split(r"\s*,\s*|\s+(?![^(]*\))", body.strip()) if a]
        if not raw:
            return _BAD
        if fn in ("rotate", "rotatez"):
            ang = _angle(raw[0])
            if ang is None:
                return _BAD
            rot += ang
            continue
        if fn in ("scale", "scalex", "scaley", "scale3d"):
            f = [_factor(a) for a in raw]
            if any(k is None for k in f):
                return _BAD
            if fn == "scalex":
                sx *= f[0]
            elif fn == "scaley":
                sy *= f[0]
            else:
                sx *= f[0]
                sy *= f[1] if len(f) > 1 else f[0]
            continue
        args = [parse_length(a, ctx) for a in raw]
        if any(a is None for a in args):
            return _BAD
        dx = dy = ZERO
        if fn in ("translate", "translate3d"):
            dx = args[0]
            dy = args[1] if len(args) > 1 else ZERO
        elif fn == "translatex":
            dx = args[0]
        elif fn == "translatey":
            dy = args[0]
        else:
            return _BAD
        x = Length(x.px + dx.px, x.pct + dx.pct)
        y = Length(y.px + dy.px, y.pct + dy.pct)
    return (x, y, sx, sy, rot)


def compute_value(name: str, value: str, ctx: Ctx, parent_font: float):
    """Turn a declared string into a computed value, or _BAD."""
    v = value.strip()
    low = v.lower()
    if name in _ENUMS:
        key = _ENUM_ALIAS.get((name, low), low)
        if name in ("justify-content", "align-items", "align-self"):
            key = _ALIGN.get(key, key)
        if (name, low) in (("display", "grid"), ("display", "inline-grid")):
            warn_once("display: grid is not supported, using block layout")
        return key if key in _ENUMS[name] else _BAD
    if name in ("color", "background-color", "accent-color", "tint") or name.endswith("-color"):
        if name in ("accent-color", "tint") and low in ("auto", "none"):
            return None
        c = _parse_color(v)
        return _BAD if c is None else c
    if name == "font-size":
        if low in _FONT_KW:
            return float(_FONT_KW[low])
        if low == "smaller":
            return parent_font / 1.2
        if low == "larger":
            return parent_font * 1.2
        ln = parse_length(low, ctx)
        return _BAD if ln is None else max(1.0, ln.resolve(parent_font))
    if name == "font-weight":
        if low in ("bold", "bolder"):
            return True
        if low in ("normal", "lighter"):
            return False
        n = _num(low)
        return _BAD if n is _BAD else n >= 600
    if name == "font-style":
        return low in ("italic", "oblique")
    if name == "font-family":
        return tuple(f.strip().strip("'\"") for f in v.split(",") if f.strip())
    if name == "line-height":
        if low == "normal":
            return 1.25
        n = _num(low)
        if n is not _BAD:
            return n
        ln = parse_length(low, ctx)
        return _BAD if ln is None else ln.resolve(ctx.em) / max(ctx.em, 1e-6)
    if name == "letter-spacing":
        if low == "normal":
            return 0.0
        ln = parse_length(low, ctx)
        return _BAD if ln is None else ln.px
    if name == "opacity":
        n = _num(low[:-1]) if low.endswith("%") else _num(low)
        if n is _BAD:
            return _BAD
        return max(0.0, min(1.0, n / 100.0 if low.endswith("%") else n))
    if name in ("flex-grow", "flex-shrink"):
        n = _num(low)
        return _BAD if n is _BAD else max(0.0, n)
    if name == "z-index":
        if low == "auto":
            return 0
        n = _num(low)
        return _BAD if n is _BAD else int(n)
    if name.endswith("-width") and name.startswith("border-"):
        ln = parse_length(_BORDER_WIDTHS.get(low, low), ctx)
        return _BAD if ln is None else max(0.0, ln.px)
    if name in ("box-shadow", "text-shadow"):
        return _shadow(v, ctx)
    if name == "background-image":
        return _gradient(v, ctx)
    if name == "transform":
        return _translate(v, ctx)
    if name in MOTION_PROPS:
        from .anim import compute
        return compute(name, v)
    if name in ("cursor", "text-decoration"):
        return low
    if name == "border-radius":
        toks = split_ws(low.split("/")[0])
        ln = parse_length(toks[0], ctx) if toks else None
        return _BAD if ln is None else ln
    # Remaining are lengths.
    if low in ("auto", "fit-content", "max-content", "min-content", "content"):
        if name in ("width", "height", "flex-basis") or name in SIDES or name.startswith("margin-"):
            return AUTO
        if name.startswith("min-"):
            return ZERO
        return _BAD
    if low == "none" and name.startswith("max-"):
        return None
    if low == "normal" and name.endswith("gap"):
        return ZERO
    ln = parse_length(low, ctx)
    return _BAD if ln is None else ln


class Style:
    """Computed style of one element. Read values with style['width']."""
    __slots__ = ("v", "vars", "declared", "base")

    def __init__(self, values, variables, declared):
        self.base = None  # un-animated style when this one is animated
        self.v = values
        self.vars = variables
        self.declared = declared

    def __getitem__(self, key):
        return self.v[key]

    def get(self, key, default=None):
        return self.v.get(key.replace("_", "-"), default)

    def __getattr__(self, key):
        try:
            return self.v[key.replace("_", "-")]
        except KeyError:
            raise AttributeError(key) from None


def compute_style(declared: Dict[str, str], parent: Optional[Style],
                  vw: float, vh: float, rem: float) -> Style:
    base = parent.v if parent is not None else DEFAULTS
    variables = parent.vars if parent is not None else {}
    custom = {k: val for k, val in declared.items() if k.startswith("--")}
    if custom:
        variables = dict(variables)
        variables.update(custom)
        for k in custom:
            variables[k] = substitute_vars(variables[k], variables)
    if any(k.startswith("@") for k in declared):
        flat = {}
        for k, val in declared.items():
            if k.startswith("@"):
                for n, val2 in expand_deferred(k, val, variables):
                    flat.pop(n, None)
                    flat[n] = val2
            else:
                flat.pop(k, None)
                flat[k] = val
        declared = flat

    if "transition-duration" not in DEFAULTS:
        from .anim import DEFAULTS as motion
        DEFAULTS.update(motion)
    values = dict(DEFAULTS)
    if parent is not None and "transition-duration" not in base:
        base = dict(DEFAULTS, **base)
    for k in INHERITED:
        values[k] = base[k]
    parent_font = base["font-size"]
    ctx = Ctx(parent_font, rem, vw, vh)

    def apply(k, raw):
        if k in custom:
            return
        if "var(" in raw:
            raw = substitute_vars(raw, variables)
        low = raw.strip().lower()
        if low == "inherit":
            values[k] = base[k]
            return
        if low in ("initial", "unset", "revert"):
            values[k] = base[k] if (low == "unset" and k in INHERITED) else DEFAULTS[k]
            return
        val = compute_value(k, raw, ctx, parent_font)
        if val is _BAD:
            warn_once(f"unsupported value '{raw}' for {k}")
            return
        values[k] = val

    if "font-size" in declared:
        apply("font-size", declared["font-size"])
    ctx.em = values["font-size"]
    for k, raw in declared.items():
        if k != "font-size":
            apply(k, raw)
    if values["color"] == "current":
        values["color"] = base["color"]
    col = values["color"]
    for k in ("background-color", "accent-color", "tint", "border-top-color",
              "border-right-color", "border-bottom-color", "border-left-color"):
        if values[k] == "current":
            values[k] = col
    if values["position"] in ("absolute", "fixed") and values["display"] == "inline":
        values["display"] = "block"
    return Style(values, variables, declared)


def layout_differs(a: Style, b: Style) -> bool:
    av, bv = a.v, b.v
    for k in LAYOUT_PROPS:
        if av[k] != bv[k]:
            return True
    return False


UA_CSS = """
html, body, div, p, h1, h2, h3, h4, h5, h6, section, header, footer, main, nav,
article, aside, ul, ol, li, form, fieldset, table, thead, tbody, tfoot, hr,
blockquote, pre, figure, figcaption, dl, dt, dd, center, details, summary { display: block; }
head, title, meta, link, style, script, template, noscript { display: none; }
html { height: 100%; }
body { margin: 0; height: 100%; }
p { margin: 0.5em 0; }
h1 { font-size: 2em; font-weight: bold; margin: 0.4em 0; }
h2 { font-size: 1.5em; font-weight: bold; margin: 0.4em 0; }
h3 { font-size: 1.17em; font-weight: bold; margin: 0.4em 0; }
h4 { font-size: 1em; font-weight: bold; margin: 0.4em 0; }
h5 { font-size: 0.83em; font-weight: bold; margin: 0.4em 0; }
h6 { font-size: 0.67em; font-weight: bold; margin: 0.4em 0; }
b, strong, th { font-weight: bold; }
i, em { font-style: italic; }
u { text-decoration: underline; }
s, del { text-decoration: line-through; }
small { font-size: 0.8em; }
a { color: #6cb6ff; text-decoration: underline; }
pre, code, kbd { font-family: monospace; }
pre { white-space: pre; }
center, th { text-align: center; }
ul, ol { padding-left: 1.5em; margin: 0.5em 0; }
tr { display: flex; }
td, th { display: block; flex: 1 1 0; padding: 4px 8px; min-width: 0; }
hr { border-top: 1px solid rgba(255,255,255,0.25); margin: 0.5em 0; }
img { display: inline-block; }
button { display: inline-block; padding: 8px 16px; background: #2b3240; color: #ffffff;
  border: 1px solid #4a5568; border-radius: 4px; text-align: center; cursor: pointer; }
button:hover { background: #3a4457; }
button:active { background: #1f2530; }
button:disabled { opacity: 0.45; background: #2b3240; }
progress, meter { display: inline-block; width: 160px; height: 12px;
  background: rgba(255,255,255,0.18); accent-color: #3fb950; border-radius: 3px; }
input { display: inline-block; accent-color: #3b82f6; }
input[type=checkbox] { width: 18px; height: 18px; background: rgba(255,255,255,0.1);
  border: 2px solid #8b95a5; border-radius: 3px; }
input[type=range] { width: 160px; height: 18px; }
"""
