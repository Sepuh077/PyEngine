"""CSS transitions, @keyframes animations, easing and interpolation."""
from __future__ import annotations

import math
import re
from functools import lru_cache

from . import css as C

TRANSITION_PROPS = ("transition-property", "transition-duration", "transition-timing-function",
                    "transition-delay")
ANIMATION_PROPS = ("animation-name", "animation-duration", "animation-timing-function",
                   "animation-delay", "animation-iteration-count", "animation-direction",
                   "animation-fill-mode", "animation-play-state")

_DIRECTIONS = {"normal", "reverse", "alternate", "alternate-reverse"}
_FILLS = {"none", "forwards", "backwards", "both"}
_STATES = {"running", "paused"}
_TIME_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))(ms|s)$")


# ---------------------------------------------------------------------------
# Easing
# ---------------------------------------------------------------------------

class Easing:
    __slots__ = ("fn", "key")

    def __init__(self, key, fn):
        self.key, self.fn = key, fn

    def __call__(self, t):
        return self.fn(t)

    def __repr__(self):
        return self.key


def _bezier(x1, y1, x2, y2):
    cx = 3 * x1
    bx = 3 * (x2 - x1) - cx
    ax = 1 - cx - bx
    cy = 3 * y1
    by = 3 * (y2 - y1) - cy
    ay = 1 - cy - by

    def sx(t):
        return ((ax * t + bx) * t + cx) * t

    def fn(x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        t = x
        for _ in range(8):
            err = sx(t) - x
            if abs(err) < 1e-5:
                break
            d = (3 * ax * t + 2 * bx) * t + cx
            if abs(d) < 1e-6:
                break
            t -= err / d
        else:
            t = -1
        if not 0 <= t <= 1 or abs(sx(t) - x) > 1e-3:
            lo, hi = 0.0, 1.0
            for _ in range(24):
                t = (lo + hi) / 2
                if sx(t) < x:
                    lo = t
                else:
                    hi = t
        return ((ay * t + by) * t + cy) * t
    return fn


def _steps(n, pos):
    def fn(t):
        step = math.floor(t * n)
        if pos in ("jump-start", "start", "jump-both"):
            step += 1
        jumps = n + (1 if pos == "jump-both" else -1 if pos == "jump-none" else 0)
        if t >= 0 and step < 0:
            step = 0
        if t <= 1 and step > jumps:
            step = jumps
        return step / jumps
    return fn


_NAMED_EASE = {
    "ease": (0.25, 0.1, 0.25, 1.0), "ease-in": (0.42, 0.0, 1.0, 1.0),
    "ease-out": (0.0, 0.0, 0.58, 1.0), "ease-in-out": (0.42, 0.0, 0.58, 1.0),
}


@lru_cache(maxsize=256)
def parse_easing(v):
    v = v.strip().lower()
    if v == "linear":
        return Easing(v, lambda t: t)
    if v in _NAMED_EASE:
        return Easing(v, _bezier(*_NAMED_EASE[v]))
    if v == "step-start":
        return Easing(v, _steps(1, "jump-start"))
    if v == "step-end":
        return Easing(v, _steps(1, "jump-end"))
    m = re.fullmatch(r"(cubic-bezier|steps)\((.*)\)", v)
    if not m:
        return None
    args = [a.strip() for a in m.group(2).split(",")]
    try:
        if m.group(1) == "cubic-bezier":
            if len(args) != 4:
                return None
            a = [float(x) for x in args]
            if not (0 <= a[0] <= 1 and 0 <= a[2] <= 1):
                return None
            return Easing(v, _bezier(*a))
        n = int(args[0])
        pos = args[1] if len(args) > 1 else "end"
        if n < 1 or pos not in ("start", "end", "jump-start", "jump-end", "jump-none", "jump-both") \
                or (pos == "jump-none" and n < 2):
            return None
        return Easing(v, _steps(n, pos))
    except ValueError:
        return None


EASE = parse_easing("ease")


def parse_time(v):
    m = _TIME_RE.match(v.strip().lower())
    if not m:
        return None
    n = float(m.group(1))
    return n / 1000.0 if m.group(2) == "ms" else n


# ---------------------------------------------------------------------------
# Property parsing
# ---------------------------------------------------------------------------

DEFAULTS = {
    "transition-property": ("all",), "transition-duration": (0.0,),
    "transition-timing-function": (EASE,), "transition-delay": (0.0,),
    "animation-name": ("none",), "animation-duration": (0.0,),
    "animation-timing-function": (EASE,), "animation-delay": (0.0,),
    "animation-iteration-count": (1.0,), "animation-direction": ("normal",),
    "animation-fill-mode": ("none",), "animation-play-state": ("running",),
}


def _count(v):
    if v == "infinite":
        return math.inf
    try:
        f = float(v)
    except ValueError:
        return None
    return f if f >= 0 and math.isfinite(f) else None


def _one(name, v):
    v = v.strip()
    low = v.lower()
    if name.endswith("-duration"):
        t = parse_time(low)
        return t if t is not None and t >= 0 else None
    if name.endswith("-delay"):
        return parse_time(low)
    if name.endswith("-timing-function"):
        return parse_easing(low)
    if name == "transition-property":
        return low or None
    if name == "animation-name":
        return v.strip("'\"") or None
    if name == "animation-iteration-count":
        return _count(low)
    allowed = {"animation-direction": _DIRECTIONS, "animation-fill-mode": _FILLS,
               "animation-play-state": _STATES}[name]
    return low if low in allowed else None


def compute(name, value):
    out = []
    for part in C.split_top(value, ","):
        r = _one(name, part)
        if r is None:
            return C._BAD
        out.append(r)
    return tuple(out)


def expand(name, value):
    """Expand the transition / animation shorthands into longhands."""
    props = TRANSITION_PROPS if name == "transition" else ANIMATION_PROPS
    cols = {p: [] for p in props}
    for item in C.split_top(value, ","):
        got = {}
        for tok in C.split_ws(item):
            low = tok.lower()
            if parse_time(low) is not None:
                k = name + ("-delay" if name + "-duration" in got else "-duration")
            elif parse_easing(low) is not None and name + "-timing-function" not in got:
                k = name + "-timing-function"
            elif name == "transition":
                k = "transition-property"
            elif _count(low) is not None and "animation-iteration-count" not in got:
                k = "animation-iteration-count"
            elif low in _DIRECTIONS and "animation-direction" not in got:
                k = "animation-direction"
            elif low in _FILLS and low != "none" and "animation-fill-mode" not in got:
                k = "animation-fill-mode"
            elif low in _STATES and "animation-play-state" not in got:
                k = "animation-play-state"
            elif low == "none" and "animation-fill-mode" not in got and "animation-name" in got:
                k = "animation-fill-mode"
            else:
                k = "animation-name"
            if k in got:
                C.warn_once(f"invalid value '{value}' for {name}")
                return []
            got[k] = tok
        dflt = {"transition-property": "all", "animation-name": "none",
                "animation-iteration-count": "1", "animation-direction": "normal",
                "animation-fill-mode": "none", "animation-play-state": "running"}
        for p in props:
            d = dflt.get(p) or ("ease" if p.endswith("function") else "0s")
            cols[p].append(got.get(p, d))
    return [(p, ", ".join(cols[p])) for p in props]


# ---------------------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------------------

_COLOR = {"color", "background-color", "accent-color", "tint"} | {f"border-{s}-color" for s in C.SIDES}
_NUMBER = {"opacity", "font-size", "line-height", "letter-spacing", "flex-grow", "flex-shrink",
           "z-index"} | {f"border-{s}-width" for s in C.SIDES}
_LENGTH = {"top", "right", "bottom", "left", "width", "height", "min-width", "min-height",
           "max-width", "max-height", "row-gap", "column-gap", "flex-basis", "border-radius"} | \
    {f"{k}-{s}" for k in ("margin", "padding") for s in C.SIDES}
_SHADOW = {"box-shadow", "text-shadow"}
ANIMATABLE = frozenset(_COLOR | _NUMBER | _LENGTH | _SHADOW | {"transform", "visibility"})
COMPOSITED = frozenset({"opacity", "transform"})


def _mix(a, b, t):
    return a + (b - a) * t


def _mix_color(a, b, t):
    if a is None or b is None:
        return a if t < 0.5 else b
    if a[3] == 0:
        a = (b[0], b[1], b[2], 0)
    elif b[3] == 0:
        b = (a[0], a[1], a[2], 0)
    t = min(1.0, max(0.0, t))
    return (int(a[0] + (b[0] - a[0]) * t + 0.5), int(a[1] + (b[1] - a[1]) * t + 0.5),
            int(a[2] + (b[2] - a[2]) * t + 0.5), int(a[3] + (b[3] - a[3]) * t + 0.5))


def _mix_len(a, b, t):
    return C.Length(a.px + (b.px - a.px) * t, a.pct + (b.pct - a.pct) * t)


def can_mix(prop, a, b):
    if prop not in ANIMATABLE or a == b:
        return False
    if prop in _LENGTH:
        return isinstance(a, C.Length) and isinstance(b, C.Length)
    if prop in _COLOR:
        return a is not None and b is not None
    return True


def mix(prop, a, b, t):
    if a == b:
        return a
    if prop in _NUMBER:
        r = _mix(a, b, t)
        if prop == "opacity":
            return min(1.0, max(0.0, r))
        if prop == "z-index":
            return int(round(r))
        if prop == "letter-spacing":
            return r
        return max(1.0 if prop == "font-size" else 0.0, r)
    if prop in _COLOR:
        return _mix_color(a, b, t)
    if prop in _LENGTH:
        if isinstance(a, C.Length) and isinstance(b, C.Length):
            return _mix_len(a, b, t)
    elif prop == "transform":
        a = a or C.IDENTITY
        b = b or C.IDENTITY
        return (_mix_len(a[0], b[0], t), _mix_len(a[1], b[1], t), _mix(a[2], b[2], t),
                _mix(a[3], b[3], t), _mix(a[4], b[4], t))
    elif prop in _SHADOW:
        if a is None:
            a = (0.0, 0.0, 0.0, 0.0, b[4][:3] + (0,))
        if b is None:
            b = (0.0, 0.0, 0.0, 0.0, a[4][:3] + (0,))
        return (_mix(a[0], b[0], t), _mix(a[1], b[1], t), max(0.0, _mix(a[2], b[2], t)),
                _mix(a[3], b[3], t), _mix_color(a[4], b[4], t))
    elif prop == "visibility":
        if t <= 0:
            return a
        if t >= 1:
            return b
        return "visible"
    return a if t < 0.5 else b


_GROUPS = {
    "background": ("background-color",),
    "margin": tuple(f"margin-{s}" for s in C.SIDES),
    "padding": tuple(f"padding-{s}" for s in C.SIDES),
    "inset": C.SIDES,
    "border-color": tuple(f"border-{s}-color" for s in C.SIDES),
    "border-width": tuple(f"border-{s}-width" for s in C.SIDES),
    "border": tuple(f"border-{s}-{k}" for s in C.SIDES for k in ("color", "width")),
    "gap": ("row-gap", "column-gap"),
    "translate": ("transform",), "scale": ("transform",), "rotate": ("transform",),
    "flex": ("flex-grow", "flex-shrink", "flex-basis"),
}
for _s in C.SIDES:
    _GROUPS[f"border-{_s}"] = (f"border-{_s}-color", f"border-{_s}-width")


def _at(seq, i):
    return seq[i % len(seq)]


def transition_specs(v):
    """{prop: (duration, delay, easing, css_name)} for a computed style."""
    durs = v["transition-duration"]
    delays = v["transition-delay"]
    if not any(durs) and not any(d > 0 for d in delays):
        return {}
    out = {}
    eases = v["transition-timing-function"]
    for i, name in enumerate(v["transition-property"]):
        dur, delay, ease = _at(durs, i), _at(delays, i), _at(eases, i)
        if name == "none":
            continue
        props = ANIMATABLE if name == "all" else _GROUPS.get(name, (name,))
        for p in props:
            if p in ANIMATABLE:
                if dur + delay > 0:
                    out[p] = (dur, delay, ease, p if name == "all" else name)
                else:
                    out.pop(p, None)
    return out


# ---------------------------------------------------------------------------
# Keyframes
# ---------------------------------------------------------------------------

def parse_keyframes(body):
    """[(offset, [(prop, value)])] sorted by offset."""
    frames = {}
    pos = 0
    while True:
        brace = body.find("{", pos)
        if brace < 0:
            break
        end = C._block_end(body, brace)
        decls = [(k, v) for k, v, imp in C.parse_declarations(body[brace + 1:end]) if not imp]
        for sel in body[pos:brace].split(","):
            sel = sel.strip().lower()
            if sel == "from":
                off = 0.0
            elif sel == "to":
                off = 1.0
            elif sel.endswith("%"):
                try:
                    off = float(sel[:-1]) / 100.0
                except ValueError:
                    off = -1
            else:
                off = -1
            if not 0 <= off <= 1:
                C.warn_once(f"invalid keyframe selector '{sel}'")
                continue
            frames.setdefault(off, []).extend(decls)
        pos = end + 1
    return sorted(frames.items())


def build_tracks(frames, base, ctx):
    """{prop: [(offset, value, easing|None)]} resolved against a base style."""
    tracks = {}
    for off, decls in frames:
        ease = None
        flat = []
        for k, raw in decls:
            if k.startswith("@"):
                flat.extend(C.expand_deferred(k, raw, base.vars))
            else:
                flat.append((k, C.substitute_vars(raw, base.vars) if "var(" in raw else raw))
        for k, raw in flat:
            if k == "animation-timing-function":
                ease = parse_easing(raw)
        for k, raw in flat:
            if k.startswith(("animation", "transition", "--")):
                continue
            val = C.compute_value(k, raw, ctx, base.v["font-size"])
            if val is C._BAD:
                C.warn_once(f"unsupported value '{raw}' for {k}")
                continue
            if val == "current":
                val = base.v["color"]
            tracks.setdefault(k, []).append((off, val, ease))
    for k, tr in tracks.items():
        if tr[0][0] > 0:
            tr.insert(0, (0.0, base.v[k], None))
        if tr[-1][0] < 1:
            tr.append((1.0, base.v[k], None))
    return tracks


def sample(prop, track, p, ease):
    if p <= track[0][0]:
        return track[0][1]
    for i in range(len(track) - 1):
        o0, v0, e0 = track[i]
        o1, v1, _ = track[i + 1]
        if p <= o1:
            span = o1 - o0
            local = (p - o0) / span if span > 0 else 1.0
            return mix(prop, v0, v1, (e0 or ease)(local))
    return track[-1][1]


class Transition:
    __slots__ = ("prop", "name", "a", "b", "dur", "delay", "ease", "t")

    def __init__(self, prop, name, a, b, dur, delay, ease):
        self.prop, self.name, self.a, self.b = prop, name, a, b
        self.dur, self.delay, self.ease, self.t = dur, delay, ease, 0.0

    @property
    def done(self):
        return self.t >= self.delay + self.dur

    def value(self):
        local = self.t - self.delay
        if local < 0:
            return self.a
        if self.dur <= 0 or local >= self.dur:
            return self.b
        return mix(self.prop, self.a, self.b, self.ease(local / self.dur))


class Animation:
    def __init__(self, name):
        self.name = name
        self.t = 0.0
        self.ended = False
        self.tracks = {}

    def configure(self, v, i):
        self.dur = _at(v["animation-duration"], i)
        self.delay = _at(v["animation-delay"], i)
        self.ease = _at(v["animation-timing-function"], i)
        self.count = _at(v["animation-iteration-count"], i)
        self.direction = _at(v["animation-direction"], i)
        self.fill = _at(v["animation-fill-mode"], i)
        self.paused = _at(v["animation-play-state"], i) == "paused"

    @property
    def total(self):
        return self.dur * self.count if self.dur > 0 else 0.0

    @property
    def finished(self):
        return self.t - self.delay >= self.total

    def progress(self):
        """Directed progress in 0..1, or None when the animation has no effect."""
        local = self.t - self.delay
        total = self.total
        if local < 0:
            if self.fill not in ("backwards", "both"):
                return None
            it, p = 0, 0.0
        elif local >= total:
            if self.fill not in ("forwards", "both"):
                return None
            count = self.count if math.isfinite(self.count) else 1.0
            whole = math.floor(count)
            frac = count - whole
            if frac == 0 and self.count > 0:
                it, p = whole - 1, 1.0
            else:
                it, p = whole, frac
        else:
            x = local / self.dur
            it = math.floor(x)
            p = x - it
        d = self.direction
        if d == "reverse" or (d == "alternate" and it % 2 == 1) or (d == "alternate-reverse" and it % 2 == 0):
            p = 1.0 - p
        return p


class AnimState:
    """Running transitions and animations of one element."""

    def __init__(self, el, base):
        self.el = el
        self.base = base
        self.transitions = {}
        self.anims = []
        self.style = None
        self.inherited = {}   # prop -> [descendant elements]
        self.live = False
        self.applied = {}

    def running(self):
        if self.transitions:
            return True
        return any(not a.ended and not a.paused for a in self.anims)

    def composited(self):
        if not self.transitions and all(a.ended for a in self.anims):
            return False
        for p in self.applied:
            if p in COMPOSITED:
                return True
        return False


class Animator:
    def __init__(self, doc):
        self.doc = doc
        self.keyframes = {}
        self.states = {}      # el -> AnimState
        self.active = set()   # states that need ticking
        self.events = []

    def drop(self, el):
        st = self.states.pop(el, None)
        if st is not None:
            self.active.discard(st)
            el._anim = None
            el._unseen = True
            if el._computed is st.style:
                el._computed = st.base

    def drop_tree(self, el):
        if not self.states:
            return
        self.drop(el)
        for d in el.iter():
            if d._anim is not None:
                self.drop(d)

    def restyle(self, el, old_base, new, was_shown):
        """Called when el gets a new base style. Returns the style to use."""
        nv = new.v
        st = el._anim
        if nv["display"] == "none":
            self.drop_tree(el)
            return new
        has_anim = self.keyframes and any(n != "none" for n in nv["animation-name"])
        has_tr = was_shown and old_base is not None and old_base is not new and \
            (any(nv["transition-duration"]) or any(nv["transition-delay"]))
        if st is None:
            if not has_anim and not has_tr:
                return new
            st = AnimState(el, new)
        current = st.style.v if st.style is not None else (old_base.v if old_base is not None else nv)
        prev = st.base.v if st.style is not None else (old_base.v if old_base is not None else None)

        specs = transition_specs(nv) if was_shown else {}
        for p in list(st.transitions):
            if p not in specs:
                del st.transitions[p]
        if specs and prev is not None and prev is not nv:
            for p, (dur, delay, ease, name) in specs.items():
                a, b = prev[p], nv[p]
                if a == b:
                    continue
                start = current[p]
                if can_mix(p, start, b) or (start != b and can_mix(p, a, b)):
                    st.transitions[p] = Transition(p, name, start, b, dur, delay, ease)
                else:
                    st.transitions.pop(p, None)

        anims = []
        if has_anim:
            old = list(st.anims)
            ctx = C.Ctx(nv["font-size"], 16.0, self.doc.width, self.doc.height)
            for i, name in enumerate(nv["animation-name"]):
                frames = self.keyframes.get(name)
                if frames is None:
                    if name != "none":
                        from engine.errors import hint
                        C.warn_once(f"@keyframes '{name}' not found." + hint(name, sorted(self.keyframes), "Defined"))
                    continue
                a = next((o for o in old if o.name == name), None)
                if a is None:
                    a = Animation(name)
                else:
                    old.remove(a)
                a.configure(nv, i)
                a.tracks = build_tracks(frames, new, ctx)
                if a.ended and not a.finished:
                    a.ended = False
                anims.append(a)
        st.anims = anims
        st.base = new
        if not st.transitions and not st.anims:
            if el._anim is not None:
                self.states.pop(el, None)
                self.active.discard(st)
                el._anim = None
            return new
        el._anim = st
        self.states[el] = st
        st.style = C.Style(dict(nv), new.vars, new.declared)
        st.style.base = new
        st.applied = {}
        st.inherited = {}
        self._apply(st, initial=True)
        if st.running():
            self.active.add(st)
        else:
            self.active.discard(st)
        return st.style

    def _apply(self, st, initial=False):
        vals = {}
        for a in st.anims:
            p = a.progress()
            if p is not None:
                for prop, tr in a.tracks.items():
                    vals[prop] = sample(prop, tr, p, a.ease)
        for prop, tr in st.transitions.items():
            vals[prop] = tr.value()
        v = st.style.v
        base = st.base.v
        changed = []
        for prop in st.applied:
            if prop not in vals:
                v[prop] = base[prop]
                changed.append(prop)
        for prop, val in vals.items():
            if initial or v[prop] != val:
                v[prop] = val
                changed.append(prop)
        st.applied = vals
        if initial:
            return
        for prop in changed:
            if prop in C.LAYOUT_PROPS:
                self.doc._layout_dirty = True
            if prop == "z-index" and st.el._box is not None:
                st.el._box.z = v[prop]
            for d in st.inherited.get(prop, ()):
                if d._computed is None or d._computed.base is None:
                    continue
                dv = d._computed.v
                dv[prop] = v[prop]
                if prop == "color":
                    for side in d._anim_follow:
                        dv[side] = v[prop]

    def link_inherited(self):
        """Find descendants that inherit an animated property."""
        for st in self.states.values():
            props = set(st.transitions)
            for a in st.anims:
                props.update(a.tracks)
            props &= set(C.INHERITED)
            st.inherited = {}
            for prop in props:
                found = []
                self._follow(st.el, prop, st.style.v[prop], found)
                st.inherited[prop] = found

    def _follow(self, el, prop, val, found):
        for c in el._nodes:
            if c.__class__ is not type(el) or c._computed is None:
                continue
            cs = c._computed
            decl = cs.declared.get(prop)
            if decl is not None and decl.strip().lower() not in ("inherit", "unset"):
                continue
            if c._anim is not None and prop in c._anim.applied:
                continue
            if cs.base is None:
                cp = C.Style(dict(cs.v), cs.vars, cs.declared)
                cp.base = cs
                c._computed = cs = cp
            if prop == "color":
                c._anim_follow = [s for s in ("border-top-color", "border-right-color", "border-bottom-color",
                                          "border-left-color", "background-color")
                              if prop == "color" and cs.declared.get(s, "currentcolor" if s[1] == "o" else "").lower()
                              == "currentcolor"]
            cs.v[prop] = val
            if prop == "color":
                for s in c._anim_follow:
                    cs.v[s] = val
            found.append(c)
            self._follow(c, prop, val, found)

    def advance(self, dt):
        events = []
        for st in list(self.active):
            for prop, tr in list(st.transitions.items()):
                tr.t += dt
                if tr.done:
                    del st.transitions[prop]
                    ev = ("transitionend", st.el, tr.name, tr.dur)
                    if ev not in events:
                        events.append(ev)
            for a in st.anims:
                if a.ended or a.paused:
                    continue
                a.t += dt
                if a.finished:
                    a.ended = True
                    events.append(("animationend", st.el, a.name, a.total))
            self._apply(st)
            if not st.running():
                self.active.discard(st)
                if not st.anims:
                    el = st.el
                    for prop, ds in st.inherited.items():
                        for d in ds:
                            if d._computed is not None and d._computed.base is not None:
                                d._computed.v[prop] = st.base.v[prop]
                                if prop == "color":
                                    for s in d._anim_follow:
                                        d._computed.v[s] = st.base.v[prop]
                    el._computed = st.base
                    el._anim = None
                    self.states.pop(el, None)
        self.doc._paint_dirty = True
        return events
