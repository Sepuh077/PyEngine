"""Block, inline and flex layout for the HTML subset."""
from __future__ import annotations

import re

from .css import AUTO, ZERO
from .dom import Element, TextNode
from .fonts import get_font

INF = float("inf")
_WS = re.compile(r"[ \t\r\n\f]+")
_TOKENS = re.compile(r"\n| +|[^ \n]+")


class Box:
    __slots__ = ("el", "s", "x", "y", "w", "h", "kids", "runs", "frags", "m", "p", "b",
                 "font", "lh", "kind", "abs_kids", "flow", "cache", "anon", "clip",
                 "replaced", "inline_owner", "minw", "maxw", "z", "pe", "alpha", "off", "hit")

    def __init__(self, el, style):
        self.el = el
        self.s = style.v
        self.x = self.y = self.w = self.h = 0.0
        self.kids = []        # all child boxes in tree order
        self.flow = []        # in-flow items: Box or Anon
        self.abs_kids = []
        self.frags = []       # text fragments (x, y, w, h, text, style, font, owner)
        self.runs = None
        self.m = [0.0, 0.0, 0.0, 0.0]
        self.p = [0.0, 0.0, 0.0, 0.0]
        v = self.s
        self.b = (v["border-top-width"], v["border-right-width"],
                  v["border-bottom-width"], v["border-left-width"])
        self.font = None
        self.lh = 0.0
        self.kind = "block"
        self.cache = {}
        self.anon = False
        self.clip = None
        self.replaced = None
        self.inline_owner = None
        self.minw = self.maxw = None
        self.z = v["z-index"]
        self.pe = v["pointer-events"]
        self.alpha = 1.0
        self.off = (0.0, 0.0)   # paint-time translation
        self.hit = None         # transformed hit rect

    @property
    def extra_w(self):
        return self.p[1] + self.p[3] + self.b[1] + self.b[3]

    @property
    def extra_h(self):
        return self.p[0] + self.p[2] + self.b[0] + self.b[2]


class Anon:
    """A run of inline content inside a block container."""
    __slots__ = ("items", "parent", "x", "y", "w", "h", "frags", "lines")

    def __init__(self, parent):
        self.items = []  # ("t", text, style, font, owner) | ("b", Box) | ("br",)
        self.parent = parent
        self.x = self.y = self.w = self.h = 0.0
        self.frags = []
        self.lines = {}


def _len(v, base, default=None):
    if v is AUTO or v is None:
        return default
    if v.pct:
        if base is None or base == INF:
            return default
        return v.px + v.pct * base
    return v.px


def _transform(text, mode):
    if mode == "none":
        return text
    if mode == "uppercase":
        return text.upper()
    if mode == "lowercase":
        return text.lower()
    return text.title()


def _is_inline(d):
    return d == "inline" or d == "inline-block" or d == "inline-flex"


def _decorated(v):
    if v["background-color"][3] or v["background-image"] or v["width"] is not AUTO \
            or v["height"] is not AUTO or v["position"] != "static":
        return True
    for side in ("top", "right", "bottom", "left"):
        if v["border-" + side + "-width"] or v["padding-" + side] != ZERO or v["margin-" + side] != ZERO:
            return True
    return False


class Layout:
    def __init__(self, doc, width, height):
        self.doc = doc
        self.vw = float(width)
        self.vh = float(height)
        self.base = doc.base_dir
        self.pending_abs = []

    # ------------------------------------------------------------------
    # Box tree
    # ------------------------------------------------------------------
    def _visible(self, el):
        return not (el._hidden or el._bound_hidden) and el._computed is not None \
            and el._computed.v["display"] != "none"

    def build(self, el):
        box = Box(el, el._computed)
        el._box = box
        v = box.s
        box.font = get_font(el._computed, self.base)
        box.lh = v["font-size"] * v["line-height"]
        tag = el.tag
        if tag == "img":
            box.kind = "replaced"
            box.replaced = self.doc.image_size(el.attrs.get("src", ""))
            return box
        if tag in ("progress", "meter", "input"):
            box.kind = "replaced"
            box.replaced = (160.0, 16.0)
            return box
        flex = v["display"] in ("flex", "inline-flex")
        if flex:
            box.kind = "flex"
        anon = None
        for n in el._nodes:
            if n.__class__ is TextNode:
                if flex and not n.text.strip():
                    continue
                if anon is None:
                    anon = Anon(box)
                    box.flow.append(anon)
                anon.items.append(self._text_item(n.text, el._computed, box.font, el))
                if flex:
                    anon = None
                continue
            if not self._visible(n):
                continue
            cs = n._computed.v
            if n.tag == "br":
                if anon is None:
                    anon = Anon(box)
                    box.flow.append(anon)
                anon.items.append(("br",))
                continue
            if cs["position"] in ("absolute", "fixed"):
                kid = self.build(n)
                box.kids.append(kid)
                box.abs_kids.append(kid)
                continue
            d = cs["display"]
            if not flex and _is_inline(d):
                if anon is None:
                    anon = Anon(box)
                    box.flow.append(anon)
                self._inline(n, anon, box)
                continue
            anon = None
            kid = self.build(n)
            box.kids.append(kid)
            box.flow.append(kid)
        if not flex:
            box.flow = [f for f in box.flow if f.__class__ is Box or not _blank(f)]
        return box

    def _text_item(self, text, style, font, owner):
        v = style.v
        ws = v["white-space"]
        if ws == "pre" or ws == "pre-wrap":
            text = text.replace("\r", "").replace("\t", "    ")
        elif ws == "pre-line":
            text = re.sub(r"[ \t\r\f]+", " ", text)
        else:
            text = _WS.sub(" ", text)
        return ("t", _transform(text, v["text-transform"]), v, font, owner)

    def _inline(self, el, anon, owner_box):
        v = el._computed.v
        simple = v["display"] == "inline" and el.tag not in ("img", "input", "progress", "meter", "button") \
            and not _decorated(v) and not el._handlers and v["opacity"] >= 1.0
        if simple:
            for c in el._nodes:
                if c.__class__ is Element and self._visible(c) and c.tag != "br" and \
                        (not _is_inline(c._computed.v["display"]) or c._computed.v["position"] in ("absolute", "fixed")):
                    simple = False
                    break
        if not simple:
            kid = self.build(el)
            owner_box.kids.append(kid)
            anon.items.append(("b", kid))
            return
        font = get_font(el._computed, self.base)
        marker = Box(el, el._computed)
        marker.kind = "inline"
        marker.font = font
        el._box = marker
        for c in el._nodes:
            if c.__class__ is TextNode:
                anon.items.append(self._text_item(c.text, el._computed, font, el))
            elif self._visible(c):
                if c.tag == "br":
                    anon.items.append(("br",))
                else:
                    self._inline(c, anon, owner_box)

    # ------------------------------------------------------------------
    # Sizing helpers
    # ------------------------------------------------------------------
    def _edges(self, box, cw):
        v = box.s
        base = cw if cw is not None and cw != INF else 0.0
        box.m = [_len(v["margin-top"], base, 0.0), _len(v["margin-right"], base, 0.0),
                 _len(v["margin-bottom"], base, 0.0), _len(v["margin-left"], base, 0.0)]
        box.p = [_len(v["padding-top"], base, 0.0), _len(v["padding-right"], base, 0.0),
                 _len(v["padding-bottom"], base, 0.0), _len(v["padding-left"], base, 0.0)]

    def _spec_w(self, box, cw, key="width"):
        w = _len(box.s[key], cw)
        if w is None:
            return None
        return w + box.extra_w if box.s["box-sizing"] == "content-box" else w

    def _spec_h(self, box, ch, key="height"):
        h = _len(box.s[key], ch)
        if h is None:
            return None
        return h + box.extra_h if box.s["box-sizing"] == "content-box" else h

    def _clamp_w(self, box, w, cw):
        mx = self._spec_w(box, cw, "max-width")
        if mx is not None and w > mx:
            w = mx
        mn = self._spec_w(box, cw, "min-width") or 0.0
        return max(w, mn, box.extra_w)

    def _clamp_h(self, box, h, ch):
        mx = self._spec_h(box, ch, "max-height")
        if mx is not None and h > mx:
            h = mx
        mn = self._spec_h(box, ch, "min-height") or 0.0
        return max(h, mn, box.extra_h)

    def intrinsic(self, box):
        """(min-content, max-content) border-box widths."""
        if box.maxw is not None:
            return box.minw, box.maxw
        self._edges(box, 0.0)
        spec = self._spec_w(box, None)
        if spec is not None:
            lo = hi = spec
        elif box.kind == "replaced":
            iw, ih = box.replaced
            sh = self._spec_h(box, None)
            if sh is not None and ih > 0 and box.el.tag == "img":
                iw = iw * max(0.0, sh - box.extra_h) / ih
            lo = hi = iw + box.extra_w
        else:
            lo = hi = 0.0
            if box.kind == "flex" and box.s["flex-direction"].startswith("row"):
                gap = _len(box.s["column-gap"], 0.0, 0.0)
                n = 0
                for f in box.flow:
                    a, b = self._item_intrinsic(f)
                    hi += b
                    lo = max(lo, a) if box.s["flex-wrap"] == "wrap" else lo + a
                    n += 1
                if n > 1:
                    hi += gap * (n - 1)
                    if box.s["flex-wrap"] != "wrap":
                        lo += gap * (n - 1)
            else:
                for f in box.flow:
                    a, b = self._item_intrinsic(f)
                    lo, hi = max(lo, a), max(hi, b)
            lo += box.extra_w
            hi += box.extra_w
        box.minw = self._clamp_w(box, lo, None)
        box.maxw = self._clamp_w(box, hi, None)
        return box.minw, box.maxw

    def _item_intrinsic(self, f):
        if f.__class__ is Anon:
            return self._anon_intrinsic(f)
        a, b = self.intrinsic(f)
        self._edges(f, 0.0)
        m = f.m[1] + f.m[3]
        return a + m, b + m

    def _anon_intrinsic(self, anon):
        lo = hi = line = word = 0.0
        for it in anon.items:
            if it[0] == "br":
                hi = max(hi, line)
                lo = max(lo, word)
                line = word = 0.0
            elif it[0] == "b":
                a, b = self._item_intrinsic(it[1])
                lo = max(lo, word, a)
                word = 0.0
                line += b
            else:
                _, text, v, font, _o = it
                sp = v["letter-spacing"]
                nowrap = v["white-space"] in ("nowrap", "pre")
                for tok in _TOKENS.findall(text):
                    if tok == "\n":
                        hi = max(hi, line)
                        lo = max(lo, word)
                        line = word = 0.0
                        continue
                    w = font.width(tok, sp)
                    if tok[0] == " " and not nowrap:
                        if line > 0:
                            line += w
                        lo = max(lo, word)
                        word = 0.0
                    else:
                        line += w
                        word += w
        return max(lo, word), max(hi, line)

    # ------------------------------------------------------------------
    # Layout of one box
    # ------------------------------------------------------------------
    def layout(self, box, cw, ch, force_w=None, force_h=None, shrink=False):
        """Size box and place its content. cw/ch are the containing block size."""
        key = (cw, ch, force_w, force_h, shrink)
        if box.cache.get("k") == key:
            return
        self._edges(box, cw)
        mh = box.m[1] + box.m[3]
        w = force_w
        h = force_h if force_h is not None else self._spec_h(box, ch)
        if h is not None and force_h is None:
            h = self._clamp_h(box, h, ch)
        if w is None:
            w = self._spec_w(box, cw)
            if w is None:
                if box.kind == "replaced":
                    iw, ih = box.replaced
                    if h is not None and ih > 0 and box.el.tag == "img":
                        w = iw * max(0.0, h - box.extra_h) / ih + box.extra_w
                    else:
                        w = iw + box.extra_w
                elif shrink:
                    lo, hi = self.intrinsic(box)
                    self._edges(box, cw)
                    w = max(lo, min(hi, cw - mh)) if cw != INF else hi
                else:
                    w = cw - mh
            w = self._clamp_w(box, w, cw)
        box.w = w
        inner_w = max(0.0, w - box.extra_w)
        inner_h = None if h is None else max(0.0, h - box.extra_h)
        box.frags = []
        if box.kind == "replaced":
            content_h = 0.0
            if h is None:
                iw, ih = box.replaced
                content_h = ih * inner_w / iw if (iw > 0 and box.el.tag == "img") else ih
        elif box.kind == "flex":
            content_h = self._flex(box, inner_w, inner_h)
        else:
            content_h = self._block(box, inner_w, inner_h)
        box.h = h if h is not None else self._clamp_h(box, content_h + box.extra_h, ch)
        if box.kind == "flex" and h is None and box.h - box.extra_h != content_h \
                and abs(box.h - box.extra_h - content_h) > 0.01:
            box.frags = []
            self._flex(box, inner_w, max(0.0, box.h - box.extra_h))
        elif box.el.tag == "button" and box.kind == "block" and inner_h is not None and inner_h > content_h:
            dy = (inner_h - content_h) / 2
            for f in box.flow:
                f.y += dy
            box.frags = [(f[0], f[1] + dy) + f[2:] for f in box.frags]
        box.cache["k"] = key

    def _block(self, box, inner_w, inner_h):
        ox = box.b[3] + box.p[3]
        oy = box.b[0] + box.p[0]
        y = 0.0
        for f in box.flow:
            if f.__class__ is Anon:
                self._lines(f, inner_w, inner_h)
                f.x, f.y = ox, oy + y
                self._emit(box, f)
                y += f.h
                continue
            self.layout(f, inner_w, inner_h)
            x = f.m[3]
            free = inner_w - f.w - f.m[1] - f.m[3]
            if free > 0:
                la, ra = f.s["margin-left"] is AUTO, f.s["margin-right"] is AUTO
                if la and ra:
                    x += free / 2
                elif la:
                    x += free
            f.x, f.y = ox + x, oy + y + f.m[0]
            y += f.h + f.m[0] + f.m[2]
        return y

    def _emit(self, box, anon):
        for fr in anon.frags:
            box.frags.append((fr[0] + anon.x, fr[1] + anon.y) + fr[2:])
        for it in anon.items:
            if it[0] == "b":
                k = it[1]
                k.x += anon.x
                k.y += anon.y

    # ------------------------------------------------------------------
    # Inline lines
    # ------------------------------------------------------------------
    def _lines(self, anon, avail, avail_h):
        parent = anon.parent
        pv = parent.s
        for it in anon.items:
            if it[0] == "b":
                self.layout(it[1], avail, avail_h, shrink=True)
                it[1].cache["k"] = None
        lines = []
        cur = []
        x = 0.0

        def newline():
            nonlocal cur, x
            while cur and cur[-1][0] == "s":
                x -= cur.pop()[1]
            lines.append((cur, x))
            cur, x = [], 0.0

        for it in anon.items:
            kind = it[0]
            if kind == "br":
                newline()
                continue
            if kind == "b":
                k = it[1]
                w = k.w + k.m[1] + k.m[3]
                if cur and x + w > avail + 0.5 and pv["white-space"] not in ("nowrap", "pre"):
                    newline()
                cur.append(("b", w, k))
                x += w
                continue
            _, text, v, font, owner = it
            sp = v["letter-spacing"]
            ws = v["white-space"]
            wrap = ws not in ("nowrap", "pre")
            keep = ws in ("pre", "pre-wrap")
            for tok in _TOKENS.findall(text):
                if tok == "\n":
                    newline()
                    continue
                w = font.width(tok, sp)
                if tok[0] == " " and not keep:
                    if not cur:
                        continue
                    cur.append(("s", w, tok, it))
                    x += w
                    continue
                if wrap and cur and x + w > avail + 0.5 and cur[-1][0] in ("s", "b"):
                    newline()
                cur.append(("t", w, tok, it))
                x += w
        if cur:
            newline()

        frags = []
        y = 0.0
        widest = 0.0
        align = pv["text-align"]
        for items, lw in lines:
            widest = max(widest, lw)
            lh = 0.0
            for item in items:
                if item[0] == "b":
                    k = item[2]
                    lh = max(lh, k.h + k.m[0] + k.m[2])
                else:
                    v = item[3][2]
                    lh = max(lh, v["font-size"] * v["line-height"])
            if lh == 0.0:
                lh = parent.lh
            if align == "center":
                cx = (avail - lw) / 2
            elif align == "right":
                cx = avail - lw
            else:
                cx = 0.0
            run = None  # [x, w, text, item]
            for item in items + [None]:
                if item is not None and item[0] != "b" and run is not None and run[3] is item[3]:
                    run[1] += item[1]
                    run[2] += item[2]
                    cx += item[1]
                    continue
                if run is not None:
                    _, _, v, font, owner = run[3]
                    frags.append((run[0], y, run[1], lh, run[2], v, font, owner))
                    run = None
                if item is None:
                    break
                if item[0] == "b":
                    k = item[2]
                    k.x = cx + k.m[3]
                    k.y = y + (lh - (k.h + k.m[0] + k.m[2])) / 2 + k.m[0]
                else:
                    run = [cx, item[1], item[2], item[3]]
                cx += item[1]
            y += lh
        anon.frags = frags
        anon.w = widest
        anon.h = y

    # ------------------------------------------------------------------
    # Flex
    # ------------------------------------------------------------------
    def _flex(self, box, inner_w, inner_h):
        v = box.s
        direction = v["flex-direction"]
        row = direction.startswith("row")
        reverse = direction.endswith("reverse")
        wrap = v["flex-wrap"] == "wrap"
        rgap = _len(v["row-gap"], inner_h, 0.0)
        cgap = _len(v["column-gap"], inner_w, 0.0)
        gap, cgap_x = (cgap, rgap) if row else (rgap, cgap)
        main_size = inner_w if row else inner_h
        cross_size = inner_h if row else inner_w
        ox = box.b[3] + box.p[3]
        oy = box.b[0] + box.p[0]

        items = []
        for f in (reversed(box.flow) if reverse else box.flow):
            if f.__class__ is Anon:
                _, hi = self._anon_intrinsic(f)
                w = min(hi, inner_w)
                self._lines(f, w + 0.5, inner_h)
                w = f.w
                self._lines(f, w + 0.5, inner_h)
                main, cross = (w, f.h) if row else (f.h, w)
                items.append({"f": f, "anon": True, "base": main, "size": main, "cross": cross,
                              "grow": 0.0, "shrink": 1.0 if row else 0.0, "min": 0.0, "max": INF,
                              "m0": 0.0, "m1": 0.0, "c0": 0.0, "c1": 0.0,
                              "align": v["align-items"], "auto_cross": False, "am": (False, False)})
                continue
            s = f.s
            self._edges(f, inner_w)
            align = s["align-self"] if s["align-self"] != "auto" else v["align-items"]
            basis = _len(s["flex-basis"], main_size)
            if basis is not None and s["box-sizing"] == "content-box":
                basis += f.extra_w if row else f.extra_h
            if row:
                lo, hi = self.intrinsic(f)
                self._edges(f, inner_w)
                spec = self._spec_w(f, inner_w)
                if basis is None:
                    basis = spec if spec is not None else hi
                mn = self._spec_w(f, inner_w, "min-width") or 0.0
                if "min-width" not in f.el._computed.declared and s["overflow"] == "visible":
                    mn = max(mn, min(lo, spec) if spec is not None else lo)
                mx = self._spec_w(f, inner_w, "max-width")
                auto_cross = self._spec_h(f, inner_h) is None
                m = (f.m[3], f.m[1], f.m[0], f.m[2])
                am = (s["margin-left"] is AUTO, s["margin-right"] is AUTO)
            else:
                cw_spec = self._spec_w(f, inner_w)
                if cw_spec is None and align == "stretch":
                    fw = self._clamp_w(f, inner_w - f.m[1] - f.m[3], inner_w)
                    self.layout(f, inner_w, inner_h, force_w=fw)
                else:
                    self.layout(f, inner_w, inner_h, shrink=True)
                spec = self._spec_h(f, inner_h)
                if basis is None:
                    basis = f.h
                mn = self._spec_h(f, inner_h, "min-height") or 0.0
                if "min-height" not in f.el._computed.declared and s["overflow"] == "visible":
                    mn = max(mn, f.h if spec is None else min(f.h, spec))
                mx = self._spec_h(f, inner_h, "max-height")
                auto_cross = cw_spec is None
                m = (f.m[0], f.m[2], f.m[3], f.m[1])
                am = (s["margin-top"] is AUTO, s["margin-bottom"] is AUTO)
            mx = INF if mx is None else mx
            items.append({"f": f, "anon": False, "base": basis, "size": max(mn, min(mx, basis)),
                          "cross": 0.0 if row else f.w, "grow": s["flex-grow"],
                          "shrink": s["flex-shrink"], "min": mn, "max": mx,
                          "m0": m[0], "m1": m[1], "c0": m[2], "c1": m[3],
                          "align": align, "auto_cross": auto_cross, "am": am,
                          "fw": None if row else f.w})

        # Split into lines.
        lines = [[]]
        used = 0.0
        for it in items:
            outer = it["size"] + it["m0"] + it["m1"]
            if wrap and lines[-1] and main_size is not None and used + gap + outer > main_size + 0.01:
                lines.append([])
                used = 0.0
            used += (gap if lines[-1] else 0.0) + outer
            lines[-1].append(it)

        laid = []
        total_cross = 0.0
        total_main = 0.0
        for line in lines:
            if not line:
                continue
            fixed = gap * (len(line) - 1) + sum(i["m0"] + i["m1"] for i in line)
            if main_size is not None:
                _resolve_flex(line, main_size - fixed)
            line_cross = 0.0
            for it in line:
                f = it["f"]
                if it["anon"]:
                    if row and abs(it["size"] - it["base"]) > 0.5:
                        self._lines(f, it["size"] + 0.5, inner_h)
                        it["cross"] = f.h
                elif row:
                    self.layout(f, inner_w, inner_h, force_w=it["size"])
                    it["cross"] = f.h
                else:
                    self.layout(f, inner_w, inner_h, force_w=it["fw"], force_h=it["size"])
                line_cross = max(line_cross, it["cross"] + it["c0"] + it["c1"])
            used = fixed + sum(i["size"] for i in line)
            total_main = max(total_main, used)
            total_cross += line_cross + (cgap_x if laid else 0.0)
            laid.append([line, line_cross, used])

        if len(laid) == 1 and cross_size is not None:
            laid[0][1] = cross_size
        elif not row and len(laid) == 1:
            laid[0][1] = inner_w
        avail_main = main_size if main_size is not None else total_main
        just = v["justify-content"]
        if reverse and just in ("flex-start", "flex-end"):
            just = "flex-end" if just == "flex-start" else "flex-start"

        cpos = 0.0
        for line, line_cross, used in laid:
            free = avail_main - used
            n_auto = sum(i["am"][0] + i["am"][1] for i in line)
            auto_share = 0.0
            pos, between = 0.0, gap
            n = len(line)
            if n_auto and free > 0:
                auto_share = free / n_auto
            elif just == "center":
                pos = free / 2
            elif just == "flex-end":
                pos = free
            elif free > 0:
                if just == "space-between" and n > 1:
                    between += free / (n - 1)
                elif just == "space-around":
                    between += free / n
                    pos = free / n / 2
                elif just == "space-evenly":
                    between += free / (n + 1)
                    pos = free / (n + 1)
            for it in line:
                f = it["f"]
                if it["am"][0]:
                    pos += auto_share
                pos += it["m0"]
                cross = it["cross"]
                room = line_cross - it["c0"] - it["c1"]
                al = it["align"]
                if al == "stretch" and it["auto_cross"] and abs(room - cross) > 0.01:
                    if row:
                        cross = self._clamp_h(f, room, inner_h)
                        self.layout(f, inner_w, inner_h, force_w=it["size"], force_h=cross)
                    else:
                        cross = self._clamp_w(f, room, inner_w)
                        self.layout(f, inner_w, inner_h, force_w=cross, force_h=it["size"])
                off = it["c0"]
                if al == "center":
                    off += (room - cross) / 2
                elif al == "flex-end":
                    off += room - cross
                if row:
                    f.x, f.y = ox + pos, oy + cpos + off
                else:
                    f.x, f.y = ox + cpos + off, oy + pos
                if it["anon"]:
                    self._emit(box, f)
                pos += it["size"] + it["m1"] + between + (auto_share if it["am"][1] else 0.0)
            cpos += line_cross + cgap_x
        return total_cross if row else total_main

    # ------------------------------------------------------------------
    # Absolute placement
    # ------------------------------------------------------------------
    def run(self, root_el):
        root = self.build(root_el)
        self.layout(root, self.vw, self.vh, force_w=self.vw, force_h=self.vh)
        root.x = root.y = 0.0
        self._place(root, 0.0, 0.0, (0.0, 0.0, self.vw, self.vh), None)
        return root

    def _place(self, box, px, py, cb, clip):
        box.x += px
        box.y += py
        v = box.s
        pos = v["position"]
        if pos == "relative":
            left, right = _len(v["left"], cb[2]), _len(v["right"], cb[2])
            top, bottom = _len(v["top"], cb[3]), _len(v["bottom"], cb[3])
            box.x += left if left is not None else (-right if right is not None else 0.0)
            box.y += top if top is not None else (-bottom if bottom is not None else 0.0)
        box.clip = clip
        inner_clip = clip
        if v["overflow"] == "hidden":
            r = (box.x, box.y, box.x + box.w, box.y + box.h)
            inner_clip = r if clip is None else (max(r[0], clip[0]), max(r[1], clip[1]),
                                                 min(r[2], clip[2]), min(r[3], clip[3]))
        if pos != "static" or box.el.parent is None:
            b = box.b
            cb = (box.x + b[3], box.y + b[0], box.w - b[1] - b[3], box.h - b[0] - b[2])
        for fr in box.frags:
            owner = fr[7]
            while owner is not None and owner is not box.el:
                mb = owner._box
                if mb is not None and mb.kind == "inline":
                    x0, y0 = box.x + fr[0], box.y + fr[1]
                    if mb.w == 0 and mb.h == 0:
                        mb.x, mb.y, mb.w, mb.h = x0, y0, fr[2], fr[3]
                    else:
                        x1, y1 = max(mb.x + mb.w, x0 + fr[2]), max(mb.y + mb.h, y0 + fr[3])
                        mb.x, mb.y = min(mb.x, x0), min(mb.y, y0)
                        mb.w, mb.h = x1 - mb.x, y1 - mb.y
                    mb.clip = inner_clip
                owner = owner.parent
        for kid in box.kids:
            kv = kid.s
            if kv["position"] in ("absolute", "fixed"):
                kcb = cb if kv["position"] == "absolute" else (0.0, 0.0, self.vw, self.vh)
                self._absolute(kid, box, kcb)
                self._place(kid, 0.0, 0.0, kcb, inner_clip if kv["position"] == "absolute" else None)
            else:
                self._place(kid, box.x, box.y, cb, inner_clip)

    def _absolute(self, kid, parent, cb):
        cx, cy, cw, ch = cb
        v = kid.s
        left, right = _len(v["left"], cw), _len(v["right"], cw)
        top, bottom = _len(v["top"], ch), _len(v["bottom"], ch)
        self._edges(kid, cw)
        m = list(kid.m)
        fw = fh = None
        if left is not None and right is not None and self._spec_w(kid, cw) is None:
            fw = self._clamp_w(kid, cw - left - right - m[1] - m[3], cw)
        if top is not None and bottom is not None and self._spec_h(kid, ch) is None:
            fh = self._clamp_h(kid, ch - top - bottom - m[0] - m[2], ch)
        avail = cw - (left or 0.0) - (right or 0.0)
        self.layout(kid, cw, ch, force_w=fw, force_h=fh, shrink=True)
        if fw is None and avail < cw and kid.w > avail and self._spec_w(kid, cw) is None:
            lo, _ = self.intrinsic(kid)
            self.layout(kid, cw, ch, force_w=max(lo, avail - m[1] - m[3]), force_h=fh)
        m = kid.m
        if left is not None:
            x = cx + left + m[3]
            if right is not None and v["margin-left"] is AUTO and v["margin-right"] is AUTO:
                x = cx + left + (cw - left - right - kid.w) / 2
        elif right is not None:
            x = cx + cw - right - m[1] - kid.w
        else:
            x = parent.x + parent.b[3] + parent.p[3] + m[3]
            if parent.kind == "flex":
                x = self._static_align(parent, True, x, kid.w + m[1] + m[3])
        if top is not None:
            y = cy + top + m[0]
            if bottom is not None and v["margin-top"] is AUTO and v["margin-bottom"] is AUTO:
                y = cy + top + (ch - top - bottom - kid.h) / 2
        elif bottom is not None:
            y = cy + ch - bottom - m[2] - kid.h
        else:
            y = parent.y + parent.b[0] + parent.p[0] + m[0]
            if parent.kind == "flex":
                y = self._static_align(parent, False, y, kid.h + m[0] + m[2])
        kid.x, kid.y = x, y

    def _static_align(self, parent, horiz, start, size):
        pv = parent.s
        row = pv["flex-direction"].startswith("row")
        mode = pv["justify-content"] if row == horiz else pv["align-items"]
        room = (parent.w - parent.extra_w if horiz else parent.h - parent.extra_h) - size
        if mode == "center":
            return start + room / 2
        if mode == "flex-end":
            return start + room
        return start


def _blank(anon):
    return all(it[0] == "t" and not it[1].strip() and it[2]["white-space"] not in ("pre", "pre-wrap")
               for it in anon.items)


def _resolve_flex(line, space):
    total = sum(i["base"] for i in line)
    growing = total < space
    frozen = set()
    for idx, i in enumerate(line):
        i["size"] = max(i["min"], min(i["max"], i["base"]))
        factor = i["grow"] if growing else i["shrink"]
        if factor == 0 or (growing and i["base"] > i["size"]) or (not growing and i["base"] < i["size"]):
            frozen.add(idx)
    for _ in range(len(line) + 1):
        free_items = [i for idx, i in enumerate(line) if idx not in frozen]
        if not free_items:
            break
        used = sum(i["size"] if idx in frozen else i["base"] for idx, i in enumerate(line))
        free = space - used
        if growing:
            weight = sum(i["grow"] for i in free_items)
        else:
            weight = sum(i["shrink"] * i["base"] for i in free_items)
        if weight <= 0:
            break
        viol = 0.0
        for i in free_items:
            if growing:
                target = i["base"] + free * i["grow"] / max(weight, 1.0)
            else:
                target = i["base"] + free * i["shrink"] * i["base"] / weight
            i["size"] = max(i["min"], min(i["max"], target))
            i["viol"] = i["size"] - target
            viol += i["viol"]
        if abs(viol) < 0.01:
            break
        for idx, i in enumerate(line):
            if idx not in frozen and ((viol > 0 and i["viol"] > 0) or (viol < 0 and i["viol"] < 0)):
                frozen.add(idx)
