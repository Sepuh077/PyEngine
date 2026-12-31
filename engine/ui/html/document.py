"""HtmlDocument: an in-game UI described with HTML and CSS."""
from __future__ import annotations
from engine import errors as _err

import os
import re
import sys
from typing import Any, Callable, Dict, List, Optional

import pygame

from engine.log import get_logger, log_ignored

from . import render
from .anim import Animator
from .binding import Scope, _snapshot, Stats, Template, compile_expr, format_value, has_template, split_format
from .css import UA_CSS, compute_style, layout_differs, media_matches, parse_stylesheet, warn_once
from .dom import Element, Event, TextNode, _clone, call_handler, parse_html
from .layout import Layout

_log = get_logger("ui.html")
_UA_RULES = parse_stylesheet(UA_CSS, -10000)
_MOTION_EVENTS = frozenset(("transitionend", "animationend"))
_STRUCTURAL = {"first-child", "last-child", "only-child", "nth-child", "empty"}
_EACH_RE = re.compile(r"^\s*\(?\s*(\w+)\s*(?:,\s*(\w+)\s*)?\)?\s+(?:in|of)\s+(.+)$", re.S)
_ENGINE_ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "d3", "assets")


def _search_roots():
    roots = [os.getcwd()]
    try:
        from engine.drawing import get_window
        win = get_window()
        if win is not None and getattr(win, "project_root", None):
            roots.append(str(win.project_root))
    except Exception:
        log_ignored("ui.html: project root")
    try:
        from engine.resources import Resources
        roots.append(str(Resources.get_assets_path()))
    except Exception:
        log_ignored("ui.html: assets path")
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    if sys.argv and sys.argv[0]:
        roots.append(os.path.dirname(os.path.abspath(sys.argv[0])))
    roots.append(os.path.dirname(os.path.abspath(sys.executable)))
    return roots


def resolve_path(path, base=None) -> Optional[str]:
    path = str(path)
    if path.startswith("engine:"):
        cand = os.path.join(_ENGINE_ASSETS, path[7:].lstrip("/"))
        return cand if os.path.isfile(cand) else None
    if os.path.isabs(path):
        return path if os.path.isfile(path) else None
    for root in ([base] if base else []) + _search_roots():
        cand = os.path.join(root, path)
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _missing(path, base=None) -> str:
    path = str(path)
    if path.startswith("engine:"):
        places = [os.path.join(_ENGINE_ASSETS, path[7:].lstrip("/"))]
    elif os.path.isabs(path):
        places = [path]
    else:
        places = [os.path.abspath(os.path.join(r, path)) for r in ([base] if base else []) + _search_roots()]
    return "." + _err.file_hint(path, places)


def _read(path) -> str:
    with open(path, "r", encoding="utf-8-sig") as f:
        return f.read()


class _Binding:
    __slots__ = ("keys", "fn", "el")

    def __init__(self, el, keys, fn):
        self.el, self.keys, self.fn = el, keys, fn


class _Each:
    def __init__(self, parent, template, var, idx, expr):
        self.parent, self.template, self.var, self.idx, self.expr = parent, template, var, idx, expr
        self.anchor = TextNode("", parent)
        self.rows: List[Element] = []
        self.keys: list = []
        k = template.attrs.get("data-key")
        self.key = compile_expr(k) if k else None


class HtmlDocument:
    """A UI document. Create with HtmlDocument.load(path) or HtmlDocument(markup)."""

    def __init__(self, html: str = "", css: Optional[str] = None, *, stats=None,
                 base_dir=None, size=(1280, 720), modal: bool = False, layer: int = 0,
                 visible: bool = True, handlers: Optional[Dict[str, Callable]] = None,
                 interactive_when_locked: bool = False):
        self.base_dir = str(base_dir) if base_dir else None
        self.source = None
        self.width, self.height = int(size[0]), int(size[1])
        self.modal = bool(modal)
        self.layer = layer
        self.interactive_when_locked = interactive_when_locked
        self._visible = bool(visible)
        self.canvas = None
        self.handlers: Dict[str, Callable] = dict(handlers or {})
        self.images: Dict[str, Any] = {}
        self._img_cache = {}

        self._rules = []
        self._index = {}
        self._style_cache = {}
        self._uses_attrs = False
        self._uses_structural = False
        self._uses_state = set()
        self._has_media = False

        self._style_dirty = True
        self._layout_dirty = True
        self._paint_dirty = True
        self._hits_dirty = True
        self._root_box = None
        self._order = []
        self._cmds = []
        self._surface = None
        self.bounds = None
        self.uploads: List[pygame.Rect] = []
        self.layout_count = 0
        self.paint_count = 0
        self.binding_updates = 0

        self._hover_chain: List[Element] = []
        self._pressed: Optional[Element] = None
        self._active_chain: List[Element] = []
        self._captured = set()
        self._drag = None
        self._animator = Animator(self)
        self._motion = False
        self._has_transform = False
        self.animations_enabled = True

        self._deps: Dict[str, List[_Binding]] = {}
        self._dirty_keys = set()
        if stats is None:
            stats = Stats()
        elif not isinstance(stats, Stats):
            stats = Stats(stats)
        self.stats: Stats = stats
        stats.subscribe(self._on_stat)

        self.root = self._build_root(html)
        self._extra_css = []
        self._collect_styles(self.root)
        if css:
            self._extra_css.append(css)
        self._rebuild_rules()
        self._attach(self.root, True)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path, css=None, **kw) -> "HtmlDocument":
        """Load an .html file. css may be an extra stylesheet path."""
        found = resolve_path(path, kw.get("base_dir"))
        if found is None:
            raise FileNotFoundError(f"HTML UI file not found: {path}" + _missing(path, kw.get("base_dir")))
        kw.setdefault("base_dir", os.path.dirname(found))
        extra = None
        if css is not None:
            cpath = resolve_path(css, kw["base_dir"]) if "{" not in str(css) else None
            if cpath is None and "{" not in str(css):
                raise FileNotFoundError(f"CSS file not found: {css}" + _missing(css, kw["base_dir"]))
            extra = _read(cpath) if cpath else css
        doc = cls(_read(found), extra, **kw)
        doc.source = found
        return doc

    from_file = load

    @classmethod
    def from_string(cls, html, css=None, **kw):
        return cls(html, css, **kw)

    def _build_root(self, html):
        parsed = parse_html(html or "")
        root = next((n for n in parsed._nodes if n.__class__ is Element and n.tag == "html"), None)
        if root is None:
            root = Element("html")
            root._nodes = parsed._nodes
        else:
            others = [n for n in parsed._nodes if n is not root]
            root._nodes = others + root._nodes
        root.parent = None
        body = next((n for n in root._nodes if n.__class__ is Element and n.tag == "body"), None)
        if body is None:
            body = Element("body")
            keep = []
            for n in root._nodes:
                if n.__class__ is Element and n.tag in ("head", "style", "link", "title", "meta", "script"):
                    keep.append(n)
                else:
                    n.parent = body
                    body._nodes.append(n)
            root._nodes = keep + [body]
        for n in root._nodes:
            n.parent = root
        self.body = body
        return root

    def _collect_styles(self, root):
        for el in list(root.iter()):
            if el.tag == "style":
                self._extra_css.append(el.text)
                el.parent._nodes.remove(el)
            elif el.tag == "link":
                if "stylesheet" in el.attrs.get("rel", "stylesheet").lower() and el.attrs.get("href"):
                    p = resolve_path(el.attrs["href"], self.base_dir)
                    if p is None:
                        warn_once(f"stylesheet not found: {el.attrs['href']}" + _missing(el.attrs['href'], self.base_dir))
                    else:
                        self._extra_css.append(_read(p))
                el.parent._nodes.remove(el)
            elif el.tag == "script":
                warn_once("<script> is ignored; use Python callbacks")
                el.parent._nodes.remove(el)

    def add_css(self, css: str):
        self._extra_css.append(css)
        self._rebuild_rules()
        return self

    def _rebuild_rules(self):
        rules = list(_UA_RULES)
        order = 0
        self._animator.keyframes = {}
        for css in self._extra_css:
            sub = parse_stylesheet(css, order)
            self._animator.keyframes.update(sub.keyframes)
            rules.extend(sub)
            order += (sub[-1].order - order + 1) if sub else 0
        rules.sort(key=lambda r: (r.order >= 0, r.selector.specificity, r.order))
        self._rules = rules
        self._motion = bool(self._animator.keyframes) or any(
            k.lstrip("@").startswith(("transition", "animation")) for r in rules for k, _, _ in r.decls)
        for el in list(self._animator.states):
            self._animator.drop(el)
        self._index = {}
        self._uses_attrs = self._uses_structural = self._has_media = False
        self._uses_state = set()
        for i, r in enumerate(rules):
            self._index.setdefault(r.selector.key, []).append((i, r))
            sel = r.selector
            if r.order >= 0:
                self._uses_attrs |= sel.has_attrs
                self._uses_state |= sel.pseudos & {"hover", "active"}
            if sel.pseudos & _STRUCTURAL or any(c in "+~" for c, _ in sel.parts):
                self._uses_structural = True
            self._has_media |= r.media is not None
        self._style_cache.clear()
        self._invalidate_style(self.root)
        self._layout_dirty = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def query(self, selector: str) -> Optional[Element]:
        self._flush_bindings()
        return self.root.query(selector)

    def query_all(self, selector: str) -> List[Element]:
        self._flush_bindings()
        return self.root.query_all(selector)

    query_selector = query
    query_selector_all = query_all

    def get(self, element_id: str) -> Optional[Element]:
        return self.query("#" + element_id.lstrip("#"))

    def __getitem__(self, selector: str) -> Element:
        el = self.query(selector)
        if el is None:
            raise _err.LookupMessage(self._no_match(selector))
        return el

    def _no_match(self, selector) -> str:
        ids, classes = [], []
        for e in self.root.iter():
            i = getattr(e, "id", "")
            if i and "#" + i not in ids:
                ids.append("#" + i)
            for c in getattr(e, "_classes", ()):
                if "." + c not in classes:
                    classes.append("." + c)
        known = ids + classes
        sel = str(selector)
        if "#" + sel in ids:
            return f"no element matches '{sel}'. Did you mean '#{sel}'?"
        if "." + sel in classes:
            return f"no element matches '{sel}'. Did you mean '.{sel}'?"
        return f"no element matches '{sel}'." + _err.hint(sel, known, "Selectors in this document", 25)

    def create(self, tag: str, text: str = "", **attrs) -> Element:
        el = Element(tag, {k.rstrip("_").replace("_", "-"): str(v) for k, v in attrs.items()})
        if text:
            el.text = text
        return el

    def on(self, selector_or_event: str, event=None, callback=None):
        """ui.on("#resume", "click", fn), ui.on("#resume", fn) or ui.on("resume_game", fn)
        for a handler named in markup with data-on-click="resume_game"."""
        if callback is None and (callable(event) or event is None):
            if event is None:
                def deco(fn):
                    self.on(selector_or_event, fn)
                    return fn
                return deco
            if selector_or_event.isidentifier():
                self.handlers[selector_or_event] = event
                return self
            callback, event = event, "click"
        els = self.query_all(selector_or_event)
        if not els:
            warn_once(self._no_match(selector_or_event))
        for el in els:
            el.on(event, callback)
        return self

    def bind_handlers(self, obj):
        """Expose public methods of obj (or a dict) to data-on-* attributes."""
        if isinstance(obj, dict):
            self.handlers.update(obj)
        else:
            for name in dir(obj):
                if not name.startswith("_"):
                    fn = getattr(obj, name, None)
                    if callable(fn):
                        self.handlers[name] = fn
        return self

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, v):
        v = bool(v)
        if v != self._visible:
            self._visible = v
            if not v:
                self._reset_pointer()
                if self._animator.states:
                    self._animator.drop_tree(self.root)
                    self._invalidate_style(self.root)
                    self._layout_dirty = True

    def show(self):
        self.visible = True
        return self

    def hide(self):
        self.visible = False
        return self

    def toggle(self):
        self.visible = not self._visible
        return self._visible

    def close(self):
        """Remove the document from its canvas and stop listening to stats."""
        if self.canvas is not None:
            self.canvas.remove_html(self)
        self.stats.unsubscribe(self._on_stat)

    def set_image(self, name: str, surface):
        """Register a pygame Surface usable as <img src="name">."""
        self.images[name] = _to_alpha(surface)
        self._img_cache.pop(name, None)
        render.clear_render_cache()
        self._layout_dirty = self._paint_dirty = True

    def image(self, src):
        if not src:
            return None
        if src in self.images:
            return self.images[src]
        if src in self._img_cache:
            return self._img_cache[src]
        surf = None
        p = resolve_path(src, self.base_dir)
        if p is None:
            warn_once(f"image not found: {src}" + _missing(src, self.base_dir))
        else:
            try:
                surf = _to_alpha(pygame.image.load(p))
            except Exception as exc:
                warn_once(f"cannot load image {src}: {exc}")
        self._img_cache[src] = surf
        return surf

    def image_size(self, src):
        s = self.image(src)
        return (float(s.get_width()), float(s.get_height())) if s is not None else (0.0, 0.0)

    # ------------------------------------------------------------------
    # Tree attachment and bindings
    # ------------------------------------------------------------------
    def _attach(self, node, bind=True):
        if node.__class__ is TextNode:
            if bind and has_template(node.text):
                node._tpl = node.text
                tpl = Template(node.text)
                parent = node.parent

                def apply(tpl=tpl, node=node, parent=parent):
                    t = tpl.render(parent._scope)
                    if t != node.text:
                        node.text = t
                        self.binding_updates += 1
                        self._invalidate_layout(parent)
                self._bind(parent, tpl.deps, apply)
            return
        node._doc = self
        node._style_dirty = True
        node._computed = None
        node._scope = node.parent._scope if node.parent is not None else Scope(self.stats)
        if bind and node.attrs:
            each = node.attrs.get("data-each") or node.attrs.get("data-for")
            if each and node.parent is not None:
                self._make_each(node, each)
                return
            self._bind_attrs(node)
        for c in list(node._nodes):
            self._attach(c, bind)

    def _detach(self, node):
        if node.__class__ is TextNode:
            return
        for b in node._bindings:
            for k in b.keys:
                lst = self._deps.get(k)
                if lst and b in lst:
                    lst.remove(b)
        node._bindings = []
        if node._anim is not None:
            self._animator.drop(node)
        node._doc = None
        node._box = None
        node._hover = node._active = False
        if node in self._hover_chain:
            self._hover_chain.remove(node)
        if self._pressed is node:
            self._pressed = None
        if self._drag is node:
            self._drag = None
        for c in node._nodes:
            self._detach(c)

    def _bind(self, el, deps, fn):
        scope = el._scope
        keys = [k for k in (scope.root_key(d) for d in deps) if k is not None]
        b = _Binding(el, keys, fn)
        el._bindings.append(b)
        for k in keys:
            self._deps.setdefault(k, []).append(b)
        fn()

    def _on_stat(self, key):
        if key in self._deps:
            self._dirty_keys.add(key)

    def _flush_bindings(self):
        guard = 0
        while self._dirty_keys and guard < 8:
            guard += 1
            keys, self._dirty_keys = self._dirty_keys, set()
            seen = set()
            for k in keys:
                for b in list(self._deps.get(k, ())):
                    if b not in seen and b.el._doc is self:
                        seen.add(b)
                        b.fn()

    def _bind_attrs(self, el):
        attrs = el.attrs
        if not any(k.startswith(("data-", "on")) or "{{" in v for k, v in attrs.items()):
            return
        el._src_attrs = dict(attrs)
        scope = el._scope

        def counted(fn):
            def run():
                self.binding_updates += 1
                fn()
            return run

        def setter(name):
            if name == "checked":
                return lambda v: setattr(el, "checked", bool(v))
            if name in ("disabled", "hidden"):
                return lambda v: el.set(name, True if v and v != "false" else None)
            if name == "value":
                return lambda v: setattr(el, "value", "" if v is None else v)
            return lambda v: el.set(name, "" if v is None else format_value(v, None))

        fmt = attrs.get("data-format")
        for name, raw in list(attrs.items()):
            if name in ("data-each", "data-for", "data-format", "data-key"):
                continue
            if name.startswith("data-on-") or (name.startswith("on") and name[2:] in
                                                ("click", "change", "input", "mousedown", "mouseup",
                                                 "mouseenter", "mouseleave",
                                                 "transitionend", "animationend")):
                ev = name[8:] if name.startswith("data-on-") else name[2:]
                el.on(ev, self._named_handler(raw))
                continue
            if name in ("data-bind", "data-text", "data-bind-text"):
                src, spec = split_format(raw)
                ex, spec = compile_expr(src), spec or fmt
                if name == "data-bind" and el.tag in ("progress", "meter", "input"):
                    target = "checked" if el.input_type == "checkbox" else "value"
                    if el.tag == "input":
                        el._writeback = scope.root_key(ex.path) if ex.path else None
                    self._bind(el, ex.deps, counted(lambda ex=ex, s=setter(target): s(ex.eval(scope))))
                else:
                    self._bind(el, ex.deps, counted(
                        lambda ex=ex, spec=spec: setattr(el, "text", format_value(ex.eval(scope), spec))))
                continue
            if name in ("data-show", "data-if", "data-hide"):
                ex = compile_expr(raw)
                inv = name == "data-hide"
                self._bind(el, ex.deps, counted(
                    lambda ex=ex, inv=inv: el._set_bound_visible(bool(ex.eval(scope)) != inv)))
                continue
            if name.startswith("data-class-"):
                ex = compile_expr(raw)
                cls = name[11:]
                self._bind(el, ex.deps, counted(lambda ex=ex, cls=cls: el.classes.toggle(cls, bool(ex.eval(scope)))))
                continue
            if name.startswith("data-style-"):
                ex = compile_expr(raw)
                prop = name[11:]
                self._bind(el, ex.deps, counted(lambda ex=ex, prop=prop: el.style.__setitem__(prop, ex.eval(scope))))
                continue
            if name.startswith("data-bind-"):
                target = name[10:]
                src, spec = split_format(raw)
                ex = compile_expr(src)
                if el.tag == "input" and target in ("value", "checked") and ex.path:
                    el._writeback = scope.root_key(ex.path)
                s = setter(target)
                self._bind(el, ex.deps, counted(
                    lambda ex=ex, s=s, spec=spec: s(format_value(ex.eval(scope), spec) if spec else ex.eval(scope))))
                continue
            if has_template(raw):
                tpl = Template(raw)
                if name == "class":
                    state = {"prev": set()}

                    def apply_cls(tpl=tpl, state=state):
                        now = set(tpl.render(scope).split())
                        el.classes.remove(*[c for c in el._classes if "{{" in c or "}}" in c or c in tpl.src.split()])
                        el.classes.remove(*(state["prev"] - now))
                        el.classes.add(*now)
                        state["prev"] = now
                    el._classes = []
                    self._bind(el, tpl.deps, counted(apply_cls))
                elif name in ("checked", "disabled", "hidden", "value"):
                    self._bind(el, tpl.deps, counted(lambda tpl=tpl, s=setter(name): s(tpl.value(scope))))
                else:
                    self._bind(el, tpl.deps, counted(lambda tpl=tpl, name=name: el.set(name, tpl.render(scope))))

    def _named_handler(self, raw):
        name = raw.strip()
        if name.endswith("()"):
            name = name[:-2].strip()

        def run(event):
            fn = self.handlers.get(name)
            if fn is None:
                warn_once(f"no handler registered for '{name}'." + _err.hint(name, sorted(self.handlers), "Registered handlers", 20)
                          + " Register it with ui.bind_handlers({...}).")
                return
            call_handler(fn, event)
        return run

    def _make_each(self, node, spec):
        m = _EACH_RE.match(spec)
        if m:
            var, idx, src = m.group(1), m.group(2), m.group(3)
        else:
            var, idx, src = "item", "index", spec
        parent = node.parent
        tpl = _clone(node)
        tpl.attrs.pop("data-each", None)
        tpl.attrs.pop("data-for", None)
        each = _Each(parent, tpl, var, idx, compile_expr(src))
        pos = parent._nodes.index(node)
        parent._nodes[pos] = each.anchor
        node.parent = None
        node._doc = None
        self._bind(parent, each.expr.deps, lambda: self._render_each(each))

    def _render_each(self, each):
        parent = each.parent
        if each.anchor not in parent._nodes:
            return
        items = each.expr.eval(parent._scope)
        if isinstance(items, dict):
            items = [{"key": k, "value": v} for k, v in items.items()]
        elif isinstance(items, int) and not isinstance(items, bool):
            items = list(range(max(0, min(items, 1000))))
        items = _snapshot(list(items or []))
        self.binding_updates += 1
        if each.key is not None:
            self._rekey(each, items)
        while len(each.rows) > len(items):
            each.rows.pop().remove()
        for i, item in enumerate(items):
            vars_ = {each.var: item, "$item": item, "$index": i}
            if each.idx:
                vars_[each.idx] = i
            if i < len(each.rows) and each.rows[i] is not None:
                row = each.rows[i]
                if row._scope.vars != vars_:
                    row._scope.vars = vars_
                    for b in row._bindings:
                        b.fn()
                    for d in list(row.iter()):
                        for b in d._bindings:
                            b.fn()
                continue
            row = _clone(each.template)
            row.parent = parent
            before = each.anchor
            if i < len(each.rows):
                before = next((r for r in each.rows[i + 1:] if r is not None), each.anchor)
            parent._nodes.insert(parent._nodes.index(before), row)
            holder = Scope(self.stats, vars_, parent._scope)
            saved = parent._scope
            parent._scope = holder
            try:
                self._attach(row, True)
            finally:
                parent._scope = saved
            if i < len(each.rows):
                each.rows[i] = row
            else:
                each.rows.append(row)
            self._invalidate_tree(parent)

    def _rekey(self, each, items):
        """Keep row elements attached to their item so animations follow it."""
        parent = each.parent
        keys = []
        for i, item in enumerate(items):
            vs = {each.var: item, "$item": item, "$index": i}
            if each.idx:
                vs[each.idx] = i
            keys.append(each.key.eval(Scope(self.stats, vs, parent._scope)))
        if keys == each.keys:
            return
        try:
            unique = len(set(keys)) == len(keys)
        except TypeError:
            unique = False
        if not unique:
            each.keys = keys
            return
        pool = dict(zip(each.keys, each.rows))
        rows = [pool.pop(k, None) for k in keys]
        for row in pool.values():
            row.remove()
        kept = [r for r in rows if r is not None]
        ids = set(map(id, kept))
        rest = [n for n in parent._nodes if id(n) not in ids]
        at = rest.index(each.anchor)
        parent._nodes = rest[:at] + kept + rest[at:]
        each.rows, each.keys = rows, keys
        self._invalidate_tree(parent)

    # ------------------------------------------------------------------
    # Invalidation, style, layout
    # ------------------------------------------------------------------
    def _shown(self, el):
        while el is not None:
            if el._hidden or el._bound_hidden:
                return False
            if el._computed is not None and el._computed.v["display"] == "none" and not el._style_dirty:
                return False
            el = el.parent
        return True

    def _invalidate_style(self, el, siblings=False):
        if siblings and self._uses_structural and el.parent is not None:
            el = el.parent
        el._style_dirty = True
        if el.parent is None or self._shown(el.parent):
            self._style_dirty = True

    def _invalidate_layout(self, el):
        if not self._layout_dirty and self._shown(el):
            self._layout_dirty = True

    def _invalidate_paint(self, el):
        if not self._paint_dirty and el._box is not None:
            self._paint_dirty = True

    def _invalidate_tree(self, el):
        if self._uses_structural:
            el._style_dirty = True
        self._style_dirty = True
        self._invalidate_layout(el)

    def _invalidate_visibility(self, el):
        if el.parent is None or self._shown(el.parent):
            self._style_dirty = True
            self._layout_dirty = True

    def _compute(self, el, parent_style):
        matched = []
        idx = self._index
        for key in ("*", el.tag):
            for i, r in idx.get(key, ()):
                matched.append((i, r))
        if el.id:
            matched.extend(idx.get("#" + el.id, ()))
        for c in el._classes:
            matched.extend(idx.get("." + c, ()))
        matched.sort(key=lambda t: t[0])
        hits = tuple(i for i, r in matched
                     if (r.media is None or media_matches(r.media, self.width, self.height))
                     and r.selector.matches(el))
        inline = tuple(el._inline._decls) if el._inline is not None else ()
        pres = ()
        if el.tag == "img":
            pres = tuple((k, el.attrs[k], False) for k in ("width", "height") if k in el.attrs)
        ckey = (hits, inline, pres, id(parent_style))
        hit = self._style_cache.get(ckey)
        if hit is not None:
            return hit[1]
        declared, important = {}, {}
        for k, v, _ in pres:
            declared[k] = v
        for i in hits:
            for k, v, imp in self._rules[i].decls:
                tgt = important if imp else declared
                tgt.pop(k, None)
                tgt[k] = v
        for k, v, imp in inline:
            tgt = important if imp else declared
            tgt.pop(k, None)
            tgt[k] = v
        for k, v in important.items():
            declared.pop(k, None)
            declared[k] = v
        rem = 16.0
        if parent_style is not None and self.root._computed is not None:
            rem = self.root._computed.v["font-size"]
        st = compute_style(declared, parent_style, self.width, self.height, rem)
        if inline and not self._motion and any(k.startswith(("transition", "animation")) for k in declared):
            self._motion = True
        if len(self._style_cache) > 4096:
            self._style_cache.clear()
        self._style_cache[ckey] = (parent_style, st)
        return st

    def _restyle(self, el, parent_style, force, fresh=False):
        if el._hidden or el._bound_hidden:
            if force:
                el._style_dirty = True
            if self._motion and el._computed is not None:
                self._forget(el)
            return
        force = force or el._style_dirty or el._computed is None
        if force:
            old = el._computed
            new = self._compute(el, parent_style)
            el._style_dirty = False
            old_base = old.base if old is not None and old.base is not None else old
            if self._motion and self.animations_enabled:
                was_shown = old_base is not None and not fresh and not el._unseen \
                    and old_base.v["display"] != "none"
                el._unseen = False
                if not was_shown:
                    fresh = True
                if new is not old_base or fresh:
                    used = self._animator.restyle(el, old_base, new, was_shown)
                else:
                    used = old
            else:
                used = new
            if used is not old:
                el._computed = used
                if old is None or layout_differs(old, used):
                    self._layout_dirty = True
                self._paint_dirty = True
            st = new
        else:
            st = el._computed.base or el._computed
        if st.v["display"] == "none":
            if force:
                for c in el._nodes:
                    if c.__class__ is Element:
                        c._style_dirty = True
            return
        for c in el._nodes:
            if c.__class__ is Element:
                self._restyle(c, st, force, fresh)

    def _forget(self, el):
        """Drop animation state of a hidden subtree so it restarts when shown."""
        self._animator.drop_tree(el)
        el._computed = None
        el._unseen = True
        el._style_dirty = True

    def _compute_chain(self, el):
        chain = []
        while el is not None:
            chain.append(el)
            el = el.parent
        parent = None
        for e in reversed(chain):
            if e._computed is None or e._style_dirty:
                if e._computed is None:
                    e._unseen = True
                e._computed = self._compute(e, parent)
                e._style_dirty = True
            parent = e._computed

    def resize(self, width, height):
        width, height = int(width), int(height)
        if (width, height) != (self.width, self.height) and width > 0 and height > 0:
            self.width, self.height = width, height
            self._style_cache.clear()
            self._invalidate_style(self.root)
            self._layout_dirty = True
            self._surface = None

    def update(self, dt: float = 0.0, anim_dt: Optional[float] = None):
        """Poll stat sources, apply pending binding changes and advance animations."""
        if self.stats._updaters:
            self.stats.poll(dt)
        if self._dirty_keys:
            self._flush_bindings()
        if self._motion:
            self.advance(dt if anim_dt is None else anim_dt)

    @property
    def animating(self) -> bool:
        """True while any transition or animation is running."""
        return bool(self._animator.active)

    def advance(self, dt: float):
        """Advance CSS transitions and animations by dt seconds."""
        if not self._motion or not self._visible:
            return
        if self._dirty_keys or self._style_dirty:
            self.flush()
        if not self._animator.active:
            return
        self._has_transform = True
        for kind, el, name, elapsed in self._animator.advance(max(0.0, dt)):
            if el._doc is not self:
                continue
            ev = Event(kind, el, value=name)
            ev.elapsed_time = elapsed
            if kind == "transitionend":
                ev.property_name = name
            else:
                ev.animation_name = name
            try:
                el.dispatch(ev)
            except Exception:
                _log.exception("HTML UI %s handler failed on %r", kind, el)

    def flush(self):
        """Bring bindings, styles and layout up to date."""
        if self._dirty_keys:
            self._flush_bindings()
        if self._style_dirty:
            self._style_dirty = False
            self._restyle(self.root, None, False)
            if self._animator.states:
                self._animator.link_inherited()
        if self._layout_dirty:
            self._layout_dirty = False
            if self._root_box is not None:
                _clear_boxes(self._root_box)
            self._root_box = Layout(self, self.width, self.height).run(self.root)
            if not self._has_transform and (self._motion or _any_transform(self._root_box)):
                self._has_transform = True
            self.layout_count += 1
            self._paint_dirty = True
            self._hits_dirty = True

    def render(self):
        """Return the premultiplied-alpha surface, repainting only what changed."""
        self.flush()
        full = pygame.Rect(0, 0, self.width, self.height)
        if self._surface is None:
            self._surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
            self._surface.fill((0, 0, 0, 0))
            self._cmds = []
            self.uploads = [full]
            self._paint_dirty = True
        if self._paint_dirty:
            self._paint_dirty = False
            cmds, self._order = render.build_display_list(self, self._root_box)
            self._hits_dirty = False
            rects = render.diff(self._cmds, cmds, full)
            self._cmds = cmds
            if cmds:
                x0 = max(0, min(c[1][0] for c in cmds))
                y0 = max(0, min(c[1][1] for c in cmds))
                x1 = min(self.width, max(c[1][0] + c[1][2] for c in cmds))
                y1 = min(self.height, max(c[1][1] + c[1][3] for c in cmds))
                self.bounds = (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None
            else:
                self.bounds = None
            if rects:
                render.repaint(self, self._surface, cmds, rects)
                self.paint_count += 1
                self.uploads = render.merge(self.uploads + rects, full) if self.uploads else rects
        return self._surface

    def draw(self, surface):
        """Composite onto another pygame surface (straight alpha)."""
        if self._visible:
            surface.blit(self.to_surface(), (0, 0))

    def to_surface(self):
        """Copy of the rendered UI with straight alpha."""
        import numpy as np
        src = self.render()
        arr = np.frombuffer(pygame.image.tobytes(src, "RGBA"), np.uint8).reshape(-1, 4).astype(np.uint16)
        a = arr[:, 3:4]
        arr[:, :3] = np.minimum(255, arr[:, :3] * 255 // np.maximum(a, 1))
        return pygame.image.frombuffer(arr.astype(np.uint8).tobytes(), src.get_size(), "RGBA").copy()

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def _interactive(self, el) -> bool:
        if el._handlers and not _MOTION_EVENTS.issuperset(el._handlers):
            return True
        t = el.tag
        if t == "button" or t == "input" or (t == "a" and "href" in el.attrs):
            return True
        if t == "label":
            return self._label_target(el) is not None
        return False

    def _label_target(self, el):
        f = el.attrs.get("for")
        if f:
            return self.root.query("#" + f)
        return el.query("input")

    def _ensure_order(self, force=False):
        self.flush()
        if self._paint_dirty and (force or self._has_transform or not self._order
                                  or self._order[0] is not self._root_box):
            self.render()

    def hit_test(self, x, y) -> Optional[Element]:
        """Topmost element under (x, y) that takes pointer input, or None."""
        if not self._visible:
            return None
        self._ensure_order()
        for box in reversed(self._order):
            if self._has_transform:
                h = box.hit
                if h is None:
                    bx, by, bw, bh = box.x + box.off[0], box.y + box.off[1], box.w, box.h
                else:
                    bx, by, bw, bh = h
                if not (bx <= x < bx + bw and by <= y < by + bh):
                    continue
            elif not (box.x <= x < box.x + box.w and box.y <= y < box.y + box.h):
                continue
            c = box.clip
            if c is not None and not (c[0] <= x < c[2] and c[1] <= y < c[3]):
                continue
            v = box.s
            if v["pointer-events"] == "none" or v["visibility"] != "visible":
                continue
            if v["pointer-events"] == "auto":
                return box.el
            el = box.el
            while el is not None:
                if self._interactive(el):
                    return box.el
                el = el.parent
        return None

    @property
    def captures_input(self) -> bool:
        return self._visible and (self.modal or bool(self._captured))

    def _set_state(self, chain, attr, on):
        name = attr[1:]
        for el in chain:
            setattr(el, attr, on)
            if el._doc is self and (name in self._uses_state or el.tag == "button"):
                self._invalidate_style(el)

    @staticmethod
    def _chain(el):
        out = []
        while el is not None:
            out.append(el)
            el = el.parent
        return out

    def _reset_pointer(self):
        self._set_state(self._hover_chain, "_hover", False)
        self._set_state(self._active_chain, "_active", False)
        self._hover_chain, self._active_chain = [], []
        self._pressed = self._drag = None

    def _emit(self, el, type_, x=0, y=0, button=0, value=None, bubble=True):
        try:
            el.dispatch(Event(type_, el, x, y, button, value), bubble)
        except Exception:
            _log.exception("HTML UI %s handler failed on %r", type_, el)

    def mouse_move(self, x, y) -> bool:
        if not self._visible:
            return False
        if self._drag is not None:
            self._drag_to(self._drag, x, y)
            return True
        el = self.hit_test(x, y)
        chain = self._chain(el)
        if chain != self._hover_chain:
            left = [e for e in self._hover_chain if e not in chain]
            entered = [e for e in chain if e not in self._hover_chain]
            self._set_state(left, "_hover", False)
            self._set_state(entered, "_hover", True)
            self._hover_chain = chain
            for e in left:
                if "mouseleave" in e._handlers:
                    self._emit(e, "mouseleave", x, y, bubble=False)
            for e in reversed(entered):
                if "mouseenter" in e._handlers:
                    self._emit(e, "mouseenter", x, y, bubble=False)
        return self.modal

    def mouse_down(self, x, y, button=1) -> bool:
        """Returns True when the UI consumed the press."""
        if not self._visible:
            return False
        el = self.hit_test(x, y)
        if el is None:
            if self.modal:
                self._captured.add(button)
                return True
            return False
        self._captured.add(button)
        self.mouse_move(x, y)
        if button != 1:
            return True
        ctl = self._control(el)
        if ctl is not None and ctl.disabled:
            return True
        self._pressed = el
        self._active_chain = self._chain(el)
        self._set_state(self._active_chain, "_active", True)
        self._emit(el, "mousedown", x, y, button)
        if ctl is not None and ctl.input_type == "range":
            self._drag = ctl
            self._drag_to(ctl, x, y)
        return True

    def mouse_up(self, x, y, button=1) -> bool:
        if button not in self._captured:
            return self._visible and self.modal
        self._captured.discard(button)
        if button != 1 or not self._visible:
            return True
        pressed, self._pressed = self._pressed, None
        self._set_state(self._active_chain, "_active", False)
        self._active_chain = []
        el = self.hit_test(x, y)
        if self._drag is not None:
            d, self._drag = self._drag, None
            self._emit(d, "mouseup", x, y, button)
            self._emit(d, "change", x, y, button, d.value)
            return True
        if el is not None:
            self._emit(el, "mouseup", x, y, button)
        if pressed is not None and el is not None and pressed._doc is self:
            target = self._control(pressed) or pressed
            if target in self._chain(el):
                self._activate(el, x, y)
        return True

    def _control(self, el):
        while el is not None:
            if self._interactive(el):
                return el
            el = el.parent
        return None

    def _drag_to(self, el, x, y):
        b = el._box
        if b is None:
            return
        lo, hi = el._range()
        knob = min(b.h, 16)
        f = max(0.0, min(1.0, (x - b.x - b.off[0] - knob / 2) / max(1.0, b.w - knob)))
        val = lo + f * (hi - lo)
        step_raw = el.attrs.get("step", "1")
        if step_raw != "any":
            try:
                step = float(step_raw)
            except ValueError:
                step = 1.0
            if step > 0:
                val = min(hi, round(lo + round((val - lo) / step) * step, 10))
        if float(val).is_integer():
            val = int(val)
        if val != el.value:
            el.value = val
            if el._writeback:
                self.stats.set(el._writeback, val)
            self._emit(el, "input", x, y, 1, val)

    def _activate(self, el, x, y):
        ctl = self._control(el)
        if ctl is not None and ctl.disabled:
            return
        self._emit(el, "click", x, y, 1)
        if ctl is not None and ctl.tag == "label":
            ctl = self._label_target(ctl)
            if ctl is None or ctl.disabled:
                return
        if ctl is not None and ctl.input_type == "checkbox":
            ctl.checked = not ctl.checked
            if ctl._writeback:
                self.stats.set(ctl._writeback, ctl.checked)
            self._emit(ctl, "input", x, y, 1, ctl.checked)
            self._emit(ctl, "change", x, y, 1, ctl.checked)


def _any_transform(box):
    if box.s["transform"] is not None:
        return True
    return any(_any_transform(k) for k in box.kids)


def _clear_boxes(root):
    stack = [root.el]
    while stack:
        el = stack.pop()
        el._box = None
        for c in el._nodes:
            if c.__class__ is Element and (c._box is not None or c._nodes):
                if c._box is None and (c._hidden or c._bound_hidden):
                    continue
                stack.append(c)


def _to_alpha(surf):
    out = pygame.Surface(surf.get_size(), pygame.SRCALPHA, 32)
    out.fill((0, 0, 0, 0))
    out.blit(surf, (0, 0))
    return out
