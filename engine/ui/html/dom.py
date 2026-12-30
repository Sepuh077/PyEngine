"""DOM nodes and the HTML parser."""
from __future__ import annotations

import inspect
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional

from .css import parse_color, parse_declarations, parse_selector_list, warn_once

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
        "source", "track", "wbr"}
_AUTO_CLOSE = {
    "li": {"li"}, "p": {"p"}, "tr": {"tr", "td", "th"}, "td": {"td", "th"},
    "th": {"td", "th"}, "option": {"option"}, "dt": {"dt", "dd"}, "dd": {"dt", "dd"},
}
_PAINT_ATTRS = {"value", "max", "min"}


def _num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class Event:
    """Passed to event callbacks that take an argument."""

    def __init__(self, type, target, x=0, y=0, button=0, value=None):
        self.type = type
        self.target = target
        self.current_target = target
        self.x, self.y = x, y
        self.button = button
        self.value = value
        self.stopped = False
        self.property_name = ""
        self.animation_name = ""
        self.elapsed_time = 0.0

    @property
    def element(self):
        return self.current_target

    @property
    def data(self):
        """The list item of the data-each row this event happened in."""
        return self.current_target.data

    def stop_propagation(self):
        self.stopped = True

    def __repr__(self):
        return f"<Event {self.type} {self.target!r}>"


_arity: Dict[Any, bool] = {}


def _takes_arg(fn) -> bool:
    try:
        key = fn.__func__ if inspect.ismethod(fn) else fn
        hit = _arity.get(key)
    except TypeError:
        key, hit = None, None
    if hit is not None:
        return hit
    try:
        params = inspect.signature(fn).parameters.values()
        hit = any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
                  and p.default is p.empty for p in params)
    except (TypeError, ValueError):
        hit = True
    if key is not None:
        if len(_arity) > 1024:
            _arity.clear()
        _arity[key] = hit
    return hit


def call_handler(fn, event):
    """Call fn(event), or fn() when the callback takes no arguments."""
    return fn(event) if _takes_arg(fn) else fn()


class TextNode:
    __slots__ = ("text", "parent", "_tpl")

    def __init__(self, text, parent=None):
        self.text = text
        self.parent = parent
        self._tpl = None


class ClassList:
    """element.classes.add("low"), .remove(), .toggle(), "low" in element.classes."""

    def __init__(self, el):
        self._el = el

    def add(self, *names):
        for group in names:
            for n in group.split():
                if n not in self._el._classes:
                    self._el._classes.append(n)
                    self._el._class_changed()
        return self

    def remove(self, *names):
        for group in names:
            for n in group.split():
                if n in self._el._classes:
                    self._el._classes.remove(n)
                    self._el._class_changed()
        return self

    def toggle(self, name, force=None) -> bool:
        on = (name not in self._el._classes) if force is None else bool(force)
        (self.add if on else self.remove)(name)
        return on

    def contains(self, name) -> bool:
        return name in self._el._classes

    def replace(self, old, new):
        if old in self._el._classes:
            self.remove(old)
            self.add(new)

    def __contains__(self, name):
        return name in self._el._classes

    def __iter__(self):
        return iter(list(self._el._classes))

    def __len__(self):
        return len(self._el._classes)

    def __str__(self):
        return " ".join(self._el._classes)

    def __repr__(self):
        return f"ClassList({self._el._classes!r})"


_UNITLESS = {"opacity", "flex-grow", "flex-shrink", "flex", "z-index", "line-height",
             "font-weight", "order", "scale", "animation-iteration-count"}


def _css_value(name, value) -> str:
    if isinstance(value, (tuple, list)):
        c = parse_color(value)
        return "rgba(%d,%d,%d,%.3f)" % (c[0], c[1], c[2], c[3] / 255.0) if c else ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if name in _UNITLESS or name.startswith("--"):
            return f"{value:g}"
        if name.endswith(("-duration", "-delay")):
            return f"{value:g}s"
        if name == "rotate":
            return f"{value:g}deg"
        return f"{value:g}px"
    return str(value)


def _css_name(name: str) -> str:
    if name.startswith("--"):
        return name
    if "_" in name:
        return name.replace("_", "-").lower()
    if any(ch.isupper() for ch in name):
        return "".join("-" + ch.lower() if ch.isupper() else ch for ch in name)
    return name


class InlineStyle:
    """Inline style. el.style.color = "red", el.style["width"] = "50%",
    el.style.set(width=120, background_color="#222")."""

    def __init__(self, el):
        object.__setattr__(self, "_el", el)
        object.__setattr__(self, "_props", {})
        object.__setattr__(self, "_decls", [])

    def _load(self, text):
        self._props.clear()
        from .css import split_top
        for chunk in split_top(text or "", ";"):
            if ":" in chunk:
                k, v = chunk.split(":", 1)
                if k.strip() and v.strip():
                    self._props[_css_name(k.strip())] = v.strip()
        self._rebuild()

    def _rebuild(self):
        decls = []
        for k, v in self._props.items():
            decls.extend(parse_declarations(f"{k}:{v}"))
        object.__setattr__(self, "_decls", decls)
        self._el._style_changed()

    def __setitem__(self, name, value):
        name = _css_name(name)
        if value is None or value == "":
            if self._props.pop(name, None) is not None:
                self._rebuild()
            return
        v = _css_value(name, value)
        if self._props.get(name) == v:
            return
        self._props.pop(name, None)
        self._props[name] = v
        self._rebuild()

    def __getitem__(self, name):
        return self._props.get(_css_name(name), "")

    def __setattr__(self, name, value):
        self[name] = value

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self[name]

    def __delitem__(self, name):
        self[name] = None

    def __contains__(self, name):
        return _css_name(name) in self._props

    def get(self, name, default=""):
        return self._props.get(_css_name(name), default)

    def set(self, props=None, **kw):
        for k, v in list((props or {}).items()) + list(kw.items()):
            self[k] = v
        return self

    def remove(self, name):
        self[name] = None

    def clear(self):
        self._props.clear()
        self._rebuild()

    def __str__(self):
        return "; ".join(f"{k}: {v}" for k, v in self._props.items())

    __repr__ = __str__


class Element:
    """One HTML element."""

    def __init__(self, tag: str, attrs: Optional[Dict[str, str]] = None):
        self.tag = tag.lower()
        self.attrs: Dict[str, str] = dict(attrs or {})
        self.parent: Optional[Element] = None
        self._nodes: list = []
        self._doc = None
        self.id = self.attrs.get("id", "")
        self._classes: List[str] = self.attrs.get("class", "").split()
        self._classlist = None
        self._inline = None
        self._handlers: Dict[str, list] = {}
        self._hover = False
        self._active = False
        self._checked = "checked" in self.attrs
        self._hidden = "hidden" in self.attrs
        self._bound_hidden = False
        self._computed = None
        self._style_dirty = True
        self._box = None
        self._scope = None
        self._bindings = []
        self._each = None
        self._src_attrs = None
        self._writeback = None
        self._anim = None
        self._anim_follow = ()
        self._unseen = False
        if "style" in self.attrs:
            self.style._load(self.attrs["style"])

    def __repr__(self):
        ident = f"#{self.id}" if self.id else ""
        cls = "".join("." + c for c in self._classes)
        return f"<{self.tag}{ident}{cls}>"

    # -- invalidation ---------------------------------------------------
    def _style_changed(self):
        self._style_dirty = True
        if self._doc is not None:
            self._doc._invalidate_style(self)

    def _class_changed(self):
        self._style_dirty = True
        if self._doc is not None:
            self._doc._invalidate_style(self, siblings=True)

    def _layout_changed(self):
        if self._doc is not None:
            self._doc._invalidate_layout(self)

    def _paint_changed(self):
        if self._doc is not None:
            self._doc._invalidate_paint(self)

    def _tree_changed(self):
        if self._doc is not None:
            self._doc._invalidate_tree(self)

    # -- tree -----------------------------------------------------------
    @property
    def document(self):
        return self._doc

    @property
    def children(self) -> List["Element"]:
        return [n for n in self._nodes if n.__class__ is Element]

    def iter(self):
        """Depth-first walk over descendant elements."""
        for n in self._nodes:
            if n.__class__ is Element:
                yield n
                yield from n.iter()

    def query(self, selector: str) -> Optional["Element"]:
        sels = parse_selector_list(selector)
        for el in self.iter():
            for s in sels:
                if s.matches(el):
                    return el
        return None

    def query_all(self, selector: str) -> List["Element"]:
        sels = parse_selector_list(selector)
        return [el for el in self.iter() if any(s.matches(el) for s in sels)]

    query_selector = query
    query_selector_all = query_all

    def matches(self, selector: str) -> bool:
        return any(s.matches(self) for s in parse_selector_list(selector))

    def closest(self, selector: str) -> Optional["Element"]:
        sels = parse_selector_list(selector)
        el = self
        while el is not None:
            if any(s.matches(el) for s in sels):
                return el
            el = el.parent
        return None

    def append(self, child):
        """Append an Element or an HTML string. Returns the appended element."""
        return self.insert(len(self._nodes), child)

    def insert(self, index: int, child):
        if isinstance(child, str):
            nodes = parse_fragment(child)
            for i, n in enumerate(nodes):
                self._insert_node(index + i, n)
            els = [n for n in nodes if n.__class__ is Element]
            return els[0] if els else None
        if child.parent is not None:
            child.remove()
        self._insert_node(index, child)
        return child

    def _insert_node(self, index, node, bind=True):
        node.parent = self
        self._nodes.insert(index, node)
        if self._doc is not None:
            self._doc._attach(node, bind)
        self._tree_changed()

    def remove(self):
        p = self.parent
        if p is None:
            return
        p._nodes.remove(self)
        if self._doc is not None:
            self._doc._detach(self)
        self.parent = None
        self._box = None
        p._tree_changed()

    def clear(self):
        for n in self._nodes:
            if self._doc is not None:
                self._doc._detach(n)
            n.parent = None
        self._nodes = []
        self._tree_changed()

    def clone(self) -> "Element":
        return _clone(self)

    # -- content --------------------------------------------------------
    @property
    def text(self) -> str:
        return "".join(n.text if n.__class__ is TextNode else n.text for n in self._nodes)

    @text.setter
    def text(self, value):
        value = "" if value is None else str(value)
        nodes = self._nodes
        if len(nodes) == 1 and nodes[0].__class__ is TextNode:
            if nodes[0].text == value:
                return
            nodes[0].text = value
            self._layout_changed()
            return
        if not nodes and not value:
            return
        if nodes:
            self.clear()
        self._nodes = [TextNode(value, self)]
        self._layout_changed()

    @property
    def html(self) -> str:
        return "".join(_serialize(n) for n in self._nodes)

    @html.setter
    def html(self, markup: str):
        self.clear()
        for n in parse_fragment(markup):
            self._insert_node(len(self._nodes), n)

    # -- attributes -----------------------------------------------------
    def get(self, name, default=None):
        return self.attrs.get(name, default)

    def set(self, name: str, value):
        name = name.lower()
        if value is None or value is False:
            return self.remove_attr(name)
        value = "" if value is True else str(value)
        if name == "checked":
            self.checked = True
            return self
        if self.attrs.get(name) == value and name not in ("style", "class", "hidden"):
            return self
        self.attrs[name] = value
        self._attr_changed(name)
        return self

    def remove_attr(self, name):
        name = name.lower()
        if name == "checked":
            self.checked = False
            return self
        if name in self.attrs or (name == "hidden" and self._hidden):
            self.attrs.pop(name, None)
            self._attr_changed(name)
        return self

    get_attribute = get
    set_attribute = set
    remove_attribute = remove_attr

    def _attr_changed(self, name):
        v = self.attrs.get(name)
        if name == "id":
            self.id = v or ""
            self._class_changed()
        elif name == "class":
            self._classes = (v or "").split()
            self._class_changed()
        elif name == "style":
            self.style._load(v or "")
        elif name == "hidden":
            self.visible = v is None
        elif name in _PAINT_ATTRS and self.tag in ("progress", "meter", "input"):
            self._paint_changed()
        elif name in ("src", "width", "height", "type"):
            self._style_changed()
            self._layout_changed()
        elif name == "disabled" or (self._doc is not None and self._doc._uses_attrs):
            self._class_changed()

    @property
    def dataset(self) -> Dict[str, str]:
        return {k[5:]: v for k, v in self.attrs.items() if k.startswith("data-")}

    @property
    def data(self):
        """Item bound to the enclosing data-each row, if any."""
        s = self._scope
        return s.vars.get("$item") if s is not None and s.vars else None

    # -- classes and style ----------------------------------------------
    @property
    def classes(self) -> ClassList:
        if self._classlist is None:
            self._classlist = ClassList(self)
        return self._classlist

    @classes.setter
    def classes(self, value):
        new = value.split() if isinstance(value, str) else list(value)
        if new != self._classes:
            self._classes = new
            self._class_changed()

    class_list = classes

    def add_class(self, *names):
        self.classes.add(*names)
        return self

    def remove_class(self, *names):
        self.classes.remove(*names)
        return self

    def toggle_class(self, name, force=None):
        return self.classes.toggle(name, force)

    def has_class(self, name) -> bool:
        return name in self._classes

    @property
    def style(self) -> InlineStyle:
        if self._inline is None:
            self._inline = InlineStyle(self)
        return self._inline

    @style.setter
    def style(self, value):
        if isinstance(value, dict):
            self.style.clear()
            self.style.set(value)
        else:
            self.style._load(value or "")

    @property
    def computed_style(self):
        if self._doc is not None:
            self._doc.flush()
            if self._computed is None or self._style_dirty:
                self._doc._compute_chain(self)
        return self._computed

    # -- visibility -----------------------------------------------------
    @property
    def visible(self) -> bool:
        return not (self._hidden or self._bound_hidden)

    @visible.setter
    def visible(self, value):
        hidden = not value
        if hidden != self._hidden:
            self._hidden = hidden
            if hidden:
                self.attrs["hidden"] = ""
            else:
                self.attrs.pop("hidden", None)
            self._visibility_changed()

    def _set_bound_visible(self, value):
        hidden = not value
        if hidden != self._bound_hidden:
            self._bound_hidden = hidden
            self._visibility_changed()

    def _visibility_changed(self):
        if self._doc is not None:
            self._doc._invalidate_visibility(self)

    def show(self):
        self.visible = True
        return self

    def hide(self):
        self.visible = False
        return self

    def toggle(self, force=None) -> bool:
        self.visible = (not self.visible) if force is None else bool(force)
        return self.visible

    @property
    def rect(self):
        """(x, y, width, height) in document pixels, or None when not laid out."""
        if self._doc is not None:
            self._doc.flush()
        b = self._box
        if b is None:
            return None
        if self._doc is not None and self._doc._has_transform:
            self._doc._ensure_order(force=True)
        return (b.x + b.off[0], b.y + b.off[1], b.w, b.h)

    # -- form state -----------------------------------------------------
    @property
    def input_type(self):
        return self.attrs.get("type", "text").lower() if self.tag == "input" else None

    @property
    def value(self):
        if self.tag == "input" and self.input_type == "range":
            lo, hi = self._range()
            return max(lo, min(hi, _num(self.attrs.get("value"), (lo + hi) / 2)))
        if self.tag in ("progress", "meter"):
            return _num(self.attrs.get("value"), 0.0)
        return self.attrs.get("value", "")

    @value.setter
    def value(self, v):
        self.set("value", "" if v is None else (repr(float(v)) if isinstance(v, float) else str(v)))

    @property
    def max(self):
        return self._range()[1]

    @max.setter
    def max(self, v):
        self.set("max", str(v))

    def _range(self):
        if self.tag == "progress":
            return 0.0, _num(self.attrs.get("max"), 1.0)
        if self.tag == "meter":
            return _num(self.attrs.get("min"), 0.0), _num(self.attrs.get("max"), 1.0)
        return _num(self.attrs.get("min"), 0.0), _num(self.attrs.get("max"), 100.0)

    @property
    def fraction(self) -> float:
        lo, hi = self._range()
        if hi <= lo:
            return 0.0
        return max(0.0, min(1.0, (_num(self.value) - lo) / (hi - lo)))

    @property
    def checked(self) -> bool:
        return self._checked

    @checked.setter
    def checked(self, v):
        v = bool(v)
        if v != self._checked:
            self._checked = v
            self._class_changed()
            self._paint_changed()

    @property
    def disabled(self) -> bool:
        return "disabled" in self.attrs

    @disabled.setter
    def disabled(self, v):
        self.set("disabled", True if v else None)

    @property
    def hovered(self) -> bool:
        return self._hover

    # -- events ---------------------------------------------------------
    def on(self, event: str, callback: Optional[Callable] = None):
        """Register a callback. Usable as a decorator: @el.on("click")."""
        event = _event_name(event)
        if callback is None:
            def deco(fn):
                self.on(event, fn)
                return fn
            return deco
        if event not in _KNOWN_EVENTS:
            from engine.errors import typo
            typo("UI event", event, _KNOWN_EVENTS, 0.75, "ui")
        self._handlers.setdefault(event, []).append(callback)
        if self._doc is not None:
            self._doc._hits_dirty = True
        return self

    def off(self, event: str, callback: Optional[Callable] = None):
        event = _event_name(event)
        if callback is None:
            self._handlers.pop(event, None)
        elif callback in self._handlers.get(event, ()):
            self._handlers[event].remove(callback)
        return self

    def on_click(self, callback=None):
        return self.on("click", callback)

    def on_change(self, callback=None):
        return self.on("change", callback)

    add_event_listener = on

    def dispatch(self, event: Event, bubble=True) -> Event:
        el = self
        while el is not None:
            event.current_target = el
            for fn in list(el._handlers.get(event.type, ())):
                call_handler(fn, event)
            if event.stopped or not bubble:
                break
            el = el.parent
        return event

    def click(self):
        """Activate the element as if the user clicked it."""
        if self._doc is not None:
            self._doc._activate(self, 0, 0)
        else:
            self.dispatch(Event("click", self, button=1))


_EVENT_ALIAS = {"mouseover": "mouseenter", "mouseout": "mouseleave", "hover": "mouseenter",
                "pointerdown": "mousedown", "pointerup": "mouseup"}


_KNOWN_EVENTS = ("click", "change", "input", "mousedown", "mouseup", "mouseenter", "mouseleave",
                 "transitionend", "animationend")


def _event_name(name: str) -> str:
    name = name.lower().replace("_", "")
    if name.startswith("on"):
        name = name[2:]
    return _EVENT_ALIAS.get(name, name)


def _clone(node):
    if node.__class__ is TextNode:
        return TextNode(node._tpl if node._tpl is not None else node.text)
    el = Element(node.tag, node._src_attrs if node._src_attrs is not None else node.attrs)
    for c in node._nodes:
        cc = _clone(c)
        cc.parent = el
        el._nodes.append(cc)
    return el


def _serialize(node) -> str:
    from html import escape
    if node.__class__ is TextNode:
        return escape(node.text, quote=False)
    attrs = dict(node.attrs)
    if node._classes:
        attrs["class"] = " ".join(node._classes)
    if node._inline is not None:
        attrs["style"] = str(node._inline)
    a = "".join(f' {k}="{escape(v)}"' for k, v in attrs.items())
    if node.tag in VOID:
        return f"<{node.tag}{a}>"
    return f"<{node.tag}{a}>{node.html}</{node.tag}>"


class _Builder(HTMLParser):
    def __init__(self, root):
        super().__init__(convert_charrefs=True)
        self.stack = [root]

    def _open(self, tag, attrs):
        closers = _AUTO_CLOSE.get(tag)
        if closers:
            while len(self.stack) > 1 and self.stack[-1].tag in closers:
                self.stack.pop()
        elif tag in ("div", "ul", "ol", "table", "h1", "h2", "h3", "section") and self.stack[-1].tag == "p":
            self.stack.pop()
        el = Element(tag, {k: (v if v is not None else "") for k, v in attrs})
        parent = self.stack[-1]
        el.parent = parent
        parent._nodes.append(el)
        return el

    def handle_starttag(self, tag, attrs):
        el = self._open(tag, attrs)
        if tag not in VOID:
            self.stack.append(el)

    def handle_startendtag(self, tag, attrs):
        self._open(tag, attrs)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        parent = self.stack[-1]
        if parent._nodes and parent._nodes[-1].__class__ is TextNode:
            parent._nodes[-1].text += data
        else:
            parent._nodes.append(TextNode(data, parent))


def parse_html(markup: str) -> Element:
    """Parse markup into a detached tree rooted at an <html> element."""
    root = Element("#document")
    b = _Builder(root)
    try:
        b.feed(markup)
        b.close()
    except Exception as exc:  # html.parser is lenient; never crash a game
        warn_once(f"HTML parse error: {exc}")
    return root


def parse_fragment(markup: str) -> list:
    root = parse_html(markup)
    nodes = root._nodes
    for n in nodes:
        n.parent = None
    return nodes
