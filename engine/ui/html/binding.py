"""Stats store, safe binding expressions and number formatting."""
from __future__ import annotations

import ast
import copy
import math
import operator
import re
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, List, Optional

from .css import warn_once

_MISSING = object()


def _snapshot(value):
    if isinstance(value, (list, tuple, dict, set)):
        try:
            return copy.deepcopy(value)
        except Exception:
            return copy.copy(value)
    return value


def _same(a, b) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except Exception:
        return False


class Stats:
    """Key/value store of game stats that HTML bindings listen to.

    >>> stats = Stats(health=100, score=0)
    >>> stats["score"] += 50
    >>> stats.health = 80
    >>> stats.add("kills")

    Assigning the value a key already holds does nothing, so calling
    stats.update(...) every frame is cheap. Lists and dicts are copied on
    assignment. After mutating one in place, call stats.touch(key).
    """

    def __init__(self, initial: Optional[Dict[str, Any]] = None, **values):
        d = self.__dict__
        d["_data"] = {}
        d["_listeners"] = []
        d["_updaters"] = []
        d["_version"] = 0
        d["_computed"] = {}
        d["_busy"] = False
        if initial:
            self.update(initial)
        if values:
            self.update(values)

    # -- mapping access -------------------------------------------------
    def __getitem__(self, key):
        try:
            return self._data[key]
        except KeyError:
            from engine.errors import LookupMessage, hint
            raise LookupMessage(f"Stats has no key '{key}'." + hint(key, self._data, "Keys")) from None

    def __setitem__(self, key, value):
        self.set(key, value)

    def __delitem__(self, key):
        if key in self._data:
            del self._data[key]
            self._changed(key)

    def __contains__(self, key):
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __getattr__(self, key):
        data = self.__dict__.get("_data")
        if data is not None and key in data:
            return data[key]
        if data is None or key.startswith("_"):
            raise AttributeError(key)
        from engine.errors import hint
        raise AttributeError(f"Stats has no key '{key}'." + hint(key, data, "Keys"))

    def __setattr__(self, key, value):
        if key.startswith("_"):
            self.__dict__[key] = value
        else:
            self.set(key, value)

    def __repr__(self):
        return f"Stats({self._data!r})"

    def get(self, key, default=None):
        return self._data.get(key, default)

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def to_dict(self) -> Dict[str, Any]:
        return _snapshot(self._data)

    @property
    def version(self) -> int:
        """Incremented on every real change."""
        return self._version

    # -- mutation -------------------------------------------------------
    def set(self, key: str, value: Any) -> bool:
        """Store value. Returns True when it actually changed."""
        old = self._data.get(key, _MISSING)
        if old is not _MISSING:
            if old is value:
                if isinstance(value, (list, dict, set)):
                    # Same container handed back: assume it was edited in place.
                    self._data[key] = _snapshot(value)
                    self._changed(key)
                    return True
                return False
            if _same(old, value):
                return False
        self._data[key] = _snapshot(value)
        self._changed(key)
        return True

    def update(self, values: Optional[Dict[str, Any]] = None, **kw) -> None:
        if values:
            for k, v in dict(values).items():
                self.set(k, v)
        for k, v in kw.items():
            self.set(k, v)

    def add(self, key: str, amount: float = 1, *, max: Optional[float] = None,
            min: Optional[float] = None):
        """Increment a numeric stat and return the new value."""
        v = (self._data.get(key) or 0) + amount
        if max is not None and v > max:
            v = max
        if min is not None and v < min:
            v = min
        self.set(key, v)
        return v

    increment = add

    def toggle(self, key: str) -> bool:
        v = not self._data.get(key, False)
        self.set(key, v)
        return v

    def push(self, key: str, item: Any, *, limit: Optional[int] = None, front: bool = False):
        """Append to a list stat, dropping the oldest entries beyond limit."""
        items = list(self._data.get(key) or [])
        if front:
            items.insert(0, item)
            if limit is not None:
                items = items[:limit]
        else:
            items.append(item)
            if limit is not None:
                items = items[-limit:] if limit > 0 else []
        self._data[key] = _snapshot(items)
        self._changed(key)
        return self._data[key]

    def touch(self, key: str) -> None:
        """Notify bindings after editing a list or dict stat in place."""
        self._changed(key)

    def clear(self) -> None:
        for k in list(self._data):
            del self[k]

    def compute(self, key: str, fn: Callable[["Stats"], Any], deps: Iterable[str] = ()):
        """Derived stat recomputed whenever one of deps changes (or any key)."""
        self._computed[key] = (fn, frozenset(deps))
        self.set(key, fn(self))
        return self

    # -- observers ------------------------------------------------------
    def subscribe(self, fn: Callable[[str], None]) -> Callable[[str], None]:
        self._listeners.append(fn)
        return fn

    def unsubscribe(self, fn) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def add_updater(self, updater) -> Any:
        """Register an object with update(dt) polled once per frame."""
        if updater not in self._updaters:
            self._updaters.append(updater)
        return updater

    def remove_updater(self, updater) -> None:
        if updater in self._updaters:
            self._updaters.remove(updater)

    def poll(self, dt: float = 0.0) -> None:
        for u in self._updaters:
            u.update(dt)

    def _changed(self, key: str) -> None:
        self.__dict__["_version"] += 1
        for fn in self._listeners:
            fn(key)
        if self._computed and not self._busy:
            self.__dict__["_busy"] = True
            try:
                for k, (fn, deps) in self._computed.items():
                    if k != key and (not deps or key in deps):
                        self.set(k, fn(self))
            finally:
                self.__dict__["_busy"] = False


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _fmt_time(v, with_hours=False):
    total = max(0, int(float(v)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if with_hours or h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _fmt_compact(v):
    v = float(v)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= div:
            return f"{v / div:.1f}".rstrip("0").rstrip(".") + suf
    return default_format(v)


def _fmt_signed(v):
    return ("+" if float(v) > 0 else "") + default_format(v)


FORMATS: Dict[str, Callable[[Any], str]] = {
    "int": lambda v: str(int(round(float(v)))),
    "floor": lambda v: str(int(math.floor(float(v)))),
    "ceil": lambda v: str(int(math.ceil(float(v)))),
    "comma": lambda v: f"{float(v):,.0f}",
    "time": _fmt_time,
    "mmss": lambda v: "{:02d}:{:02d}".format(*divmod(max(0, int(float(v))), 60)),
    "hhmmss": lambda v: _fmt_time(v, True),
    "percent": lambda v: f"{float(v) * 100:.0f}%",
    "compact": _fmt_compact,
    "signed": _fmt_signed,
    "upper": lambda v: default_format(v).upper(),
    "lower": lambda v: default_format(v).lower(),
    "onoff": lambda v: "On" if v else "Off",
}


def register_format(name: str, fn: Callable[[Any], str]) -> None:
    """Add a named format usable as {{value:name}}."""
    FORMATS[name] = fn


def default_format(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return str(v)


def format_value(v, spec: Optional[str]) -> str:
    if not spec:
        return default_format(v)
    if v is None:
        return ""
    try:
        fn = FORMATS.get(spec)
        if fn is not None:
            return str(fn(v))
        if spec.endswith("d"):
            v = int(round(float(v)))
        return format(v, spec)
    except (ValueError, TypeError, OverflowError):
        extra = ""
        if spec not in FORMATS and spec.isalpha():
            from engine.errors import hint
            extra = "." + hint(spec, sorted(FORMATS), "Named formats")
        warn_once(f"cannot format {type(v).__name__} with '{spec}'" + extra)
        return default_format(v)


# ---------------------------------------------------------------------------
# Safe expressions
# ---------------------------------------------------------------------------

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
        ast.Is: operator.is_, ast.IsNot: operator.is_not}
_UN = {ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


_FUNCS = {
    "min": min, "max": max, "abs": abs, "round": round, "int": int, "float": float,
    "str": default_format, "len": lambda v: len(v) if v is not None else 0,
    "bool": bool, "sum": sum, "clamp": _clamp, "floor": math.floor, "ceil": math.ceil,
    "fmt": format_value,
    "default": lambda v, d: d if v is None else v,
    "pct": lambda v, total=1: (float(v) / float(total) * 100.0) if total else 0.0,
}
_CONSTS = {"true": True, "false": False, "null": None, "none": None, "undefined": None}


def lookup(obj, name):
    if obj is None:
        return None
    if isinstance(obj, dict):
        if name == "length" and name not in obj:
            return len(obj)
        return obj.get(name)
    if isinstance(obj, (list, tuple, str)) and name in ("length", "size"):
        return len(obj)
    if name.startswith("_"):
        return None
    val = getattr(obj, name, None)
    return None if callable(val) else val


class Scope:
    __slots__ = ("stats", "vars", "parent")

    def __init__(self, stats, vars=None, parent=None):
        self.stats = stats
        self.vars = vars
        self.parent = parent

    def get(self, name):
        s = self
        while s is not None:
            if s.vars is not None and name in s.vars:
                return s.vars[name]
            s = s.parent
        return self.stats._data.get(name)

    def root_key(self, name):
        """Top-level stats key that name lives in, or None for locals."""
        s = self
        while s is not None:
            if s.vars is not None and name in s.vars:
                return None
            s = s.parent
        return name


def _compile(node, deps):
    if isinstance(node, ast.Constant):
        c = node.value
        return lambda s: c
    if isinstance(node, ast.Name):
        name = node.id
        if name in _CONSTS:
            c = _CONSTS[name]
            return lambda s: c
        deps.add(name)
        return lambda s: s.get(name)
    if isinstance(node, ast.Attribute):
        if node.attr.startswith("_"):
            raise ValueError("private attribute")
        inner, attr = _compile(node.value, deps), node.attr
        return lambda s: lookup(inner(s), attr)
    if isinstance(node, ast.Subscript):
        inner, idx = _compile(node.value, deps), _compile(node.slice, deps)

        def sub(s):
            o, i = inner(s), idx(s)
            try:
                return o[i]
            except (KeyError, IndexError, TypeError):
                return None
        return sub
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        op = _BIN[type(node.op)]
        left, right = _compile(node.left, deps), _compile(node.right, deps)
        if isinstance(node.op, ast.Add):
            def add(s):
                a, b = left(s), right(s)
                if isinstance(a, str) or isinstance(b, str):
                    return default_format(a) + default_format(b)
                return a + b
            return add
        if isinstance(node.op, (ast.Pow, ast.Mult)):
            def guarded(s):
                a, b = left(s), right(s)
                if isinstance(a, (str, list)) or isinstance(b, (str, list)):
                    raise ValueError("sequence repeat")
                if op is operator.pow and abs(b) > 64:
                    raise ValueError("exponent too large")
                return op(a, b)
            return guarded
        return lambda s: op(left(s), right(s))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        op = _UN[type(node.op)]
        inner = _compile(node.operand, deps)
        return lambda s: op(inner(s))
    if isinstance(node, ast.BoolOp):
        vals = [_compile(v, deps) for v in node.values]
        is_and = isinstance(node.op, ast.And)

        def boolop(s):
            r = None
            for f in vals:
                r = f(s)
                if bool(r) != is_and:
                    return r
            return r
        return boolop
    if isinstance(node, ast.Compare):
        first = _compile(node.left, deps)
        rest = [(_CMP[type(o)], _compile(c, deps)) for o, c in zip(node.ops, node.comparators)]

        def cmp(s):
            a = first(s)
            for op, f in rest:
                b = f(s)
                if not op(a, b):
                    return False
                a = b
            return True
        return cmp
    if isinstance(node, ast.IfExp):
        t, a, b = (_compile(n, deps) for n in (node.test, node.body, node.orelse))
        return lambda s: a(s) if t(s) else b(s)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS \
            and not node.keywords:
        fn = _FUNCS[node.func.id]
        args = [_compile(a, deps) for a in node.args]
        return lambda s: fn(*[a(s) for a in args])
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_compile(e, deps) for e in node.elts]
        return lambda s: [f(s) for f in items]
    raise ValueError(f"unsupported syntax {type(node).__name__}")


def _normalize(src: str) -> str:
    """Accept JS-style && || ! === !== and a ? b : c outside string literals."""
    parts = re.split(r"""('[^']*'|"[^"]*")""", src)
    for i in range(0, len(parts), 2):
        p = parts[i].replace("&&", " and ").replace("||", " or ")
        p = p.replace("===", "==").replace("!==", "!=")
        p = re.sub(r"!(?!=)", " not ", p)
        parts[i] = p
    out = "".join(parts).strip()
    m = re.fullmatch(r"([^?'\"]+)\?([^:]+):(.+)", out)
    if m:
        out = f"({m.group(2)}) if ({m.group(1)}) else ({m.group(3)})"
    return out


class Expr:
    __slots__ = ("src", "fn", "deps", "path")

    def __init__(self, src: str):
        self.src = src.strip()
        deps = set()
        self.path = None
        try:
            tree = ast.parse(_normalize(self.src), mode="eval")
            self.fn = _compile(tree.body, deps)
            if isinstance(tree.body, ast.Name):
                self.path = tree.body.id
        except (SyntaxError, ValueError, KeyError, RecursionError) as exc:
            warn_once(f"invalid binding expression '{self.src}': {exc}")
            deps = set()
            self.fn = lambda s: None
        self.deps = frozenset(deps)

    def eval(self, scope):
        try:
            return self.fn(scope)
        except Exception:
            # Missing stats before the game fills them in evaluate to None.
            return None


compile_expr = lru_cache(maxsize=2048)(Expr)


def split_format(src: str):
    """Split 'expr:spec' or 'expr | spec' at the top level."""
    depth, quote, ternary = 0, "", 0
    for i, ch in enumerate(src):
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            if ch == "?":
                ternary += 1
            elif ch == ":":
                if ternary:
                    ternary -= 1
                    continue
                return src[:i].strip(), src[i + 1:].strip()
            elif ch == "|":
                if src[i + 1:i + 2] == "|" or src[i - 1:i] == "|":
                    continue
                return src[:i].strip(), src[i + 1:].strip()
    return src.strip(), None


_MUSTACHE = re.compile(r"\{\{(.+?)\}\}", re.S)


def has_template(text: Optional[str]) -> bool:
    return bool(text) and "{{" in text and _MUSTACHE.search(text) is not None


class Template:
    """Text with {{ expr }} or {{ expr:format }} placeholders."""
    __slots__ = ("parts", "deps", "src")

    def __init__(self, src: str):
        self.src = src
        self.parts: List[Any] = []
        deps = set()
        pos = 0
        for m in _MUSTACHE.finditer(src):
            if m.start() > pos:
                self.parts.append(src[pos:m.start()])
            e, spec = split_format(m.group(1))
            ex = compile_expr(e)
            deps |= ex.deps
            self.parts.append((ex, spec))
            pos = m.end()
        if pos < len(src):
            self.parts.append(src[pos:])
        self.deps = frozenset(deps)

    def render(self, scope) -> str:
        return "".join(p if isinstance(p, str) else format_value(p[0].eval(scope), p[1])
                       for p in self.parts)

    def value(self, scope):
        """Raw value when the template is a single bare placeholder."""
        if len(self.parts) == 1 and not isinstance(self.parts[0], str) and not self.parts[0][1]:
            return self.parts[0][0].eval(scope)
        return self.render(scope)
