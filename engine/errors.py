"""Helpers that build error messages naming valid options and close matches."""
from __future__ import annotations

import difflib
import os
from pathlib import Path
from typing import Iterable, List, Optional


def close_matches(value, options: Iterable, n: int = 3, cutoff: float = 0.6) -> List[str]:
    """Options that look like *value*, ignoring case."""
    by_lower = {}
    for o in options:
        by_lower.setdefault(str(o).lower(), str(o))
    key = str(value).lower()
    found = difflib.get_close_matches(key, list(by_lower), n=n, cutoff=cutoff)
    if not found and len(key) >= 3:
        found = [k for k in by_lower if key in k or (len(k) >= 3 and k in key)][:n]
    return [by_lower[k] for k in found]


def did_you_mean(value, options: Iterable) -> str:
    """' Did you mean 'x'?' or an empty string."""
    found = close_matches(value, options)
    if not found:
        return ""
    return " Did you mean " + " or ".join(f"'{f}'" for f in found[:2]) + "?"


def listing(options: Iterable, limit: int = 40) -> str:
    items = [str(o) for o in options]
    if not items:
        return "(none)"
    shown = ", ".join(items[:limit])
    return shown + (f", ... ({len(items) - limit} more)" if len(items) > limit else "")


def hint(value, options: Iterable, label: str = "Valid options", limit: int = 40) -> str:
    """Suffix for an error: a suggestion plus the list of valid options."""
    options = list(options)
    return f"{did_you_mean(value, options)} {label}: {listing(options, limit)}."


def unknown(kind: str, value, options: Iterable, limit: int = 40) -> str:
    """Full message, e.g. "Unknown weapon 'riffle'. Did you mean 'rifle'? Valid options: ..."."""
    return f"Unknown {kind} '{value}'." + hint(value, options, limit=limit)


def file_hint(path, searched: Optional[Iterable] = None, suffixes: Optional[Iterable[str]] = None) -> str:
    """Suffix for a missing-file error: where we looked and similar files nearby."""
    p = Path(str(path))
    places = [Path(str(s)) for s in (searched or [])] or [p if p.is_absolute() else Path.cwd() / p]
    suffixes = {s.lower() for s in suffixes} if suffixes else ({p.suffix.lower()} if p.suffix else None)
    names = {}
    for place in places:
        folder = place.parent
        try:
            if not folder.is_dir():
                continue
            for i, entry in enumerate(os.scandir(folder)):
                if i > 500:
                    break
                if entry.is_file() and (suffixes is None or os.path.splitext(entry.name)[1].lower() in suffixes):
                    names.setdefault(entry.name, entry.name)
        except OSError:
            continue
    where = []
    for place in places:
        s = os.path.normpath(str(place))
        if s not in where:
            where.append(s)
    text = f" Looked in: {listing(where, 4)}."
    if names:
        text += hint(p.name, sorted(names), label="Files nearby", limit=15)
    return text


_warned = set()


def warn(message: str, category: str = "usage") -> None:
    """Log a usage warning once. Used where raising would break existing games."""
    if message in _warned:
        return
    _warned.add(message)
    from engine.log import get_logger
    get_logger(category).warning("%s", message)


def typo(kind: str, value, options: Iterable, cutoff: float = 0.8, category: str = "usage") -> None:
    """Warn when a free-form name looks like a misspelling of a known one."""
    options = [str(o) for o in options]
    if not isinstance(value, str) or value in options:
        return
    by_lower = {o.lower(): o for o in options}
    found = difflib.get_close_matches(value.lower(), list(by_lower), n=1, cutoff=cutoff)
    if found:
        warn(f"{kind} '{value}' looks like a typo. Did you mean '{by_lower[found[0]]}'? "
             f"Known: {listing(options)}.", category)


class LookupMessage(KeyError):
    """KeyError whose str() is the plain message, without extra quotes."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


def missing_file(exc: FileNotFoundError, path, what: str = "File", suffixes=None) -> FileNotFoundError:
    """Same exception type and errno, with a hint about nearby files."""
    msg = f"{what} not found: {path}." + file_hint(path, suffixes=suffixes)
    return FileNotFoundError(exc.errno or 2, msg, str(path))


def open_hinted(path, what: str = "File", suffixes=None, **kw):
    try:
        return open(path, **kw)
    except FileNotFoundError as exc:
        raise missing_file(exc, path, what, suffixes) from None


def attr_hint(name: str, available: Iterable[str], elsewhere: Optional[dict] = None, aliases: Optional[dict] = None) -> str:
    """Suffix for a missing attribute on a module."""
    if aliases and name in aliases:
        return f". Did you mean '{aliases[name]}'?"
    if elsewhere and name in elsewhere:
        return f". Import it with: from {elsewhere[name]} import {name}"
    return "." + did_you_mean(name, [a for a in available if not a.startswith("_")])


def missing_attr(module: str, name: str, suffix: str, frame=None):
    """Raise AttributeError, or ImportError inside a 'from module import name'
    statement, where Python would otherwise drop the message."""
    # Checked on CPython 3.10-3.14. Anywhere else this falls back to a plain
    # AttributeError, which Python turns into its usual ImportError.
    import dis
    op = ""
    if frame is not None:
        try:
            op = dis.opname[frame.f_code.co_code[frame.f_lasti]]
        except (AttributeError, IndexError, TypeError):
            pass
    if op in ("IMPORT_FROM", "INSTRUMENTED_IMPORT_FROM"):
        raise ImportError(f"cannot import name '{name}' from '{module}'{suffix}", name=module)
    raise AttributeError(f"module {module!r} has no attribute {name!r}{suffix}", name=name)
