"""Font lookup and cached text measurement for the HTML UI."""
from __future__ import annotations

import os

import pygame

# pygame's built-in font renders at 0.6875 of the requested size.
_DEFAULT_SCALE = 1.0 / 0.6875
_GENERIC = {
    "sans-serif": ("segoeui", "arial", "helvetica", "dejavusans", "liberationsans", "notosans"),
    "system-ui": ("segoeui", "arial", "helvetica", "dejavusans", "liberationsans", "notosans"),
    "serif": ("georgia", "timesnewroman", "dejavuserif", "liberationserif"),
    "monospace": ("consolas", "couriernew", "dejavusansmono", "liberationmono", "menlo"),
}

_fonts = {}
_paths = {}
_sizes = {}
_available = None


def _ensure():
    if not pygame.font.get_init():
        _fonts.clear()
        _sizes.clear()
        pygame.font.init()


def clear_font_cache():
    _fonts.clear()
    _sizes.clear()


def _resolve(family, bold, italic, base_dir):
    global _available
    if not family:
        return None
    key = (family, bold, italic, base_dir)
    if key in _paths:
        return _paths[key]
    found = None
    for name in family:
        low = name.lower()
        if low.endswith((".ttf", ".otf", ".ttc")):
            for cand in ([os.path.join(base_dir, name)] if base_dir else []) + [name]:
                if os.path.isfile(cand):
                    found = (cand, True)
                    break
            if found:
                break
            continue
        if low in ("default", "pygame"):
            break
        if _available is None:
            try:
                _available = set(pygame.font.get_fonts())
            except Exception:
                _available = set()
        cands = _GENERIC.get(low, (low.replace(" ", ""),))
        for cand in cands:
            if cand in _available:
                try:
                    path = pygame.font.match_font(cand, bold, italic)
                except Exception:
                    path = None
                if path:
                    regular = pygame.font.match_font(cand) if (bold or italic) else path
                    found = (path, path == regular)
                    break
        if found:
            break
    _paths[key] = found
    return found


class Font:
    __slots__ = ("font", "key", "ascent", "height", "size")

    def __init__(self, font, key, size):
        self.font = font
        self.key = key
        self.size = size
        self.ascent = font.get_ascent()
        self.height = font.get_height()

    def width(self, text, spacing=0.0):
        if not text:
            return 0
        k = (self.key, text)
        w = _sizes.get(k)
        if w is None:
            if len(_sizes) > 8192:
                _sizes.clear()
            w = _sizes[k] = self.font.size(text)[0]
        return w + spacing * len(text) if spacing else w


def get_font(style, base_dir=None) -> Font:
    _ensure()
    v = style.v
    size = max(1, int(round(v["font-size"])))
    key = (v["font-family"], size, v["font-weight"], v["font-style"], base_dir)
    f = _fonts.get(key)
    if f is not None:
        return f
    family, _, bold, italic, _ = key
    found = _resolve(family, bold, italic, base_dir)
    font = None
    synth = True
    if found:
        try:
            font = pygame.font.Font(found[0], size)
            synth = found[1]
        except Exception:
            font = None
    if font is None:
        font = pygame.font.Font(None, max(1, int(round(size * _DEFAULT_SCALE))))
    if synth:
        if bold:
            font.set_bold(True)
        if italic:
            font.set_italic(True)
    f = _fonts[key] = Font(font, key, size)
    return f
