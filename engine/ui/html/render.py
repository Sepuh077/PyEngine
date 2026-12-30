"""Retained software renderer for the HTML UI.

Boxes are flattened into a display list. Comparing it with the previous list
gives the dirty rectangles, and only those are repainted and uploaded. The
surface holds premultiplied alpha.
"""
from __future__ import annotations

import math

import numpy as np
import pygame

_PREMUL = pygame.BLEND_PREMULTIPLIED
_cache = {}


def _cached(key, make):
    s = _cache.get(key)
    if s is None:
        if len(_cache) > 1500:
            _cache.clear()
        s = _cache[key] = make()
    return s


def clear_render_cache():
    _cache.clear()
    _layers.clear()
    _tcache.clear()


def _pm(c, a=1.0):
    al = c[3] / 255.0 * a
    return (int(c[0] * al + 0.5), int(c[1] * al + 0.5), int(c[2] * al + 0.5), int(255 * al + 0.5))


def _fade(c, a):
    return c if a >= 1.0 else (c[0], c[1], c[2], int(c[3] * a + 0.5))


def _from_array(arr):
    """arr: (h, w, 4) float premultiplied 0..255."""
    h, w = arr.shape[:2]
    data = np.ascontiguousarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8)).tobytes()
    return pygame.image.frombuffer(data, (w, h), "RGBA").copy()


def _sdf(w, h, r, pad=0):
    ys, xs = np.mgrid[0:h + 2 * pad, 0:w + 2 * pad].astype(np.float32)
    xs = np.abs(xs + 0.5 - pad - w / 2.0) - (w / 2.0 - r)
    ys = np.abs(ys + 0.5 - pad - h / 2.0) - (h / 2.0 - r)
    out = np.hypot(np.maximum(xs, 0), np.maximum(ys, 0))
    return out + np.minimum(np.maximum(xs, ys), 0) - r


def _grad_array(w, h, grad, a):
    _, angle, stops = grad
    rad = math.radians(angle)
    dx, dy = math.sin(rad), -math.cos(rad)
    length = abs(w * dx) + abs(h * dy) or 1.0
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    t = ((xs + 0.5 - w / 2) * dx + (ys + 0.5 - h / 2) * dy) / length + 0.5
    pos = np.maximum.accumulate(np.array([s[1] for s in stops], dtype=np.float32))
    cols = np.array([_pm(s[0], a) for s in stops], dtype=np.float32)
    return np.stack([np.interp(t, pos, cols[:, i]) for i in range(4)], axis=-1).astype(np.float32)


def _box_sprite(w, h, r, bg, grad, bw, bc, a):
    def make():
        d = _sdf(w, h, r)
        outer = np.clip(0.5 - d, 0, 1)[..., None]
        if grad is not None:
            fill = _grad_array(w, h, grad, a)
        else:
            fill = np.broadcast_to(np.array(_pm(bg, a), np.float32), (h, w, 4))
        if bw > 0:
            inner = np.clip(0.5 - (d + bw), 0, 1)[..., None]
            edge = np.array(_pm(bc, a), np.float32)
            col = fill * inner + (edge + fill * (1 - edge[3] / 255.0)) * (1 - inner)
        else:
            col = fill
        return _from_array(col * outer)
    return _cached(("box", w, h, r, bg, grad, bw, bc, a), make)


def _shadow_sprite(w, h, r, blur, c, a):
    def make():
        pad = int(math.ceil(blur))
        d = _sdf(w, h, r, pad)
        m = np.clip(0.5 - d / max(blur, 1.0) * 0.5, 0, 1) if blur > 0 else np.clip(0.5 - d, 0, 1)
        m = m * m * (3 - 2 * m)
        return _from_array(np.array(_pm(c, a), np.float32) * m[..., None])
    return _cached(("sh", w, h, r, blur, c, a), make)


def premultiply(surf):
    """Premultiplied copy. pygame's premul_alpha corrupts some font surfaces."""
    w, h = surf.get_size()
    arr = np.frombuffer(pygame.image.tobytes(surf, "RGBA"), np.uint8).reshape(h, w, 4).astype(np.uint16)
    arr[..., :3] = (arr[..., :3] * arr[..., 3:4] + 127) // 255
    return pygame.image.frombuffer(arr.astype(np.uint8).tobytes(), (w, h), "RGBA").copy()


def _text_sprite(font, text, c, spacing):
    def make():
        if spacing:
            w = int(math.ceil(font.width(text, spacing))) + 2
            surf = pygame.Surface((max(1, w), font.font.get_height() + 2), pygame.SRCALPHA)
            x = 0.0
            for ch in text:
                g = font.font.render(ch, True, c[:3])
                surf.blit(g, (int(x), 0))
                x += font.width(ch) + spacing
        else:
            surf = font.font.render(text, True, c[:3])
        if c[3] < 255:
            surf.fill((255, 255, 255, c[3]), special_flags=pygame.BLEND_RGBA_MULT)
        if surf.get_width() == 0 or surf.get_height() == 0:
            return pygame.Surface((1, 1), pygame.SRCALPHA)
        return premultiply(surf)
    return _cached(("t", font.key, id(font), text, c, spacing), make)


def _img_sprite(src, key, w, h, a, tint, fit):
    def make():
        sw, sh = src.get_size()
        if fit in ("contain", "cover", "none") and sw and sh:
            k = 1.0 if fit == "none" else (min if fit == "contain" else max)(w / sw, h / sh)
            tw, th = max(1, int(sw * k)), max(1, int(sh * k))
            out = pygame.Surface((w, h), pygame.SRCALPHA)
            out.blit(pygame.transform.smoothscale(src, (tw, th)), ((w - tw) // 2, (h - th) // 2))
        else:
            out = pygame.transform.smoothscale(src, (w, h))
        if tint is not None or a < 1.0:
            t = tint or (255, 255, 255, 255)
            out.fill((t[0], t[1], t[2], int(t[3] * a)), special_flags=pygame.BLEND_RGBA_MULT)
        return premultiply(out)
    return _cached(("i", key, w, h, a, tint, fit), make)


def _rect(x, y, w, h):
    x0, y0 = int(round(x)), int(round(y))
    return (x0, y0, int(round(x + w)) - x0, int(round(y + h)) - y0)


def _add_box(out, clip, r, radius, bg, grad, bw, bc, a):
    x, y, w, h = r
    if w <= 0 or h <= 0:
        return
    if not bg[3] and grad is None and (bw <= 0 or not bc[3]):
        return
    radius = int(min(radius, w / 2, h / 2))
    out.append(("box", r, clip, radius, bg, grad, bw, bc, a))


def build_display_list(doc, root):
    out = []
    order = []
    doc._has_transform = False
    _walk(doc, root, 1.0, out, order)
    return out, order


_layers = {}
_layer_ids = [0]
_layer_px = [0, 0]
_LAYER_BUDGET = 12_000_000  # pixels kept in each layer cache


def _shift_tree(box, dx, dy, outer, saved, first=True):
    saved.append((box, box.x, box.y, box.clip))
    box.x += dx
    box.y += dy
    c = box.clip
    if c is not None and not first and c != outer:
        box.clip = (c[0] + dx, c[1] + dy, c[2] + dx, c[3] + dy)
    for k in box.kids:
        _shift_tree(k, dx, dy, outer, saved, False)


def _mark(box, start_order, dx, dy, hitmap):
    for b in start_order:
        ox, oy = b.off
        b.off = (ox + dx, oy + dy)
        if hitmap is not None:
            h = b.hit or (b.x + ox, b.y + oy, b.w, b.h)
            b.hit = hitmap(h)


def _walk(doc, box, alpha, out, order):
    el = box.el
    v = el._computed.v if el._computed is not None else box.s
    box.off = (0.0, 0.0)
    box.hit = None
    tr = v["transform"]
    st = el._anim
    layered = st is not None and st.composited()
    if tr is None and not layered:
        _walk_inner(doc, box, alpha, out, order)
        return
    if tr is not None:
        doc._has_transform = True
        dx, dy, sx, sy, rot = tr[0].resolve(box.w), tr[1].resolve(box.h), tr[2], tr[3], tr[4]
    else:
        dx = dy = rot = 0.0
        sx = sy = 1.0
    n0 = len(order)
    if not layered and sx == 1.0 and sy == 1.0 and rot == 0.0:
        saved = []
        _shift_tree(box, dx, dy, box.clip, saved)
        try:
            _walk_inner(doc, box, alpha, out, order)
        finally:
            for b, x, y, c in saved:
                b.x, b.y, b.clip = x, y, c
        _mark(box, order[n0:], dx, dy, None)
        return

    # Composited subtree: paint once into a layer, then fade/transform it.
    box.s = v
    a = alpha * v["opacity"]
    outer = box.clip
    saved = []
    if outer is not None:
        _shift_tree(box, 0.0, 0.0, None, saved)
        for b, *_ in saved:
            if b is box or b.clip == outer:
                b.clip = None
    inner = []
    try:
        _walk_inner(doc, box, 1.0, inner, order, 1.0)
    finally:
        for b, x, y, c in saved:
            b.clip = c
    cx, cy = box.x + box.w / 2, box.y + box.h / 2
    rad = math.radians(rot)
    co, si = math.cos(rad), math.sin(rad)

    def hitmap(h):
        pts = []
        for px, py in ((h[0], h[1]), (h[0] + h[2], h[1]), (h[0], h[1] + h[3]), (h[0] + h[2], h[1] + h[3])):
            ux, uy = (px - cx) * sx, (py - cy) * sy
            pts.append((cx + dx + ux * co - uy * si, cy + dy + ux * si + uy * co))
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    _mark(box, order[n0:], dx, dy, hitmap if (sx != 1.0 or sy != 1.0 or rot) else None)
    q = int(a * 255 + 0.5)
    if not inner or q <= 0 or abs(sx) < 0.01 or abs(sy) < 0.01:
        return
    if sx == 1.0 and sy == 1.0 and rot == 0.0 and dx == 0.0 and dy == 0.0:
        # Fade a flat backdrop directly so a full-screen overlay stays cheap.
        c = inner[0]
        if c[0] == "box" and c[3] == 0 and c[5] is None and c[6] <= 0 and c[1][2] * c[1][3] >= 100_000:
            cl = c[2]
            if outer is not None:
                o = pygame.Rect(_rect(outer[0], outer[1], max(0, outer[2] - outer[0]), max(0, outer[3] - outer[1])))
                o = o if cl is None else o.clip(cl)
                cl = (o.x, o.y, o.w, o.h)
            out.append(("box", c[1], cl) + tuple(c[3:8]) + (round(c[8] * a, 3),))
            inner = inner[1:]
            if not inner:
                return
    layer = _get_layer(doc, inner)
    if layer is None:
        return
    lid, surf, lx, ly = layer
    lw, lh = surf.get_size()
    if sx == 1.0 and sy == 1.0 and rot == 0.0:
        rect = (int(round(lx + dx)), int(round(ly + dy)), lw, lh)
        key = (1.0, 1.0, 0.0)
    else:
        key = (round(sx, 3), round(sy, 3), round(rot % 360.0, 1))
        tsurf = _transformed(lid, surf, key)
        tw, th = tsurf.get_size()
        ux, uy = (lx + lw / 2 - cx) * sx, (ly + lh / 2 - cy) * sy
        mx, my = cx + dx + ux * co - uy * si, cy + dy + ux * si + uy * co
        rect = (int(round(mx - tw / 2)), int(round(my - th / 2)), tw, th)
    clip = None
    if outer is not None:
        clip = _rect(outer[0], outer[1], max(0, outer[2] - outer[0]), max(0, outer[3] - outer[1]))
    out.append(("layer", rect, clip, lid, key, q, surf))


def _get_layer(doc, inner):
    k = (id(doc),) + tuple(c[:7] if c[0] == "layer" else c for c in inner)
    hit = _layers.get(k)
    if hit is not None:
        return hit
    x0 = min(c[1][0] for c in inner)
    y0 = min(c[1][1] for c in inner)
    x1 = max(c[1][0] + c[1][2] for c in inner)
    y1 = max(c[1][1] + c[1][3] for c in inner)
    x0, y0 = max(x0, -doc.width), max(y0, -doc.height)
    x1, y1 = min(x1, 2 * doc.width), min(y1, 2 * doc.height)
    if x1 <= x0 or y1 <= y0:
        return None
    surf = pygame.Surface((x1 - x0, y1 - y0), pygame.SRCALPHA)
    surf.fill((0, 0, 0, 0))
    moved = []
    for c in inner:
        r = c[1]
        cl = c[2]
        moved.append((c[0], (r[0] - x0, r[1] - y0, r[2], r[3]),
                      None if cl is None else (cl[0] - x0, cl[1] - y0, cl[2], cl[3])) + tuple(c[3:]))
    repaint(doc, surf, moved, [surf.get_rect()])
    _layer_px[0] += (x1 - x0) * (y1 - y0)
    if len(_layers) > 64 or _layer_px[0] > _LAYER_BUDGET:
        _layers.clear()
        _tcache.clear()
        _layer_px[0] = _layer_px[1] = 0
    _layer_ids[0] += 1
    hit = _layers[k] = (_layer_ids[0], surf, x0, y0)
    return hit


_tcache = {}


def _transformed(lid, surf, key):
    if key == (1.0, 1.0, 0.0):
        return surf
    ck = (lid, key)
    hit = _tcache.get(ck)
    if hit is not None:
        return hit
    sx, sy, rot = key
    w, h = surf.get_size()
    out = surf
    if sx < 0 or sy < 0:
        out = pygame.transform.flip(out, sx < 0, sy < 0)
    ax, ay = abs(sx), abs(sy)
    if rot and abs(ax - ay) < 1e-3:
        out = pygame.transform.rotozoom(out, -rot, min(ax, 4096.0 / max(w, h)))
    else:
        if ax != 1.0 or ay != 1.0:
            out = pygame.transform.smoothscale(out, (max(1, min(4096, int(round(w * ax)))),
                                                     max(1, min(4096, int(round(h * ay))))))
        if rot:
            out = pygame.transform.rotozoom(out, -rot, 1.0)
    _layer_px[1] += out.get_width() * out.get_height()
    if len(_tcache) > 64 or _layer_px[1] > _LAYER_BUDGET:
        _tcache.clear()
        _layer_px[1] = 0
    _tcache[ck] = out
    return out


def _walk_inner(doc, box, alpha, out, order, own=None):
    el = box.el
    v = el._computed.v if el._computed is not None else box.s
    box.s = v
    a = alpha * (v["opacity"] if own is None else own)
    box.alpha = a
    if a <= 0.004:
        return
    a = round(a, 3)
    order.append(box)
    clip = None
    if box.clip is not None:
        c = box.clip
        clip = _rect(c[0], c[1], max(0, c[2] - c[0]), max(0, c[3] - c[1]))
    inner_clip = clip
    if v["overflow"] == "hidden":
        r = pygame.Rect(_rect(box.x, box.y, box.w, box.h))
        if clip is not None:
            r = r.clip(clip)
        inner_clip = (r.x, r.y, r.w, r.h)

    if v["visibility"] == "visible" and box.w > 0 and box.h > 0:
        r = _rect(box.x, box.y, box.w, box.h)
        radius = v["border-radius"].resolve(min(box.w, box.h))
        sh = v["box-shadow"]
        if sh is not None and r[2] > 0 and r[3] > 0:
            dx, dy, blur, spread, col = sh
            blur = int(min(blur, 64))
            sr = _rect(box.x + dx - spread, box.y + dy - spread, box.w + 2 * spread, box.h + 2 * spread)
            if sr[2] > 0 and sr[3] > 0:
                out.append(("shadow", (sr[0] - blur, sr[1] - blur, sr[2] + 2 * blur, sr[3] + 2 * blur),
                            clip, sr[2], sr[3], int(min(radius, sr[2] / 2, sr[3] / 2)), blur, col, a))
        bg = v["background-color"]
        img = v["background-image"]
        grad = img if img is not None and img[0] == "linear" else None
        b = box.b
        uniform = b[0] == b[1] == b[2] == b[3]
        bc = v["border-top-color"]
        tag = el.tag
        if tag == "input" and el.input_type == "range":
            _range(out, clip, box, v, a)
        else:
            if tag == "input" and el.input_type == "checkbox" and el._checked:
                bg = v["accent-color"] or (59, 130, 246, 255)
                bc = bg
            _add_box(out, clip, r, radius, bg, grad, b[0] if uniform else 0, bc, a)
            if not uniform:
                x, y, w, h = r
                t, rr, bb, ll = (int(round(k)) for k in b)
                for side, rc in (("top", (x, y, w, t)), ("right", (x + w - rr, y, rr, h)),
                                 ("bottom", (x, y + h - bb, w, bb)), ("left", (x, y, ll, h))):
                    col = v["border-" + side + "-color"]
                    if rc[2] > 0 and rc[3] > 0 and col[3]:
                        out.append(("box", rc, clip, 0, col, None, 0, col, a))
        if img is not None and img[0] == "url":
            src = doc.image(img[1])
            if src is not None and r[2] > 0 and r[3] > 0:
                out.append(("img", r, clip, img[1], a, None, "cover"))
        ix, iy = box.x + b[3] + box.p[3], box.y + b[0] + box.p[0]
        iw, ih = box.w - box.extra_w, box.h - box.extra_h
        if tag == "img":
            key = el.attrs.get("src", "")
            ir = _rect(ix, iy, iw, ih)
            if ir[2] > 0 and ir[3] > 0 and doc.image(key) is not None:
                out.append(("img", ir, clip, key, a, v["tint"], v["object-fit"]))
        elif tag in ("progress", "meter"):
            fw = iw * el.fraction
            if fw >= 0.5:
                col = v["accent-color"] or v["color"]
                _add_box(out, clip, _rect(ix, iy, fw, ih), max(0, radius - b[0]), col, None, 0, col, a)
        elif tag == "input" and el.input_type == "checkbox" and el._checked:
            out.append(("check", r, clip, a))

    for fr in box.frags:
        fx, fy, fw, fh, text, fv, font, owner = fr
        if owner._computed is not None:
            fv = owner._computed.v
        if fv["visibility"] != "visible" or not text.strip():
            continue
        x = int(round(box.x + fx))
        y = int(round(box.y + fy + (fh - font.height) / 2))
        sp = fv["letter-spacing"]
        tw, th = int(math.ceil(fw)) + 4, font.height + 2
        ts = fv["text-shadow"]
        if ts is not None:
            col = _fade(ts[4], a)
            out.append(("text", (x + int(ts[0]), y + int(ts[1]), tw, th), inner_clip, font, text, col, sp))
        col = _fade(fv["color"], a)
        if col[3]:
            out.append(("text", (x, y, tw, th), inner_clip, font, text, col, sp))
            deco = fv["text-decoration"]
            if deco != "none":
                ly = y + (font.ascent + 2 if "underline" in deco else font.height // 2)
                out.append(("box", (x, ly, int(fw), 1), inner_clip, 0, fv["color"], None, 0, col, a))

    kids = box.kids
    if len(kids) > 1 and any(k.z for k in kids):
        kids = sorted(kids, key=lambda k: k.z)
    for k in kids:
        _walk(doc, k, a, out, order)


def _range(out, clip, box, v, a):
    col = v["accent-color"] or (59, 130, 246, 255)
    track = v["background-color"] if v["background-color"][3] else (255, 255, 255, 60)
    cy = box.y + box.h / 2
    knob = min(box.h, 16)
    span = max(0.0, box.w - knob)
    f = box.el.fraction
    _add_box(out, clip, _rect(box.x, cy - 3, box.w, 6), 3, track, None, 0, track, a)
    _add_box(out, clip, _rect(box.x, cy - 3, knob / 2 + span * f, 6), 3, col, None, 0, col, a)
    _add_box(out, clip, _rect(box.x + span * f, cy - knob / 2, knob, knob), knob / 2,
             (240, 244, 250, 255), None, 0, col, a)


_fresh = [False]  # True while painting the first command of a cleared rect


def _pixels(surf):
    w, h = surf.get_size()
    return np.frombuffer(surf.get_view("0"), np.uint32).reshape(h, surf.get_pitch() // 4)[:, :w]


def _fade_into(src, srect, dst, drect, q):
    """Copy premultiplied pixels scaled by q/255, two channels per multiply."""
    k = q + (q >> 7)
    s = _pixels(src)[srect.y:srect.bottom, srect.x:srect.right]
    d = _pixels(dst)[drect.y:drect.bottom, drect.x:drect.right]
    lo = s & 0x00FF00FF
    lo *= k
    lo >>= 8
    lo &= 0x00FF00FF
    hi = s >> 8
    hi &= 0x00FF00FF
    hi *= k
    hi &= 0xFF00FF00
    np.bitwise_or(lo, hi, out=d)


def paint(doc, surf, cmd):
    kind, r = cmd[0], cmd[1]
    x, y, w, h = r
    if kind == "box":
        _, _, _, radius, bg, grad, bw, bc, a = cmd
        if radius == 0 and grad is None and bw == 0:
            c = _pm(bg, a)
            if c[3] == 255 or _fresh[0]:
                surf.fill(c, r)
            else:
                spr = _cached(("flat", w, h, c), lambda: _flat(w, h, c))
                surf.blit(spr, (x, y), special_flags=_PREMUL)
        else:
            surf.blit(_box_sprite(w, h, radius, bg, grad, bw, bc, a), (x, y), special_flags=_PREMUL)
    elif kind == "text":
        surf.blit(_text_sprite(cmd[3], cmd[4], cmd[5], cmd[6]), (x, y), special_flags=_PREMUL)
    elif kind == "layer":
        _, _, _, lid, key, q, src = cmd
        spr = _transformed(lid, src, key)
        if q < 255:
            vis = surf.get_clip().clip(r)
            if vis.w <= 0 or vis.h <= 0:
                return
            part = pygame.Rect(vis.x - x, vis.y - y, vis.w, vis.h).clip(spr.get_rect())
            if part.w <= 0 or part.h <= 0:
                return
            dst = pygame.Rect(x + part.x, y + part.y, part.w, part.h)
            if spr.get_bytesize() != 4 or surf.get_bytesize() != 4 or spr.get_masks() != surf.get_masks():
                faded = spr.subsurface(part).copy()
                faded.fill((q, q, q, q), special_flags=pygame.BLEND_RGBA_MULT)
                surf.blit(faded, dst, special_flags=_PREMUL)
            elif _fresh[0]:
                _fade_into(spr, part, surf, dst, q)
            else:
                faded = pygame.Surface(part.size, pygame.SRCALPHA, surf)
                _fade_into(spr, part, faded, faded.get_rect(), q)
                surf.blit(faded, dst, special_flags=_PREMUL)
        else:
            surf.blit(spr, (x, y), special_flags=_PREMUL)
    elif kind == "shadow":
        surf.blit(_shadow_sprite(*cmd[3:]), (x, y), special_flags=_PREMUL)
    elif kind == "img":
        src = doc.image(cmd[3])
        if src is not None:
            surf.blit(_img_sprite(src, (id(src), cmd[3]), w, h, cmd[4], cmd[5], cmd[6]), (x, y),
                      special_flags=_PREMUL)
    elif kind == "check":
        def make():
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            pts = [(w * 0.25, h * 0.52), (w * 0.43, h * 0.7), (w * 0.76, h * 0.32)]
            pygame.draw.lines(s, _pm((255, 255, 255, 255), cmd[3]), False, pts, max(2, w // 8))
            return s
        surf.blit(_cached(("ck", w, h, cmd[3]), make), (x, y), special_flags=_PREMUL)


def _flat(w, h, c):
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    s.fill(c)
    return s


def _bounds(cmd, full):
    r = pygame.Rect(cmd[1]).clip(full)
    if cmd[2] is not None:
        r = r.clip(cmd[2])
    return r


def diff(old, new, full):
    """Rectangles that differ between two display lists."""
    n_old, n_new = len(old), len(new)
    i = 0
    lim = min(n_old, n_new)
    while i < lim and old[i] == new[i]:
        i += 1
    if i == n_old == n_new:
        return []
    j = 0
    while j < lim - i and old[n_old - 1 - j] == new[n_new - 1 - j]:
        j += 1
    rects = []
    if n_old == n_new:
        for k in range(i, n_old - j):
            if old[k] != new[k]:
                rects.append(_bounds(old[k], full))
                rects.append(_bounds(new[k], full))
    else:
        rects = [_bounds(c, full) for c in old[i:n_old - j]] + [_bounds(c, full) for c in new[i:n_new - j]]
    return merge(rects, full)


def merge(rects, full):
    out = []
    for r in rects:
        if r.w <= 0 or r.h <= 0:
            continue
        r = pygame.Rect(r)
        k = 0
        while k < len(out):
            if out[k].inflate(32, 32).colliderect(r):
                r.union_ip(out.pop(k))
                k = 0
            else:
                k += 1
        out.append(r)
        if len(out) > 8:
            return [r.unionall(rects).clip(full)]
    area = sum(r.w * r.h for r in out)
    if area > full.w * full.h * 0.6:
        return [pygame.Rect(full)]
    return out


def repaint(doc, surf, cmds, rects):
    for r in rects:
        surf.set_clip(r)
        surf.fill((0, 0, 0, 0), r)
        _fresh[0] = True
        for cmd in cmds:
            cr = cmd[1]
            if cr[0] >= r.right or cr[1] >= r.bottom or cr[0] + cr[2] <= r.x or cr[1] + cr[3] <= r.y:
                continue
            if cmd[2] is not None:
                c = r.clip(cmd[2])
                if c.w <= 0 or c.h <= 0:
                    continue
                surf.set_clip(c)
                paint(doc, surf, cmd)
                surf.set_clip(r)
            else:
                paint(doc, surf, cmd)
            _fresh[0] = False
    _fresh[0] = False
    surf.set_clip(None)
