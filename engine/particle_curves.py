"""Vectorised evaluation of user-supplied particle lifetime curves.

Curves are plain Python callables taking a 0..1 lifetime ratio, e.g.
``lambda t: 0.2 * (1.0 - t)``.  Most are simple arithmetic and therefore work
unchanged when handed a whole NumPy array of ratios, which lets the particle
system evaluate every live particle in one call instead of one call each.

Curves that cannot take an array — anything branching on ``t``, calling
``math.*``, or indexing a lookup table — raise or return the wrong shape.  Those
fall back to the per-particle loop, so behaviour is identical either way; only
the speed differs.  Nothing here approximates or resamples a curve.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

__all__ = ["eval_scalar_curve", "eval_color_curve", "eval_velocity_curve"]


class CurveNotVectorizable(Exception):
    """Raised internally when a curve cannot be evaluated on an array."""


def _as_column(value, n: int) -> np.ndarray:
    """Broadcast a scalar or length-n sequence to an (n,) float32 array."""
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float32)
    if arr.shape == (n,):
        return arr
    raise CurveNotVectorizable(f"unexpected component shape {arr.shape}")


def eval_scalar_curve(fn: Callable, t: np.ndarray) -> Optional[np.ndarray]:
    """Evaluate a float curve over ``t``; None if it is not vectorizable."""
    n = t.shape[0]
    try:
        out = fn(t)
    except Exception:
        return None
    try:
        arr = np.asarray(out, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float32)
    if arr.shape == (n,):
        return arr
    return None


def eval_color_curve(fn: Callable, t: np.ndarray) -> Optional[np.ndarray]:
    """Evaluate a colour curve over ``t`` into an (n, 4) float32 array.

    Handles curves that return a tuple whose components are each either a
    scalar or a per-particle array, which is what an expression like
    ``lambda t: (1.0, 1.0 - t, 0.0, 1.0 - t)`` produces for array input.
    Values above 1.0 are treated as 0-255 and normalised, matching the
    per-particle path.
    """
    n = t.shape[0]
    try:
        out = fn(t)
    except Exception:
        return None

    try:
        if isinstance(out, (tuple, list)):
            comps = list(out)
            if len(comps) < 3:
                return None
            channels = [_as_column(c, n) for c in comps[:4]]
            if len(channels) == 3:
                channels.append(np.ones(n, dtype=np.float32))
            rgba = np.stack(channels, axis=1)
        else:
            arr = np.asarray(out, dtype=np.float32)
            if arr.shape == (n, 4):
                rgba = arr.astype(np.float32, copy=True)
            elif arr.shape == (n, 3):
                rgba = np.concatenate(
                    [arr, np.ones((n, 1), dtype=np.float32)], axis=1)
            elif arr.shape in ((3,), (4,)):
                rgba = np.empty((n, 4), dtype=np.float32)
                rgba[:, :arr.shape[0]] = arr
                if arr.shape[0] == 3:
                    rgba[:, 3] = 1.0
            else:
                return None
    except CurveNotVectorizable:
        return None
    except Exception:
        return None

    # Match the scalar path: a channel over 1.0 means the curve is in 0-255.
    # The max() probe is one pass and no allocation; curves are almost always
    # already normalised, so the comparison arrays below are rarely built.
    rgb = rgba[:, :3]
    if float(rgb.max()) > 1.0:
        rows = (rgb > 1.0).any(axis=1)
        rgb[rows] /= 255.0
        alpha = rgba[:, 3]
        if float(alpha.max()) > 1.0:
            alpha[alpha > 1.0] /= 255.0
    return rgba


def eval_velocity_curve(fn: Callable, t: np.ndarray, width: int = 3) -> Optional[tuple]:
    """Evaluate a velocity curve over ``t``.

    Returns ``('speed', (n,) array)`` when the curve yields a magnitude, or
    ``('vector', (n, width) array)`` when it yields a direction vector, or None
    if it is not vectorizable.  ``width`` is 2 for the 2D emitter, 3 for 3D.
    """
    n = t.shape[0]
    try:
        out = fn(t)
    except Exception:
        return None

    if isinstance(out, (tuple, list)):
        try:
            comps = [_as_column(c, n) for c in out[:width]]
        except Exception:
            return None
        if len(comps) != width:
            return None
        return 'vector', np.stack(comps, axis=1)

    try:
        arr = np.asarray(out, dtype=np.float32)
    except Exception:
        return None

    if arr.ndim == 0:
        return 'speed', np.full(n, float(arr), dtype=np.float32)
    if arr.shape == (n,):
        return 'speed', arr
    if arr.shape == (n, width):
        return 'vector', arr
    if arr.shape == (width,):
        return 'vector', np.broadcast_to(arr, (n, width)).astype(np.float32, copy=True)
    return None
