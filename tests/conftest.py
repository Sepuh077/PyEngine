"""Pytest fixtures shared across the suite."""
from __future__ import annotations

import os

import pytest

from tests import window_support


def pytest_configure(config):
    # Games started by tests in subprocesses must not wait on the splash screen.
    os.environ["PYENGINE_SPLASH"] = "0"
    config.addinivalue_line(
        "markers",
        "window: opens a real OpenGL window (runs by default; skips only if "
        "window creation fails or PYENGINE_SKIP_WINDOW_TESTS=1; "
        "PYENGINE_REQUIRE_WINDOW_TESTS=1 turns those skips into failures)",
    )
    if window_support.window_tests_required() and window_support._skip_requested():
        raise pytest.UsageError(
            "PYENGINE_REQUIRE_WINDOW_TESTS and PYENGINE_SKIP_WINDOW_TESTS are both set. "
            "Unset one of them."
        )


def _open_window(kind):
    """Generator behind the window fixtures."""
    # Clear dummy SDL video driver / dead pygame state from earlier tests
    window_support.prepare_for_gl_window()
    window_support.require_display()
    make = getattr(window_support, f"make_window{kind.lower()}")
    try:
        win = make()
    except Exception as e:
        window_support.safe_close(None)
        window_support.skip_or_fail(f"cannot create Window{kind}: {type(e).__name__}: {e}")
    try:
        yield win
    finally:
        window_support.safe_close(win)


@pytest.fixture
def window3d():
    """Yield a small Window3D. Attempts to open a real window; skips only on failure."""
    yield from _open_window("3D")


@pytest.fixture
def window2d():
    """Yield a small Window2D. Attempts to open a real window; skips only on failure."""
    yield from _open_window("2D")
