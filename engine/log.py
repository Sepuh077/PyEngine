"""Central logging helpers for PyEngine.

Silent ``except Exception: pass`` blocks should log at DEBUG (or WARNING for
unexpected failures) via ``get_logger()`` or ``log_ignored()`` so developers
can enable diagnostics with the environment variable::

    PYENGINE_LOG_LEVEL=DEBUG python main.py

or from code::

    import logging
    logging.basicConfig(level=logging.DEBUG)
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Optional, Set

_LOGGER_NAME = "pyengine"
_ENV_LEVEL = "PYENGINE_LOG_LEVEL"
_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
# Upper bound on remembered contexts, in case a caller builds dynamic names.
_MAX_IGNORED_CONTEXTS = 1000

_root = logging.getLogger(_LOGGER_NAME)
_ignored_logger = logging.getLogger(f"{_LOGGER_NAME}.ignored")
_ignored_seen: Set[str] = set()


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a child logger under the ``pyengine`` namespace."""
    if name:
        return logging.getLogger(f"{_LOGGER_NAME}.{name}")
    return logging.getLogger(_LOGGER_NAME)


def log_exception(logger: logging.Logger, msg: str, *args, level: int = logging.DEBUG) -> None:
    """Log the active exception with traceback at the given level."""
    logger.log(level, msg, *args, exc_info=True)


def log_ignored(context: str) -> None:
    """Record a swallowed exception at DEBUG level, with its traceback.

    Call it from inside an ``except`` block instead of ``pass``. Each
    ``context`` is logged once per process, so use a fixed string such as
    ``"editor.undo.restore attribute"``. Costs one level check when DEBUG
    logging is off. Never raises, and never logs at ERROR, which
    ``engine.testing`` would treat as a failed run.
    """
    if not _ignored_logger.isEnabledFor(logging.DEBUG):
        return
    try:
        if context in _ignored_seen or len(_ignored_seen) >= _MAX_IGNORED_CONTEXTS:
            return
        _ignored_seen.add(context)
        exc_info = sys.exc_info()
        _ignored_logger.debug(
            "Ignored error in %s (reported once): %r", context, exc_info[1],
            exc_info=exc_info if exc_info[0] is not None else None,
        )
    except Exception:
        # Diagnostics must not break the best-effort code that calls this.
        return


def _reset_ignored() -> None:
    """Forget which contexts were already reported (for tests)."""
    _ignored_seen.clear()


class _EnvHandler(logging.Handler):
    """Writes to the current stderr unless another handler already does."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = sys.stderr
            if stream is None:
                return
            if _root.propagate:
                for other in logging.getLogger().handlers:
                    if record.levelno >= other.level and not isinstance(other, logging.NullHandler):
                        return
            stream.write(self.format(record) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)


def _configure_from_env(value: Optional[str] = None) -> Optional[int]:
    """Apply ``PYENGINE_LOG_LEVEL`` to the ``pyengine`` logger. Returns the level or None."""
    raw = os.environ.get(_ENV_LEVEL, "") if value is None else value
    name = raw.strip().upper()
    if not name:
        return None
    level = _LEVELS.get(name)
    if level is None:
        _root.warning("Ignoring %s=%r. Valid values: DEBUG, INFO, WARNING, ERROR, CRITICAL.",
                      _ENV_LEVEL, raw)
        return None
    _root.setLevel(level)
    if not any(isinstance(h, _EnvHandler) for h in _root.handlers):
        handler = _EnvHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        _root.addHandler(handler)
    return level


_configure_from_env()
