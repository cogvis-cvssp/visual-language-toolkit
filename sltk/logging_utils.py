"""Logging helpers for SLTK.

By convention a library must not configure the root logger for its users
(https://docs.python.org/3/howto/logging.html#library-config) — ``sltk``
only attaches a :class:`~logging.NullHandler` at import time.  That keeps
``sltk`` silent inside larger applications, but it also means the many
``logger.info(...)`` / ``logger.exception(...)`` calls throughout the toolkit
are invisible when you drive the library directly from a plain script.

This module bridges that gap with a single opt-in entry point:

* Call :func:`setup_logging` to route the ``sltk`` logger to stderr.
* Or set ``SLTK_LOG_LEVEL=INFO`` (or ``DEBUG`` / ``WARNING`` / ...) in the
  environment and logging is configured automatically on ``import sltk`` —
  no code change needed.

Both paths attach a handler to the ``sltk`` logger specifically (not the root
logger), so enabling SLTK logs never turns on noisy third-party logging.
"""

from __future__ import annotations

import logging
import os

_DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Sentinel handler so repeated setup_logging() calls replace, rather than stack,
# the SLTK stream handler (which would otherwise duplicate every log line).
_SLTK_HANDLER_ATTR = "_sltk_stream_handler"


def setup_logging(
    level: int | str = logging.INFO,
    *,
    fmt: str = _DEFAULT_FORMAT,
) -> logging.Logger:
    """Make SLTK's own log messages visible on stderr.

    Attaches a single :class:`~logging.StreamHandler` to the ``sltk`` logger
    and sets its level.  Safe to call more than once — the previously attached
    SLTK handler is replaced, so log lines are never duplicated.  Only the
    ``sltk`` logger is touched, so third-party libraries stay quiet.

    Args:
        level: Logging level, as a ``logging`` constant (``logging.DEBUG``) or
            its name (``"DEBUG"``, ``"info"``, ...).  Case-insensitive.
        fmt: :mod:`logging` format string for the handler.

    Returns:
        The configured ``sltk`` logger.

    Example:
        >>> import sltk
        >>> sltk.setup_logging("INFO")   # now extraction progress is visible
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger("sltk")

    # Drop any handler a previous setup_logging() installed so calling this
    # repeatedly (e.g. once per script run in a notebook) doesn't duplicate
    # every line.
    for handler in list(logger.handlers):
        if getattr(handler, _SLTK_HANDLER_ATTR, False):
            logger.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt))
    setattr(handler, _SLTK_HANDLER_ATTR, True)
    logger.addHandler(handler)

    logger.setLevel(level)
    # Don't also bubble up to the root logger's handlers (if the application
    # configured any); that would print each SLTK line twice.
    logger.propagate = False

    return logger


def configure_from_env() -> logging.Logger | None:
    """Configure SLTK logging from ``SLTK_LOG_LEVEL`` if it is set.

    Called once at ``import sltk``.  Returns the configured logger, or ``None``
    when the environment variable is unset (leaving the default NullHandler in
    place so the library stays silent).
    """
    level_name = os.environ.get("SLTK_LOG_LEVEL")
    if not level_name:
        return None
    return setup_logging(level_name)
