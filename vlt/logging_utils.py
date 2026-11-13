"""Logging helpers for VLT.

By convention a library must not configure the root logger for its users
(https://docs.python.org/3/howto/logging.html#library-config) — ``vlt``
only attaches a :class:`~logging.NullHandler` at import time.  That keeps
``vlt`` silent inside larger applications, but it also means the many
``logger.info(...)`` / ``logger.exception(...)`` calls throughout the toolkit
are invisible when you drive the library directly from a plain script.

This module bridges that gap with a single opt-in entry point:

* Call :func:`setup_logging` to route the ``vlt`` logger to stderr.
* Or set ``VLT_LOG_LEVEL=INFO`` (or ``DEBUG`` / ``WARNING`` / ...) in the
  environment and logging is configured automatically on ``import vlt`` —
  no code change needed.

Both paths attach a handler to the ``vlt`` logger specifically (not the root
logger), so enabling VLT logs never turns on noisy third-party logging.
"""

from __future__ import annotations

import logging
import os

_DEFAULT_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Sentinel handler so repeated setup_logging() calls replace, rather than stack,
# the VLT stream handler (which would otherwise duplicate every log line).
_VLT_HANDLER_ATTR = "_vlt_stream_handler"


def setup_logging(
    level: int | str = logging.INFO,
    *,
    fmt: str = _DEFAULT_FORMAT,
) -> logging.Logger:
    """Make VLT's own log messages visible on stderr.

    Attaches a single :class:`~logging.StreamHandler` to the ``vlt`` logger
    and sets its level.  Safe to call more than once — the previously attached
    VLT handler is replaced, so log lines are never duplicated.  Only the
    ``vlt`` logger is touched, so third-party libraries stay quiet.

    Args:
        level: Logging level, as a ``logging`` constant (``logging.DEBUG``) or
            its name (``"DEBUG"``, ``"info"``, ...).  Case-insensitive.
        fmt: :mod:`logging` format string for the handler.

    Returns:
        The configured ``vlt`` logger.

    Example:
        >>> import vlt
        >>> vlt.setup_logging("INFO")   # now extraction progress is visible
    """
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    logger = logging.getLogger("vlt")

    # Drop any handler a previous setup_logging() installed so calling this
    # repeatedly (e.g. once per script run in a notebook) doesn't duplicate
    # every line.
    for handler in list(logger.handlers):
        if getattr(handler, _VLT_HANDLER_ATTR, False):
            logger.removeHandler(handler)

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(fmt))
    setattr(handler, _VLT_HANDLER_ATTR, True)
    logger.addHandler(handler)

    logger.setLevel(level)
    # Leave propagation on (the default) so records still reach the root logger
    # — this is what pytest's caplog and application-level root handlers rely
    # on.  To avoid printing each line twice when the root logger is *also*
    # configured with a handler (e.g. the CLI, or an app that called
    # basicConfig), tear our handler back down via remove_logging() first.
    return logger


def remove_logging() -> None:
    """Remove the stream handler installed by :func:`setup_logging`.

    Leaves the ``vlt`` logger with only its :class:`~logging.NullHandler`, so
    VLT log records flow solely through whatever the surrounding application
    (or the CLI) has configured on the root logger — no duplicate lines.
    """
    logger = logging.getLogger("vlt")
    for handler in list(logger.handlers):
        if getattr(handler, _VLT_HANDLER_ATTR, False):
            logger.removeHandler(handler)


# Level applied on import when VLT_LOG_LEVEL is not set.
_DEFAULT_LEVEL = "INFO"

# Values of VLT_LOG_LEVEL that disable logging entirely (case-insensitive),
# leaving only the NullHandler so the library stays silent.
_OFF_VALUES = {"none", "off", "silent", "disable", "disabled", "0"}


def configure_from_env() -> logging.Logger | None:
    """Configure VLT logging on ``import vlt``.

    VLT logs are on by default at ``INFO``.  ``VLT_LOG_LEVEL`` overrides the
    level (``DEBUG``, ``WARNING``, ...), and setting it to ``none``/``off``/``0``
    disables logging entirely (only the NullHandler remains, so the library is
    silent — the convention for embedding VLT in a larger application).

    Returns the configured logger, or ``None`` when logging was disabled.
    """
    level_name = os.environ.get("VLT_LOG_LEVEL", _DEFAULT_LEVEL)
    if level_name.strip().lower() in _OFF_VALUES:
        return None
    return setup_logging(level_name)
