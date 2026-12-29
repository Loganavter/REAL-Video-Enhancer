"""Lifetime-safe subscriptions to process-wide Qt singleton signals.

A bound method connected to a long-lived signal (``ThemeManager.theme_changed``,
``UiScale.scale_changed``, ``UiMetrics.changed``) pins the receiver's Python
wrapper: PySide6's connection holds the callable, the bound method holds the
wrapper, and the wrapper holds the C++ QObject alive. Every construction then
leaks one live widget until a later garbage collection walks the dead wrappers
and aborts (measured on Windows CI as an intermittent 0xc0000374 heap corruption
inside ``pytestqt.plugin._process_events``; the toolkit measured +580 live Qt
wrappers per 20 rich ``Text`` constructions with the same pattern on 2026-12-26).

``connect_weak_slot`` holds only a ``weakref.ref`` to the receiver and drops the
signal connection when the receiver's C++ object emits ``destroyed``.
"""

from __future__ import annotations

import warnings
import weakref
from typing import Any, Callable

__all__ = ["connect_weak_slot"]


def _is_valid(obj: Any) -> bool:
    """False when *obj*'s C++ half has already been deleted."""
    try:
        import shiboken6
    except Exception:
        return True
    try:
        return bool(shiboken6.isValid(obj))
    except Exception:
        return False


def connect_weak_slot(
    signal: Any,
    receiver: Any,
    method_name: str,
    *,
    connection_type: Any = None,
    extra_disconnects: tuple[Callable[[], None], ...] = (),
) -> Any:
    """Subscribe ``receiver.method_name`` to *signal* without pinning *receiver*.

    *signal* is any Qt bound signal on a long-lived singleton; *receiver* must be
    a QObject (or weakref-able object) exposing a ``destroyed`` signal, so the
    connection can be removed when the C++ object dies. Optional positional and
    keyword arguments of the signal are forwarded to the method.

    ``connection_type`` (a ``Qt.ConnectionType`` value) is passed to
    ``signal.connect`` when given. ``extra_disconnects`` will be called once the
    receiver is destroyed, for callers that need to detach additional state.

    Returns the connection object produced by ``signal.connect`` (or ``None``
    when the receiver was already dead). The returned object and the closure
    slot hold no strong reference to *receiver*.
    """
    if not _is_valid(receiver):
        return None
    receiver_ref = weakref.ref(receiver)
    destroyed = getattr(receiver, "destroyed", None)
    if destroyed is None:
        # No lifetime hook: connecting a bound method here would pin the receiver
        # forever. Callers with an application-lifetime object connect directly.
        raise TypeError("connect_weak_slot requires a receiver with a 'destroyed' signal")

    connected = True

    def _slot(*args: Any, **kwargs: Any) -> None:
        target = receiver_ref()
        if target is None or not _is_valid(target):
            return
        try:
            getattr(target, method_name)(*args, **kwargs)
        except (RuntimeError, SystemError):
            # A queued emission can arrive after the C++ object was deleted.
            _disconnect()

    def _disconnect() -> None:
        nonlocal connected
        if not connected:
            return
        connected = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                signal.disconnect(connection)
            except (RuntimeError, TypeError, SystemError):
                pass
        for detach in extra_disconnects:
            try:
                detach()
            except (RuntimeError, TypeError, SystemError):
                pass

    try:
        if connection_type is None:
            connection = signal.connect(_slot)
        else:
            connection = signal.connect(_slot, connection_type)
    except (RuntimeError, TypeError):
        connected = False
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        try:
            destroyed.connect(_disconnect)
        except (RuntimeError, TypeError):
            _disconnect()
    return connection
