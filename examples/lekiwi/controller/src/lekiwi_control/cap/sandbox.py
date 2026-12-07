"""Runs the model's programs: one namespace for the whole run (variables survive between turns),
`print` captured per program, a wall-clock limit and a stop flag checked on every line.

This guards against accidents (an endless loop, a stray `open()`), not against an attacker: the
model writes the code for our own robot. Robot motion is only reachable through the tools, which
go through the executor and the backend's gates.
"""

from __future__ import annotations

import builtins
import linecache
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

ALLOWED_IMPORTS = frozenset({"math", "random", "json", "time", "itertools", "collections", "statistics",
                             "numpy"})
_BLOCKED_BUILTINS = frozenset({"open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit",
                               "help", "globals", "locals", "vars", "memoryview", "__import__"})


class ProgramAborted(BaseException):
    """Ends a program from outside (time limit, stop, mission over). BaseException so that the
    program's own `except Exception:` cannot swallow it."""


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import {name!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_IMPORTS))})")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


class Sandbox:
    def __init__(self, tools: dict[str, Callable[..., Any]], extra: dict[str, Any] | None = None) -> None:
        safe = {k: v for k, v in vars(builtins).items() if k not in _BLOCKED_BUILTINS and not k.startswith("_")}
        safe["__import__"] = _safe_import
        safe["__build_class__"] = builtins.__build_class__
        self.namespace: dict[str, Any] = {"__builtins__": safe, "__name__": "cap_program"}
        self.namespace.update(extra or {})
        self._tools = dict(tools)
        self.namespace.update(self._tools)
        self.abort_reason: str | None = None
        self._out: list[str] = []

    def abort(self, reason: str) -> None:
        """Ask the running program to stop at its next line or tool call."""
        self.abort_reason = reason

    def check(self) -> None:
        if self.abort_reason is not None:
            raise ProgramAborted(self.abort_reason)

    def run(self, code: str, label: str, timeout_s: float) -> tuple[str, str]:
        """Run `code` (blocking; call from a worker thread). Returns (stdout, stderr)."""
        self.abort_reason = None
        self._out = []
        deadline = time.monotonic() + timeout_s

        def _print(*args: Any, sep: str = " ", end: str = "\n", **_: Any) -> None:
            self._out.append(sep.join(str(a) for a in args) + end)

        self.namespace["print"] = _print
        self.namespace.update(self._tools)  # in case the last program overwrote a tool name
        linecache.cache[label] = (len(code), None, code.splitlines(True), label)  # source lines in tracebacks

        def tracer(frame: Any, event: str, arg: Any) -> Any:
            if self.abort_reason is None and time.monotonic() > deadline:
                self.abort_reason = f"program time limit ({timeout_s:.0f} s) reached"
            if self.abort_reason is not None and frame.f_code.co_filename == label:
                raise ProgramAborted(self.abort_reason)
            return tracer if frame.f_code.co_filename == label else None

        err = ""
        try:
            compiled = compile(code, label, "exec")
        except SyntaxError as exc:
            return "", f"SyntaxError: {exc.msg} (line {exc.lineno})\n{(exc.text or '').rstrip()}\n"
        sys.settrace(tracer)
        try:
            exec(compiled, self.namespace)  # noqa: S102 - the point of code-as-policy
        except ProgramAborted as exc:
            err = f"ProgramAborted: {exc}\n"
        except Exception:
            err = _format_tb(label)
        finally:
            sys.settrace(None)
        return "".join(self._out), err


def _format_tb(label: str) -> str:
    """Traceback limited to the program's own lines (no controller internals)."""
    etype, value, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename == label]
    out = "Traceback (most recent call last):\n"
    out += "".join(f'  {label}, line {f.lineno}, in {f.name}\n    {f.line or ""}\n' for f in frames)
    out += "".join(traceback.format_exception_only(etype, value))
    return out
