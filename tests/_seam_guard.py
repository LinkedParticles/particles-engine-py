# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Catch a test that leaves a ``particles`` module function replaced.

A patched seam that is never restored changes every later test on the same
xdist worker, and the failure shows up far from its cause. The 2026-12 case was
a fixture that patched ``pipeline._has_contradiction_signal`` with
``unittest.mock.patch`` around its ``yield`` while the test re-patched it with
``monkeypatch``. The two undo stacks unwound in the wrong order and left a
scripted mock installed, so the contradiction probe in later tests never
reached the model (in about four of six full parallel runs).

:class:`SeamGuard` records each function a ``particles`` module defines, the
first time the module is seen, and after a test's teardown reports any of those
module attributes that no longer hold the function, putting the function back.
Only functions whose ``__module__`` is the module itself are recorded, so a
re-exported name or a mock present at recording time is never the baseline.

What it does not cover:

- a module first imported during the test that leaks a patch on it (it is
  recorded at the next setup, with the mock already in place);
- class attributes and module singletons that are not functions;
- a fixture wider than function scope that patches a ``particles`` function:
  the guard would report it at the first test's teardown and put the function
  back. Patch per test instead. None does today;
- ``importlib.reload`` of a ``particles`` module, which rebinds every function
  and would be reported as a leak. No test reloads one today.
"""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from typing import Any

_PREFIX = "particles"


@dataclass
class SeamGuard:
    """The recorded functions of every ``particles`` module seen so far."""

    _seen: set[str] = field(default_factory=set)
    # (module name, the module's ``__dict__``, attribute, function): one flat
    # list, so the per-test check is a single pass with no per-module lookups.
    _slots: list[tuple[str, dict[str, Any], str, types.FunctionType]] = field(default_factory=list)

    def record(self) -> None:
        """Record the functions of every ``particles`` module not seen before."""
        for name, module in list(sys.modules.items()):
            if name in self._seen or module is None:
                continue
            if name != _PREFIX and not name.startswith(_PREFIX + "."):
                continue
            self._seen.add(name)
            namespace = vars(module)
            for attr, value in list(namespace.items()):
                if isinstance(value, types.FunctionType) and value.__module__ == name:
                    self._slots.append((name, namespace, attr, value))

    def restore_leaks(self) -> list[str]:
        """Name every recorded attribute no longer holding its function, and restore it."""
        leaked: list[str] = []
        for name, namespace, attr, function in self._slots:
            current = namespace.get(attr, function)
            if current is not function:
                leaked.append(f"{name}.{attr} (left as {type(current).__name__})")
                namespace[attr] = function
        return leaked
