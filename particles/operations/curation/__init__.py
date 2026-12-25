# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Curation surface — the curation queue + session model.

A finite, leverage-ranked worklist that **unions the existing read diagnostics**
(lint, ``links suggest``, ``corpus links suggest``, the contested digest,
``quality``) into one ``CurationCard`` list — composition only, **no new
detection logic**. The session is finite by design ("today's N") so curation
stays a habit, not an infinite backlog.

Since the expensive *collection* half is persisted (a
``curation_snapshots`` cache row, built nightly by the cycle or on a
cold read) and only the cheap *session* half runs per request, so the queue is
served in well under a second on a store where building it fresh took minutes.

Public surface:
    build_curation_queue   — the ranked, finite, snooze-filtered queue + staleness stamp
    get_curation_card      — one open card by key, every belief briefed
    apply_gesture          — dispatch a card's gesture onto an existing write op
    BeliefRevision         — the operator's replacement belief for the supersede gesture
    rebuild_curation_snapshot — force a store-wide rebuild of the collection
    CurationQueueResult    — the queue plus its staleness stamp
    QueueReach             — how the reach rule divided the open cards
    QueueSource            — snapshot (default) vs live collection
    CurationCard, CardKind — the normalized card shape
    DuplicateVerdict       — the advisory LLM same-claim verdict on a duplicate card
    register_projection_hook — wire the projection-blocking signal
    DemotionRuling, load_rulings, record_demotion_ruling, rulings_path
                           — demotion rulings kept as labelled benchmark pairs
    curation_precision     — queue precision over a window, read from the gesture log
    summarise_precision    — the pure function behind it, over plain values
"""

from __future__ import annotations

from .cards import CardKind, CurationCard, DuplicateVerdict
from .leverage import register_projection_hook
from .precision import curation_precision, render_precision_lines, summarise_precision
from .reach import QueueReach
from .rulings import DemotionRuling, load_rulings, record_demotion_ruling, rulings_path
from .session import (
    BeliefRevision,
    apply_gesture,
    build_curation_queue,
    dismiss_source_card,
    gather_abstraction_accept,
    get_curation_card,
    rebuild_curation_snapshot,
)
from .snapshot import CurationQueueResult, QueueSource

__all__ = [
    "build_curation_queue",
    "dismiss_source_card",
    "gather_abstraction_accept",
    "get_curation_card",
    "rebuild_curation_snapshot",
    "apply_gesture",
    "BeliefRevision",
    "CurationCard",
    "CardKind",
    "CurationQueueResult",
    "DemotionRuling",
    "DuplicateVerdict",
    "QueueReach",
    "QueueSource",
    "load_rulings",
    "record_demotion_ruling",
    "register_projection_hook",
    "rulings_path",
    "curation_precision",
    "render_precision_lines",
    "summarise_precision",
]
