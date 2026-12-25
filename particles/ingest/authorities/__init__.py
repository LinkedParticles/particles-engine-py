# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Subject authority registry.

Public surface: the :class:`SubjectAuthority` Protocol and its additive
:class:`ContextualRecognizer` form, the
:class:`AuthorityResolution` and :class:`RecognizeContext` types, the
:class:`AuthorityUnreachable` signal, the
registry accessors, and the built-in authority classes.
"""

from __future__ import annotations

from particles.ingest.authorities._shared import PatternAuthority
from particles.ingest.authorities.artifact import ArtifactAuthority
from particles.ingest.authorities.registry import (
    AuthorityResolution,
    AuthorityUnreachable,
    ContextualRecognizer,
    RecognizeContext,
    SubjectAuthority,
    clear_authorities,
    get_authorities,
    is_applicable,
)
from particles.ingest.authorities.wikidata import WikidataAuthority
from particles.ingest.authorities.work import WorkAuthority

__all__ = [
    "ArtifactAuthority",
    "AuthorityResolution",
    "AuthorityUnreachable",
    "ContextualRecognizer",
    "PatternAuthority",
    "RecognizeContext",
    "SubjectAuthority",
    "WikidataAuthority",
    "WorkAuthority",
    "clear_authorities",
    "get_authorities",
    "is_applicable",
]
