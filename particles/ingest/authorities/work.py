# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""The work authority: one identity per pull request and per release.

The subject gate places a change name (``#992``, ``Owner/repo#992``, a pull
request URL) or a release name (``v1.2.3``, ``repo 1.2.3``) at a repository and
hands the placement to resolution in the name's context. This authority turns
that placement into an ``ExternalRef`` in the ``work`` namespace, so every
spelling of one pull request finds the one Subject that carries it, under the
canonical name ``Owner/repo#N`` or ``Owner/repo@vX.Y.Z``.

Like the artifact authority it is a contextual recognizer only: its plain
``recognize`` answers nothing, it has no live lookup, and the resolver owns
every write. Unlike an ``artifact`` ref, a ``work`` ref is not scoped by
project, since a pull request named by its repository is the same pull request
in every project that speaks of it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from particles.core.schema import ApplicabilityClause, ExternalRef
from particles.core.work_fold import WORK_CLASSES, WORK_REF_NAMESPACE

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from particles.ingest.authorities.registry import AuthorityResolution, RecognizeContext


class WorkAuthority:
    """Recognizes the change and release names the gate placed."""

    NAMESPACE = WORK_REF_NAMESPACE
    PRIORITY = 6
    LIVE = False
    DEFAULT_LINK_CONFIDENCE = 1.0
    APPLICABILITY: list[ApplicabilityClause] = []

    def uri_for(self, external_id: str) -> str | None:
        return None

    def recognize(self, name: str) -> ExternalRef | None:
        # Never from a name alone: a bare ``#992`` names a pull request only
        # in a namespace whose repository is known.
        return None

    def recognize_in(self, name: str, context: RecognizeContext) -> ExternalRef | None:
        placement = context.work_ref
        if placement is None or context.token_class not in WORK_CLASSES:
            return None
        return ExternalRef(
            namespace=WORK_REF_NAMESPACE,
            id=placement.ref_id,
            confidence=self.DEFAULT_LINK_CONFIDENCE,
        )

    def subject_class_for(self, context: RecognizeContext) -> str | None:
        return context.work_ref.subject_class if context.work_ref else None

    def canonical_name_in(self, name: str, context: RecognizeContext) -> str:
        """The name a Subject minted for this identity carries."""
        return context.work_ref.canonical_name if context.work_ref else name.strip()

    async def resolve(
        self,
        session: AsyncSession,
        name: str,
        *,
        particle_content: str | None,
        domain: str | None,
    ) -> AuthorityResolution | None:
        return None

    async def canonical_name_for(self, session: AsyncSession, external_id: str) -> str | None:
        return None
