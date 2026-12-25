# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Route one particle through the rungs above the §6.6 ladder (D2).

The two write paths, the extract pass and ``reconcile_and_insert`` (the
assertion and interchange-import path), decide what to do with a particle by
the same rungs in the same order:

1. **Off the conflict surface** (DOCUMENT_META; non-asserted):
   insert ACTIVE without conflict-checking.
2. **Exact duplicate of an ACTIVE claim**: append this source's
   provenance to the claim already held.
3. **Twin of a judgment-retired claim or an open hold**: hold the
   re-assertion for review, or absorb it into the open hold.
4. **No live conflict**, including a conflict an earlier candidate of this pass
   already retired: insert ACTIVE.
5. **Otherwise** the §6.6 ladder against the conflict.

"Duplicate" must mean one thing on both paths, so the order lives
here once. :func:`route_particle` is pure: each path gathers its own indexes
and conflict, calls it, and applies the route.
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from enum import Enum

from particles.core.schema import Particle
from particles.core.stance import STANCE_HOLDER_KEY
from particles.core.told import TOLD_PROPERTY_KEYS
from particles.extraction.polarity import POLARITY_KEY, is_non_asserted
from particles.extraction.scope import SCOPE_KEY, is_excluded_document_meta
from particles.ingest.duplicate_suppression import DuplicateIndex, is_pending_hold


class Route(Enum):
    """What a write path does with one particle."""

    UNCHECKED = "unchecked"
    """Off the conflict surface: insert ACTIVE."""
    SUPPRESS = "suppress"
    """Append provenance to the ACTIVE twin."""
    RETIRED_TWIN = "retired_twin"
    """Hold or absorb against the retired twin or open hold."""
    CARRY = "carry"
    """Record the source on the explicitly retracted claim; mint nothing."""
    INSERT = "insert"
    """No live conflict: insert ACTIVE."""
    LADDER = "ladder"
    """Run the §6.6 ladder against the conflict."""


#: Every property that decides whether, or against what, a claim is arbitrated:
#: the scope and polarity that keep it off the conflict surface, the stance
#: holder that pairs it only with the same holder's claims and splits its
#: duplicate and retraction keys, and the told keys that name its teller. An
#: untrusted import keeps each only as the bundle's claim. A key a pairing rule
#: starts to read is added here (``tests/test_arbitration_property_keys.py``).
ARBITRATION_PROPERTY_KEYS: tuple[str, ...] = (
    SCOPE_KEY,
    POLARITY_KEY,
    STANCE_HOLDER_KEY,
    *TOLD_PROPERTY_KEYS,
)


def skips_conflict_resolution(properties: dict[str, object] | None) -> bool:
    """True for particles §6.6 conflict resolution must ignore.

    Two off-the-conflict-surface classes share the same treatment, kept out of
    the candidate set and written straight to ACTIVE without conflict-checking:

    * **DOCUMENT_META**: claims about a document's own apparatus,
      not about the world.
    * **non-asserted** (cap. 1): a document's rejected / superseded /
      deferred / counterfactual prose (``polarity`` DECLINED / HYPOTHETICAL). A
      rejected alternative must not manufacture an ``INCONSISTENCY`` against the
      chosen decision.

    Both stay stored and ACTIVE (label, never delete); the query / lint / export
    layers apply the visibility exclusion.
    """
    return is_excluded_document_meta(properties) or is_non_asserted(properties)


def route_particle(
    particle: Particle,
    *,
    duplicates: DuplicateIndex,
    retired_values: DuplicateIndex,
    conflict: Particle | None,
    retired_ids: AbstractSet[str],
    retraction: Particle | None = None,
    retraction_covers: bool = False,
    retraction_hold: Particle | None = None,
) -> tuple[Route, Particle | None]:
    """Pick the rung that handles ``particle``, and the particle it acts on.

    Args:
        particle: The candidate to route.
        duplicates: ACTIVE claims by identity key. Pass an empty
            index when suppression is disabled.
        retired_values: Judgment-retired claims and open holds by the same key.
            Pass an empty index when the quarantine is disabled.
        conflict: The §6.6 conflict candidate, or ``None`` when there is none
            or the search has not run yet.
        retired_ids: Ids retired earlier in this pass. A conflict
            among them is no longer live.
        retraction: The explicitly retracted claim ``particle`` restates under
            text and holder, or ``None``.
        retraction_covers: Whether that retraction's scope covers the
            candidate, as the caller read it.
        retraction_hold: An open hold of the candidate's text and holder,
            whatever its subjects, consulted only when ``retraction`` is set:
            a text already held for review keeps landing on its hold (§4).

    Returns:
        The route, with its target: the ACTIVE twin for ``SUPPRESS``, the
        retired twin for ``RETIRED_TWIN``, the retracted claim for ``CARRY``,
        the conflict for ``LADDER``, and
        ``None`` for ``UNCHECKED`` and ``INSERT``.
    """
    if skips_conflict_resolution(particle.properties):
        return Route.UNCHECKED, None
    duplicate_of = duplicates.find(particle)
    if duplicate_of is not None:
        return Route.SUPPRESS, duplicate_of
    retired_twin = retired_values.find(particle)
    # an open hold first, so a text already held for review keeps
    # landing on its hold; then an explicit retraction that covers the copy;
    # then the judgment-retired twin. A retraction the scope does not cover
    # holds the candidate under the text-and-holder key (§3).
    if retired_twin is not None and is_pending_hold(retired_twin):
        return Route.RETIRED_TWIN, retired_twin
    if retraction is not None:
        if retraction_hold is not None:
            return Route.RETIRED_TWIN, retraction_hold
        return (Route.CARRY if retraction_covers else Route.RETIRED_TWIN), retraction
    if retired_twin is not None:
        return Route.RETIRED_TWIN, retired_twin
    if conflict is None or conflict.id in retired_ids:
        return Route.INSERT, None
    return Route.LADDER, conflict
