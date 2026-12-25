# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Similar-particle candidate pairs: the pure decide step two passes share.

The contradiction lint (``lint/contradictions.py``, L-SEM-01) and ``links
suggest`` (``links_suggest.py``) both look for near-neighbour pairs
under the same candidacy rules, then do different things with them: the lint
probes each pair for a contradiction, the suggester proposes it as a
co-evidential link. This module holds those rules once, as a function over
plain values, so the caller gathers (candidates, co-evidential components,
recorded pairs) and this decides (D2).

A pair is a candidate when:

* its cosine similarity is at or above the threshold (scale);
* at least one side is in scope, when a scope is given;
* it is not already linked CO_EVIDENTIAL, transitively (§6.10);
* it is not in the caller's ``exclude`` set;
* both sides have the same stance holder;
* it is not a generic paired with an instance claim: "most mammals
  bear live young" and "the platypus lays eggs" are not an adjudicable pair,
  since an exception does not falsify "most", so the lint never probes them
  and ``links suggest`` never offers them as co-evidential. The rule is
  :func:`~particles.core.conflict_resolution.is_generic_instance_pair`, the
  §6.6 guard, applied here once for every caller. The audit and census
  contradiction probes reach it through the lint.

A caller may also ask for cross-source pairs first: within each
scope tier, pairs whose two sides share no SOURCE corpus entry precede pairs
from one entry. Order only; no pair is dropped.

Per-particle eligibility (truth-apt, asserted) is
:func:`is_pair_eligible`, which each caller applies while gathering, because
the lint narrows it further (DOCUMENT_META). ``links suggest``
enumerates once over every eligible claim, whatever its Subjects.
The similarity pass needs numpy, which ``core/`` does not import, so this
lives beside the operations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, overload

import numpy as np

from particles.core.conflict_resolution import is_generic_instance_pair
from particles.core.schema import Particle, ProvenanceRefType, is_truth_apt
from particles.core.stance import stance_holder
from particles.extraction.polarity import is_non_asserted
from particles.operations._scope import pair_scope_tier


@dataclass(frozen=True)
class CandidatePair:
    """One similar-particle pair that passed every candidacy rule.

    ``a`` precedes ``b`` in the caller's candidate sequence.
    """

    #: Scope tier: 0 both sides in scope (or no scope), 1 one side.
    tier: int
    #: Cosine similarity on the ``[0, 1]`` scale.
    similarity: float
    a: Particle
    b: Particle
    #: Both sides cite at least one SOURCE corpus entry in common: the two
    #: claims came out of one note, not two.
    same_source: bool = False


def source_entry_ids(p: Particle) -> frozenset[str]:
    """The corpus entries ``p`` was extracted from (its SOURCE provenance refs)."""
    return frozenset(
        r.corpus_entry_id
        for r in p.provenance
        if r.type == ProvenanceRefType.SOURCE and r.corpus_entry_id
    )


def is_pair_eligible(p: Particle) -> bool:
    """True when ``p`` may appear in a candidate pair at all.

    Only truth-apt particles share a truth that can be corroborated or
    contradicted, and non-asserted prose (a rejected, deferred or
    counterfactual claim) is off the factual surface.
    """
    return is_truth_apt(p) and not is_non_asserted(p.properties)


class CandidatePairs(list[CandidatePair]):
    """The pairs :func:`enumerate_candidate_pairs` found, in probe order.

    ``truncated`` is ``True`` when the scan stopped at ``max_hits``, so pairs
    past it were never looked at.
    """

    truncated: bool = False


class PairTable(Sequence[CandidatePair]):
    """Candidate pairs in probe order, held as arrays (one row per pair).

    Reads as a sequence of :class:`CandidatePair`, and builds each pair when it
    is asked for. A store of 110,000 claims can have nine million candidate
    pairs under a scope; as objects those are several gigabytes, as rows about
    150 MB. A caller that needs a few thousand of them reads the columns to
    choose, then indexes the ones it chose.
    """

    def __init__(
        self,
        candidates: Sequence[tuple[Particle, Any]],
        i: np.ndarray[Any, np.dtype[np.int32]],
        j: np.ndarray[Any, np.dtype[np.int32]],
        similarity: np.ndarray[Any, np.dtype[np.float64]],
        tier: np.ndarray[Any, np.dtype[np.int8]],
        same_source: np.ndarray[Any, np.dtype[np.bool_]],
        *,
        truncated: bool = False,
    ) -> None:
        #: The caller's candidate sequence; ``i`` and ``j`` index it, ``i < j``.
        self.candidates = candidates
        self.i = i
        self.j = j
        #: Cosine similarity on the ``[0, 1]`` scale.
        self.similarity = similarity
        #: Scope tier, as :attr:`CandidatePair.tier`.
        self.tier = tier
        self.same_source = same_source
        #: ``True`` when the scan stopped at ``max_hits``.
        self.truncated = truncated

    @classmethod
    def empty(cls, candidates: Sequence[tuple[Particle, Any]] = ()) -> PairTable:
        """A table with no rows."""
        return cls(
            candidates,
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.bool_),
        )

    def __len__(self) -> int:
        return len(self.i)

    @overload
    def __getitem__(self, index: int) -> CandidatePair: ...
    @overload
    def __getitem__(self, index: slice) -> list[CandidatePair]: ...
    def __getitem__(self, index: int | slice) -> CandidatePair | list[CandidatePair]:
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(len(self)))]
        return CandidatePair(
            int(self.tier[index]),
            float(self.similarity[index]),
            self.candidates[int(self.i[index])][0],
            self.candidates[int(self.j[index])][0],
            bool(self.same_source[index]),
        )

    def take(self, rows: np.ndarray[Any, Any]) -> PairTable:
        """The table of ``rows`` (a boolean mask or row numbers), in the order given."""
        return PairTable(
            self.candidates,
            self.i[rows],
            self.j[rows],
            self.similarity[rows],
            self.tier[rows],
            self.same_source[rows],
            truncated=self.truncated,
        )

    def side_in(self, ids: AbstractSet[str]) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """For each row, whether either side's id is in ``ids``."""
        if not ids or not len(self):
            return np.zeros(len(self), dtype=np.bool_)
        member = np.fromiter(
            (p.id in ids for p, _ in self.candidates), dtype=np.bool_, count=len(self.candidates)
        )
        return np.asarray(member[self.i] | member[self.j], dtype=np.bool_)


def enumerate_candidate_pairs(
    candidates: Sequence[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]],
    *,
    threshold: float,
    linked: Mapping[str, AbstractSet[str]],
    exclude: AbstractSet[frozenset[str]] = frozenset(),
    scope: frozenset[str] | None = None,
    cross_source_first: bool = False,
    decline: Callable[[Particle, Particle], bool] | None = None,
    reached: AbstractSet[str] = frozenset(),
    max_hits: int | None = None,
) -> CandidatePairs:
    """Every candidate pair among ``candidates``, in probe order.

    Args:
        candidates: ``(particle, embedding)`` pairs, already filtered for
            per-particle eligibility.
        threshold: Similarity floor, inclusive.
        linked: Particle id → its CO_EVIDENTIAL component, as
            :func:`~particles.core.equivalence.co_evidential_components`
            returns. An id that is absent is a singleton.
        exclude: Unordered id pairs to drop, e.g. contradictions already
            recorded.
        scope: Harvest scope. When set, a pair needs at least one
            side in it, and the tier records how many.
        cross_source_first: Within each scope tier, order the pairs from two
            different corpus entries before the pairs from one.
        decline: Asked last of a pair past every other rule, in place of the
            generic-versus-instance rule; ``True`` drops the pair. The
            contradiction census passes its ladder's deterministic rungs here,
            which include that rule; ``None`` applies the rule
            alone.
        reached: Claims a session reached. Under a scope, a
            pair with neither side in it is admitted when both sides are
            reached, at tier 2, after every pair the scope admits. Without a
            scope every pair is admitted already and this changes nothing.
        max_hits: Stop the similarity scan once it has found this many pairs
            at or above ``threshold``, before any other rule, and mark the
            result ``truncated``. ``None`` scans every row.

    Returns:
        The pairs ordered by tier, then (when ``cross_source_first``) cross-source
        before same-source, then similarity (highest first), then the two ids as
        a deterministic tie-break. With no scope and no source
        ordering the order is pure similarity.
    """
    table = enumerate_pair_table(
        candidates,
        threshold=threshold,
        linked=linked,
        exclude=exclude,
        scope=scope,
        cross_source_first=cross_source_first,
        decline=decline,
        reached=reached,
        max_hits=max_hits,
    )
    pairs = CandidatePairs(table)
    pairs.truncated = table.truncated
    return pairs


def enumerate_pair_table(
    candidates: Sequence[tuple[Particle, np.ndarray[Any, np.dtype[np.float32]]]],
    *,
    threshold: float,
    linked: Mapping[str, AbstractSet[str]],
    exclude: AbstractSet[frozenset[str]] = frozenset(),
    scope: frozenset[str] | None = None,
    cross_source_first: bool = False,
    decline: Callable[[Particle, Particle], bool] | None = None,
    reached: AbstractSet[str] = frozenset(),
    max_hits: int | None = None,
) -> PairTable:
    """:func:`enumerate_candidate_pairs` as a :class:`PairTable`: same pairs, same order.

    For a caller whose candidate set can run to millions of pairs, of which it
    acts on a capped few (the contradiction census). No pair object is kept.
    """
    if len(candidates) < 2:
        return PairTable.empty(candidates)

    # Row-normalise once so cosine reduces to a dot product. The stored vectors
    # are already unit-norm; normalise defensively, mirroring ``_find_conflict``.
    emb_matrix: np.ndarray[Any, np.dtype[np.float32]] = np.asarray(
        [emb for _, emb in candidates], dtype=np.float32
    )
    emb_matrix = emb_matrix / (np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-10)

    sources = [source_entry_ids(p) for p, _ in candidates]
    truncated = False
    chunks: list[tuple[np.ndarray[Any, Any], ...]] = []
    rules = _PairRules(linked, exclude, scope, decline, reached)
    n = len(candidates)
    # With a scope, a pair needs a side in it, or both sides reached, so no
    # row past the last such particle can open one: the scan stops there. A
    # caller that orders those particles first scans only their rows.
    rows = n
    if scope is not None:
        rows = max(
            (k + 1 for k, (p, _) in enumerate(candidates) if p.id in scope or p.id in reached),
            default=0,
        )
    # Under a scope, a hit with no side in it and not both sides reached is
    # dropped by the tier rule below. On a large store those are nearly all of
    # the hits, so they are masked out per block, before any object is made.
    admit_one: np.ndarray[Any, np.dtype[np.bool_]] | None = None
    admit_both: np.ndarray[Any, np.dtype[np.bool_]] | None = None
    if scope is not None:
        admit_one = np.fromiter((p.id in scope for p, _ in candidates), dtype=np.bool_, count=n)
        admit_both = np.fromiter((p.id in reached for p, _ in candidates), dtype=np.bool_, count=n)
    seen = 0
    for hit_i, hit_j, hit_sim in _similar_blocks(emb_matrix, threshold, rows):
        if max_hits is not None and len(hit_i) and seen + len(hit_i) >= max_hits:
            keep = max(max_hits - seen, 1)
            hit_i, hit_j, hit_sim = hit_i[:keep], hit_j[:keep], hit_sim[:keep]
            truncated = True
        seen += len(hit_i)
        if admit_one is not None and admit_both is not None:
            admitted = admit_one[hit_i] | admit_one[hit_j] | (admit_both[hit_i] & admit_both[hit_j])
            hit_i, hit_j, hit_sim = hit_i[admitted], hit_j[admitted], hit_sim[admitted]
        # One block's survivors are picked in plain lists, then kept as rows.
        kept: list[int] = []
        tiers: list[int] = []
        same: list[bool] = []
        for k, (i, j) in enumerate(zip(hit_i.tolist(), hit_j.tolist(), strict=True)):
            tier = _pair_tier(candidates[i][0], candidates[j][0], rules)
            if tier is None:
                continue
            kept.append(k)
            tiers.append(tier)
            same.append(not sources[i].isdisjoint(sources[j]))
        if kept:
            rows_kept = np.asarray(kept, dtype=np.intp)
            chunks.append(
                (
                    hit_i[rows_kept].astype(np.int32),
                    hit_j[rows_kept].astype(np.int32),
                    hit_sim[rows_kept],
                    np.asarray(tiers, dtype=np.int8),
                    np.asarray(same, dtype=np.bool_),
                )
            )
        if truncated:
            break

    if not chunks:
        table = PairTable.empty(candidates)
        table.truncated = truncated
        return table
    col_i, col_j, col_sim, col_tier, col_same = (
        np.concatenate([chunk[k] for chunk in chunks]) for k in range(5)
    )
    del chunks
    # Probe order: tier, then (when asked) cross-source before same-source,
    # then similarity, highest first, then the two ids. ``np.lexsort`` reads
    # its keys last to first; an id's rank among the sorted ids stands in for
    # the id itself.
    _, id_rank = np.unique(np.asarray([p.id for p, _ in candidates]), return_inverse=True)
    source_key = col_same if cross_source_first else np.zeros(len(col_same), dtype=np.bool_)
    order = np.lexsort((id_rank[col_j], id_rank[col_i], -col_sim, source_key, col_tier))
    return PairTable(
        candidates,
        col_i[order],
        col_j[order],
        col_sim[order],
        col_tier[order],
        col_same[order],
        truncated=truncated,
    )


@dataclass(frozen=True)
class _PairRules:
    """The caller's candidacy inputs, read once per hit by :func:`_pair_tier`."""

    linked: Mapping[str, AbstractSet[str]]
    exclude: AbstractSet[frozenset[str]]
    scope: frozenset[str] | None
    decline: Callable[[Particle, Particle], bool] | None
    reached: AbstractSet[str]


def _pair_tier(p_a: Particle, p_b: Particle, rules: _PairRules) -> int | None:
    """The pair's scope tier when it passes every candidacy rule, else ``None``."""
    component = rules.linked.get(p_a.id, frozenset())
    tier = pair_scope_tier(rules.scope, p_a.id, p_b.id)
    if tier > 1 and not (p_a.id in rules.reached and p_b.id in rules.reached):
        return None
    # A particle's co-evidential group always includes itself.
    if p_b.id == p_a.id or p_b.id in component:
        return None
    if frozenset((p_a.id, p_b.id)) in rules.exclude:
        return None
    # A stance pairs only with a same-holder stance, never with its
    # target or another holder's stance. Two non-stances
    # both read None and pass through.
    if stance_holder(p_a) != stance_holder(p_b):
        return None
    # A generic and an instance claim are not an adjudicable pair.
    # Read last, so only pairs past every cheaper rule
    # pay the detector. A caller's ``decline`` takes its place.
    if rules.decline is not None:
        if rules.decline(p_a, p_b):
            return None
    elif is_generic_instance_pair(p_a, p_b):
        return None
    return tier


#: Rows per block of the similarity scan: a block of 512 rows against 100,000
#: unit vectors is about 200 MB of float32, well under the engine's memory.
_BLOCK_ROWS = 512


def _similar_blocks(
    emb_matrix: np.ndarray[Any, np.dtype[np.float32]],
    threshold: float,
    rows: int,
) -> Iterator[
    tuple[
        np.ndarray[Any, np.dtype[np.intp]],
        np.ndarray[Any, np.dtype[np.intp]],
        np.ndarray[Any, np.dtype[np.float64]],
    ]
]:
    """Each block's ``(i, j, cosine)`` arrays, for cosines at or above ``threshold``.

    Every hit has ``i < j`` and ``i < rows``.

    The rows go in blocks against every later row, one matrix product each, so
    a store-wide scan is a few hundred products rather than one per particle.
    The hits are found on the flattened block: a two-dimensional
    ``np.nonzero`` over the same block costs over ten times as much. The cosine
    is clamped to the normative ``[0, 1]`` scale (the vectorized analogue of
    ``embeddings.cosine_similarity``). Ordered by ``i``, then ``j``.

    One block's hits are yielded at a time, as arrays, and the caller reads
    them before the next block is computed. The scan never holds every hit at
    once: at a threshold of 0.60 a store of 110,000 claims has some 20 million
    hits, which as one list of tuples is about 3 GB.
    """
    n = emb_matrix.shape[0]
    for start in range(0, min(rows, n - 1), _BLOCK_ROWS):
        stop = min(start + _BLOCK_ROWS, rows, n - 1)
        block = emb_matrix[start:stop] @ emb_matrix[start:].T
        if threshold <= 0.0:
            block = np.clip(block, 0.0, 1.0)
        flat = np.flatnonzero(block >= threshold)
        hit_rows, hit_cols = np.divmod(flat, block.shape[1])
        # The upper triangle (j > i) visits each unordered pair exactly once.
        upper = hit_cols > hit_rows
        sims = np.clip(block.ravel()[flat[upper]], 0.0, 1.0).astype(np.float64)
        yield start + hit_rows[upper], start + hit_cols[upper], sims
