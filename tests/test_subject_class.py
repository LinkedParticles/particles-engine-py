# SPDX-FileCopyrightText: 2026 The Particles authors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure class reading in ``particles.core.subject_class``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from particles.core.schema import ExternalRef, LinkBand
from particles.core.subject_class import (
    CacheState,
    ClassCacheEntry,
    ClassOrigin,
    ClassReason,
    adopted_qids,
    is_expired,
    normalise_qid,
    plan_fetch,
    qid_of_class,
    read_class,
    truthy_p31,
)

NOW = datetime(2026, 12, 15, tzinfo=UTC)
FLOOR = 0.25


def _ref(qid: str, confidence: float = 1.0, namespace: str = "wikidata") -> ExternalRef:
    return ExternalRef(namespace=namespace, id=qid, confidence=confidence)


def _entry(
    qid: str,
    classes: tuple[str, ...] = ("Q5",),
    *,
    age_days: float = 1,
    state: CacheState = CacheState.OK,
) -> ClassCacheEntry:
    return ClassCacheEntry(
        qid=qid,
        classes=classes,
        revision_id=7,
        state=state,
        fetched_at=NOW - timedelta(days=age_days),
    )


def _statement(qid: str | None, rank: str = "normal", snaktype: str = "value") -> dict[str, Any]:
    snak: dict[str, Any] = {"snaktype": snaktype, "property": "P31"}
    if qid is not None:
        snak["datavalue"] = {"value": {"entity-type": "item", "id": qid}}
    return {"mainsnak": snak, "rank": rank}


def _read(stored: str | None, refs: list[ExternalRef], cache: dict[str, ClassCacheEntry]) -> Any:
    return read_class(stored, refs, cache, floor=FLOOR, ttl_days=90, now=NOW)


class TestIds:
    def test_normalise_accepts_bare_and_prefixed_ids(self) -> None:
        assert normalise_qid("Q42") == "Q42"
        assert normalise_qid("42") == "Q42"
        assert normalise_qid("P31") is None
        assert normalise_qid("Q") is None

    def test_qid_of_class_reads_only_wd_curies(self) -> None:
        assert qid_of_class("wd:Q5") == "Q5"
        assert qid_of_class("nmo:Coin") is None

    def test_adopted_qids_drops_links_below_the_floor_and_other_namespaces(self) -> None:
        refs = [_ref("Q1"), _ref("Q2", 0.1), _ref("Q3", namespace="numista")]
        assert adopted_qids(refs, FLOOR) == {"Q1"}


class TestTruthyP31:
    def test_statement_order_and_normal_rank(self) -> None:
        entity = {"claims": {"P31": [_statement("Q515"), _statement("Q1549591")]}}
        assert truthy_p31(entity) == ("Q515", "Q1549591")

    def test_preferred_rank_wins_and_deprecated_never_counts(self) -> None:
        entity = {
            "claims": {
                "P31": [
                    _statement("Q1", rank="deprecated"),
                    _statement("Q2"),
                    _statement("Q3", rank="preferred"),
                ]
            }
        }
        assert truthy_p31(entity) == ("Q3",)

    def test_somevalue_and_novalue_are_skipped(self) -> None:
        entity = {
            "claims": {
                "P31": [_statement(None, snaktype="somevalue"), _statement("Q5")],
            }
        }
        assert truthy_p31(entity) == ("Q5",)

    def test_no_p31_is_empty(self) -> None:
        assert truthy_p31({"claims": {}}) == ()
        assert truthy_p31({}) == ()


class TestReadClass:
    def test_no_link(self) -> None:
        reading = _read("nmo:Coin", [], {})
        assert reading.wikidata_reason == ClassReason.NO_LINK
        assert reading.effective == "nmo:Coin"
        assert reading.origin == ClassOrigin.STORED

    def test_wikidata_class_is_the_first_value(self) -> None:
        reading = _read(None, [_ref("Q42")], {"Q42": _entry("Q42", ("Q5", "Q215627"))})
        assert reading.wikidata == "wd:Q5"
        assert reading.effective == "wd:Q5"
        assert reading.origin == ClassOrigin.WIKIDATA
        assert reading.link_band == LinkBand.ASSERTED
        assert not reading.expired

    def test_stored_class_wins_and_both_match(self) -> None:
        reading = _read("schema:Person", [_ref("Q42")], {"Q42": _entry("Q42")})
        assert reading.effective == "schema:Person"
        assert reading.wikidata == "wd:Q5"
        assert reading.matches("schema:Person")
        assert reading.matches("wd:Q5")
        assert not reading.matches("wd:Q515")

    def test_bare_numeric_ref_reads_the_same_row(self) -> None:
        reading = _read(None, [_ref("42")], {"Q42": _entry("Q42")})
        assert reading.wikidata == "wd:Q5"

    def test_below_floor(self) -> None:
        reading = _read(None, [_ref("Q42", 0.1)], {"Q42": _entry("Q42")})
        assert reading.wikidata_reason == ClassReason.BELOW_FLOOR
        assert reading.effective is None

    def test_two_adopted_items_are_ambiguous(self) -> None:
        cache = {"Q1": _entry("Q1"), "Q2": _entry("Q2")}
        reading = _read(None, [_ref("Q1"), _ref("Q2", 0.6)], cache)
        assert reading.wikidata_reason == ClassReason.AMBIGUOUS

    def test_not_fetched_gone_and_no_p31(self) -> None:
        assert _read(None, [_ref("Q1")], {}).wikidata_reason == ClassReason.NOT_FETCHED
        gone = {"Q1": _entry("Q1", (), state=CacheState.GONE)}
        assert _read(None, [_ref("Q1")], gone).wikidata_reason == ClassReason.GONE
        empty = {"Q1": _entry("Q1", ())}
        assert _read(None, [_ref("Q1")], empty).wikidata_reason == ClassReason.NO_P31

    def test_an_expired_row_is_still_served(self) -> None:
        reading = _read(None, [_ref("Q1")], {"Q1": _entry("Q1", age_days=120)})
        assert reading.wikidata == "wd:Q5"
        assert reading.expired

    def test_scored_link_reads_its_band(self) -> None:
        reading = _read(None, [_ref("Q1", 0.7)], {"Q1": _entry("Q1")})
        assert reading.link_band == LinkBand.SCORED
        assert reading.link_confidence == 0.7


class TestExpiry:
    def test_ninety_days(self) -> None:
        assert not is_expired(_entry("Q1", age_days=89), ttl_days=90, now=NOW)
        assert is_expired(_entry("Q1", age_days=90), ttl_days=90, now=NOW)

    def test_zero_turns_expiry_off(self) -> None:
        assert not is_expired(_entry("Q1", age_days=10_000), ttl_days=0, now=NOW)


class TestPlanFetch:
    def test_order_is_missing_then_labels_then_expired_oldest_first(self) -> None:
        cache = {
            "Q2": _entry("Q2", age_days=200),
            "Q3": _entry("Q3", age_days=100),
            "Q4": _entry("Q4", age_days=1),
        }
        fetch, labels, expired, left = plan_fetch(
            ["Q1", "Q2", "Q3", "Q4"], cache, ["Q5"], ttl_days=90, now=NOW, cap=10
        )
        assert fetch == ["Q1", "Q2", "Q3"]
        assert labels == ["Q5"]
        assert expired == ["Q2", "Q3"]
        assert left == 0

    def test_the_cap_counts_all_three_and_discloses_the_rest(self) -> None:
        cache = {"Q2": _entry("Q2", age_days=200)}
        fetch, labels, expired, left = plan_fetch(
            ["Q1", "Q2"], cache, ["Q5", "Q6"], ttl_days=90, now=NOW, cap=2
        )
        assert fetch == ["Q1"]
        assert labels == ["Q5"]
        assert expired == []
        assert left == 2

    def test_cap_zero_fetches_nothing(self) -> None:
        fetch, labels, _expired, left = plan_fetch(["Q1"], {}, ["Q5"], ttl_days=90, now=NOW, cap=0)
        assert fetch == [] and labels == [] and left == 2
