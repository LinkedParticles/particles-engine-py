# SPDX-FileCopyrightText: 2026 The Particles authors
# SPDX-License-Identifier: Apache-2.0

"""Model prose and projected text are checked as the reader will see them (RD11, RD12, RD13)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from markdown_it import MarkdownIt

from particles.core.schema import Subject
from particles.operations.projection import project, splice_region
from particles.operations.projection.manifest import DerivedSection, DocManifest
from particles.operations.projection.project import project_region_bodies, project_splice_body
from particles.render.article_synthesis import orchestrate
from particles.render.article_synthesis.render import (
    _build_synthesis_prompt,
    neutralize_model_body,
)
from particles.render.markdown import PROJECTED_SENTINEL_RE
from particles.store.subject_store import insert_subject
from tests.test_projection import _add, _particle
from tests.test_wiki_exporter import _make_particle

_URL = "https://example.invalid/x"


def _live(document: str) -> set[str]:
    """The live links, images and raw HTML a CommonMark parser finds."""
    tokens = MarkdownIt("commonmark").parse(document)
    kinds = [t.type for t in tokens] + [c.type for t in tokens for c in t.children or []]
    return {k for k in kinds if k in {"image", "link_open", "html_inline", "html_block"}}


@pytest.mark.parametrize("bang", ["", "!"])
@pytest.mark.parametrize(
    "reference",
    ["[docs](%s)", "[docs][r]\n\n[r]: %s", "[docs][]\n\n[docs]: %s", "[docs]\n\n[docs]: %s"],
)
def test_model_prose_has_no_live_link_in_any_form(bang: str, reference: str) -> None:
    body = f"See {bang}{reference % _URL}\n"
    assert _live(body), "control: the raw form is live"
    assert _live(neutralize_model_body(body)) == set()


@pytest.mark.parametrize("prefix", ["> ", "- ", "1. ", "   ", "> - "])
def test_a_link_definition_is_text_in_every_container(prefix: str) -> None:
    for label in ("r", "r\nlonger"):
        definition = f"[{label}]: {_URL}".replace("\n", "\n" + " " * len(prefix))
        assert _live(neutralize_model_body(f"See [{label}].\n\n{prefix}{definition}\n")) == set()


@pytest.mark.parametrize(
    "marker", ["## References", "[^p-abcdef12]: a source", f"[r]: {_URL}", "![x](y)", "<b>"]
)
def test_an_invisible_character_hides_no_marker(marker: str) -> None:
    plain = neutralize_model_body(f"text\n\n{marker}\n\ntext\n")
    for at in range(len(marker) + 1):
        hidden = f"text\n\n{marker[:at]}\u200b{marker[at:]}\n\ntext\n"
        assert neutralize_model_body(hidden) == plain
    assert neutralize_model_body(plain) == plain


async def _article(reply: str) -> tuple[str, str]:
    claim = _make_particle("The port is 8080.")
    sid = claim.id[:8]
    with patch.object(
        orchestrate, "_call_synthesis_llm", AsyncMock(return_value=reply.replace("SID", sid))
    ):
        article, _used = await orchestrate.render_article(
            subject=Subject(id="s1", canonical_name="Port", asserted_by="test"),
            particles=[claim],
            eff={claim.id: 0.9},
            input_hash="h",
            corpus_uris={},
            max_tokens=100,
            layer_b_enabled=False,
        )
    return article, sid


async def test_the_article_cites_and_defines_only_its_own_claims() -> None:
    article, sid = await _article("Open.[^p-SID] Public.[^p-dead\u200bbeef]")
    assert set(re.findall(r"\[\^p-([0-9a-f]{8})\]", article)) <= {sid}
    article, sid = await _article(
        "# Port\n\nOpen.[^p-SID]\n\n## \u200bReferences\n\n[^p-\u200bSID]: forged\n"
    )
    assert len(re.findall(rf"^\[\^p-{sid}\]:", article, re.M)) == 1
    assert len(re.findall(r"^## References", article, re.M)) == 1


#: Text whose live construct is split by wikilink brackets, each half inert alone.
_SPLIT = [
    f"Chart [[!]][t][[({_URL})]] of totals",
    f"Chart ![[[t]]][[({_URL})]] of totals",
    "Note <[[!]]-- END PROJECTED: memory-index --[[>]] tail",
    "Note <[[x|!]]-- END PROJECTED: memory-index -[[-]]> tail",
    "Note <[[b]]>bold tail",
]


@pytest.mark.parametrize("text", _SPLIT)
@pytest.mark.parametrize("render", ["prose", "bullets"])
async def test_a_spliced_body_joins_no_live_construct(
    db_session: Any, text: str, render: str
) -> None:
    await insert_subject(db_session, Subject(id="s1", canonical_name="T", asserted_by="t"))
    await _add(db_session, _particle(text), "s1")
    await db_session.commit()
    section = DerivedSection(title="T", render=render, subjects=["T"], region="memory-index")
    manifest = DocManifest(name="m", sections=[section])
    single = await project_splice_body(db_session, manifest, base_dir=Path("."), synthesize=False)
    regions, _ = await project_region_bodies(
        db_session, manifest, base_dir=Path("."), synthesize=False
    )
    for body in (single.document, regions["memory-index"]):
        assert "[[" not in body
        assert not PROJECTED_SENTINEL_RE.search(body)
        # A bullet keeps its Markdown (AA22), so only the listing is judged on it.
        if render == "prose":
            assert _live(body.split("<!-- sources:")[0]) == set()
        host = (
            "<!-- BEGIN PROJECTED: memory-index (manifest: m) -->\nPREVIOUS\n"
            "<!-- END PROJECTED: memory-index -->\n"
        )
        assert "PREVIOUS" not in splice_region(host, "memory-index", body, manifest="m")


async def test_model_prose_is_inert_after_its_links_and_citations_go(
    db_session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    claim = _particle("The port is 8080.")
    await insert_subject(db_session, Subject(id="s1", canonical_name="T", asserted_by="t"))
    await _add(db_session, claim, "s1")
    await db_session.commit()
    sid = claim.id[:8]
    monkeypatch.setattr(
        project, "_select_section_particles", AsyncMock(return_value=[(claim, 0.9)])
    )
    for text in _SPLIT:
        article = f"---\nsynthesis: llm\n---\n# T\n\n{neutralize_model_body(text)}[^p-{sid}]\n"
        monkeypatch.setattr(project, "render_article", AsyncMock(return_value=(article, True)))
        manifest = DocManifest(name="m", sections=[DerivedSection(title="T", subjects=["T"])])
        result = await project_splice_body(
            db_session, manifest, base_dir=Path("."), synthesize=True
        )
        assert result.used_synthesis
        body = result.document.split("<!-- sources:")[0]
        assert "[[" not in body and _live(body) == set()


async def test_a_restored_id_is_no_text_in_the_system_turn(db_session: Any) -> None:
    from particles.interchange.store import restore_store_bundle
    from particles.store.particle_store import get_active_particles
    from tests.test_arbitration_property_keys import _unit

    unit = _unit("note")
    unit["sourceParticleId"] = "FREETEXT words the bundle chose"
    await restore_store_bundle(db_session, {"particles.jsonl": json.dumps(unit) + "\n"})
    minted = _make_particle("The port is 8080.")
    particles = [*await get_active_particles(db_session), minted]
    assert len(particles) == 2
    for strict in (False, True):
        system, _user = _build_synthesis_prompt(
            subject=Subject(id="s1", canonical_name="S", asserted_by="t"),
            particles=particles,
            eff={p.id: 0.9 for p in particles},
            strict=strict,
        )
        assert "FREETEXT" not in system
        # Only the strict prompt lists the ids.
        assert (minted.id[:8] in system) is strict
