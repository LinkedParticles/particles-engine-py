# A 35B mixture-of-experts model on the local-model kit (2026-12-23)

**A dated snapshot, as of 2026-12-23.** `Qwen4-35B-A3B` is an open-weight model
with 3B active parameters. This page runs the local-model kit
(`scripts/local_model_kit/`) on it to learn whether it can do the model work of
an ingest: extracting claims, and checking pairs of claims for contradictions
and duplicates. With the kit's default settings it missed three of the four
extraction marks, partly because 7 of 60 extractions returned an empty list.
With JSON-schema enforcement turned off, no extraction came back empty and it
passed three of the four. Precision on the holdout suite missed the mark both
times. Both judge checks passed.

## How it was run

The model was served through OpenRouter with the host pinned to CoreWeave,
which lists the model at BF16. OpenRouter routes the same model name to hosts
at precisions from INT4 up, so an unpinned run could have mixed them. Every one
of the 234 calls reported CoreWeave as its provider. Fireworks, which served
the earlier `gpt-oss-120b` measurement, offers this model only on a dedicated
GPU.

| Item | Value |
|---|---|
| Model | `qwen/qwen4-35b-a3b`, CoreWeave through OpenRouter, BF16 as listed by the host |
| Kit | kit 1, linkedparticles 1.303.13, commit `1bf034f9b`, `general-extractor` 0.22.0 |
| Thinking | off (`reasoning_effort: none`); no call reported reasoning text |
| Output budget | 8,192 tokens, one retry at 12,288; no reply reached it |
| First run | schema enforcement on (`structured_output: auto`), 3 passes of all three measurements, 174 calls, US$0.098 |
| Second run | schema enforcement off (`structured_output: off`), 3 passes of the extractor only, 60 calls, US$0.110 |

Two things differ from a plain kit run. A wrapper added OpenRouter's
host-pinning field to each request, which the kit cannot send. The wrapper also
made the calls concurrently (up to 10 at once in the first run after its first
pass, up to 20 in the second), and the kit then scored the recorded replies.
For that reason the results files show every call as replayed, and their wall
times are not model timings. The median extraction call in the first run took
about 25 seconds.

## Results

The marks are the ones fixed for `gpt-oss-120b` before its run on 2026-11-08.
Each figure is the mean of three passes, with the range in brackets.

| Check | Mark | Schema on | Schema off | `gpt-oss-120b` |
|---|---|---|---|---|
| Seed suite, recall | at least 0.75 | 0.733 (0.600 to 0.860), fails | 0.867 (0.820 to 0.920), passes | 0.427 |
| Seed suite, precision | at least 0.75 | 0.814 (0.793 to 0.845), passes | 0.824 (0.794 to 0.858), passes | 0.490 |
| Holdout suite, recall | at least 0.70 | 0.687 (0.496 to 0.814), fails | 0.770 (0.743 to 0.805), passes | 0.687 |
| Holdout suite, precision | at least 0.75 | 0.681 (0.635 to 0.750), fails | 0.640 (0.612 to 0.663), fails | 0.749 |
| Extractions left unparsed | none | none | none | none |
| Extractions that returned no claims | no mark was set | 7 of 60 | 0 of 60 | 0 of 60 |
| Contradiction probe | at least 29 of 30 in every pass | 30, 30, 30 | not run | 30, 29, 29 |
| Co-evidential precision | at least 0.97 | 0.988 | not run | 0.983 |
| Co-evidential kappa | at least 0.85 | 0.862 (0.840 to 0.881) | not run | 0.943 |

On the calibration suite, precision was 0.617 with the schema and 0.663
without, and recall 0.689 and 0.684. Raw calibration error on the seed suite
was 0.103 and 0.096.

## The empty extractions

Seven replies in the first run were a well-formed empty list for a full
article. One of the 20 documents came back empty in two of its three passes.
None was a truncated reply or an HTTP error. One occurred in the first pass,
which made its calls one at a time, so concurrency is not the only cause.

With the schema no longer enforced, the same 60 extractions returned no empty
list. If the two settings behaved alike, a split at least this lopsided would
arise by chance about once in 80 (Fisher's exact test, two-sided p = 0.013).
The empties were clustered, four of them in one pass over one suite, so the
calls may not be independent and the figure is a guide only. The likely
explanation is that constrained decoding lets the model close the list as its
first step, but the mechanism was not tested, and only one host was measured.

The empties also account for the gain in recall. Over the documents that
returned claims, recall in the first run was already 0.894 on the seed suite
and 0.790 on the holdout suite.

**An empty list is accepted without a warning.** The extractor treats it as a
complete reply, so an ingest records the document as extracted with no claims
and does not retry it. The 2026-10 provider survey saw the same symptom from
`glm-5p3-flash`. Whether the schema was the cause there is not known.

## Why holdout precision misses

The kit counts a claim that matches no listed claim against precision, even
when it is true. Of the 183 unmatched holdout claims in the second run, a random
30 were read against their source documents. All 30 were supported. The reading
was done by the Claude session that ran the benchmark, knowing which model
wrote the claims, and not by a blind reviewer. With no unsupported claim in 30,
the true rate among the unmatched could still be as high as about 10%.

About a third of the sample stated who wrote an article, or where or when it
was published. Such claims are true and seldom useful, and a store would hold
more of them.

The defect that failed `gpt-oss-120b`, claims that do not name their subject,
is rare here. In the first run, 4 of 1,069 claims opened with a pronoun, against
64 of 860 for `gpt-oss-120b`.

## Against the default model

`claude-sonnet-5-5` read the same 20 documents once at the same extractor
version on 2026-12-20. Pooled over the documents:

| | Recall | Precision | Cost per extraction call |
|---|---:|---:|---:|
| `Qwen4-35B-A3B`, schema off, three passes | 0.772 | 0.707 | US$0.0018 |
| `claude-sonnet-5-5`, one reading | 0.721 | 0.816 | US$0.037 |

One reading has no run-to-run range, so the comparison is indicative. The Qwen
price is what OpenRouter charged for this host on this date.

## What this decides

- **No default changes.** The model misses one mark, and the three suites hold
  20 short, clean documents. Long transcripts and working notes, which make up
  much of a real store, were not measured.
- **Turn schema enforcement off for this model.** Set
  `structured_output: off` on its `llm.providers` entry.
- **An ingest should not accept an empty extraction silently.** That holds for
  any model, and is recorded as an open decision.

Results: `local-model-kit-qwen4-35b-a3b-2026-12-23.json` (schema on) and
`local-model-kit-qwen4-35b-a3b-noschema-2026-12-23.json` (schema off), beside
this page.
