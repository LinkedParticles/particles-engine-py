# Qwen4 Max on the local-model kit (2026-12-23)

**A dated snapshot, as of 2026-12-23.** `Qwen4 Max` is the hosted flagship of
the family whose 35B model is measured on
[its own page](local-model-kit-qwen4-35b-a3b-2026-12-23.md). This page asks
whether the larger model does the model work of an ingest better. As a judge of
claim pairs it does: it made no false link on the duplicate set and no error on
the contradiction set. As an extractor it does not. It writes about a third
more claims than the 35B model for a small gain in recall, misses both
precision marks, and costs about as much per document as `claude-sonnet-5-5`.

## How it was run

| Item | Value |
|---|---|
| Model | `qwen/qwen4-max`, Alibaba through OpenRouter, the only provider listed |
| Kit | kit 1, linkedparticles 1.303.13, `general-extractor` 0.22.0 |
| Thinking | off (`reasoning_effort: none`); no call reported reasoning text |
| Extractor | schema enforcement off, 3 passes of 20 documents, 64 calls, US$2.04 |
| Judges | schema enforcement on, 3 passes, US$0.28 |

The settings match the 35B model's better extraction run and its judge run.
Whether this model returns empty lists with the schema enforced was not
measured. As on the 35B page, a wrapper pinned the host and made the calls
concurrently, and the kit scored the recorded replies, so the wall times in the
results files are not model timings.

**A first judge run was discarded.** OpenRouter limits a new account to 20
requests a minute on this model, and most of the judge calls were refused. The
kit scores a refused call as an unanswered pair, which gave false results
(16 of 30 on one probe pass). The missing calls were made again at a paced rate.
Replies already received were kept, and a refused call is never recorded, so
every figure below rests on answered calls.

## Results

The marks are the ones fixed on 2026-11-08. Each figure is the mean of three
passes, with the range in brackets.

| Check | Mark | Qwen4 Max | `Qwen4-35B-A3B` |
|---|---|---|---|
| Seed suite, recall | at least 0.75 | 0.860 (0.860 in each pass), passes | 0.867 |
| Seed suite, precision | at least 0.75 | 0.628 (0.616 to 0.637), fails | 0.824 |
| Holdout suite, recall | at least 0.70 | 0.791 (0.752 to 0.814), passes | 0.770 |
| Holdout suite, precision | at least 0.75 | 0.530 (0.500 to 0.552), fails | 0.640 |
| Extractions that returned no claims | no mark was set | 0 of 60 | 0 of 60 |
| Contradiction probe | at least 29 of 30 in every pass | 30, 30, 30 | 30, 30, 30 |
| Co-evidential precision | at least 0.97 | 1.000 | 0.988 |
| Co-evidential recall | no mark was set | 0.972 (0.958 to 0.983) | 0.934 |
| Co-evidential kappa | at least 0.85 | 0.949 (0.925 to 0.969) | 0.862 |

The 35B column takes the extractor from its schema-off run and the judges from
its schema-on run. On the calibration suite Qwen4 Max reached precision 0.541
and recall 0.729. Raw calibration error on the seed suite was 0.240 against
0.096. That measure counts an unmatched claim as wrong, so it moves with
precision.

Four extractions reached the 8,192-token budget and were retried at 12,288. In
two of them the retry held fewer claims than the cut reply, and the extractor
kept the longer one, as it is designed to.

## Pooled, with the default model

| | Recall | Precision | Claims per pass | Cost per document |
|---|---:|---:|---:|---:|
| Qwen4 Max, three passes | 0.802 | 0.567 | 494 | US$0.034 |
| `Qwen4-35B-A3B`, three passes | 0.772 | 0.707 | 375 | US$0.0018 |
| `claude-sonnet-5-5`, one reading (2026-12-20) | 0.721 | 0.816 | 272 | US$0.037 |

Costs are those charged on the date of each run, per extraction reading, with
retries included. The Sonnet row is a single reading and has no run-to-run
range.

## What the unmatched claims are

The kit counts a true claim that matches no listed claim against precision. A
random 30 of the 302 unmatched holdout claims were read against their sources
by the Claude session that ran the benchmark, not by a blind reviewer. Of the
30, 29 were supported. The other restated an essayist's opinion as a general
fact, at a stated confidence of 0.5.

The low precision is therefore mostly surplus detail rather than invention. The
model splits one sentence into several claims, states what a text presupposes
("Account books written by Josiah Penhallow survive"), and records page
furniture such as a copyright notice. Every extra claim is stored, embedded and
compared with others, so the surplus has a cost even when it is true.

## What this decides

- **Qwen4 Max is not a candidate extractor at this price.** It costs about 19
  times the 35B model for three points of recall, and about what the default
  model costs at lower precision.
- **It is a strong judge.** On these fixtures it is level with the hosted
  judges the kit cites. The 35B model also clears every judge mark, at a small
  fraction of the price.
- **No default changes.**

Results: `local-model-kit-qwen4-max-extractor-2026-12-23.json` and
`local-model-kit-qwen4-max-judges-2026-12-23.json`, beside this page.
