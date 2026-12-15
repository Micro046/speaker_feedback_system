# PRISM evaluation update

The three development recordings improved in runtime and screen coverage. The main remaining risks are missed short screens, text recognition, and long processing times for browser demonstrations. The [protocol](README.md) describes the reference labels, model settings and recording sources. The [original results](RESULTS.md) include detector evaluation and the frame-split caveats.

## Paired development runs

One complete run per configuration on an Apple M1 Pro. Elapsed seconds include the analysis and original PDF generation, excluding downloads and interpreter startup. The new rehearsal guides were regenerated separately for these recordings. Speech and vision overlap. Times are observations under varying host load, without repeat-run uncertainty.

| Recording | Video length | Baseline | Adaptive | Speedup |
|---|---:|---:|---:|---:|
| Schoolwiki | 244.8 s | 1617.5 s | 670.0 s | 2.41x |
| Emily Johnston | 198.2 s | 661.3 s | 212.2 s | 3.12x |
| Erik Hanberg | 129.0 s | 250.4 s | 43.2 s | 5.80x |

Each event can match one reference event within one second. Schoolwiki counts reported changes between screens. Emily counts the start and end of visible projections. Comparing across these two tasks as a pooled F1 would obscure the different reference definitions.

| Recording and version | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Schoolwiki baseline | 14 | 9 | 13 | 60.9% | 51.9% | 56.0% |
| Schoolwiki adaptive | 23 | 0 | 4 | 100% | 85.2% | 92.0% |
| Emily baseline | 6 | 4 | 2 | 60.0% | 75.0% | 66.7% |
| Emily adaptive | 8 | 0 | 0 | 100% | 100% | 100% |

Schoolwiki missed changes at 89.28, 159.52, 162.40 and 204.40 seconds. Six of eight incoming screens shorter than two seconds were detected. The Schoolwiki OCR sample of 324 reference words had 9.57% word error in both runs. Character error went from 9.99% to 10.03%. There is no evidence of an overall OCR accuracy gain here.

The two runs of each video yielded the same ASR words and timestamps. We score the reference screen at each word midpoint against the reference identity of the selected crop. This measures assignment conditional on ASR output, without testing whether the words were transcribed correctly.

| Recording | Correct visible words, baseline | Correct visible words, adaptive | Assignment precision, baseline to adaptive |
|---|---:|---:|---:|
| Schoolwiki | 442/511 | 465/511 | 96.5% to 99.8% |
| Emily | 76/85 | 82/85 | 100% to 96.5% |

Erik had no slides. All 343 words remained off-screen in the adaptive run. Emily gained six correct visible assignments and three incorrect assignments. Her opening title at 7.50–15.75 seconds has no presenter speech after the configured 24.64-second start. The automatic report draws its spoken examples from timed ASR words.

## Isolated regression check

The first adaptive Schoolwiki pass matched 24 changes. A later fused-word filter caused a complete 89.50–101.75 second interval to disappear when the second OCR read was empty. A subsequent fallback removes suspicious long tokens and retains other high-confidence words. Run `PYTHONPATH=src .venv/bin/python evaluation/replay_ocr_gaps.py` on the saved timed run to repeat the check.

Replaying the two uncovered candidate regions with an empty second read recovered only the 89.50-second interval. Holding every other prediction fixed gives 24/27 matches and zero extras, or 94.1% F1. This is a diagnostic projection. The timed result remains 92.0%. The earlier passes and [gap replay](results/adaptive/schoolwiki_gap_replay.json) are archived separately.

## Additional recordings

The visibility samples were recorded before processing. Screen coverage counts a sample when any proposed screen interval spans its timestamp. It does not establish correct content, OCR, screen identity or transition boundaries.

**Entity Explosion.** The 270.0-second browser demo took 1,615.0 seconds including 1,316.3 seconds in slide extraction. It returned 48 intervals covering 52/54 positive samples (96.3%). Both misses were in the biodiversity sequence at 187.5 and 202.5 seconds. With no negative samples on this recording, specificity cannot be estimated. Of 734 ASR words, 722 were assigned to a screen, with no reference for assignment correctness.

The timed run logged 109 HTTP attempts, 22 successes and 87 rate-limit responses. Of 48 content intervals, 26 were withheld before inference, four passed source checks, four failed source checks, one abstained and 13 requests failed after retries. The original visual fallback combined request errors and abstentions. Of 43 visual intervals, 13 had a review and 30 were unavailable. The current code distinguishes visual failures.

In a separate paced recovery, all 13 missing content calls succeeded. Five additional proposals passed source checks, five were rejected and three abstained. After revisiting unavailable visual results, 42 visual intervals had a review and one had no exercise. Successful responses reported zero cost. Recovery time is excluded from the original timing. Passing a source check does not measure recommendation accuracy, helpfulness or factual correctness.

**Stage recording.** On the 308-second age-verification talk, the default pipeline took 2,381.4 seconds. It predicted 99 screen intervals despite a stage backdrop. At 24/31 negative timestamps a screen was incorrectly present. It assigned 580/756 words to these spurious regions. Of 111 HTTP attempts, 86 were rate-limited and 25 succeeded with zero reported cost. Content review withheld 98 intervals and abstained on one. No content suggestion was supported. Visual review returned 20 exercises and 47 unavailable results under the earlier fallback. The recording should be presented as a failure case.

A post-hoc filter looks for a short recurring label in at least 80% of ten or more intervals, with stage-related descriptions in at least 60%. It removes repeated label variants while retaining distinct text. Run `PYTHONPATH=src .venv/bin/python evaluation/replay_backdrop.py` to repeat the [cached replay](results/adaptive/backdrop_replay.json). It retained one false interval at 245.00–246.25 seconds, covering 1/31 sampled negatives. The other four saved interval lists were unchanged. These thresholds were chosen after inspecting the failure. They need independent validation, especially for talks with repeated short headings. This check runs after OCR and does not address its cost.

In a separate run with **Speech only** selected, the same 308-second video took 72.1 seconds from speech analysis to rehearsal PDF. This mode bypasses all vision and remote recommendations. The full and speech-only runs overlapped on the same machine. No full rerun with all subsequent filters and pacing is included. Use preprocessed examples when demonstrating the full pipeline.

## Interpretation

These recordings provide case studies, with a single reference pass and no independent assessment of inter-rater agreement. The new recordings test sampled coverage only. The primary runs preceded the request-pacing change. The [recovery counts](results/adaptive/entity-explosion_recovery.json) are separate. All successful logged responses reported zero cost. Presenter usefulness remains unmeasured. The [pilot protocol](PRESENTER_PILOT.md) describes how to evaluate automatic reports without mixing in editorial examples.
