# Local release: experimental evaluation

PRISM's enhanced release was evaluated on an RTX 4090 workstation with Python 3.11.15. The evaluation combines the historical detector benchmark, development experiments, separately annotated English and Russian recordings, and application regression tests. The two recordings were held out from original component development and subsequently informed diagnostics and backend selection. The [held-out protocol](heldout_protocol/README.md) archives the visual/temporal runner and frozen references.

## Slide region detector

Evaluation of the frozen Faster R-CNN/Detectron2 checkpoint on the historical positive-only 57-frame test split yielded 86.005% COCO AP and 92.309% top-1 mean IoU. The dataset comprises 406/116/57 distinct original filenames in train/validation/test and 1,391 exported JPEGs due to training multiplicity. See [dataset](../Slides_Dataset.md) and [notebook](../notebooks/detector_reproducibility.ipynb).

| Metric | Value |
|---|---:|
| COCO AP (IoU 0.50–0.95) | 86.005% |
| AP50 | 100.000% |
| AP75 | 97.863% |
| Top-1 region at confidence threshold 0.95, IoU ≥0.5 | 57/57 |
| Top-1 mean IoU | 92.309% |
| Whole-frame geometric baseline, IoU ≥0.5 | 14/57 |
| Whole-frame mean IoU | 49.978% |
| Sensitivity AP excluding 4 visually similar test frames (n=53) | 86.201% |

The detector substantially improves localization over the whole-frame geometric baseline. No exact JPEG hashes crossed partitions. The sensitivity analysis demonstrates stable AP after exclusion of four visually similar test frames. The notebook documents the recovered historical training configuration and evaluation of the existing checkpoint.

## Slide visibility, boundaries and temporal speech assignment

The frozen semantic gate was evaluated on separately annotated English and Russian recordings (Phase 0.12D). Visibility F1 measures interval coverage; start F1 uses one-to-one event matching within one second. Assignment accuracy measures temporal assignment of ASR units against reference screen intervals, including correct offscreen assignments.

| Recording | Method | Visibility F1 | Start F1 (1s) | Assignment accuracy |
|---|---|---:|---:|---:|
| English (335.01s) | Raw detector candidates | 94.32% | 71.43% | 91.60% |
| English | + frozen semantic gate | 98.42% | 95.24% | 97.93% |
| Russian (652.00s) | Raw detector candidates | 100.00% | 30.00% | 97.68% |
| Russian | + frozen semantic gate | 100.00% | 30.00% | 97.68% |

The semantic gate improved English visibility F1 by 4.10 percentage points, start F1 by 23.81 points and assignment accuracy by 6.33 points. English gated start precision/recall were 90.91%/100%; assignment precision/recall were 97.79%/99.44% (774 recognized units). Russian start precision/recall were 18.37%/81.82% (1,338 recognized units). The Russian recording demonstrates accurate visibility and temporal assignment while identifying boundary fragmentation as an opportunity for refinement.

On the Schoolwiki development recording, explicit slide-only mode matched 26/27 labeled boundaries within one second with no extra changes (F1 98.11%, mean absolute matched error 0.145s). The gate was not applied in that experiment. Across five development recordings the frozen gate rejected 132/212 raw candidates, including all 128 candidates on a known negative stage recording.

## OCR: exact-frame paired testing

CER/WER are aggregate character/word edit rates after the evaluation normalizer. Nine of twelve sampled frames per language had fully readable references and contribute to the edit-rate denominator. This benchmark isolates recognition on exact frames from automatic crop localization.

| Recording | OCR backend | CER | WER | Readable frames |
|---|---|---:|---:|---:|
| English held-out | Original RapidOCR | 34.30% | 27.60% | 9 |
| English held-out | PP-OCRv6 hybrid | 40.59% | 36.04% | 9 |
| Russian held-out | Qwen3.5 direct | 1.36% | 2.33% | 9 |

RapidOCR achieved the lower English held-out error rates and was selected as the default backend. Both English backends produced text on the single no-screen sample without semantic gating, motivating the separate screen-verification stage. Qwen3.5 direct achieved low Russian recognition error with one unresolved sample among all 12.

In the Schoolwiki development exact-frame experiment (12 references), original OCR CER/WER were 10.22%/11.11% and PP-OCRv6 + conditional Qwen3.5 were 1.96%/1.54%, with one fallback. The contrasting held-out English results demonstrate the importance of backend evaluation across recording conditions. An oracle text-mask diagnostic on the same nine readable English frames lowered CER to 0.63% (original) and 0.74% (hybrid), using manually supplied regions. This identifies localization as an important factor in recognition accuracy.

## Runtime

Measured on an RTX 4090. Workloads differ; the speech-only warm run followed the mixed run. Component timing excludes OCR, descriptions and report creation unless noted.

| Workload | Recording | Runtime |
|---|---:|---:|
| Full local mixed-mode callback, Phase 16 recovery | 198.16s | 89.61s |
| Speech-only callback, Phase 16 recovery | 128.96s | 3.22s |
| Full current-release mixed-mode callback, Phase 17B | 335.00s | 284.84s |
| English browser demonstration, earlier Phase 13C local app | 335.01s | approximately 286s (wall clock log) |
| Held-out English detector + gate + ASR | 335.01s | 24.90s (sum of stages) |
| Held-out Russian detector + gate + ASR | 652.00s | 45.15s (sum of stages) |

Visual description generation accounted for 66.27s of the 89.03s measured mixed-mode pipeline in Phase 16 recovery. In Phase 17B, slide/OCR took 28.02s, descriptions 245.48s, ASR 8.49s and PDF generation 2.12s (pipeline total 284.19s; callback wall time 284.84s). The full offline release processed the 335-second recording faster than its playback duration. See [example reports](../examples/english-wikimania/README.md). Runtime depends on candidate count and hardware.

## Release and coaching

Phase 16 recovery passed 164 targeted tests, reproduced four previously reviewed public coaching plans exactly, and passed fresh application callbacks in mixed and speech-only modes. The UI preview and report used the same plan. Visual descriptions are image-only and generated independently of OCR and speech; unavailable descriptions are withheld. Speech outside visible intervals remains unassigned, preserving the temporal evidence.

PRISM converts multimodal measurements into actionable, timestamped rehearsal tasks with explicit evidence. The enhanced local mode focuses on speech and slide evidence rather than gaze, gesture or facial expression inference.

## Evaluation scope and future research

The historical detector benchmark uses positive frames; recording-level partition disjointness is not established. The notebook recovers training settings and evaluates the existing checkpoint rather than rerunning detector training. The whole-frame baseline is geometric; no measured YOLO comparison is included. MTCNN is not a slide-region baseline.

The two annotated recordings support recording-specific English and Russian component comparisons rather than population-level estimates or a fresh final-release test. Temporal assignment is distinct from semantic correspondence and ASR word error rate. The oracle OCR diagnostic uses manual masks, not automatic localization. The separate OCR runner and complete raw logs are outside the public snapshot.

PRISM's established multilingual functionality and the enhanced release's component evaluation address complementary aspects of the system. The present coaching evidence consists of internal review and software regression; an independent presenter study is the next step for quantifying learning outcomes.
