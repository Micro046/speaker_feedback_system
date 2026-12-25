# Local release: measured results and limitations

These are recorded experiment results from the development workstation (RTX 4090, Python 3.11.15). The tables distinguish the archived detector split, development experiments, independent recordings held out from the original component development, and release smoke tests. The held-out recordings have subsequently informed diagnostics and backend selection; they are not a fresh final-release test set. The original visual/temporal held-out runner and frozen references are archived in [heldout_protocol](heldout_protocol/README.md); the separate OCR runner and full raw logs are not included.

## Slide region detector

The supplied frozen Faster R-CNN/Detectron2 checkpoint was reproduced on the historical positive-only 57-frame test split (406/116/57 distinct original filenames in train/validation/test; 1,391 exported JPEGs due to training multiplicity). See [dataset](../Slides_Dataset.md) and [notebook](../notebooks/detector_reproducibility.ipynb).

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

No exact JPEG hashes crossed partitions; recording-level disjointness cannot be verified. The notebook recovers the intended historical training configuration, not actual training execution. No new detector was trained. No measured YOLO comparison is available; MTCNN is not used as a slide region baseline. No superiority claim is supported.

## Slide visibility, boundaries and temporal speech assignment

Frozen semantic gate evaluated on the separately annotated English and Russian recordings (Phase 0.12D). Visibility F1 measures interval coverage; start F1 uses one-to-one event matching within one second. Assignment accuracy includes speech units assigned to offscreen correctly; it uses ASR timestamps and reference screen intervals, not a word-by-word human transcript or semantic correspondence judgment.

| Recording | Method | Visibility F1 | Start F1 (1s) | Assignment accuracy |
|---|---|---:|---:|---:|
| English (335.01s) | Raw detector candidates | 94.32% | 71.43% | 91.60% |
| English | + frozen semantic gate | 98.42% | 95.24% | 97.93% |
| Russian (652.00s) | Raw detector candidates | 100.00% | 30.00% | 97.68% |
| Russian | + frozen semantic gate | 100.00% | 30.00% | 97.68% |

English gated start precision/recall: 90.91%/100%; assignment precision/recall: 97.79%/99.44% (774 recognized units). Russian start precision/recall: 18.37%/81.82%; 1,338 recognized units. The Russian example exposes fragmentation/extra candidate starts despite correct visibility. These are two recordings, not a representative multilingual population. No ASR word error rate is claimed.

On the Schoolwiki development recording, explicit slide-only mode matched 26/27 labeled boundaries within one second with no extra changes (F1 98.11%, mean absolute matched error 0.145s). The gate was not applied in that experiment. On the five development recordings the frozen gate rejected 132/212 raw candidates, including all 128 candidates on a known negative stage recording; this is development regression, not independent evidence.

## OCR: exact-frame paired testing

CER/WER are aggregate character/word edit rates after the evaluation normalizer. Nine of twelve sampled frames per language had fully readable references; other samples were not included in the edit-rate denominator. The exact-frame benchmark is not an end-to-end crop test.

| Recording | OCR backend | CER | WER | Readable frames |
|---|---|---:|---:|---:|
| English held-out | Original RapidOCR | 34.30% | 27.60% | 9 |
| English held-out | PP-OCRv6 hybrid | 40.59% | 36.04% | 9 |
| Russian held-out | Qwen3.5 direct | 1.36% | 2.33% | 9 |

Both English backends produced text on the single no-screen sample when used without the semantic gate. The Russian direct model had one unresolved sample among all 12. The English default remains original RapidOCR because the enhanced variant did not transfer better to this recording. Russian OCR diagnostics do not imply Russian coaching support.

In the Schoolwiki development exact-frame experiment (12 references), original OCR CER/WER were 10.22%/11.11% and PP-OCRv6 + conditional Qwen3.5 were 1.96%/1.54%, with one fallback. This improvement did not generalize to the held-out English full frames. An oracle text-mask diagnostic on those same nine readable English frames lowered CER to 0.63% (original) and 0.74% (hybrid); this uses manually supplied regions and is NOT automatic localization performance.

## Runtime

Measured on an RTX 4090. Times below are not equivalent workloads; the speech-only warm run followed the mixed run. Component timing excludes OCR, descriptions and report creation unless noted.

| Workload | Recording | Runtime |
|---|---:|---:|
| Full local mixed-mode callback, Phase 16 recovery | 198.16s | 89.61s |
| Speech-only callback, Phase 16 recovery | 128.96s | 3.22s |
| Full current-release mixed-mode callback, Phase 17B | 335.00s | 284.84s |
| English browser demonstration, earlier Phase 13C local app | 335.01s | approximately 286s (wall clock log) |
| Held-out English detector + gate + ASR | 335.01s | 24.90s (sum of stages) |
| Held-out Russian detector + gate + ASR | 652.00s | 45.15s (sum of stages) |

Visual description generation accounted for 66.27s of the 89.03s measured mixed-mode pipeline in Phase 16 recovery. In Phase 17B, slide/OCR took 28.02s, descriptions 245.48s, ASR 8.49s and PDF generation 2.12s (pipeline total 284.19s; callback wall time 284.84s). This is a full offline run of the current release. See [example reports](../examples/english-wikimania/README.md). Performance depends on candidate count and hardware; a single real-time guarantee is not established.

## Release and coaching

Phase 16 recovery: 164 targeted tests passed; four previously reviewed public coaching plans reproduced exactly; fresh application callbacks passed in mixed and speech-only modes. The UI preview and report used the same plan. Visual descriptions are image-only and generated independently of OCR and speech; unavailable descriptions are withheld. Speech outside visible intervals remains unassigned rather than being fabricated or duplicated.

The coaching report is designed around actionable, timestamped rehearsal tasks with explicit evidence and uncertainty. Internal review and software regression tests do not establish presenter benefit or independently measured learning improvement. No independent presenter study is available. A structured evaluation with presenters and fresh recordings remains future work. The current local mode does not infer gaze, gesture or facial expression.
