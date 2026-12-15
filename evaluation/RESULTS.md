# PRISM quantitative evaluation • 15 December 2026

## What changed

The revised interval rule recovered speech associated with visible screens, at the cost of more false transitions. Detector localization was strong on the supplied image split. The largest remaining problems in the video pilot were fragmented screens, short changes, OCR omissions and coaching claims that exceeded the evidence.

## Detector

The original [Roboflow export](https://drive.google.com/drive/folders/1zUud9wjfsMxWPiAL7OmPsW-hNbZ17w5l) contains 406 training sources with three versions each, 116 validation sources and 57 test sources. All 1,391 JPEGs decoded and all have one slide annotation. There were no shared source names or byte-identical files across partitions. Four test frames had very similar training or validation neighbors. These results describe the supplied split. They cannot establish performance on unseen recordings.

| Evaluation | Images | COCO AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| Frozen Detectron2 checkpoint | 57 | 86.0% | 100.0% | 97.9% |
| Excluding four flagged frames | 53 | 86.2% | 100.0% | 97.8% |

At the application threshold of 0.95 the top box reached IoU ≥ 0.5 on 57/57 images, with mean IoU 0.923. Predicting the entire frame reached that threshold on 14/57 with mean IoU 0.500. Every image contains a slide. AP50 cannot answer how often the detector fires when slides are absent. No YOLO or MTCNN superiority claim is supported.

## Screen changes in Schoolwiki

Each event matches at most one reference change within one second. The final report emits interval starts, including repeated detections after a gap. The first interval is excluded. The raw detector uses SSIM on detected crops.

| Output | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Raw changes, fresh run | 24 | 21 | 3 | 53.3% | 88.9% | 66.7% |
| Earlier report | 8 | 1 | 19 | 88.9% | 29.6% | 44.4% |
| Revised report | 14 | 9 | 13 | 60.9% | 51.9% | 56.0% |

The revised report matched 2/8 transitions to screens lasting under two seconds and 12/19 transitions to longer screens. Matched changes were 0.44 seconds away from the reference on average. A match measures temporal proximity. It does not guarantee the new screen identity. Precision fell as the report retained additional intervals. The pilot does not support a claim that the change added no false events.

## OCR

Comparing the normalized report text against 12 selected English Schoolwiki slides yielded **209/2,093 character edits (9.99% CER)** and **31/324 word edits (9.57% WER)**. Nine slides matched after normalization. The closing card alone accounted for 15 of the 31 word edits because OCR mostly captured the logo. Text in embedded thumbnails was excluded. Prior inspection of pipeline outputs and the English-only selection limit generalization. No independent human transcription was obtained.

## Speech assignment

The prior and fresh transcript words and timestamps matched exactly in all three recordings. A correct assignment links a word to an interval whose representative frame shows the same screen as the word midpoint. The reference is visible content, not intended meaning. Precision divides correct links by assigned words. Recall divides them by words spoken while a slide was visible. Word times come from Whisper and were not independently aligned by a human.

| Recording | Correct / assigned | Visible words | Precision | Recall |
|---|---:|---:|---:|---:|
| Schoolwiki earlier | 330 / 339 | 511 | 97.3% | 64.6% |
| Schoolwiki fresh | 442 / 458 | 511 | 96.5% | 86.5% |
| Emily earlier | 25 / 145 | 85 | 17.2% | 29.4% |
| Emily fresh | 76 / 76 | 85 | 100% | 89.4% |

The talking-head control produced no intervals and all 343 words remained unassigned in both runs. Positive-class precision and recall are undefined on this control. Emily's revised report matched six of eight full-screen onset and offset events within one second, with ten predicted edges (F1 66.7%). Within two seconds it matched all eight (F1 88.9%). An opening branding card accounts for two extra edges. This visibility task differs from Schoolwiki's changes between screens.

## Fresh processing times

Apple M1 Pro, local Whisper small, Detectron2 on CPU and quantized Qwen2.5-VL via MLX. Each accepted run started from the original recording with no intermediate stage reuse. Time runs from speech analysis through PDF generation. The final three runs produced seven successful free-router requests at a reported total of USD 0. No other model route was used. Only one timed run per recording was retained. These observations do not provide an exact five-minute benchmark.

| Recording | Source seconds | Elapsed seconds | Slide extraction including detector | Intervals withheld / total |
|---|---:|---:|---:|---:|
| Emily Johnston | 198.16 | 661.3 | 579.7 | 3 / 5 |
| Schoolwiki | 244.76 | 1617.5 | 1452.5 | 19 / 24 |
| Erik Hanberg | 128.96 | 250.4 | 221.8 | 0 / 0 |

The first Emily run inadvertently included the host. It was discarded and rerun from scratch. The corrected run verified that the first retained word starts at 24.64 s. The title interval contains no presenter speech, and the 144–151 s interval receives no instruction to finish a sentence.

## Remaining recommendation errors

These are research outputs for review. Automated checks verified the source excerpts and abstention rules. They do not establish factual accuracy of generated advice. Examples from the revised Schoolwiki report include the following.

* At 94–102 s the coach suggests removing the reference to the info box even though the webpage visibly includes one on the right.
* At 137–150 s the excerpt contains two occurrences of “So”. The coach claims three.
* At 150–160 s the coach cites “right” as a filler even though it is absent from the assigned excerpt.

The current results support narrower claims about temporal matching and recovery. They do not establish improved presentation quality. The references were prepared with AI-assisted visual review on development videos. Independent reference annotation, source-disjoint evaluation and a presenter study remain future work.

[Protocol and reproduction](README.md) · [Machine-readable results](results/) · [Dataset audit](../notebooks/detector_training_audit.ipynb)
