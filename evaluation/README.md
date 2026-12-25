> Historical documentation for the earlier workflow. For the local release see [current setup](../docs/local-release.md) and [release evaluation](../evaluation/RELEASE_RESULTS.md).

# Evaluate PRISM

[Current results](ADAPTIVE_RESULTS.md) · [Baseline results](RESULTS.md) · [Reference labels](references/) · [Presenter study plan](PRESENTER_PILOT.md)

## Choose a starting point

| Task | Files and instructions |
| --- | --- |
| Inspect the five runs without installing anything | [Results](ADAPTIVE_RESULTS.md) and [machine-readable summaries](results/adaptive/) |
| Repeat a Mac run | [Adaptive protocol](#adaptive-protocol) and [environment notes](../docs/setup.md#platform-notes) |
| Check the image split and bounding boxes | [Dataset and localization](#dataset-and-localization) |
| Understand scoring and the earlier implementation | [Baseline video protocol](#baseline-video-protocol-at-commit-9964546) |
| Render the reports again | [Presenter reports](#presenter-reports) |

Run commands from the repository root. Model weights, videos, credentials and raw analyses stay local. The checked-in results contain measurements only. The [reference files](references/) are inputs to scoring. Keep them separate from model predictions.

## Adaptive protocol

Use the same detector checkpoint, local four-bit Qwen snapshot and Mac setup. Install rapidocr-onnxruntime 1.4.4 in the main environment. The optional English semantic cue uses [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) with tokenizer.json and onnx/model_qint8_arm64.onnx placed together in data/models/minilm. Without the files, semantic similarity is omitted. A cosine is descriptive only. Text is truncated at 256 tokens per input. The embedded model does not decide whether the presenter made an error.

The reference runs use the original three videos. Two further recordings were visually sampled before processing. The CSV timestamps approximate the centers of five- or ten-second sampling windows. Screen visibility counts presentation content, including a browser demonstration. A conference backdrop is negative. The new samples assess coverage only. They do not establish correct slide identity, OCR or transition accuracy.

* [Using Wikidata via Entity Explosion to Navigate the Web](https://commons.wikimedia.org/wiki/File:WikimaniaKatowice_TobyHudson_UsingEntityExplosionToNavigateTheWeb.webm), Toby Hudson, Wikimania 2024, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original WebM SHA-256 b9cc8abb78e4e1ae375ec4d1db6e4d54541f7680bf7d8d9215448a7cc2087719. Transcoded without trimming to H.264 and AAC, with a presenter inset and browser navigation.
* [Age-Verification on Wikimedia Projects](https://commons.wikimedia.org/wiki/File:Wikimania_2023_-_Plenary_-_18_August_-_Lightning_Talk_-_Age-Verification_on_Wikimedia_Projects.webm), Dimi_z and Wikimedia Commons contributors, Wikimania 2023, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Stage view with branding. Transcoded without trimming.

Use a fresh directory per recording. The verification utility rejects resumed timings. Local pickle files must be trusted. The Mac runner submits presentation evidence to OpenRouter's free route. Use public or cleared material.

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1
for name in schoolwiki emily erik-hanberg entity-explosion wikimania-age-verification; do
  dir="data/outputs/optimized/$name"
  mkdir -p data/outputs/optimized
  mkdir "$dir" || break
  .venv/bin/python -u evaluation/run_mac.py "$name" > "$dir/run.log" 2>&1 || break
  .venv/bin/python evaluation/compare_adaptive.py "$name" || break
done
```

The adaptive path compares quarter-second grayscale thumbnails in fixed coordinates. A perceptual hash, pixel changes, global SSIM and a second observation filter unstable changes. These raw events include camera motion. The detector checks each scene in windows up to ten seconds, retaining the first box when successive boxes overlap sufficiently. A missing detection or confirmed cut resets reuse. The minimum scene length is two probes (0.5 s), overriding the older two-second minimum. Three crops compete by sharpness. Confidence and token count determine when to use Qwen after local OCR. Exact duplicate images can reuse text and descriptions. The speech and video stages overlap, so stage times cannot be summed. The timing comparison includes all configuration changes, not a causal breakdown by component.

The content model proposes two spans and an exercise. A deterministic verifier checks that the spans occur in their respective sources. It supplies the exercise wording. The speech rule requires timestamp evidence and matching transcript counts for repeated hesitation sounds. The visual coach selects among exercises gated by the available measurements. A valid source span can still be irrelevant or misrecognized. The verifier does not establish usefulness.

### Presenter reports

Run `PYTHONPATH=src .venv/bin/python evaluation/review_reports.py emily erik-hanberg schoolwiki entity-explosion wikimania-age-verification` to render automatic.pdf in each completed run folder without additional model calls. Use only trusted local pickle files. The rehearsal guide uses the original timestamped speech across cuts, including words outside detected screens. It proposes emphasis or a pause, then selects up to three replay prompts using the transcript and available checked recommendations. Its timestamps are displayed in whole seconds. The technical PDF retains diagnostic measurements.

An optional local editor-notes.json produces a separate reviewed.pdf. The renderer derives timestamps from exact transcript matches and rejects unknown excerpts. The suggestions in this version are editorial examples. Exclude them from automated results and any evaluation of the app's unaided output.

### Free-route recovery

The application and Mac runner now share a request schedule between the content and visual agents within each run. Requests start at least 3.2 seconds apart. An HTTP 429 response extends the wait using a numeric Retry-After value or a 60-second default. Independent jobs can still share a provider quota. Do not start multiple jobs against the same key when measuring request failures.

For a trusted local run with missing responses, use `PYTHONPATH=src .venv/bin/python evaluation/retry_content.py entity-explosion`. Add `--visual` for the visual review. The first visual recovery includes unavailable results because the earlier runner conflated request failures and abstentions. Further visual recoveries revisit only explicit failures. Outputs starting with retry are separate from timed results. Report their request counts separately. The local speech-only path needs no API key and is an explicit user selection, independent of the detector test.

## Dataset and localization

[Original Roboflow export](https://drive.google.com/drive/folders/1zUud9wjfsMxWPiAL7OmPsW-hNbZ17w5l) from the repository. Place the three folders in data/dataset. Each contains its COCO file and JPEGs. The export reports CC BY 4.0. The repository describes manual annotation in Roboflow. Source video names, author agreement, augmentation recipes, training history and checkpoint selection are unknown. Matching original filenames and byte hashes cannot rule out near-duplicates or shared source videos.

Run evaluation/check_dataset.py to check the folders. With PYTHONPATH=src, run evaluation/detector.py. The evaluation uses the supplied test partition once with model_best.pth and my_custom_config.yaml. Remove the saved prediction JSON only when intentionally repeating inference. The script remaps ground-truth annotation IDs to positive integers because COCO uses zero for unmatched predictions. It evaluates the Slide class, omitting the unused parent category. AP uses standard COCO box thresholds from 0.50 through 0.95, a 0.001 score floor and up to 100 detections per image. For the application operating point only the best box above 0.95 is kept. IoU uses floating-point coordinates, with zero for misses. A whole-frame prediction is a simple geometric baseline. The test set contains only positives. It cannot estimate performance on negative frames.

## Baseline video protocol at commit 9964546

These commands describe the frozen baseline. For the current branch, use the adaptive protocol below.

Run the following in a fresh output directory. The runner resumes an interrupted run from local stage files if present. A resumed time is unsuitable for a full runtime comparison. It uses the existing .venv/prism-mlx environment, local Qwen2.5-VL 3B four-bit snapshot, Whisper small, Detectron2, and OpenRouter free routing. The runner limits concurrency to three per coach with one retry and skips visual generation without valid gaze frames. No paid fallback is configured.

```sh
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1
for name in emily erik-hanberg schoolwiki; do
  mkdir -p "data/outputs/validated/$name"
  .venv/bin/python -u evaluation/run_mac.py "$name" > "data/outputs/validated/$name/run.log" 2>&1
done
.venv/bin/python evaluation/score.py
```

The recordings are the same as the development pilot. The reviewer is an AI assistant. Reference frames were inspected after earlier pipeline runs. These are exploratory results without independent human adjudication. Do not treat them as a held-out generalization study.

* Schoolwiki uses a frame-level change list in [screens.csv](references/screens.csv). Review covered one-second contact sheets plus adjacent frames at pixel-change peaks across the 25 fps video. The reference includes the switch to the translated site, individual artworks and the final thank-you card. A partial page load, interface overlay or delayed logo on the same slide is not a new screen. First appearance at the start is excluded. The raw detector emits SSIM changes. For the final report every interval start after initial acquisition counts, including repeats following a gap. We match events in chronological order, maximizing one-to-one matches and then minimizing absolute timing error. The primary tolerance is one second, the sampling period. We also give 0.5 and 2 seconds. Short incoming screens are those visible for less than two seconds.
* Emily uses estimated crossfade midpoints from inspection of frames near pixel-change peaks. Each full-screen title or map appearance has an onset and an offset. The host, partial projections, branding and camera views count as off-screen. We score all reported starts and ends against visibility edges separately from Schoolwiki slide changes. Presenter speech starts at 24.64 seconds. Erik is the talking-head negative control. F1 is undefined with no reference events and no predictions.
* Word assignment evaluates the visible screen at the midpoint of each Whisper word against the identity of the selected frame (ocr_best_time) in the assigned interval. Branding counts as a false slide. We verify the reconstructed grouping against the actual exported text and unassigned list. Report precision among assigned words and recall among visible words. Overall accuracy includes correctly unassigned words and can be inflated by camera views. This tests temporal association conditional on ASR timestamps, not transcription accuracy, independent audio alignment, or which slide a speaker intended to discuss.
* OCR references in [ocr.json](references/ocr.json) cover 12 selected English Schoolwiki slides, including the problematic closing screen. They transcribe headings, body, credits and legible standalone logos in reading order, excluding tiny text inside embedded photographs and magazine covers. Compare the interval OCR at each timestamp, with missing reports scored as empty. Case-fold, replace punctuation by spaces, collapse whitespace and divide pooled Levenshtein edits by total reference length. CER includes spaces. WER uses whitespace tokens. This restricted sample does not estimate accuracy on Malayalam webpages or all video frames.

## Additional checks

Before detector scoring run evaluation/similarity.py. It compares each test frame with all training and validation frames at 96 by 96 grayscale resolution. A nearest mean absolute difference of at most 5 on a 0–255 scale flags a pair for visual inspection. This exploratory threshold was chosen after inspecting neighbors. The sensitivity calculation removes four flagged test frames. Similar framing can trigger this check and unflagged frames may still come from shared recordings.

Run evaluation/verify_runs.py with PYTHONPATH=src to validate evidence excerpts, abstentions, timings and API cost logs. Wall time spans the start of speech analysis through the completed PDF, excluding interpreter startup, authentication and downloads. Region detection is nested in slide extraction. Do not add the two durations. Runs use local model files but no cached stage outputs. Dataset downloads and diagnostic checks overlapped part of the batch. The first Emily attempt included the host due to a runner variable collision and was discarded. The corrected run checks the earliest word timestamp against the requested presenter start.

If prior pilot folders are present, score.py evaluates the earlier interval rule with the same reference files and verifies whether the word text and timestamps match the fresh runs. These are paired engineering comparisons on development recordings. Any OCR error on an uncovered screen includes a localization failure and should not be attributed solely to the text reader.
