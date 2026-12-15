# PRISM quantitative evaluation

Run from the repository root with the existing Mac environment. Local media, model weights, credentials and raw analysis files stay under ignored paths. The summary files under results are intended for review.

## Dataset and localization

[Original Roboflow export](https://drive.google.com/drive/folders/1zUud9wjfsMxWPiAL7OmPsW-hNbZ17w5l) from the repository. Place the three folders in data/dataset. Each contains its COCO file and JPEGs. The export reports CC BY 4.0. The repository describes manual annotation in Roboflow. Source video names, author agreement, augmentation recipes, training history and checkpoint selection are unknown. Matching original filenames and byte hashes cannot rule out near-duplicates or shared source videos.

Run evaluation/check_dataset.py to check the folders. With PYTHONPATH=src, run evaluation/detector.py. The evaluation uses the supplied test partition once with model_best.pth and my_custom_config.yaml. Remove the saved prediction JSON only when intentionally repeating inference. The script remaps ground-truth annotation IDs to positive integers because COCO uses zero for unmatched predictions. It evaluates the Slide class, omitting the unused parent category. AP uses standard COCO box thresholds from 0.50 through 0.95, a 0.001 score floor and up to 100 detections per image. For the application operating point only the best box above 0.95 is kept. IoU uses floating-point coordinates, with zero for misses. A whole-frame prediction is a simple geometric baseline. The test set contains only positives. It cannot estimate performance on negative frames.

## Video protocol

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

* Schoolwiki uses a frame-level change list in screens.csv. Review covered one-second contact sheets plus adjacent frames at pixel-change peaks across the 25 fps video. The reference includes the switch to the translated site, individual artworks and the final thank-you card. A partial page load, interface overlay or delayed logo on the same slide is not a new screen. First appearance at the start is excluded. The raw detector emits SSIM changes. For the final report every interval start after initial acquisition counts, including repeats following a gap. We match events in chronological order, maximizing one-to-one matches and then minimizing absolute timing error. The primary tolerance is one second, the sampling period. We also give 0.5 and 2 seconds. Short incoming screens are those visible for less than two seconds.
* Emily uses estimated crossfade midpoints from inspection of frames near pixel-change peaks. Each full-screen title or map appearance has an onset and an offset. The host, partial projections, branding and camera views count as off-screen. We score all reported starts and ends against visibility edges separately from Schoolwiki slide changes. Presenter speech starts at 24.64 seconds. Erik is the talking-head negative control. F1 is undefined with no reference events and no predictions.
* Word assignment evaluates the visible screen at the midpoint of each Whisper word against the identity of the selected frame (ocr_best_time) in the assigned interval. Branding counts as a false slide. We verify the reconstructed grouping against the actual exported text and unassigned list. Report precision among assigned words and recall among visible words. Overall accuracy includes correctly unassigned words and can be inflated by camera views. This tests temporal association conditional on ASR timestamps, not transcription accuracy, independent audio alignment, or which slide a speaker intended to discuss.
* OCR references in ocr.json cover 12 selected English Schoolwiki slides, including the problematic closing screen. They transcribe headings, body, credits and legible standalone logos in reading order, excluding tiny text inside embedded photographs and magazine covers. Compare the interval OCR at each timestamp, with missing reports scored as empty. Case-fold, replace punctuation by spaces, collapse whitespace and divide pooled Levenshtein edits by total reference length. CER includes spaces. WER uses whitespace tokens. This restricted sample does not estimate accuracy on Malayalam webpages or all video frames.

## Additional checks

Before detector scoring run evaluation/similarity.py. It compares each test frame with all training and validation frames at 96 by 96 grayscale resolution. A nearest mean absolute difference of at most 5 on a 0–255 scale flags a pair for visual inspection. This exploratory threshold was chosen after inspecting neighbors. The sensitivity calculation removes four flagged test frames. Similar framing can trigger this check and unflagged frames may still come from shared recordings.

Run evaluation/verify_runs.py with PYTHONPATH=src to validate evidence excerpts, abstentions, timings and API cost logs. Wall time spans the start of speech analysis through the completed PDF, excluding interpreter startup, authentication and downloads. Region detection is nested in slide extraction. Do not add the two durations. Runs use local model files but no cached stage outputs. Dataset downloads and diagnostic checks overlapped part of the batch. The first Emily attempt included the host due to a runner variable collision and was discarded. The corrected run checks the earliest word timestamp against the requested presenter start.

If prior pilot folders are present, score.py evaluates the earlier interval rule with the same reference files and verifies whether the word text and timestamps match the fresh runs. These are paired engineering comparisons on development recordings. Any OCR error on an uncovered screen includes a localization failure and should not be attributed solely to the text reader.
