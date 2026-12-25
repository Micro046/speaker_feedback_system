# PRISM — Presentation rehearsal coach

PRISM turns a recorded talk into timestamped, evidence-led rehearsal exercises. It supports English speech-only analysis and, with the configured local models, English speech with slides. It does not require a paid API for these local workflows.

[Local release setup](docs/local-release.md) · [Evaluation results and limitations](evaluation/RELEASE_RESULTS.md) · [Detector dataset](Slides_Dataset.md) · [Detector reproducibility notebook](notebooks/detector_reproducibility.ipynb)

## Public example

[See the generated rehearsal guide, diagnostics and technical report for an English Wikimedia talk](examples/english-wikimania/README.md). The complete 335-second recording took 284.84 seconds to process on the RTX 4090. The example is illustrative, not an independent effectiveness assessment.

## What the application produces

- **Rehearsal guide:** prioritized, chronological exercises based on recognized speech and available slide evidence. Compare a second take with the original. The app can withhold a suggestion when evidence is insufficient.
- **Coaching diagnostics:** timing, recognized speech and evidence coverage for review.
- **Technical report:** in speech + slides mode, candidate intervals, representative images, OCR, independent image-based descriptions (when available), and temporally assigned speech.

OCR, visual descriptions and speech are separate sources. Automatically recognized text and visual descriptions may be wrong. The exercises are practice opportunities, not validated diagnoses of presenter skill or audience response.

## Run the local release

See the [setup guide](docs/local-release.md) and [observed environment inventories](requirements/snapshots/README.md) for the tested Linux configuration, local model assets, and launching safely. Speech-only mode does not require a slide detector or vision-language model. Mixed-camera, slide-only and fixed-screen viewport modes are available in the configured slide workflow. Original RapidOCR is the default; the enhanced hybrid backend is experimental.

The current release was tested on Linux with an RTX 4090. A fresh installation on a different computer has not yet been verified. The earlier setup and legacy remote workflow are retained for historical reference, not claimed as tested release installation paths.

## Evaluation

The [release results](evaluation/RELEASE_RESULTS.md) report the detector frame-level audit, held-out slide visibility and timing, exact-frame OCR, temporal speech assignment and measured runtimes. Detector AP does not establish unseen-recording performance. The enhanced OCR did worse than original OCR on the readable English held-out frames; it remains optional. Russian component tests are not validation of Russian coaching. Presenter usefulness has not been independently established.

Earlier results and workflow: [historical evaluation](evaluation/ADAPTIVE_RESULTS.md), [historical setup](docs/setup.md), [historical code guide](docs/code-guide.md). [Earlier prototype demo](https://www.youtube.com/watch?v=7pFJXnWfZ_c) does not show the current release.

## Privacy

Use recordings you have permission to process. The release launcher is intended for localhost, with local model caches and reports outside the Git checkout. Uploads and outputs remain on the host until removed. Do not expose an unprotected server or publish private reports.

## Credits

Hassan Iftikhar and Ali Arshad, supervised by Andrey Savchenko (Sber AI Lab).

Slide region detection uses [Detectron2](https://github.com/facebookresearch/detectron2) (Wu, Kirillov, Massa, Lo and Girshick, 2019); tested revision `120de07ce38535a4ad7de8b0d88112a6d4f693c5`. Other components include Whisper, RapidOCR, SigLIP 2 and Qwen3.5.

[Apache License 2.0](LICENSE)
