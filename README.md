# PRISM — Presentation rehearsal coach

PRISM is a multilingual, multimodal presentation analysis and coaching system supporting English and Russian. It integrates speech recognition, slide analysis and temporally grounded feedback to transform recorded presentations into actionable rehearsal exercises. The enhanced local release provides English speech-only and speech-with-slides coaching without requiring a paid API.

[Local release setup](docs/local-release.md) · [Evaluation results](evaluation/RELEASE_RESULTS.md) · [Detector dataset](Slides_Dataset.md) · [Detector reproducibility notebook](notebooks/detector_reproducibility.ipynb)

## Public example

[Explore the generated rehearsal guide, diagnostics and technical report for an English Wikimedia talk](examples/english-wikimania/README.md). PRISM processed the complete 335-second recording in 284.84 seconds on an RTX 4090.

## What the application produces

- **Rehearsal guide:** prioritized, chronological exercises grounded in recognized speech and available slide evidence, supporting comparison of a second take with the original.
- **Coaching diagnostics:** timing, recognized speech and evidence coverage for review.
- **Technical report:** in speech + slides mode, candidate intervals, representative images, OCR, independent image-based descriptions (when available), and temporally assigned speech.

PRISM maintains OCR, visual descriptions and speech as distinct evidence sources. Its evidence checks withhold unsupported recommendations and enable users to review the underlying observations.

## Run the local release

The [setup guide](docs/local-release.md) and [environment inventories](requirements/snapshots/README.md) document the enhanced release's Linux RTX 4090 configuration, dependencies and local model assets. Speech-only mode requires neither a slide detector nor a vision-language model. The slide workflow supports mixed-camera, slide-only and fixed-screen viewport modes. RapidOCR is the default backend, with an optional experimental hybrid backend.

## Evaluation

The [release results](evaluation/RELEASE_RESULTS.md) quantify detector accuracy, slide visibility and timing, exact-frame OCR, temporal speech assignment and runtime. On the evaluated English recording, the semantic gate achieved 98.42% visibility F1 and 97.93% speech assignment accuracy. On the Russian recording, visibility F1 reached 100% and assignment accuracy reached 97.68%. Comparative OCR experiments informed backend selection for the enhanced release.

The enhanced system builds on previously tested installation and multilingual functionality. The release evaluation focuses on component accuracy, runtime and evidence-grounded coaching; independent measurement of presenter learning outcomes is a separate research objective.

Earlier results and workflow: [historical evaluation](evaluation/ADAPTIVE_RESULTS.md), [historical setup](docs/setup.md), [historical code guide](docs/code-guide.md). [Earlier prototype demo](https://www.youtube.com/watch?v=7pFJXnWfZ_c).

## Privacy

Use recordings you have permission to process. The release launcher is intended for localhost, with local model caches and reports outside the Git checkout. Uploads and outputs remain on the host until removed. Do not expose an unprotected server or publish private reports.

## Credits

Hassan Iftikhar and Ali Arshad, supervised by Andrey Savchenko (Sber AI Lab).

Slide region detection uses [Detectron2](https://github.com/facebookresearch/detectron2) (Wu, Kirillov, Massa, Lo and Girshick, 2019); tested revision `120de07ce38535a4ad7de8b0d88112a6d4f693c5`. Other components include Whisper, RapidOCR, SigLIP 2 and Qwen3.5.

[Apache License 2.0](LICENSE)
