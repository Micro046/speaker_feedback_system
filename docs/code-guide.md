> Historical documentation for the earlier workflow. For the local release see [current setup](../docs/local-release.md) and [release evaluation](../evaluation/RELEASE_RESULTS.md).

# Follow a recording through PRISM

[Setup](setup.md) · [Evaluation](../evaluation/README.md) · [Project overview](../README.md)

Start with [pipeline.py](../src/speaker_feedback/pipeline.py). Its `generate_report_pdf_from_video` generator yields progress updates and finishes with the path to the presenter guide. The web interface and the Mac evaluation runner use the same entry point. The optional focus callback shares the exact exercise used by the PDF with the interactive coaching card.

## Processing flow

```mermaid
flowchart TD
    A[Recording and presenter start] --> B{Mode}
    B -->|Speech only| C[Transcribe locally]
    C --> D[Rehearsal guide]
    B -->|Full| E[Transcribe and find slides]
    E --> F[Measure delivery in visible intervals]
    F --> G[Align speech and screen evidence]
    G --> H[Request and verify coaching]
    H --> D
    H --> I[Technical report]
```

In full mode, adaptive slide extraction overlaps with speech transcription. Each word belongs to at most one slide, chosen by its midpoint. Words spoken without a visible screen stay available to the rehearsal guide. A model proposal must pass source checks before it appears as slide advice.

## Where to make a change

| Change | File or directory |
| --- | --- |
| Upload controls and downloads | [gradio_app.py](../gradio_app.py) and [ui.css](../src/speaker_feedback/ui.css) |
| Execution order, progress and output paths | [pipeline.py](../src/speaker_feedback/pipeline.py) |
| Local paths and model options | [runtime.py](../src/speaker_feedback/config/runtime.py) and [thresholds.yml](../src/speaker_feedback/config/thresholds.yml) |
| Audio decoding and word timestamps | [audio_processing.py](../src/speaker_feedback/speech_analysis/audio_processing.py) |
| Transition candidates and repeated backdrops | [stability.py](../src/speaker_feedback/slide_analysis/stability.py) |
| Apple Silicon OCR worker | [mlx_client.py](../src/speaker_feedback/slide_analysis/mlx_client.py) and [mlx_worker.py](../src/speaker_feedback/slide_analysis/mlx_worker.py) |
| Read a slide and select its crop | [slide_refine_ocr.py](../src/speaker_feedback/slide_analysis/slide_refine_ocr.py) |
| Connect model calls to the workflow | [visual_stages.py](../src/speaker_feedback/visual_stages.py) and [tool adapters](../src/speaker_feedback/agents/tools/) |
| Measure gaze, expression or movement | [video_analysis](../src/speaker_feedback/video_analysis/) |
| Match words, screens and delivery measurements | [alignment.py](../src/speaker_feedback/alignment.py) |
| Configure requests and retries | [combined_recommendations.py](../src/speaker_feedback/reporting/combined_recommendations.py) |
| Check evidence or withhold a suggestion | [evidence.py](../src/speaker_feedback/reporting/evidence.py) |
| Change report wording or layout | [Rehearsal guide](../src/speaker_feedback/reporting/rehearsal.py) and [technical PDF](../src/speaker_feedback/reporting/technical_pdf.py) |

## Output files

The app creates a unique folder under `data/outputs/gradio/` for each run. The Mac evaluation runner keeps its own outputs in `data/outputs/optimized/<recording>/`.

| App file | Contains |
| --- | --- |
| `presentation_feedback_report.pdf` | The rehearsal guide. This is the only speech-only output. |
| `technical_report.pdf` | Screen intervals, source excerpts and delivery measurements |
| `content_report_payload.json` | Slide text, timestamps, assigned words and off-screen speech |
| `visual_report_payload.json` | Visual summaries, measurements and events |

## Development checks

Use the full development environment for the entire suite. Run from the repository root. The pytest configuration supplies the import paths.

```bash
.venv/bin/python -m pytest -q
uvx ruff check src evaluation tests gradio_app.py
uvx ruff format --check src evaluation tests gradio_app.py
```

The [tests](../tests/) cover speech-only execution, report generation, slide boundaries, OCR fallback and evidence checks. A passing test suite does not establish accuracy on new recordings. Use the [evaluation protocol](../evaluation/README.md) for that work.

## Research material

The [pipeline notebook](../notebooks/speaker_feedback.ipynb) and [recommendation notebook](../notebooks/Recommendation.ipynb) document earlier experiments. Use the Python modules above for current behavior. The [detector audit](../notebooks/detector_training_audit.ipynb) records recoverable checkpoint and dataset details.
