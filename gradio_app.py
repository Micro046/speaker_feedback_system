"""Launch the PRISM web app from a source checkout."""

from __future__ import annotations

import argparse
import sys
from importlib.util import find_spec
from pathlib import Path

import gradio as gr

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from speaker_feedback.pipeline import (  # noqa: E402
    generate_report_pdf_from_video as generate_report_pdf_from_video,
)
from speaker_feedback.pipeline import report_downloads  # noqa: E402

PAPER_GRADIENT_CSS = (SRC / "speaker_feedback" / "ui.css").read_text(encoding="utf-8")


def build_app() -> gr.Blocks:
    has_vision = find_spec("detectron2") is not None
    pdf_component = gr.PDF if hasattr(gr, "PDF") else gr.File

    with gr.Blocks(title="PRISM: Slide-Aligned Feedback for Presentation Skills") as demo:
        gr.HTML(
            """
            <section class="prism-hero">
              <h1 class="prism-title">PRISM: Slide-Aligned Feedback for Presentation Skills</h1>
              <p class="prism-subtitle">Upload a talk to find a moment to replay, a change to try and a way to check it.</p>
              <div class="prism-badges">
                <span class="prism-badge">Timestamped speech</span>
                <span class="prism-badge">Slide + Speech Alignment</span>
                <span class="prism-badge">Visual Delivery Coaching</span>
              </div>
            </section>
            """
        )

        with gr.Row(elem_classes=["prism-grid"]):
            with gr.Column(scale=2, elem_classes=["prism-panel"]):
                gr.Markdown("### Upload your video")
                video_file = gr.File(
                    label="Presentation video",
                    file_types=[".mp4", ".mov", ".mkv", ".avi"],
                    type="filepath",
                    elem_classes=["prism-upload"],
                )
                presenter_start = gr.Number(
                    label="Presenter starts at (seconds)", value=0, minimum=0
                )
                speech_only = gr.Checkbox(
                    value=not has_vision,
                    interactive=has_vision,
                    label="Speech only · skip slide and camera analysis",
                    info=(
                        "Analyze locally. Full mode sends excerpts and measurements to OpenRouter."
                        if has_vision
                        else "Local speech analysis is available. Full mode requires the vision setup."
                    ),
                )
            run_btn = gr.Button("Generate PRISM Report", elem_classes=["prism-primary"])
            with gr.Column(scale=1, elem_classes=["prism-panel", "prism-side"]):
                gr.Markdown("### How to use your guide")
                gr.Markdown(
                    "1. Replay the highlighted passage.\n"
                    "2. Record a second take using the suggested exercise.\n"
                    "3. Ask a listener what they remember."
                )
                if has_vision:
                    gr.Markdown(
                        "Full analysis also includes a technical report with slide evidence."
                    )

        with gr.Accordion("Live progress", open=False):
            log_out = gr.Textbox(
                label="Progress log", lines=12, interactive=False, elem_classes=["prism-log"]
            )

        pdf_out = pdf_component(label="Your rehearsal guide", elem_classes=["prism-pdf"])
        technical_out = gr.File(
            label="Technical report with supporting evidence", visible=has_vision
        )

        run_btn.click(
            fn=report_downloads,
            inputs=[video_file, presenter_start, speech_only],
            outputs=[log_out, pdf_out, technical_out],
        )

    demo.queue()
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    args = parser.parse_args()
    build_app().launch(share=args.share, css=PAPER_GRADIENT_CSS)
