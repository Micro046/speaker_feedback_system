"""Launch PRISM locally. Public sharing is opt-in."""

from __future__ import annotations

import argparse
import os
import re
import sys
from html import escape
from importlib.util import find_spec
from pathlib import Path

os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from speaker_feedback.config import runtime  # noqa: E402
from speaker_feedback.pipeline import report_downloads  # noqa: E402
from speaker_feedback.reporting.rehearsal import choose_exercise, span  # noqa: E402

CSS = (SRC / "speaker_feedback" / "ui.css").read_text(encoding="utf-8")
SPEECH = "Speech only"
FULL = "Speech + slides"
SAMPLES = (
    "We planted 2,000 trees and returned a year later to measure their growth.",
    "What makes a city walkable? We asked residents to map their daily routes.",
    "Our prototype worked in the lab but failed on the first rainy day.",
)


def full_available():
    paths = (
        os.getenv("DETECTRON_MODEL_PATH") or runtime.DEFAULT_DETECTRON_MODEL_PATH,
        os.getenv("DETECTRON_CONFIG_PATH") or runtime.DEFAULT_DETECTRON_CONFIG_PATH,
    )
    return (
        bool(os.getenv("OPEN_ROUTER"))
        and all(Path(p).is_file() for p in paths)
        and all(
            find_spec(module)
            for module in (
                "detectron2",
                "agents",
                "emotiefflib",
                "mediapipe",
                "ultralytics",
                "facenet_pytorch",
                "transformers",
            )
        )
    )


def coaching_card(focus, sample=None):
    """Render only escaped source text and exercises selected by the PDF renderer."""
    if not focus:
        return '<div class="tip"><h2>Check your audio</h2><p>No clear passage was found. Check the microphone and start time, then try again.</p></div>'
    badge = "Sample coaching" if sample is not None else "Your rehearsal"
    stamp = f"{sample + 1} / {len(SAMPLES)}" if sample is not None else span(focus)
    line = re.sub(
        r"\[pause\]",
        '<strong class="beat">Ⅱ Pause</strong>',
        escape(focus["example"]),
        flags=re.IGNORECASE,
    )
    keep = f"<p><b>What to keep</b><br>{escape(focus['keep'])}</p>" if focus.get("keep") else ""
    original = "Original sentence" if sample is not None else "Original transcript"
    return f"""
    <div class="tip">
      <div class="tagline"><span>{badge}</span><span>{stamp}</span></div>
      <h2>{escape(focus["headline"])}</h2>
      {keep}
      <p>{escape(focus["why"])}</p>
      <div class="reading"><small>Try saying it this way</small><blockquote>{line}</blockquote></div>
      <details><summary>{original}</summary><p>{escape(focus["text"])}</p></details>
      <details><summary>How to practice</summary>
      <p>{escape(focus["cue"])}</p><p><b>Ask a listener</b><br>{escape(focus["check"])}</p></details>
    </div>"""


def sample_card(index):
    index %= len(SAMPLES)
    # Synthetic timings drive the normal coaching rules. No invented timestamps are displayed.
    words = [dict(text=t, start=i, end=i + 1) for i, t in enumerate(SAMPLES[index].split())]
    return coaching_card(choose_exercise(words), index)


def next_example(index):
    index = (index + 1) % len(SAMPLES)
    return index, sample_card(index)


def reset_guide(index):
    """A different recording must never keep the last recording’s results."""
    return (
        "",
        "",
        sample_card(index),
        gr.update(visible=True),
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False),
    )


def analyze(video, start, mode):
    if not video:
        raise gr.Error("Choose a recording first.")
    if mode not in (SPEECH, FULL) or (mode == FULL and not full_available()):
        raise gr.Error(
            "Full analysis needs the vision models and an OpenRouter key. Choose Speech only."
        )
    if start is not None and start < 0:
        raise gr.Error("The presenter start time must be zero or later.")
    selected = []
    try:
        for log, guide, technical in report_downloads(
            video, start, mode == SPEECH, on_focus=selected.append
        ):
            status = log.splitlines()[-1].split("] ", 1)[-1]
            if guide:
                card = coaching_card(selected[-1] if selected else None)
                yield (
                    "Guide ready · Download below",
                    log,
                    card,
                    gr.update(visible=False),
                    gr.update(value=guide, visible=True),
                    gr.update(value=technical, visible=bool(technical)),
                )
            else:
                yield (
                    status,
                    log,
                    gr.skip(),
                    gr.skip(),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                )
    except Exception as exc:
        raise gr.Error(
            "Analysis stopped. Check the recording, audio track and presenter start time. See the terminal for details."
        ) from exc


def mode_info(mode):
    if mode == FULL:
        return "Adds a technical report. Sends excerpts and measurements to OpenRouter’s free route. May take several minutes."
    return "Runs on the host computer. No account or API key needed."


def build_app():
    vision = full_available()
    with gr.Blocks(title="PRISM · Presentation coach", analytics_enabled=False) as demo:
        gr.HTML("""
          <header class="brandbar">
            <div class="wordmark"><svg viewBox="0 0 40 38" width="38" height="36" aria-hidden="true">
              <path fill="#0b5c50" d="M20 1 1 35h13l13-22Z"/>
              <path fill="#27a88b" d="m28 15-6 11 5 9h12Z"/>
              <path fill="#e8ac4d" d="m20 28-4 7h8Z"/></svg>PRISM</div>
            <span class="brandnote">Presentation coach</span>
          </header>
          <div class="intro"><h1>Practice your next talk.</h1>
          <p>Find a moment to replay, try a small change, and hear the difference.</p></div>
        """)
        example = gr.State(0)
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=6, min_width=300, elem_id="recording"):
                gr.HTML('<h2 class="section-title">Your recording</h2>')
                video = gr.File(
                    label="Upload a presentation",
                    show_label=False,
                    type="filepath",
                    file_types=[".mp4", ".mov", ".mkv", ".avi"],
                    elem_id="dropzone",
                    height=144,
                )
                gr.HTML(
                    '<div class="formats">MP4, MOV, MKV or AVI · Include an audible speech track</div>'
                )
                with gr.Row(elem_id="settings"):
                    mode = gr.Radio(
                        [SPEECH, FULL] if vision else [SPEECH],
                        value=SPEECH,
                        label="Analysis",
                        scale=3,
                        min_width=220,
                        elem_id="mode",
                    )
                    start = gr.Number(
                        value=0,
                        minimum=0,
                        label="Start at (seconds)",
                        scale=1,
                        min_width=145,
                        elem_id="start",
                    )
                hint = gr.Markdown(mode_info(SPEECH), elem_id="privacy")
                mode.change(mode_info, mode, hint, queue=False, api_name=False)
                submit = gr.Button("Create rehearsal guide  →", variant="primary", elem_id="create")
                status = gr.Markdown("", elem_id="status")
                guide = gr.File(label="Rehearsal guide · PDF", visible=False, interactive=False)
                technical = gr.File(
                    label="Technical report · PDF", visible=False, interactive=False
                )
            with gr.Column(scale=5, min_width=300, elem_id="coach"):
                card = gr.HTML(sample_card(0), elem_id="exercise")
                cycle = gr.Button("Next example   →", elem_id="cycle")
                cycle.click(next_example, example, [example, card], queue=False, api_name=False)
        with gr.Accordion("Recording tips and privacy", open=False, elem_id="help"):
            gr.Markdown(
                "**Start time** skips introductions. Enter 30 if your talk starts half a minute into the video.\n\n"
                "**Speech only** works with a laptop and uses a local speech model. The first run downloads the model. "
                "The rehearsal prompts are designed for English.\n\n"
                "**Speech + slides** appears on computers configured with the detector, vision tools and a free-route key. "
                "Use recordings you have permission to process.\n\n"
                "**Files** are processed on the computer running PRISM. Local copies and outputs can remain on that computer. "
                "If you are using a shared link, the host receives your upload."
            )
        with gr.Accordion("Processing log", open=False, elem_id="logs"):
            log = gr.Textbox(show_label=False, lines=6, interactive=False)
        results = [status, log, card, cycle, guide, technical]
        video.change(reset_guide, example, results, queue=False, api_name=False)
        submit.click(
            analyze,
            [video, start, mode],
            results,
            show_progress="minimal",
            concurrency_limit=1,
            api_name=False,
        )
    return demo.queue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--open", action="store_true", help="Open the app in a browser")
    args = parser.parse_args()
    build_app().launch(
        share=args.share,
        inbrowser=args.open,
        css=CSS,
        footer_links=[],
        theme=gr.themes.Base(font=["system-ui", "sans-serif"]),
    )
