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

from speaker_feedback.config import runtime
from speaker_feedback.config.offline import local_available  # noqa: E402
from speaker_feedback.pipeline import report_downloads  # noqa: E402
from speaker_feedback.reporting.rehearsal import choose_exercise, span  # noqa: E402

CSS = (SRC / "speaker_feedback" / "ui.css").read_text(encoding="utf-8")
SPEECH = "Speech only"
FULL = "Speech + slides (legacy remote)"
LOCAL = "Speech + slides (local)"
INPUT_MODES = [("Camera or mixed recording","camera_or_mixed"), ("Slides fill video frame","slide_only"), ("Fixed screen-share viewport","fixed_region")]
OCR_MODES = [("Original RapidOCR (default)","legacy"),("Enhanced OCR (experimental)","experimental_hybrid")]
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


def release_card(focus):
    entry=focus.get("entry")
    if not entry:
        return '<div class="tip"><h2>No specific rehearsal cue selected</h2><p>Review the guide and coverage diagnostics. This is not a quality rating.</p></div>'
    kind=entry["coaching_role"]
    tag={"verification":"Check source", "retain":"Keep this example", "optional_follow_up":"Optional comparison"}.get(kind,"Your rehearsal")
    timestamp=span(entry)
    quote_parts=entry.get("practice_blocks") or ([entry["quote"]] if entry.get("quote") else [])
    quote_html="".join(f"<p>{escape(q['text'])}</p>" for q in quote_parts)
    examples=f'<details><summary>Original automatically recognized wording</summary>{quote_html}</details>' if quote_html else ""
    return f"""<div class="tip">
      <div class="tagline"><span>{escape(tag)}</span><span>{escape(timestamp)}</span></div>
      <h2>{escape(entry["title"])}</h2>
      <p>Item #{int(entry["id"])} in the rehearsal guide.</p>
      <div class="reading"><small>{'Verify' if kind=='verification' else 'Try'}</small><p>{escape(entry["action"])}</p></div>
      {examples}
      <details><summary>How to check</summary><p>{escape(entry["check"])}</p></details>
    </div>"""


def coaching_card(focus, sample=None):
    """Render only escaped source text and exercises selected by the PDF renderer."""
    if focus and focus.get("coaching_release"):
        return release_card(focus)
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
        gr.update(value=None, visible=False),
    )


def analyze(video, start, mode, input_mode="camera_or_mixed",ocr_mode="legacy",region_text=""):
    if not video:
        raise gr.Error("Choose a recording first.")
    if mode == LOCAL and not local_available():
        raise gr.Error("Local slide analysis is not configured. See the workstation launch instructions.")
    if mode not in (SPEECH, FULL, LOCAL) or (mode == FULL and not full_available()):
        raise gr.Error(
            "Full analysis needs the vision models and an OpenRouter key. Choose Speech only."
        )
    if start is not None and start < 0:
        raise gr.Error("The presenter start time must be zero or later.")
    if mode == LOCAL and input_mode == "fixed_region":
        from speaker_feedback.slide_analysis.fixed_region import parse_region
        try:
            parse_region(region_text)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
    selected = []
    try:
        for log, guide, technical, diagnostics in report_downloads(
            video, start, mode == SPEECH, on_focus=selected.append, local_slides=mode == LOCAL,
            input_mode=input_mode,ocr_mode=ocr_mode,region_text=region_text,include_diagnostics=True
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
                    gr.update(value=diagnostics, visible=bool(diagnostics)),
                )
            else:
                yield (
                    status,
                    log,
                    gr.skip(),
                    gr.skip(),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                    gr.update(value=None, visible=False),
                )
    except Exception as exc:
        raise gr.Error(
            "Analysis stopped. Check the recording, audio track and presenter start time. See the terminal for details."
        ) from exc


def mode_info(mode):
    if mode == LOCAL:
        return "English local rehearsal guide, coaching diagnostics and slide evidence. No API key. Does not analyze faces, gaze or gestures. Experimental OCR is optional."
    if mode == FULL:
        return "Adds a technical report. Sends excerpts and measurements to OpenRouter’s free route. May take several minutes."
    return "English rehearsal guide and coaching diagnostics. Runs on the host computer. No account or API key needed."


def build_app():
    vision = full_available()
    offline = local_available()
    choices = [SPEECH] + ([LOCAL] if offline else []) + ([FULL] if vision else [])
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
                    file_types=[".mp4", ".mov", ".mkv", ".avi", ".webm"],
                    elem_id="dropzone",
                    height=144,
                )
                gr.HTML(
                    '<div class="formats">MP4, MOV, MKV, AVI or WebM · Include an audible speech track</div>'
                )
                with gr.Row(elem_id="settings"):
                    mode = gr.Radio(
                        choices,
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
                with gr.Column(visible=False) as offline_controls:
                    input_mode=gr.Radio(INPUT_MODES,value="camera_or_mixed",label="Recording layout")
                    ocr_mode=gr.Radio(OCR_MODES,value="legacy",label="Slide text backend")
                    region_text=gr.Textbox(label="Left, top, right, bottom (%)",visible=False,
                        placeholder="e.g. 10, 5, 75, 90",
                        info="Only if the same slide viewport remains visible throughout. Exclude chat/participant pane.")
                    input_mode.change(lambda v: gr.update(visible=v=="fixed_region"),input_mode,region_text,
                                      queue=False,api_name=False)
                hint = gr.Markdown(mode_info(SPEECH), elem_id="privacy")
                mode.change(lambda v:(mode_info(v),gr.update(visible=v==LOCAL)),mode,[hint,offline_controls],
                            queue=False,api_name=False)
                submit = gr.Button("Create rehearsal guide  →", variant="primary", elem_id="create")
                status = gr.Markdown("", elem_id="status")
                guide = gr.File(label="Rehearsal guide · PDF", visible=False, interactive=False)
                diagnostics = gr.File(label="Coaching diagnostics · PDF", visible=False, interactive=False)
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
                "**Speech only** uses a local speech model. This offline release needs the cached model. "
                "The rehearsal guide supports English speech.\n\n"
                "**Speech + slides (local)** uses local English OCR, visual descriptions and ASR. Fixed viewport mode assumes slides stay in that region. The automatic region can be wrong. No API is used. The legacy remote mode is separate and needs a key. "
                "Use recordings you have permission to process.\n\n"
                "**Files** are processed on the computer running PRISM. Local copies and outputs remain on that computer unless removed. "
                "If you are using a shared link, the host receives your upload."
            )
        with gr.Accordion("Processing log", open=False, elem_id="logs"):
            log = gr.Textbox(show_label=False, lines=6, interactive=False)
        results = [status, log, card, cycle, guide, technical, diagnostics]
        video.change(reset_guide, example, results, queue=False, api_name=False)
        submit.click(
            analyze,
            [video, start, mode,input_mode,ocr_mode,region_text],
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
