"""Run local speech coaching or the full slide-aware workflow without a UI dependency."""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import List

from .agents.tools.speech_analysis_tool import analyze_speech_tool
from .alignment import build_payloads
from .config.runtime import PROJECT_ROOT
from .config.thresholds import DEFAULT_THRESHOLDS_PATH, load_thresholds
from .reporting.rehearsal import render_guide, words_from_speech


def _push_log(log_lines: List[str], message: str) -> str:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {message}"
    print(line, flush=True)
    log_lines.append(line)
    return "\n".join(log_lines)


def _new_run_directory():
    output_root = PROJECT_ROOT / "data" / "outputs" / "gradio"
    output_root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=output_root))


def generate_report_pdf_from_video(
    video_path: str,
    presenter_start_sec: float | None = None,
    speech_only: bool = False,
    *,
    on_focus=None,
):
    if not video_path:
        raise ValueError("Video file is required.")

    presenter_start_sec = float(presenter_start_sec or 0)
    if not math.isfinite(presenter_start_sec) or presenter_start_sec < 0:
        raise ValueError("Presenter start must be a non-negative time in seconds.")

    log_lines: List[str] = []
    thresholds = load_thresholds(DEFAULT_THRESHOLDS_PATH)
    speech_cfg = thresholds["speech"]
    slides_cfg = thresholds["slides"]
    whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "small")
    language = os.getenv("WHISPER_LANGUAGE", "en")

    logs_text = _push_log(
        log_lines, "Transcribing speech locally" if speech_only else "Step 1/7: Speech analysis"
    )
    yield logs_text, None

    def speech_stage():
        return analyze_speech_tool(
            video_path=video_path,
            language=language,
            whisper_model_size=whisper_model_size,
            intelligibility_segment_len=speech_cfg["intelligibility_segment_len"],
            presenter_start_sec=presenter_start_sec,
        )

    if speech_only:
        # This path needs neither a detector checkpoint nor an OpenRouter key.
        speech = speech_stage()
        directory = _new_run_directory()
        guide = render_guide(
            directory / "presentation_feedback_report.pdf",
            {},
            {},
            words_from_speech(speech),
            Path(video_path).stem.replace("_", " "),
            on_focus=on_focus,
        )
        yield _push_log(log_lines, "Speech-only rehearsal guide ready"), str(guide)
        return

    from . import visual_stages
    from .reporting import combined_recommendations as reporting

    def slide_stage():
        return visual_stages.extract_slides(video_path, slides_cfg)

    if slides_cfg.get("adaptive", False):
        from concurrent.futures import ThreadPoolExecutor

        logs_text = _push_log(log_lines, "Step 2/7: Slide detection and OCR alongside speech")
        yield logs_text, None
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(speech_stage)
            slide_result = slide_stage()
            speech_result = pending.result()
    else:
        speech_result = speech_stage()
        yield _push_log(log_lines, "Step 2/7: Slide detection and OCR"), None
        slide_result = slide_stage()
    slide_count = len(slide_result.get("segments", []))
    logs_text = _push_log(log_lines, f"Slide analysis done with {slide_count} slides")
    yield logs_text, None

    gaze_result, emotion_result, gesture_result = yield from visual_stages.analyze_delivery(
        video_path,
        presenter_start_sec,
        slide_result,
        thresholds,
        lambda message: _push_log(log_lines, message),
    )
    logs_text = _push_log(log_lines, "Step 5/7: Build payloads")
    yield logs_text, None
    content_payload, visual_payload = build_payloads(
        speech_result=speech_result,
        slide_result=slide_result,
        clothing_result=None,
        gaze_result=gaze_result,
        emotion_result=emotion_result,
        gesture_result=gesture_result,
    )

    run_dir = _new_run_directory()

    for name, payload in (
        ("content_report_payload.json", content_payload),
        ("visual_report_payload.json", visual_payload),
    ):
        (run_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    logs_text = _push_log(log_lines, "Step 6/7: LLM recommendations and PDF")
    yield logs_text, None
    content_cfg = reporting.ContentRunConfig(max_concurrency=1, max_retries=4, backoff_base_sec=1.5)
    visual_cfg = reporting.VisualRunConfig(max_concurrency=1, max_retries=4, backoff_base_sec=1.5)
    results = asyncio.run(
        reporting.run_combined_recommendations(
            content_report_payload=content_payload,
            transcript_words=words_from_speech(speech_result),
            presentation_name=Path(video_path).stem.replace("_", " "),
            visual_report_payload=visual_payload,
            output_dir=run_dir,
            content_cfg=content_cfg,
            visual_cfg=visual_cfg,
            on_focus=on_focus,
        )
    )

    logs_text = _push_log(log_lines, "Step 7/7: Done")
    yield logs_text, results["paths"]["combined_pdf"]


def report_downloads(video_path, presenter_start_sec, speech_only=False, *, on_focus=None):
    for log, guide in generate_report_pdf_from_video(
        video_path, presenter_start_sec, speech_only, on_focus=on_focus
    ):
        appendix = Path(guide).with_name("technical_report.pdf") if guide else None
        yield log, guide, str(appendix) if appendix and appendix.is_file() else None
