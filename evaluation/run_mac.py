"""Run one timed Mac evaluation. Use a fresh output folder for performance measurements."""

import argparse
import functools
import json
import os
import pickle
import time
from pathlib import Path

import httpx
from agents import OpenAIChatCompletionsModel, set_tracing_disabled
from dotenv import dotenv_values
from openai import AsyncOpenAI

root = Path(__file__).resolve().parents[1]

PRESENTER_START = {
    "emily": 24.64,
    "schoolwiki": 0,
    "erik-hanberg": 0,
    "wikimania-age-verification": 0,
    "entity-explosion": 0,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", choices=sorted(PRESENTER_START))
    name = parser.parse_args().recording
    presenter_start = PRESENTER_START[name]
    out = root / "data/outputs/optimized" / name
    out.mkdir(exist_ok=True, parents=True)
    os.environ["PRISM_OCR_DEVICE"] = "mlx"
    video = (
        root
        / "data/inputs"
        / ("emily-johnston-3mt.mp4" if name == "emily" else f"pilot/{name}.mp4")
    )
    model = "openrouter/free"
    secret = dotenv_values(root / ".env").get("OPEN_ROUTER")
    assert secret, "OPEN_ROUTER key is missing"
    with httpx.Client(timeout=25, headers={"Authorization": f"Bearer {secret}"}) as client:
        res = client.get("https://openrouter.ai/api/v1/key")
        res.raise_for_status()
        print("OpenRouter authentication verified", flush=True)
    os.environ["DETECTRON_MODEL_PATH"] = str(root / "data/models/model_best.pth")
    os.environ["DETECTRON_CONFIG_PATH"] = str(root / "data/models/my_custom_config.yaml")
    os.environ["SF_OFFLINE_MODE"] = "0"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    set_tracing_disabled(True)

    import torch

    from speaker_feedback import pipeline, visual_stages

    if not hasattr(torch.compiler, "is_compiling"):
        from torch._dynamo import is_compiling

        torch.compiler.is_compiling = is_compiling
    from speaker_feedback.agents.tools import slide_ocr_tool
    from speaker_feedback.reporting import combined_recommendations as report
    from speaker_feedback.slide_analysis import slide_refine_ocr

    def save_json(path, payload):
        path.write_text(
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
            )
        )

    def cache_stage(owner, name):
        func = getattr(owner, name)
        cache = out / f"{name}.pkl"

        @functools.wraps(func)
        def measured(*args, **kwargs):
            started = time.monotonic()
            if cache.exists():
                print(f"{name}: reusing this run's completed stage", flush=True)
                with cache.open("rb") as source:
                    return pickle.load(source)
            print(f"{name}: started", flush=True)
            result = func(*args, **kwargs)
            if name == "analyze_speech_tool":
                starts = [w["start"] for seg in result["segments_raw"] for w in seg["words"]]
                assert starts and min(starts) >= presenter_start
                print(f"Presenter start {presenter_start}, first word {min(starts)}", flush=True)
            with cache.with_suffix(".tmp").open("wb") as target:
                pickle.dump(result, target)
            cache.with_suffix(".tmp").replace(cache)
            print(f"{name}: completed in {time.monotonic() - started:.1f}s", flush=True)
            return result

        setattr(owner, name, measured)

    cache_stage(slide_ocr_tool, "detect_transitions_and_segments")
    for stage_name in [
        "analyze_speech_tool",
        "slide_extraction_tool",
        "build_face_cache_tool",
        "gaze_analysis_tool",
        "emotion_analysis_tool",
        "gesture_analysis_tool",
    ]:
        cache_stage(pipeline if stage_name == "analyze_speech_tool" else visual_stages, stage_name)

    if os.environ.get("PRISM_OCR_DEVICE") == "mlx":
        import subprocess

        import cv2

        def mlx_crop(self, frame, prompt):
            started = time.monotonic()
            if not getattr(self, "_worker", None):
                self._worker = subprocess.Popen(
                    [
                        str(root / ".venv/prism-mlx/bin/python"),
                        str(root / "evaluation/mlx_worker.py"),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                )
                if self._worker.stdout.readline().strip() != "ready":
                    raise RuntimeError("MLX worker did not initialize")
            image = out / "ocr-crop.png"
            if not cv2.imwrite(str(image), frame):
                raise RuntimeError("Could not save OCR crop")
            self._worker.stdin.write(json.dumps({"image": str(image), "prompt": prompt}) + "\n")
            self._worker.stdin.flush()
            reply = json.loads(self._worker.stdout.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            print(f"MLX OCR crop: {time.monotonic() - started:.1f}s", flush=True)
            return reply["text"]

        def mlx_rich(self, image_path):
            image = cv2.imread(image_path)
            if image is None:
                return {"description": "", "key_takeaway": "", "layout": ""}
            raw = mlx_crop(self, image, self.cfg.desc_prompt)
            return {
                "description": self._parse_tag(raw, "DESC") or self._strip_tag_markers(raw),
                "key_takeaway": self._parse_tag(raw, "TAKEAWAY") or "",
                "layout": self._parse_tag(raw, "LAYOUT") or self._strip_tag_markers(raw),
            }

        original_unload = slide_refine_ocr.SlideOCRRefiner.unload

        def unload_worker(self):
            if getattr(self, "_worker", None):
                self._worker.stdin.close()
                self._worker.wait()
                self._worker = None
            original_unload(self)

        slide_refine_ocr.SlideOCRRefiner._generate_content_from_crop = mlx_crop
        slide_refine_ocr.SlideOCRRefiner._rich_analysis = mlx_rich
        slide_refine_ocr.SlideOCRRefiner.unload = unload_worker

    async def log_response(response):
        await response.aread()
        data = response.json()
        usage = data.get("usage") or {}
        entry = {"http_status": response.status_code, "model": data.get("model"), "usage": usage}
        if not response.is_success:
            error = data.get("error") or {}
            entry["error"] = str(error.get("message", ""))[:300]
        with (out / "openrouter-requests.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    original_run = report.run_combined_recommendations

    async def run_report(**kwargs):
        save_json(out / "content-payload.json", kwargs["content_report_payload"])
        save_json(out / "visual-payload.json", kwargs["visual_report_payload"])
        for key in ("content_cfg", "visual_cfg"):
            kwargs[key].max_concurrency = 3
            kwargs[key].max_retries = 1
        kwargs["output_dir"] = out
        kwargs["model_name"] = model
        async with httpx.AsyncClient(
            timeout=75, event_hooks=report.FreeRoutePacer().hooks(log_response)
        ) as http_client:
            client = AsyncOpenAI(
                base_url=report.OPEN_ROUTER_BASE_URL,
                api_key=secret,
                http_client=http_client,
                max_retries=0,
            )
            original = report._load_open_router_model
            report._load_open_router_model = lambda model_name=model: OpenAIChatCompletionsModel(
                model=model, openai_client=client
            )
            try:
                result = await original_run(**kwargs)
            finally:
                report._load_open_router_model = original
            save_json(out / "content-report.json", result["content_report"])
            save_json(out / "visual-report.json", result["visual_report"])
            return result

    report.run_combined_recommendations = run_report

    started = time.monotonic()
    for log, pdf in pipeline.generate_report_pdf_from_video(
        str(video), presenter_start_sec=presenter_start
    ):
        print(f"{time.monotonic() - started:.1f}s {log.splitlines()[-1]}", flush=True)
    print("PDF:", pdf, flush=True)

    assert pdf and Path(pdf).is_file()


if __name__ == "__main__":
    main()
