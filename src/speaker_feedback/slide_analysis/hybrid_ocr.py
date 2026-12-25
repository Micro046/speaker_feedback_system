"""English development OCR routing using persistent local model workers."""
import base64
import json
import math
import os
import re
import select
import subprocess
from pathlib import Path

MODEL_REVISION = "851c006e80dd9326f526897522b40fc1e136cc30"
LAYOUT_PROMPT = (
    "Transcribe the presentation-relevant text visible on this slide, "
    "preserving its original language and wording. "
    "Include titles, headings, body text, lists, relevant diagram labels, "
    "captions, visible links, and readable footer or branding labels. "
    "Follow the natural reading order of the slide, reading each "
    "text block completely before moving to the next one. "
    "Do not transcribe incidental small text inside illustrative "
    "photographs, magazine covers, or thumbnails. "
    "When a screenshot itself is the main presentation content, "
    "retain its relevant readable text. "
    "Do not summarize, translate, invent, or correct the text. "
    "Return plain text only. If nothing is readable, return NO_SLIDE."
)


def fallback_reason(text, confidence):
    """Phase 0.10G frozen English policy, not a calibrated probability."""
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid OCR confidence")
    if confidence < 0.88:
        return "low_confidence"
    if len(re.findall(r"[a-z0-9]+", text.lower())) < 3:
        return "insufficient_tokens"
    if re.search(r"[A-Za-z]{18,}", text):
        return "possible_fused_word"
    return None


def route_english(primary, fallback):
    """Invoke the fallback callable only when the frozen rule requests it."""
    reason = fallback_reason(primary["text"], primary["confidence"])
    result = {
        "text": primary["text"],
        "source": "primary",
        "fallback_reason": reason,
        "status": "produced",
        "primary": primary,
        "fallback": None,
    }
    if reason:
        second = fallback()
        result.update(fallback=second, source="qwen3.5", text=second["text"])
        if (
            not second["text"].strip()
            or re.fullmatch(r"no[ _]+slide[.!]?", second["text"].strip(), re.I)
            or second.get("generation_limit_reached", False)
        ):
            # Do not infer slide absence or silently accept questionable text.
            result.update(text="", status="unresolved")
    return result


class Worker:
    """One isolated interpreter; stdout is a JSON-lines data channel."""

    def __init__(self, command, logfile, cpu=False, timeout=180):
        self.command = list(map(str, command))
        self.logfile = Path(logfile)
        self.cpu = cpu
        self.timeout = timeout
        self.process = None

    def request(self, image):
        if self.process is None:
            env = os.environ.copy()
            env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                       HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
            env.pop("OPEN_ROUTER", None)
            if self.cpu:
                env["CUDA_VISIBLE_DEVICES"] = ""
            with self.logfile.open("a", encoding="utf-8") as log:
                self.process = subprocess.Popen(
                    self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=log, text=True, encoding="utf-8", bufsize=1, env=env,
                )
        p = self.process
        try:
            if p.poll() is not None:
                raise RuntimeError("OCR worker exited")
            p.stdin.write(json.dumps({"image": image}) + "\n")
            p.stdin.flush()
            if not select.select([p.stdout], [], [], self.timeout)[0]:
                raise TimeoutError("OCR worker response timed out")
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("OCR worker returned no response")
            message = json.loads(line)
            if not message["ok"]:
                raise RuntimeError(message["error"])
            return message["result"]
        except Exception as exc:
            self.close()
            raise RuntimeError(f"OCR worker failed; see {self.logfile}: {exc}") from exc

    def close(self):
        p, self.process = self.process, None
        if p is None:
            return
        try:
            if p.stdin:
                p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        finally:
            if p.stdout:
                p.stdout.close()


class HybridOCR:
    """English-only candidate. Other languages must use an explicit backend."""

    def __init__(self, primary_python, vlm_python, ocr_dir, qwen_dir, logdir,
                 language="en"):
        if language != "en":
            raise ValueError("Hybrid OCR candidate is validated only on English development data")
        script = Path(__file__).with_name("hybrid_ocr_worker.py")
        logdir = Path(logdir)
        logdir.mkdir(parents=True, exist_ok=True)
        self.primary = Worker(
            [primary_python, "-u", script, "primary", ocr_dir],
            logdir / "primary_worker.log", cpu=True,
        )
        self.fallback = Worker(
            [vlm_python, "-u", script, "fallback", qwen_dir],
            logdir / "fallback_worker.log",
        )

    def recognize(self, frame):
        import cv2
        ok, encoded = cv2.imencode(".png", frame)  # lossless local transfer
        if not ok:
            raise ValueError("Image encoding failed")
        image = base64.b64encode(encoded.tobytes()).decode("ascii")
        primary = self.primary.request(image)
        return route_english(primary, lambda: self.fallback.request(image))

    def close(self):
        try:
            self.primary.close()
        finally:
            self.fallback.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
