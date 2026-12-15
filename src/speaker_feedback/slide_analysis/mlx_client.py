"""Run the optional Apple Silicon model in its own Python environment."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2

from speaker_feedback.config.runtime import PROJECT_ROOT

PYTHON = PROJECT_ROOT / ".venv/prism-mlx/bin/python"
CHECKPOINT = Path(
    os.getenv(
        "PRISM_MLX_MODEL",
        Path.home()
        / ".cache/huggingface/hub/models--mlx-community--Qwen2.5-VL-3B-Instruct-4bit/snapshots/46d4cf06a06ffc1a766c214174f9cbed2f45bcab",
    )
)


def enabled():
    choice = os.getenv("PRISM_OCR_DEVICE", "auto")
    return choice == "mlx" or (
        choice == "auto"
        and PYTHON.is_file()
        and (CHECKPOINT / "config.json").is_file()
        and not os.getenv("OCR_MODEL_ID")
    )


class MLXClient:
    def __init__(self):
        self.worker = subprocess.Popen(
            [str(PYTHON), str(Path(__file__).with_name("mlx_worker.py")), str(CHECKPOINT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        if self.worker.stdout.readline().strip() != "ready":
            self.close()
            raise RuntimeError("MLX worker failed to load the local model.")

    def generate(self, frame, prompt):
        started = time.monotonic()
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder) / "crop.png"
            if not cv2.imwrite(str(image), frame):
                raise RuntimeError("Could not prepare the slide image.")
            self.worker.stdin.write(json.dumps({"image": str(image), "prompt": prompt}) + "\n")
            self.worker.stdin.flush()
            reply = json.loads(self.worker.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        print(f"MLX OCR crop: {time.monotonic() - started:.1f}s", flush=True)
        return reply["text"]

    def close(self):
        self.worker.stdin.close()
        try:
            self.worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
        self.worker.stdout.close()
