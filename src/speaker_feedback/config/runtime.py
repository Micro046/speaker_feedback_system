"""Local paths and model configuration shared by the app and evaluation runner."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env", override=True)

LOCAL_MODELS = PROJECT_ROOT / "data" / "models"
DEFAULT_DETECTRON_MODEL_PATH = LOCAL_MODELS / "model_best.pth"
DEFAULT_DETECTRON_CONFIG_PATH = LOCAL_MODELS / "my_custom_config.yaml"
if not DEFAULT_DETECTRON_MODEL_PATH.is_file():
    DEFAULT_DETECTRON_MODEL_PATH = Path("/datasets/model_best/model_best.pth")
if not DEFAULT_DETECTRON_CONFIG_PATH.is_file():
    DEFAULT_DETECTRON_CONFIG_PATH = Path("/notebooks/data/cache/my_custom_config.yaml")
DEFAULT_OCR_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

OFFLINE_MODE = os.getenv("SF_OFFLINE_MODE", "1") == "1"
if OFFLINE_MODE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def resolve_path(env_key: str, default_path: Path) -> str:
    value = os.getenv(env_key)
    path = Path(value) if value else default_path
    if not path.exists():
        raise RuntimeError(f"{env_key} not found. Set it in .env or place the file at {path}")
    return str(path)
