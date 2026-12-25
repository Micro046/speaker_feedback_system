"""Explicit local configuration. No checkpoint discovery or automatic downloads."""
import json
import os
from pathlib import Path

REQUIRED=("detector_weights","detector_config","legacy_python","models_python",
          "qwen_dir","gate_config","hf_home","whisper_cache")
OPTIONAL=("modern_ocr_python","modern_ocr_dir")
QWEN_REVISION="851c006e80dd9326f526897522b40fc1e136cc30"

def read_offline_config():
    value=os.getenv("PRISM_LOCAL_CONFIG")
    if not value: raise RuntimeError("Set PRISM_LOCAL_CONFIG to an existing local configuration file.")
    cfg=json.loads(Path(value).expanduser().read_text(encoding="utf8"))
    paths={}
    for key in REQUIRED+OPTIONAL:
        if key not in cfg and key in OPTIONAL: continue
        p=Path(cfg[key]).expanduser()
        if not p.is_absolute() or not p.exists():
            raise RuntimeError(f"Local asset not available: {key}")
        paths[key]=p
    if paths["qwen_dir"].name!=QWEN_REVISION or not (paths["qwen_dir"]/"config.json").is_file():
        raise RuntimeError("Expected cached Qwen3.5 revision missing.")
    if not (paths["whisper_cache"]/"whisper/small.pt").is_file():
        raise RuntimeError("English Whisper Small checkpoint is not cached.")
    for key in ("legacy_python","models_python","modern_ocr_python"):
        if key in paths and not os.access(paths[key],os.X_OK):
            raise RuntimeError(f"Interpreter is not executable: {key}")
    if ("modern_ocr_python" in paths)!=("modern_ocr_dir" in paths):
        raise RuntimeError("Specify both experimental OCR paths or neither.")
    return paths

def local_available():
    try:
        read_offline_config()
        return True
    except (OSError,ValueError,KeyError,TypeError,RuntimeError):
        return False
