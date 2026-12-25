# Local PRISM release: environment and launch

This page records the verified configuration, rather than claiming a fresh installation was tested. Use isolated Python 3.11 environments. Do not install into a shared system Python. Model weights and private inputs are not included in the repository. The archived setup guide describes a previous application.

## Runtime environments

| Environment | Tested components |
|---|---|
| Main | Python 3.11.15, torch 2.2.2+cu121, torchvision 0.17.2+cu121, Gradio 6.17.3, whisper-timestamped 1.15.9, openai-whisper 20250625, numpy 1.26.4, opencv-contrib-python-headless 4.11.0.86, MoviePy 2.2.1, reportlab 5.1.0, Detectron2 revision 120de07ce38535a4ad7de8b0d88112a6d4f693c5 |
| Legacy OCR worker | rapidocr-onnxruntime 1.4.4, onnxruntime 1.20.1, numpy 1.26.4, opencv-python 4.11.0.86 |
| Vision model worker | torch 2.9.1+cu128, transformers 5.3.0; CUDA and BF16 support; description worker requires at least 12 GiB free GPU memory |
| Optional experimental OCR worker | rapidocr 3.10.1, onnxruntime 1.20.1, PP-OCRv6 small ONNX models |

The main and vision model workers intentionally use different PyTorch versions. Do not merge the environments. Standalone speech mode can omit slide workers. The existing requirements files are not a complete lock of this multi-environment configuration. The [observed four-environment package inventories](../requirements/snapshots/README.md) now record all tested package versions and the Detectron2 commit. They do not establish a successful fresh installation; a portable clean-install reproduction and hash-pinned wheel lock remain follow-up tasks.

## Local assets and configuration

Configure `PRISM_LOCAL_CONFIG` to a JSON file outside the Git checkout. Each value must be an existing absolute path on the host. The following is a template, not a runnable configuration:

```json
{
  "detector_weights": "/absolute/path/model_best.pth",
  "detector_config": "/absolute/path/my_custom_config.yaml",
  "legacy_python": "/absolute/path/legacy-ocr/bin/python",
  "models_python": "/absolute/path/vision-models/bin/python",
  "qwen_dir": "/absolute/path/851c006e80dd9326f526897522b40fc1e136cc30",
  "gate_config": "/absolute/path/repository/src/speaker_feedback/config/frozen_screen_gate.json",
  "hf_home": "/absolute/path/hf-cache",
  "whisper_cache": "/absolute/path/whisper-cache"
}
```

For the optional experimental backend add both `modern_ocr_python` and `modern_ocr_dir` (directory with verified ONNX files). Use authorized original detector assets and public model caches. The detector notebook verifies detector asset identity. Model revisions:

- Whisper Small: `whisper_cache/whisper/small.pt`, SHA256 `9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794`.
- Qwen/Qwen3.5-2B: `851c006e80dd9326f526897522b40fc1e136cc30`.
- google/siglip2-base-patch16-224: `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` under the Hugging Face cache.
- Experimental PP-OCRv6 detection SHA256: `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f`; recognition SHA256: `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884`.

## Launch after preparing the environments and caches

The tested Linux workstation uses a private launcher. The following equivalent shell settings are a portable template for an already provisioned host, not a fresh installation recipe. Set all three paths first. Run from the checkout. Do not use an existing .env or a public share flag.

```bash
# Replace these path values on your machine.
PRISM_PY=/absolute/path/main/bin/python
export PRISM_LOCAL_CONFIG=/absolute/path/local-config.json
export PRISM_REPORT_ROOT=/absolute/path/private-reports
test ! -e .env || { echo "Use a checkout without .env"; exit 1; }
umask 077
mkdir -p "$PRISM_REPORT_ROOT/gradio_cache"
chmod 700 "$PRISM_REPORT_ROOT" "$PRISM_REPORT_ROOT/gradio_cache"
unset OPEN_ROUTER OPENROUTER_API_KEY OPENAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN GRADIO_SHARE
export HF_HOME=$("$PRISM_PY" -c 'import os,json; print(json.load(open(os.environ["PRISM_LOCAL_CONFIG"]))["hf_home"])')
export XDG_CACHE_HOME=$("$PRISM_PY" -c 'import os,json; print(json.load(open(os.environ["PRISM_LOCAL_CONFIG"]))["whisper_cache"])')
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export SF_OFFLINE_MODE=1 GRADIO_ANALYTICS_ENABLED=False OPENAI_AGENTS_DISABLE_TRACING=1
export WHISPER_MODEL_SIZE=small WHISPER_LANGUAGE=en
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false
export GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT=7861
export GRADIO_TEMP_DIR="$PRISM_REPORT_ROOT/gradio_cache" TMPDIR="$PRISM_REPORT_ROOT"
"$PRISM_PY" gradio_app.py
```

For speech-only offline use the same main interpreter and environment flags, set XDG_CACHE_HOME directly to the cached Whisper directory, and omit PRISM_LOCAL_CONFIG and the vision-model paths. For a remote server use an authorized SSH tunnel; do not expose its port publicly.

Choose the appropriate recording layout and enter the actual presenter start time after introductions. Use original RapidOCR by default. Download the guide and diagnostics; slide mode additionally provides a technical report. Stop the server with Ctrl+C. Output directories are intentionally not automatically deleted. Check recognized text and source references before acting on advice.
