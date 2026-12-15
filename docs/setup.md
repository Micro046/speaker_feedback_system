# Set up PRISM

[Project overview](../README.md) · [Code guide](code-guide.md) · [Evaluation](../evaluation/README.md)

Run the commands from the repository root. The instructions use uv, Python 3.11 and a macOS shell. If the project already has a working `.venv`, keep it. The app opens locally by default. Only use `--share` if you intend to create a public Gradio link.

## Speech only

For a fresh checkout, install the [speech dependencies](../requirements/speech.txt).

```bash
uv venv --python 3.11
uv pip install -r requirements/speech.txt
.venv/bin/python gradio_app.py
```

1. Open the local URL printed by Gradio.
2. Upload an MP4, MOV, MKV or AVI file with an audible speech track.
3. Enter the time in seconds when the presenter begins. Leave it at zero for an untrimmed talk without an introduction.
4. Choose **Speech only** and generate the guide. The app selects this mode automatically when Detectron2 is absent.

The first run needs the Whisper model. MoviePy uses the bundled FFmpeg binary to decode the audio. No detector checkpoint, OpenRouter key or separate FFmpeg installation is needed for this path.

## Full analysis

Full mode adds slide detection, OCR, delivery measurements and remote coaching. Use the existing configured environment on the project Mac. The speech installation alone does not provide the full model stack.

### Model files

Keep model files out of Git. Place the matching detector pair together.

```text
data/models/
├── model_best.pth
├── my_custom_config.yaml
└── minilm/                      optional English similarity model
    ├── tokenizer.json
    └── model_qint8_arm64.onnx
```

The [dataset page](../Slides_Dataset.md) describes the image export. The [audit notebook](../notebooks/detector_training_audit.ipynb) documents the recovered configuration. The export alone cannot recreate the original training run.

### Environment

Copy [.env.example](../.env.example) to `.env` only if you do not have one. Set `OPEN_ROUTER` locally. Keep keys and recordings private.

| Setting | Default or purpose |
| --- | --- |
| `OPEN_ROUTER` | Required for full coaching. The default route is `openrouter/free`. |
| `DETECTRON_MODEL_PATH`, `DETECTRON_CONFIG_PATH` | Override the two local detector paths. |
| `WHISPER_MODEL_SIZE`, `WHISPER_LANGUAGE` | Default to `small` and `en`. The rehearsal rules are English-specific. |
| `OCR_MODEL_ID` | Default full app model is `Qwen/Qwen2.5-VL-3B-Instruct`. |
| `SF_OFFLINE_MODE` | Defaults to 1 for Hugging Face caches. Set to 0 when fetching missing weights. This setting does not disable OpenRouter. |

### Platform notes

- **Apple Silicon**. The development Mac uses PyTorch 2.2.2, torchvision 0.17.2, MediaPipe 0.10.21, facenet-pytorch 2.6.0, EmotiEffLib 1.1.1, Ultralytics 8.4.237, Transformers 4.57.6, RapidOCR ONNX Runtime 1.4.4 and openai-agents 0.27.0. Detectron2 was built from revision `120de07ce38535a4ad7de8b0d88112a6d4f693c5` with the C++ flag `-Wno-invalid-specialization`. These are environment notes. A fresh full install has not been validated.
- **Mac evaluation**. The [timed runner](../evaluation/run_mac.py) uses a separate `.venv/prism-mlx` environment with mlx-vlm 0.8.4 and a local four-bit Qwen snapshot. The normal Gradio app uses the Transformers backend. Their runtimes are not interchangeable.
- **CUDA and Paperspace**. The root [requirements file](../requirements.txt) contains CUDA 12.1 pins. The historical [setup script](../scripts/setup_env.sh) targets `/notebooks` and recreates that environment. Do not run it on an existing Mac setup.

Launch with `.venv/bin/python gradio_app.py`. Clear **Speech only** for a slide-based recording. Full analysis can take longer than the recording. For a live presentation, prepare reports in advance.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Only speech mode is available | Confirm you launched the environment with Detectron2 installed. |
| Model files are missing | Check both detector paths and whether the OCR weights are cached. |
| The transcript starts with the host | Set the presenter start time to the first word of the talk. |
| A backdrop is detected as a slide | Choose speech only for a stage recording with no slides. |
| Some recommendations are missing | Check the evidence and the request log. The verifier can withhold prompts and the free provider can rate-limit requests. |
