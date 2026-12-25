> Historical documentation for the earlier workflow. For the local release see [current setup](../docs/local-release.md) and [release evaluation](../evaluation/RELEASE_RESULTS.md).

# Set up PRISM

[Project overview](../README.md) · [Code guide](code-guide.md) · [Evaluation](../evaluation/README.md)

PRISM runs on the computer that starts the app. No cloud account, dedicated GPU or paid model is needed for the default speech workflow. The public source distribution is designed for local use. It does not include a hosted service.

## Get the project

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and download the [evaluation branch](https://github.com/Micro046/speaker_feedback_system/tree/aamas-2027-evaluation) with **Code → Download ZIP**, then extract it. Alternatively, use Git.

```sh
git clone --branch aamas-2027-evaluation --single-branch https://github.com/Micro046/speaker_feedback_system.git
cd speaker_feedback_system
```

Run the commands below from the project folder. Keep an existing working environment. Only run the environment creation and installation steps for a fresh checkout.

## macOS and Linux

On a Mac you can double-click **Start PRISM.command**. If the downloaded launcher is not executable, use the terminal instructions. The Mac launcher checks for uv and creates the environment on first use. You can also use these commands directly.

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/python gradio_app.py --open
```

## Windows

In PowerShell, from the project folder, use the Windows path to the interpreter.

```powershell
uv venv --python 3.11
uv pip install -r requirements.txt
.\.venv\Scripts\python.exe gradio_app.py --open
```

The fresh speech installation and upload workflow were tested on Apple Silicon. Windows and Linux instructions have not been independently tested.

## Speech only

1. Follow the local URL printed in the terminal if the browser does not open automatically.
2. Try **Next example** or upload an MP4, MOV, MKV or AVI with an audible speech track.
3. Set **Start at (seconds)** to the first word of the presentation. Leave it at zero if there is no host introduction.
4. Keep **Speech only** selected and click **Create rehearsal guide**.
5. Open **Original transcript** and **How to practice**, then download the guide. Check the words against the recording. Press **Control-C** in the terminal to stop the app.

The first transcription needs an internet connection to download Whisper unless its weights are already cached. The app uses MoviePy’s bundled FFmpeg. The speech path does not need a detector or API key. The form and PDF stay on the host computer. If you start a shared server, other people’s uploads will arrive on your machine. Do not expose an unprotected development server as a public service.

## Full analysis

Full mode adds slide detection, OCR, delivery measurements and remote coaching. The speech installation alone does not provide the full model stack.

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

- **Apple Silicon**. The tested configuration used PyTorch 2.2.2, torchvision 0.17.2, MediaPipe 0.10.21, facenet-pytorch 2.6.0, EmotiEffLib 1.1.1, Ultralytics 8.4.237, Transformers 4.57.6, RapidOCR ONNX Runtime 1.4.4 and openai-agents 0.27.0. Detectron2 was built from revision `120de07ce38535a4ad7de8b0d88112a6d4f693c5` with the C++ flag `-Wno-invalid-specialization`. These are environment notes. A fresh full install has not been validated.
- **Mac acceleration**. The Gradio app and [timed runner](../evaluation/run_mac.py) can use the same local four-bit MLX model. The runner selects MLX explicitly. The app detects `.venv/prism-mlx/bin/python` with mlx-vlm 0.8.4 and the [local Qwen snapshot](../src/speaker_feedback/slide_analysis/mlx_client.py). Set `PRISM_MLX_MODEL` to override its location. Set `PRISM_OCR_DEVICE=transformers` to force the Transformers backend. The app uses Transformers by default when MLX is absent.
- **Older CUDA experiments**. The [archived dependencies](../requirements/cuda-legacy.txt) and [cloud scripts](../scripts/legacy/) are retained for historical reference. The public installer does not use them.

Choose **Speech + slides** on configured machines. It requires the matched model files, the vision packages, a cached OCR model or download access, and a working OpenRouter key. The menu checks for the detector pair, key and core packages. It cannot verify the provider quota or every cached model. Full analysis can take longer than the recording. Prepare earlier runs for a live presentation.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Only speech mode is available | Check the detector files, installed vision libraries and OpenRouter key. |
| Model files are missing | Check both detector paths and whether the OCR weights are cached. |
| The transcript starts with the host | Set the presenter start time to the first word of the talk. |
| A backdrop is detected as a slide | Choose speech only for a stage recording with no slides. |
| Some recommendations are missing | Check the evidence and the request log. The verifier can withhold prompts and the free provider can rate-limit requests. |
