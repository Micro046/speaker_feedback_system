# PRISM

**Turn a recorded presentation into a rehearsal plan.** PRISM finds a passage to replay, suggests one change to try, and gives the speaker a way to check whether the next take is clearer.

[Setup](docs/setup.md) · [Code guide](docs/code-guide.md) · [Five-video evaluation](evaluation/ADAPTIVE_RESULTS.md) · [Detector dataset](Slides_Dataset.md)

![PRISM with a recording uploader and an interactive practice example](docs/prism.png)

## Try PRISM

Use **Next example** to explore three sample passages without uploading anything. Open **Original sentence** and **How to practice** to compare the wording and try the exercise.

### On a Mac

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, double-click **Start PRISM.command** in the project folder. Keep its Terminal window open. Press **Control-C** to stop. The launcher reuses the project environment when available.

### From a terminal

For a fresh checkout with uv and Python 3.11, run these commands from the project folder.

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
.venv/bin/python gradio_app.py --open
```

For Windows, see the [PowerShell instructions](docs/setup.md#windows). If you already have the project environment, run only the launch command.

Upload a recording, set the start time to skip any host introduction, and select **Create rehearsal guide**. The first transcription downloads Whisper weights if needed. The coaching card and PDF use the same exercise.

| Choose | Best for | Output |
| --- | --- | --- |
| **Speech only** | Talks without visible slides or a first local run | Rehearsal guide |
| **[Speech + slides](docs/setup.md#full-analysis)** | Slide presentations and screen demonstrations | Rehearsal guide, technical PDF and analysis JSON |

Speech-only analysis runs locally. Full analysis sends selected text and measurements to the OpenRouter free route. Use recordings cleared for that processing. Generated files stay under `data/outputs/gradio/<run>/`.

## Explore the project

| Goal | Start here |
| --- | --- |
| Follow a video through the code | [Pipeline walkthrough](docs/code-guide.md) |
| Understand the slide detector | [Dataset and split](Slides_Dataset.md) · [Checkpoint audit](notebooks/detector_training_audit.ipynb) |
| Check reported numbers | [Results and limitations](evaluation/ADAPTIVE_RESULTS.md) · [Reproduction instructions](evaluation/README.md) |
| Test the code | [Development checks](docs/code-guide.md#development-checks) |
| Watch the original prototype | [Earlier demo video](https://www.youtube.com/watch?v=7pFJXnWfZ_c) · The current reports have changed. |

## What the evaluation shows

On Schoolwiki, the timed adaptive run matched 23 of 27 screen changes within one second, with no extra changes. The baseline matched 14 and added nine. Camera motion against a repeating conference backdrop remained a major failure case. The [evaluation](evaluation/ADAPTIVE_RESULTS.md) separates timed runs from later diagnostic replays.

Check transcript names and suggested exercises against the recording. Whether presenters find the feedback useful remains an [open evaluation question](evaluation/PRESENTER_PILOT.md).

## Credits

Hassan Iftikhar and Ali Arshad, supervised by Andrey Savchenko (Sber AI Lab).

[Apache License 2.0](LICENSE)
