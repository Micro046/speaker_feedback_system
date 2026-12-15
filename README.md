# PRISM

**Turn a recorded presentation into a rehearsal plan.** PRISM finds a passage to replay, suggests one change to try, and gives the speaker a way to check whether the next take is clearer.

[Setup](docs/setup.md) · [Code guide](docs/code-guide.md) · [Five-video evaluation](evaluation/ADAPTIVE_RESULTS.md) · [Detector dataset](Slides_Dataset.md)

![PRISM with a recording uploader and an interactive practice example](docs/prism.png)

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [download or clone the project](docs/setup.md#get-the-project). Open a terminal in the extracted project folder. The default speech analysis runs locally on a CPU without an API key.

Run these commands once to install the dependencies.

```sh
uv venv --python 3.11
uv pip install -r requirements.txt
```

Start the app with the same command on Windows, Linux or macOS.

```sh
uv run --no-project python gradio_app.py --open
```

Keep the terminal open while using PRISM. Press **Ctrl+C** to stop it. See the [setup guide](docs/setup.md) for platform-specific instructions and testing status.

## Your first rehearsal

Select **Next example** to explore a sample without uploading a video. Open **Original sentence** and **How to practice** to compare the wording and try the exercise.

Upload a recording, set the start time to skip any host introduction, and select **Create rehearsal guide**. The first transcription downloads Whisper weights if needed. The coaching card and PDF use the same exercise.

| Choose | Best for | Output |
| --- | --- | --- |
| **Speech only** | Talks without visible slides or a first local run | Rehearsal guide |
| **[Speech + slides](docs/setup.md#full-analysis)** | Slide presentations and screen demonstrations | Rehearsal guide, technical PDF and analysis JSON |

Speech-only analysis runs locally. Full analysis sends selected text and measurements to the OpenRouter free route. Use recordings cleared for that processing. Generated files stay under `data/outputs/gradio/<run>/`.

## How to read the PDF

1. **Replay the timestamped excerpt.** Check the transcript against the recording, especially names and figures.
2. **Keep what works.** Look for a specific feature worth preserving, such as a question or a concrete example. When the evidence is limited, the guide gives you a listening prompt instead.
3. **Try one change.** Record a second take using the cue or fill in the practice template in your own words.
4. **Compare both takes.** Ask a listener what they remember. When additional excerpts are available, the second page suggests other moments to review.

The guide samples individual moments. It cannot determine how an audience actually responded or grade the whole talk.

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
