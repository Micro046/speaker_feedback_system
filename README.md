# PRISM

**Turn a recorded presentation into a rehearsal plan.** PRISM finds a passage to replay, suggests one change to try, and gives the speaker a way to check whether the next take is clearer.

[Setup](docs/setup.md) · [Code guide](docs/code-guide.md) · [Five-video evaluation](evaluation/ADAPTIVE_RESULTS.md) · [Detector dataset](Slides_Dataset.md)

## What a presenter sees

A rehearsal guide starts with the speaker’s own words. When there is enough evidence, a second page highlights up to three more moments to review.

> **Example from a research talk · 01:40–01:46**
>
> “Then I captured over 20,000 hungry mosquitoes and let them feed on the card for a week before testing the cards for a virus.”
>
> **Try it again**
>
> Pause for one beat after “20,000 hungry mosquitoes.” Then finish the sentence.
>
> **Check the result**
>
> Can a listener repeat the number and explain what it measures?

## Run locally

Use Python 3.11 and uv. For a fresh checkout on Apple Silicon, start with speech analysis.

```bash
uv venv --python 3.11
uv pip install -r requirements/speech.txt
.venv/bin/python gradio_app.py
```

Open the local URL, upload a recording, set the presenter’s start time in seconds, and select **Generate PRISM Report**. The first transcription downloads Whisper weights if they are missing. If you already have the full environment, just run the last command.

| Choose | Best for | Output |
| --- | --- | --- |
| **Speech only** | Talks without visible slides or a first local run | Rehearsal guide |
| **[Full analysis](docs/setup.md#full-analysis)** | Slide presentations and screen demonstrations | Rehearsal guide, technical PDF and analysis JSON |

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
