#!/bin/bash
# Open the local app from Finder, even if the checkout path contains spaces.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export GRADIO_ANALYTICS_ENABLED=False
export OPENAI_AGENTS_DISABLE_TRACING=1
if [[ ! -x .venv/bin/python ]]; then
    if ! command -v uv >/dev/null; then
        echo "Install uv first. See docs/setup.md for instructions."
        exit 1
    fi
    uv venv --python 3.11
fi
if ! .venv/bin/python -c 'import gradio, whisper_timestamped, moviepy, reportlab' >/dev/null 2>&1; then
    uv pip install --python .venv/bin/python -r requirements.txt
fi
echo "Starting PRISM on this Mac. Keep this window open. Press Control-C to stop."
exec .venv/bin/python gradio_app.py --open
