import contextlib
import json
import sys


protocol = sys.stdout
with contextlib.redirect_stdout(sys.stderr):
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    checkpoint = sys.argv[1]
    model, processor = load(checkpoint)
    config = load_config(checkpoint)
print("ready", file=protocol, flush=True)
for line in sys.stdin:
    query = json.loads(line)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            prompt = apply_chat_template(processor, config, query["prompt"], num_images=1)
            result = generate(
                model,
                processor,
                prompt,
                [query["image"]],
                max_tokens=512,
                temperature=0.0,
                verbose=False,
            )
        print(json.dumps({"text": result.text}), file=protocol, flush=True)
    except Exception as exc:
        print(json.dumps({"error": repr(exc)}), file=protocol, flush=True)
