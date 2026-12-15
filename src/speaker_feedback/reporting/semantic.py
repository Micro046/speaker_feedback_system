"""Optional local English semantic cue. Never used as a correctness threshold."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def load(folder):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(
        str(folder / "model_qint8_arm64.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, model


def similarity(a, b, folder):
    folder = Path(folder)
    if (
        not a.strip()
        or not b.strip()
        or not all((folder / f).is_file() for f in ("tokenizer.json", "model_qint8_arm64.onnx"))
    ):
        return None
    tokenizer, model = load(folder)
    enc = tokenizer.encode_batch([a, b])
    inputs = {
        key: np.asarray([getattr(e, attr) for e in enc], dtype=np.int64)
        for key, attr in [
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ]
    }
    hidden = model.run(None, inputs)[0]
    mask = inputs["attention_mask"][..., None]
    summed = (hidden * mask).sum(axis=1)
    vectors = summed / np.maximum(np.linalg.norm(summed, axis=1, keepdims=True), 1e-9)
    return round(float(vectors[0] @ vectors[1]), 4)
