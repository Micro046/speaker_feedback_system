"""Private local subprocess entrypoint; use hybrid_ocr.HybridOCR."""
import base64
import contextlib
import hashlib
import json
import sys
import traceback
from pathlib import Path

from hybrid_ocr import LAYOUT_PROMPT, MODEL_REVISION

MODEL_HASHES = {
    "PP-OCRv6_det_small.onnx":
        "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    "PP-OCRv6_rec_small.onnx":
        "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
}


def primary_backend(directory):
    from rapidocr import RapidOCR, EngineType, LangDet, LangRec, ModelType, OCRVersion
    from local_ocr import format_lines

    for filename, expected in MODEL_HASHES.items():
        with (directory / filename).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    engine = RapidOCR(params={
        "Global.model_root_dir": str(directory),
        "Global.use_cls": False,
        "Global.text_score": 0.5,
        "EngineConfig.onnxruntime.use_cuda": False,
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.lang_type": LangDet.EN,
        "Det.model_type": ModelType.SMALL,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_path": str(directory / "PP-OCRv6_det_small.onnx"),
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.lang_type": LangRec.EN,
        "Rec.model_type": ModelType.SMALL,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.model_path": str(directory / "PP-OCRv6_rec_small.onnx"),
    })

    def recognize(frame):
        result = engine(frame, use_cls=False)
        boxes = getattr(result, "boxes", None)
        texts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        rows = [] if any(x is None for x in (boxes, texts, scores)) else [
            (box.tolist(), str(text), float(score))
            for box, text, score in zip(boxes, texts, scores)
        ]
        text, confidence = format_lines(frame, rows)
        return {"text": text, "confidence": confidence, "raw_lines": rows}

    return recognize


def fallback_backend(directory):
    import cv2
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText

    assert directory.name == MODEL_REVISION, "Unexpected model revision"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Required GPU runtime unavailable")
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        raise RuntimeError("Insufficient free GPU memory; no other jobs disturbed")

    processor = AutoProcessor.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForImageTextToText.from_pretrained(
        str(directory), dtype=torch.bfloat16, local_files_only=True,
        trust_remote_code=False, attn_implementation="sdpa",
    ).to("cuda").eval()

    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": LAYOUT_PROMPT}
    ]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )

    def recognize(frame):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        generated = output[:, inputs["input_ids"].shape[1]:]
        text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        return {
            "text": text,
            "generated_tokens": int(generated.shape[1]),
            "generation_limit_reached": generated.shape[1] >= 512,
        }

    return recognize


def main():
    wire = sys.stdout
    # Third-party logging must not pollute the data channel.
    with contextlib.redirect_stdout(sys.stderr):
        import cv2
        import numpy as np
        mode, path = sys.argv[1:]
        backend = None
        for line in sys.stdin:
            try:
                if backend is None:
                    backend = {
                        "primary": primary_backend,
                        "fallback": fallback_backend,
                    }[mode](Path(path))
                payload = json.loads(line)
                image = base64.b64decode(payload["image"], validate=True)
                frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Invalid image")
                response = {"ok": True, "result": backend(frame)}
                wire.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
                wire.flush()
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                wire.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
                wire.flush()
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
