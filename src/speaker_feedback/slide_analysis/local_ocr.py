"""Optional lightweight OCR. The packaged ONNX models run locally."""

from functools import lru_cache


@lru_cache(maxsize=1)
def engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def recognize(frame):
    lines, _ = engine()(frame, use_cls=False)
    return format_lines(frame, lines)


def format_lines(frame, lines):
    if not lines:
        return "", 0.0
    confidence = sum(float(c) for _, _, c in lines) / len(lines)
    lines = [row for row in lines if row[2] >= 0.75]
    # Keep title fragments together and read well-separated columns top to bottom.
    h, w = frame.shape[:2]
    title = [r for r in lines if r[0][0][1] < 0.19 * h]
    body = [r for r in lines if r[0][0][1] >= 0.19 * h]
    starts = sorted(r[0][0][0] for r in body)
    gap, split = max(((b - a, b) for a, b in zip(starts, starts[1:])), default=(0, 0))
    if gap > 0.22 * w:
        cols = [[r for r in body if (r[0][0][0] >= split) == right] for right in (False, True)]
        if all(cols):
            cols.sort(key=lambda col: col[0][0][0][1])
            body = cols[0] + cols[1]
    return " ".join(text for _, text, _ in title + body), confidence
