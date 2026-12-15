"""Cheap change probes, independent of detector box jitter."""

import cv2
import numpy as np


def thumbnail(frame):
    gray = cv2.cvtColor(
        cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32) / 255


def phash(gray):
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA))[:8, :8].ravel()[1:]
    return low > np.median(low)


def changed(a, b, threshold):
    from .slide_transition_ssim import ssim_simple

    # Compare identical coordinates, even when the detected rectangle moved.
    score = ssim_simple(a, b)
    distance = np.count_nonzero(phash(a) != phash(b))
    return (score < threshold and (distance >= 4 or score < 0.70)) or (
        score < 0.98 and np.mean(np.abs(a - b) > 0.12) > 0.035 and distance >= 6
    )


def confirmed_cuts(frames, threshold=0.90):
    """Two observations of a change, using constant space even on long talks."""
    from .slide_transition_ssim import ssim_simple

    frames = iter(frames)
    anchor = next(frames, None)
    curr = next(frames, None)
    cuts = []
    for i, nxt in enumerate(frames, 1):
        delta = np.mean(np.abs(curr - anchor) > 0.12)
        # Require stability after a localized change. Large cuts may lead to motion.
        if (
            delta > 0.04
            and changed(anchor, curr, threshold)
            and changed(anchor, nxt, threshold)
            and (
                ssim_simple(curr, nxt) > 0.95
                or (delta > 0.45 and np.mean(np.abs(curr - nxt) > 0.12) < 0.35)
            )
        ):
            if not cuts or i - cuts[-1] > 1:
                cuts.append(i)
            anchor = curr
        elif delta < 0.04:
            anchor = curr
        curr = nxt
    return cuts


def scan(video, step):
    """Sample cheaply at fixed time coordinates without re-seeking each GOP."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or step <= 0:
        cap.release()
        raise ValueError("Expected a readable video and positive probe interval")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    sampled = 0
    idx = 0
    try:
        while cap.grab():
            if idx >= round(sampled * step * fps):
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode frame {idx}")
                yield thumbnail(frame)
                sampled += 1
            idx += 1
    finally:
        cap.release()


def overlap(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def adaptive_segments(video, predictor, duration, step, threshold, max_side, refresh=10.0):
    """Localize each confirmed scene. Never propagate a box across a cut or miss."""
    from .slide_transition_ssim import detect_bbox_on_frame

    cuts = [i * step for i in confirmed_cuts(scan(video, step), threshold) if i * step < duration]
    samples, segments = [], []
    cap = cv2.VideoCapture(video)
    try:
        for start, end in zip([0.0] + cuts, cuts + [duration]):
            active = None
            # Even a brief scene must have two thumbnail observations.
            if end - start < 2 * step:
                continue
            count = max(1, int(np.ceil((end - start) / refresh)))
            bounds = np.linspace(start, end, count + 1).tolist()
            for a, b in zip(bounds, bounds[1:]):
                t = (a + b) / 2
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
                ok, frame = cap.read()
                box = detect_bbox_on_frame(frame, predictor, max_side) if ok else None
                rect = [box.x1, box.y1, box.x2, box.y2] if box else None
                samples.append(
                    dict(t=t, bbox_xyxy=rect, score=box.score if box else None, ssim=None)
                )
                if rect is None:
                    active = None
                    continue
                h, w = frame.shape[:2]
                area = (box.x2 - box.x1) * (box.y2 - box.y1) / (w * h)
                # Tiny flashes within a camera view need sustained visibility.
                if b - a < 1 and area < 0.2:
                    active = None
                    continue
                if area >= 0.9:
                    rect = [0, 0, w, h]
                if active and overlap(active["bbox_xyxy"], rect) >= 0.6:
                    active["end_time"] = b
                    continue
                active = dict(slide_id=len(segments) + 1, start_time=a, end_time=b, bbox_xyxy=rect)
                segments.append(active)
    finally:
        cap.release()
    return samples, cuts, segments


def remove_branding_bookends(slides, duration):
    """Drop only brief matching logo cards at both video boundaries."""
    if len(slides) < 3:
        return slides
    first, last = slides[0], slides[-1]
    if first["start_time"] > 0.5 or last["end_time"] < duration - 0.5:
        return slides
    labels = []
    for row in [first, last]:
        if (
            row["end_time"] - row["start_time"] > 5
            or "logo" not in row.get("description", "").casefold()
        ):
            return slides
        text = row.get("ocr_text", "").casefold()
        if len(text.split()) > 8:
            return slides
        labels.append("".join(c for c in text if c.isalnum()))
    if not labels[0] or labels[0] != labels[1]:
        return slides
    return [dict(row, slide_id=i) for i, row in enumerate(slides[1:-1], 1)]


def filter_repeated_backdrop(slides):
    """Reject a dominant short stage label while keeping distinct screen content.

    This runs after OCR. It can avoid downstream camera work but cannot save the
    time already spent detecting regions and reading them.
    """
    from collections import Counter
    import re

    if len(slides) < 10:
        return slides
    labels = [" ".join(re.findall(r"\w+", (s.get("ocr_text") or "").casefold())) for s in slides]
    label, frequency = Counter(labels).most_common(1)[0]
    if not 1 <= len(label.split()) <= 4 or frequency < 0.8 * len(slides):
        return slides
    stage = re.compile(
        r"\b(microphone|podium|stage|conference|lectern|speaker|stands|standing)\b", re.I
    )
    if sum(bool(stage.search(s.get("description") or "")) for s in slides) < 0.6 * len(slides):
        return slides

    def branding(text):
        # Preserve a distinct subtitle even when it shares the event heading.
        if text == label or (len(text) >= 5 and text in label):
            return True
        if not text.startswith(label + " "):
            return False
        extra = text[len(label) :].split()
        return all(
            len(t) <= 2
            or t in label
            or any(
                len(t) >= 5 and len(t) == len(word) and sum(a != b for a, b in zip(t, word)) == 1
                for word in label.split()
            )
            for t in extra
        )

    kept = [s for s, text in zip(slides, labels) if not branding(text)]
    return [dict(s, slide_id=i) for i, s in enumerate(kept, 1)]
