"""Cheap change probes, independent of detector box jitter."""
import cv2
import numpy as np


def thumbnail(frame):
    gray = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32) / 255


def phash(gray):
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA))[:8, :8].ravel()[1:]
    return low > np.median(low)


def changed(a, b, threshold):
    from .slide_transition_ssim import ssim_simple
    # Compare identical coordinates, even when the detected rectangle moved.
    score = ssim_simple(a,b)
    distance = np.count_nonzero(phash(a) != phash(b))
    return (score < threshold and (distance >= 4 or score < .70)) or (
        score < .98 and np.mean(np.abs(a-b) > .12) > .035 and distance >= 6)


def confirmed_cuts(frames, threshold=.90):
    """Two observations of a change, using constant space even on long talks."""
    from .slide_transition_ssim import ssim_simple
    frames = iter(frames)
    anchor = next(frames, None)
    curr = next(frames, None)
    cuts = []
    for i, nxt in enumerate(frames, 1):
        delta = np.mean(np.abs(curr - anchor) > .12)
        # Require stability after a localized change. Large cuts may lead to motion.
        if (delta > .04 and changed(anchor, curr, threshold)
                and changed(anchor, nxt, threshold)
                and (ssim_simple(curr, nxt) > .95 or
                     (delta > .45 and np.mean(np.abs(curr-nxt) > .12) < .35))):
            if not cuts or i - cuts[-1] > 1:
                cuts.append(i)
            anchor = curr
        elif delta < .04:
            anchor = curr
        curr = nxt
    return cuts


def scan(video, step):
    """Sample cheaply at fixed time coordinates without re-seeking each GOP."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or step <= 0:
        cap.release()
        raise ValueError("Expected a readable video and positive probe interval")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.
    sampled = 0
    idx = 0
    try:
        while cap.grab():
            if idx >= round(sampled*step*fps):
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError(f"Cannot decode frame {idx}")
                yield thumbnail(frame)
                sampled += 1
            idx += 1
    finally:
        cap.release()
