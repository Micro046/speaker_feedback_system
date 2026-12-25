"""Unicode-aware OCR text-processing utilities."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import List


_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


def normalize_text(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def tokenize(s: str) -> List[str]:
    return _WORD_RE.findall(normalize_text(s))


# =========================================================
# Similarity metrics
# =========================================================
def jaccard_tokens(a: List[str], b: List[str]) -> float:
    A, B = set(a), set(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)


def edit_sim_prefix(a: str, b: str, n: int = 200) -> float:
    a = normalize_text(a)[:n]
    b = normalize_text(b)[:n]
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b).ratio())


def combined_similarity(
    text_a: str,
    text_b: str,
    *,
    min_token_count_for_similarity: int = 5,
    edit_prefix_chars: int = 200,
    w_jaccard: float = 0.6,
    w_edit: float = 0.4,
) -> float:
    ta = tokenize(text_a)
    tb = tokenize(text_b)

    if len(ta) < min_token_count_for_similarity and len(tb) < min_token_count_for_similarity:
        return float(ta == tb)

    j = jaccard_tokens(ta, tb)
    e = edit_sim_prefix(text_a, text_b, n=edit_prefix_chars)
    return w_jaccard * j + w_edit * e


# =========================================================
# OCR cleanup & quality scoring (CRITICAL)
# =========================================================
def dedupe_lines(text: str, max_repeat: int = 2) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    seen = {}
    out = []
    for ln in lines:
        key = ln.lower()
        seen[key] = seen.get(key, 0) + 1
        if seen[key] <= max_repeat:
            out.append(ln)
    return "\n".join(out)


def clamp_repeated_ngrams(text: str, n: int = 3, max_repeat: int = 3) -> str:
    toks = tokenize(text)
    if len(toks) < n * 2:
        return text

    seen = {}
    out = []
    i = 0
    while i < len(toks):
        gram = tuple(toks[i : i + n])
        if len(gram) < n:
            out.extend(toks[i:])
            break

        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] <= max_repeat:
            out.append(toks[i])
        i += 1

    return " ".join(out)


def ocr_cleanup(text: str) -> str:
    if not text:
        return ""
    text = normalize_text(text)
    text = text.replace("\u2022", "\n").replace(" - ", "\n")
    text = dedupe_lines(text, max_repeat=2)
    text = clamp_repeated_ngrams(text, n=3, max_repeat=3)
    return normalize_text(text)


def ocr_quality_score(text: str) -> float:
    toks = tokenize(text)
    if not toks:
        return 0.0
    uniq = len(set(toks))
    total = len(toks)
    repetition_penalty = total - uniq
    return float(uniq) - 2.5 * repetition_penalty
