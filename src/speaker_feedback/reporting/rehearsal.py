"""A short rehearsal guide, built locally from the timestamped speech track."""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


def timestamp(sec):
    minutes, seconds = divmod(max(0, int(sec)), 60)
    return f"{minutes:02d}:{seconds:02d}"


def words_from_speech(speech):
    return [
        w
        for segment in speech.get("segments_raw", [])
        for w in segment.get("words", [])
        if w.get("text") and w["text"] != "[*]"
    ]


def phrase(words):
    return " ".join(" ".join(w["text"] for w in words).split())


def clip(words):
    return dict(start=words[0]["start"], end=words[-1]["end"], text=phrase(words))


def passages(words):
    """Keep sentences intact across screen cuts. Bound unpunctuated ASR excerpts."""
    group = []
    for w in words:
        if group and (
            w["start"] - group[-1]["end"] > 1.6
            or (
                len(group) >= 9
                and w["text"] in ("So", "Now", "Then", "Also", "And", "There", "This", "These")
            )
        ):
            yield group
            group = []
        group.append(w)
        if w["text"].endswith((".", "?", "!")) or len(group) >= 45:
            yield group
            group = []
    if group:
        yield group


def screen_example(words, content):
    """Look for a spoken list with a verified, shared heading and a concrete example."""
    for slide in content.get("slides", []):
        if slide.get("verification") != "accepted":
            continue
        group = [
            w
            for w in words
            if slide["start_time"] <= (w["start"] + w["end"]) / 2 < slide["end_time"]
        ]
        spoken = phrase(group)
        match = re.search(r"\b(?:like|such as) (.{2,35}?), (.{2,35}?),", spoken, re.I)
        if not match or len(spoken) > 215:
            continue
        screen = slide.get("ocr_excerpt", "").lower()
        before = spoken[: match.start()].lower().split()
        shared = next(
            (
                " ".join(pair)
                for pair in zip(before, before[1:])
                if all(t.isalpha() and len(t) >= 4 for t in pair) and " ".join(pair) in screen
            ),
            "",
        )
        if not shared:
            continue
        example = match[1].strip()
        return dict(
            clip(group),
            keep=f"You use the same phrase as the slide, “{shared}”, then name examples such as {example}. That gives listeners a way to connect the screen to your words.",
            headline="Show one example first",
            why=f"The list moves from {example} to {match[2]} and beyond. Someone still reading the slide may miss the first example.",
            example=f"Let’s look at {example} first. [Pause] Notice ___. This matters because ___.",
            kind="Practice template",
            cue=f"Keep the screen still as you say “{example}”. Give people a moment to look, then explain one detail before moving on.",
            check="Can a listener name the first example and say why you chose it?",
        )


def delivery(group, split, *, question=False, number=None):
    """Distinguish a measured word boundary from a suggested change in delivery."""
    left, right = phrase(group[:split]), phrase(group[split:])
    gap = group[split]["start"] - group[split - 1]["end"]
    anchor = phrase(group[max(0, split - 3) : split]).rstrip(",.!?")
    if question:
        keep = "You ask a short question before explaining the idea. It gives listeners something specific to listen for."
        headline = "Give the question room"
        check = "How would you answer the question in your own words?"
    elif number:
        keep = f"You give a concrete figure, “{number.group()}”. Keep it and the words that explain what it measures."
        headline = "Let the number sink in"
        check = "Can a listener repeat the number and tell you what it measures?"
    else:
        link = right.split()[0].lower()
        keep = {
            "but": "The word “but” signals a change of direction. Keep that contrast so the second point stands out.",
            "because": "You introduce a reason with “because”. Keep the explanation next to the claim it supports.",
            "before": "You use “before” to put events in order. Keep that cue when you describe the sequence.",
            "then": "You mark the next step with “then”. Keep that signal to help listeners follow the sequence.",
        }.get(link)
        headline = "Give each idea its own beat"
        check = "Can a listener paraphrase both parts after hearing the line once?"
    data = dict(clip(group), keep=keep, headline=headline, check=check)
    if gap >= 0.65:
        # Don't prescribe extra silence when the speaker already separates the ideas.
        data.update(
            keep=(keep or "")
            + f" The transcript timing already shows about {gap:.1f} seconds between the two parts.",
            headline="Bring the answer forward"
            if question
            else "Explain why the number matters"
            if number
            else "Bring out the second point",
            why=f"The next part has {len(right.split())} words. Try stating why the figure matters before adding detail."
            if number
            else f"The next part has {len(right.split())} words. Try leading with the one idea you want people to remember.",
            kind="Practice template",
            example=(left + " The short answer is ___.")
            if question
            else (left + " That matters because ___.")
            if number
            else "My first point is ___. The next point is ___.",
            cue="Keep your existing pause. Fill the blank in your own words, then add the supporting detail. Compare both takes."
            if question or number
            else "Keep the pause. Record the two points separately, then join them in a single take.",
        )
        if number and not question:
            data["check"] = "Can a listener recall the number and explain why it matters here?"
    else:
        count = len(phrase(group).split())
        why = f"In this {count}-word passage, the words after “{anchor}” follow closely. Try a pause there and listen for whether the first idea stands out."
        if question:
            why = "The explanation follows closely after the question. Try giving listeners a moment to form their own answer."
        data.update(
            why=why,
            kind="Delivery cue",
            example=f"{left.rstrip(',')}  [pause]  {right}",
            cue=f"After “{anchor}”, wait one beat before continuing. Keep the wording the same so you can compare the timing.",
        )
    return data


def choose_exercise(words):
    choices = []
    groups = list(passages(words))
    number = re.compile(
        r"(?<![\w.])(?:(?:about|over|nearly|around|more than|less than|at least|up to) )?"
        r"[$€£]?\d+(?:,\d{3})*(?:\.\d+)?\b(?:%| (?:hundred|thousand|million|billion|trillion|percent)\b)?",
        re.I,
    )
    for index, group in enumerate(groups):
        # Let the audience think before answering a short, explicit question.
        if (
            3 <= len(group) <= 12
            and phrase(group).endswith("?")
            and index + 1 < len(groups)
            and 6 <= len(groups[index + 1]) <= 27
            and groups[index + 1][0]["start"] - group[-1]["end"] <= 1.6
            and phrase(groups[index + 1]).endswith(".")
            and len(phrase(group + groups[index + 1])) <= 210
        ):
            return delivery(group + groups[index + 1], len(group), question=True)
        if len(group) < 6 or len(phrase(group)) > 225 or phrase(group).endswith((",", ":", ";")):
            continue
        if (
            re.search(number, phrase(group))
            and len(group) <= 18
            and phrase(group).endswith(".")
            and index + 1 < len(groups)
        ):
            following = groups[index + 1]
            if (
                len(following) >= 4
                and phrase(following).endswith((".", "!", "?"))
                and len(phrase(group + following)) <= 215
                and following[0]["start"] - group[-1]["end"] <= 1.6
            ):
                choices.append((8.6, group + following, len(group)))
        if len(group) > 28:
            continue
        for i in range(4, len(group) - 3):
            left, right = phrase(group[:i]), phrase(group[i:])
            if re.match(r"and\b", right, re.I) and not (
                left.endswith(",")
                or re.match(
                    r"and (?:I|we|they|it|you|he|she|let|found|saw|gave|made|took|[a-z]+ed)\b",
                    right,
                    re.I,
                )
            ):
                continue
            if re.match(r"(and|but|before|because|then|so|while)\b", right, re.I):
                score = 3
            elif left.endswith(",") and re.match(r"(I|we|they|it|you|he|she)\b", right, re.I):
                score = 2
            else:
                continue
            if re.search(number, left):
                score += 5 if i <= 15 else 1
            if re.match(r"(and|but|because|before)\b", right, re.I):
                score += 2
            choices.append((score - abs(i - len(group) / 2) / len(group), group, i))
    if choices:
        _, group, i = max(choices, key=lambda item: item[0])
        return delivery(group, i, number=re.search(number, phrase(group[:i])))
    usable = [g for g in groups if len(phrase(g).split()) >= 5 and len(phrase(g)) <= 215]
    if usable:
        group = max(usable, key=lambda g: (phrase(g).endswith((".", "!", "?")), min(len(g), 18)))
        return dict(
            clip(group),
            kind="Practice template",
            headline="Choose one phrase to stress",
            why="A clear emphasis gives listeners a cue about what to remember.",
            cue="Underline the words you want a listener to repeat. Slow down just for those words.",
            example="The one thing I want you to remember is ___. This matters because ___.",
            check="Did a listener repeat the idea you underlined without a hint?",
        )


def find_excerpt(words, quote):
    """A reviewer may supply a rewrite, but the quotation and times come from ASR."""
    target = quote.split()
    words = [dict(w, text=t) for w in words for t in w["text"].split()]
    count = len(target)
    for i, w in enumerate(words):
        if target and w["text"].strip() == target[0] and phrase(words[i : i + count]) == quote:
            return clip(words[i : i + count])
    raise ValueError(f"Transcript excerpt not found: {quote!r}")


def replay_items(words, focus, content, visual, bounds=None):
    """Choose time-local prompts. Don't imply the last short sentence is the ending."""
    items = []
    start, end = bounds or (words[0]["start"], words[-1]["end"])
    duration = end - start
    first_limit = start + min(35, duration * 0.25)
    last_limit = end - min(25, duration * 0.2)
    groups = list(passages(words))

    def add(group, title, cue):
        if group and all(
            group[-1]["end"] <= x["start"] or group[0]["start"] >= x["end"] for x in [focus, *items]
        ):
            items.append(dict(clip(group), title=title, cue=cue))

    opening = next(
        (
            g
            for g in groups
            if g[0]["start"] < first_limit
            and len(g) >= 7
            and not re.search(
                r"\b(my name is|welcome to|thank you|hello|hi|g'day|known around|i'm from|i live in)\b",
                phrase(g),
                re.I,
            )
        ),
        None,
    )
    add(
        opening,
        "Test the opening",
        "Stop here. Ask a listener what they expect to learn. If that differs from your aim, add the question your talk will answer.",
    )

    # Choose a complete spoken thought containing the verified phrase. Slide boundaries
    # can split a sentence or a proper name, so never use a clipped slide as a quote.
    def shared_words(slide):
        pair = (slide.get("evidence") or [""])[0].split("” and transcript “")
        if len(pair) != 2:
            return 0
        terms = [set(re.findall(r"\b[a-z]{4,}\b", side.lower())) for side in pair]
        return len(terms[0] & terms[1])

    for slide in sorted(content.get("slides", []), key=shared_words, reverse=True):
        if slide.get("verification") != "accepted" or not slide.get("recommendations"):
            continue
        evidence = (slide.get("evidence") or [""])[0]
        pair = re.fullmatch(r"Slide text “(.+?)” and transcript “(.+?)”\.", evidence)
        if not pair:
            continue
        screen, spoken = pair.groups()
        group = next(
            (
                g
                for g in groups
                if g[-1]["end"] >= slide["start_time"]
                and g[0]["start"] <= slide["end_time"]
                and (" " + spoken + " ") in (" " + phrase(g) + " ")
            ),
            None,
        )
        if group:
            cue = slide["recommendations"][0]
            if (
                screen.casefold() not in spoken.casefold()
                or len(screen.split()) > 6
                or len(cue) > 190
            ):
                cue = (
                    f"Freeze the screen at “{spoken}”. Point to the detail that helps explain it. "
                    "If there is no matching detail, try saying the line before showing the screen."
                )
            # Shorten a noisy surrounding transcript to the exact verified phrase.
            if screen.casefold() == spoken.casefold() and len(spoken.split()) >= 4:
                excerpt = find_excerpt(group, spoken)
                group = [w for w in group if excerpt["start"] <= w["start"] < excerpt["end"]]
                cue = "Say this phrase once, then point to the matching text and give a concrete example. Ask a listener which detail they remember."
            add(group, "Connect speech and screen", cue)
            if items and items[-1]["title"] == "Connect speech and screen":
                break

    signoff = next(
        (
            i
            for i, g in enumerate(groups)
            if g[0]["start"] > last_limit
            and re.fullmatch(r"(so )?(thanks|thank you)( so much)?[.!]?", phrase(g), re.I)
        ),
        len(groups),
    )
    closing = next(
        (
            g
            for g in reversed(groups[:signoff])
            if g[0]["start"] >= focus["end"]
            and g[-1]["end"] > last_limit
            and len(g) >= 6
            and len(phrase(g)) <= 230
            and not re.fullmatch(r"(thanks|thank you)( so much)?[.!]?", phrase(g), re.I)
        ),
        None,
    )
    if closing and re.search(r"\b(thanks|thank you)\b", phrase(closing), re.I):
        closing = None
    add(
        closing,
        "Test the takeaway",
        "Record a second ending. State one action or idea just before signing off. Which ending can a listener summarize more easily?",
    )

    if len(items) < 3:
        for slide in visual.get("slides", []):
            if slide.get("status") != "Review" or not slide.get("coaching_tip"):
                continue
            match = next(
                (
                    s
                    for s in content.get("slides", [])
                    if str(s["slide_id"]) == str(slide["slide_id"])
                ),
                None,
            )
            if match:
                group = [w for w in words if match["start_time"] <= w["start"] < match["end_time"]]
                add(group, "Watch the replay", slide["coaching_tip"])
                if len(items) >= 3:
                    break
    return sorted(items, key=lambda x: x["start"])


INK, TEAL, MUTED, RULE = "#142D40", "#006F66", "#496172", "#CEDDDC"
WIDTH, HEIGHT = A4


class Guide:
    def __init__(self, path, title):
        self.pdf = Canvas(str(path), pagesize=A4)
        self.pdf.setTitle(title + " | PRISM rehearsal guide")
        self.title = title

    def box(self, x, top, width, height, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, HEIGHT - top - height, width, height, stroke=0, fill=1)

    def text(self, top, value, size=13, font="Helvetica", color=INK, x=44, width=507, height=55):
        # Bound every block independently so long filenames or transcripts cannot overlap.
        value = " ".join(str(value).split())

        def block(s):
            p = Paragraph(
                escape(s),
                ParagraphStyle(
                    "guide",
                    fontName=font,
                    fontSize=size,
                    leading=size * 1.28,
                    textColor=HexColor(color),
                ),
            )
            return p, p.wrap(width, height)[1]

        p, h = block(value)
        if h > height:
            lo, hi = 0, len(value)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if block(value[:mid] + "...")[1] <= height:
                    lo = mid
                else:
                    hi = mid - 1
            p, h = block(value[:lo].rsplit(" ", 1)[0] + "...")
        p.drawOn(self.pdf, x, HEIGHT - top - h)

    def label(self, y, value, x=44):
        self.text(
            y, value.upper(), 10, "Helvetica-Bold", TEAL, x=x, width=WIDTH - x - 44, height=15
        )

    def frame(self, number, total, reviewed):
        self.box(0, 0, WIDTH, 7, TEAL)
        self.text(30, "PRISM", 17, "Helvetica-Bold", TEAL)
        self.text(33, self.title, 11, "Helvetica-Bold", MUTED, x=125, width=426, height=16)
        self.box(44, 64, 507, 1, RULE)
        self.box(44, 782, 507, 1, RULE)
        mode = "Editor-reviewed practice notes" if reviewed else "Automated practice notes"
        self.text(
            795, mode + "   /   Check transcript wording against the recording.", 9, color=MUTED
        )
        self.text(794, f"{number} / {total}", 10, "Helvetica-Bold", x=521, width=40)

    def first(self, f):
        self.label(84, "Rehearsal focus   /   " + span(f))
        self.text(105, f["headline"], 24, "Helvetica-Bold", height=63)
        self.box(44, 178, 507, 114, "#F1F4F6")
        self.label(191, "From your transcript", 60)
        self.text(212, f["text"], 14, "Times-Roman", x=60, width=475, height=74)
        self.label(314, "What to keep" if f.get("keep") else "What to listen for")
        self.text(335, f.get("keep") or f["why"], 13, height=69)
        self.text(413, "WHAT TO TRY", 10, "Helvetica-Bold", "#934710")
        self.text(
            434,
            f["why"]
            if f.get("keep")
            else "Compare the original with a take that changes only the timing."
            if f.get("kind") == "Delivery cue"
            else f["cue"],
            13,
            height=69,
        )
        self.box(44, 513, 507, 151, "#E5F5EF")
        self.box(44, 513, 4, 151, TEAL)
        self.label(528, f.get("kind", "Suggested wording") + "   /   Next take", 60)
        if f.get("kind") == "Delivery cue":
            self.text(553, f["cue"], 15, "Helvetica-Bold", x=60, width=475, height=81)
        else:
            self.text(
                550,
                f["example"],
                14,
                "Times-Roman",
                x=60,
                width=475,
                height=58 if f.get("keep") else 95,
            )
            if f.get("keep"):
                self.text(611, f["cue"], 11.5, x=60, width=475, height=48)
        self.label(692, "Check after one playback")
        self.text(715, f["check"], 15, "Helvetica-Bold", height=60)

    def replay(self, items):
        self.label(90, "Replay guide")
        self.text(110, "Check the rest of your talk", 25, "Helvetica-Bold")
        self.text(
            147,
            "Replay each excerpt. Decide what to keep and what to change.",
            12,
            color=MUTED,
        )
        step = min(235, 540 / len(items))
        for i, item in enumerate(items):
            top = 174 + i * step
            self.box(44, top, 507, 1, RULE)
            self.label(top + 16, span(item))
            self.text(top + 12, item["title"], 16, "Helvetica-Bold", x=170, width=381, height=24)
            self.text(top + 44, item["text"], 13, "Times-Italic", color=MUTED, height=52)
            self.text(top + 103, item["cue"], 12.5, height=66)
        if len(items) < 3:
            top = 174 + len(items) * 193
            self.box(44, top, 507, 1, RULE)
            self.label(top + 17, "After playback")
            self.text(top + 42, "What worked well enough to keep?", 15, "Helvetica-Bold")
            for offset in range(90, 710 - int(top), 32):
                self.box(44, top + offset, 507, 0.7, RULE)
            if len(items) == 1:
                self.box(44, top + 159, 507, 36, "#FFFFFF")
                self.text(top + 163, "What will you change on the next take?", 15, "Helvetica-Bold")
        self.box(44, 719, 507, 46, "#F9F2E4")
        self.text(
            732,
            "Keep one change per take so you can hear what helped.",
            12,
            "Helvetica-Bold",
            x=60,
            width=475,
        )


def span(item):
    return timestamp(item["start"]) + " - " + timestamp(item["end"])


def render_guide(
    path: Path, content, visual, words, title="Presentation", notes=None, *, on_focus=None
):
    guide = Guide(path, title)
    if notes:
        focus, *items = [dict(item, **find_excerpt(words, item["quote"])) for item in notes]
    else:
        # Exclude intervals with flagged name conflicts from rehearsal excerpts.
        conflicts = [
            (s["start_time"], s["end_time"])
            for s in content.get("slides", [])
            if any(
                e.startswith("Possible name or domain transcription error")
                for e in s.get("evidence", [])
            )
        ]
        bounds = (words[0]["start"], words[-1]["end"]) if words else None
        if conflicts:
            # A conflicting name can recur on a slide with too little OCR to flag it.
            from .evidence import name_conflict

            screen_text = " ".join(s.get("ocr_excerpt", "") for s in content["slides"])
            words = [
                w
                for group in passages(words)
                if not name_conflict(phrase(group), screen_text)
                and not any(a < group[-1]["end"] and b > group[0]["start"] for a, b in conflicts)
                for w in group
            ]
        focus = screen_example(words, content) or choose_exercise(words)
        items = replay_items(words, focus, content, visual, bounds) if focus else []
    guide.frame(1, 2 if items else 1, bool(notes))
    if focus:
        guide.first(focus)
    else:
        guide.label(100, "Recording check")
        guide.text(135, "Check the speech track", 26, "Helvetica-Bold")
        guide.text(
            205,
            "No reliable timed excerpt was selected. Check the audio, presenter start time and transcript names against the recording before trying again.",
            height=100,
        )
    if items:
        guide.pdf.showPage()
        guide.frame(2, 2, bool(notes))
        guide.replay(items)
    guide.pdf.save()
    if on_focus is not None:
        on_focus(focus)
    return path
