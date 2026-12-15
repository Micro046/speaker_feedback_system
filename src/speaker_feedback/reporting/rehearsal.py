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
    return [w for segment in speech.get("segments_raw", []) for w in segment.get("words", [])
            if w.get("text") and w["text"] != "[*]"]


def phrase(words):
    return " ".join(" ".join(w["text"] for w in words).split())


def clip(words):
    return dict(start=words[0]["start"], end=words[-1]["end"], text=phrase(words))


def passages(words):
    """Keep sentences intact across screen cuts. Bound unpunctuated ASR excerpts."""
    group = []
    for w in words:
        if group and (w["start"] - group[-1]["end"] > 1.6 or
                      (len(group) >= 9 and w["text"] in ("So", "Now", "Then", "Also", "And", "There", "This", "These"))):
            yield group
            group = []
        group.append(w)
        if w["text"].endswith((".", "?", "!")) or len(group) >= 45:
            yield group
            group = []
    if group:
        yield group


def choose_exercise(words):
    choices = []
    groups = list(passages(words))
    number = r"(?<![\w.])(?:\$)?\d[\d,]*(?:\.\d+)?\b"
    for index, group in enumerate(groups):
        if len(group) < 6 or len(phrase(group)) > 225:
            continue
        if (re.search(number, phrase(group)) and len(group) <= 18
                and phrase(group).endswith(".") and index + 1 < len(groups)):
            following = groups[index+1]
            if len(following) >= 4 and len(phrase(group+following)) <= 215:
                choices.append((8.6, group+following, len(group)))
        if len(group) > 28:
            continue
        for i in range(4, len(group) - 3):
            left, right = phrase(group[:i]), phrase(group[i:])
            if re.search(r"\b(and|but|before|because|then|so|while|which|where|like)\b", right.split()[0], re.I):
                score = 3
            elif left.endswith(","):
                score = 2
            else:
                continue
            if re.search(number, left):
                score += 5 if i <= 15 else 1
            if re.match(r"(and|but|because|before)\b", right, re.I):
                score += 2
            choices.append((score - abs(i - len(group)/2)/len(group), group, i))
    if choices:
        _, group, i = max(choices, key=lambda item: item[0])
        left, right = phrase(group[:i]), phrase(group[i:])
        numeric = re.search(number, left)
        return dict(clip(group), headline="Let the number sink in" if numeric else "Give each idea its own beat",
                    why=("A number is easier to remember when listeners have a moment to picture its scale."
                         if numeric else "A short pause can help listeners hear where one thought ends and the next begins."),
                    cue=f"Pause after “{phrase(group[i-3:i]).rstrip(',.!?')}”. Take one quiet beat, then finish the thought.",
                    example=f"{left.rstrip(',')}  [pause]  {right}",
                    check=("Can a listener repeat the number and tell you what it measures?" if numeric else
                           "Can a listener paraphrase both parts after hearing the line once?"))
    if words:
        group = max(groups, key=lambda g: min(len(g), 18))[:18]
        return dict(clip(group), headline="Choose one phrase to stress",
                    why="A clear emphasis gives listeners a cue about what to remember.",
                    cue="Underline the words you want a listener to repeat. Slow down just for those words.",
                    example="The one thing I want you to remember is ___. This matters because ___.",
                    check="Did a listener repeat the idea you underlined without a hint?")


def find_excerpt(words, quote):
    """A reviewer may supply a rewrite, but the quotation and times come from ASR."""
    target = quote.split()
    words = [dict(w, text=t) for w in words for t in w["text"].split()]
    count = len(target)
    for i, w in enumerate(words):
        if target and w["text"].strip() == target[0] and phrase(words[i:i+count]) == quote:
            return clip(words[i:i+count])
    raise ValueError(f"Transcript excerpt not found: {quote!r}")


def replay_items(words, focus, content, visual):
    """Choose time-local prompts. Don't imply the last short sentence is the ending."""
    items = []
    duration = words[-1]["end"] - words[0]["start"]
    first_limit = words[0]["start"] + min(35, duration * .25)
    last_limit = words[-1]["end"] - min(25, duration * .2)
    groups = list(passages(words))

    def add(group, title, cue):
        if group and all(group[-1]["end"] <= x["start"] or group[0]["start"] >= x["end"]
                         for x in [focus, *items]):
            items.append(dict(clip(group), title=title, cue=cue))

    opening = next((g for g in groups if g[0]["start"] < first_limit and len(g) >= 7
                    and not re.search(r"\b(my name is|welcome to|thank you|hello)\b", phrase(g), re.I)), None)
    add(opening, "Test the opening",
        "Stop here. Ask a listener what they expect to learn. If that differs from your aim, add the question your talk will answer.")

    # Choose a complete spoken thought containing the verified phrase. Slide boundaries
    # can split a sentence or a proper name, so never use a clipped slide as a quote.
    for slide in content.get("slides", []):
        if slide.get("verification") != "accepted" or not slide.get("recommendations"):
            continue
        evidence = (slide.get("evidence") or [""])[0]
        pair = re.fullmatch(r"Slide text “(.+?)” and transcript “(.+?)”\.", evidence)
        if not pair:
            continue
        screen, spoken = pair.groups()
        group = next((g for g in groups if g[-1]["end"] >= slide["start_time"]
                      and g[0]["start"] <= slide["end_time"] and spoken in phrase(g)), None)
        if group:
            cue = slide["recommendations"][0]
            if len(screen.split()) > 6 or len(cue) > 190:
                cue = (f"Freeze the screen at “{spoken}”. Point to the detail that helps explain it. "
                       "If there is no matching detail, try saying the line before showing the screen.")
            add(group, "Connect speech and screen", cue)
            if items and items[-1]["title"] == "Connect speech and screen":
                break

    closing = next((g for g in reversed(groups) if g[-1]["end"] > last_limit and len(g) >= 6
                    and not re.fullmatch(r"(thanks|thank you)( so much)?[.!]?", phrase(g), re.I)), None)
    add(closing, "Test the takeaway",
        "Record a second ending. State one action or idea just before signing off. Which ending can a listener summarize more easily?")

    if len(items) < 3:
        for slide in visual.get("slides", []):
            if slide.get("status") != "Review" or not slide.get("coaching_tip"):
                continue
            match = next((s for s in content.get("slides", []) if s["slide_id"] == slide["slide_id"]), None)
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
        self.pdf.rect(x, HEIGHT-top-height, width, height, stroke=0, fill=1)

    def text(self, top, value, size=13, font="Helvetica", color=INK, x=44, width=507, height=55):
        # Bound every block independently so long filenames or transcripts cannot overlap.
        value = " ".join(str(value).split())
        def block(s):
            p = Paragraph(escape(s), ParagraphStyle("guide", fontName=font, fontSize=size,
                          leading=size*1.28, textColor=HexColor(color)))
            return p, p.wrap(width, height)[1]
        p, h = block(value)
        if h > height:
            lo, hi = 0, len(value)
            while lo < hi:
                mid = (lo+hi+1)//2
                if block(value[:mid]+"...")[1] <= height:
                    lo = mid
                else:
                    hi = mid-1
            p, h = block(value[:lo].rsplit(" ", 1)[0]+"...")
        p.drawOn(self.pdf, x, HEIGHT-top-h)

    def label(self, y, value, x=44):
        self.text(y, value.upper(), 10, "Helvetica-Bold", TEAL, x=x, width=WIDTH-x-44, height=15)

    def frame(self, number, total, reviewed):
        self.box(0, 0, WIDTH, 7, TEAL)
        self.text(30, "PRISM", 17, "Helvetica-Bold", TEAL)
        self.text(33, self.title, 11, "Helvetica-Bold", MUTED, x=125, width=426, height=16)
        self.box(44, 64, 507, 1, RULE)
        self.box(44, 782, 507, 1, RULE)
        mode = "Editor-reviewed practice notes" if reviewed else "Automated practice notes"
        self.text(795, mode + "   /   Check transcript wording against the recording.", 9, color=MUTED)
        self.text(794, f"{number} / {total}", 10, "Helvetica-Bold", x=521, width=40)

    def first(self, f):
        self.label(90, "Your next rehearsal")
        self.text(110, f["headline"], 27, "Helvetica-Bold", height=72)
        self.text(184, f["why"], 14, color=MUTED, height=56)
        self.box(44, 253, 507, 136, "#F1F4F6")
        self.label(268, "Transcript     /     " + span(f), 62)
        self.text(294, f["text"], 15, "Times-Roman", x=62, width=469, height=82)
        self.box(44, 401, 507, 151, "#E5F5EF")
        self.box(44, 401, 4, 151, TEAL)
        self.label(418, "Try saying it this way", 62)
        self.text(444, f["example"], 15, "Times-Roman", x=62, width=469, height=95)
        self.label(582, "Record a second take")
        self.text(606, f["cue"], 14, height=60)
        self.label(683, "How to tell if it worked")
        self.text(706, f["check"], 15, "Helvetica-Bold", height=64)

    def replay(self, items):
        self.label(90, "Replay guide")
        self.text(110, "What to listen for", 27, "Helvetica-Bold")
        step = min(235, 540/len(items))
        for i, item in enumerate(items):
            top = 174+i*step
            self.box(44, top, 507, 1, RULE)
            self.label(top+16, span(item))
            self.text(top+12, item["title"], 16, "Helvetica-Bold", x=170, width=381, height=24)
            self.text(top+44, item["text"], 13, "Times-Italic", color=MUTED, height=52)
            self.text(top+103, item["cue"], 12.5, height=66)
        self.box(44, 719, 507, 46, "#F9F2E4")
        self.text(732, "Keep one change per take so you can hear what helped.", 12, "Helvetica-Bold", x=60, width=475)


def span(item):
    return timestamp(item["start"]) + " - " + timestamp(item["end"])


def render_guide(path: Path, content, visual, words, title="Presentation", notes=None):
    guide = Guide(path, title)
    if notes:
        focus, *items = [dict(item, **find_excerpt(words, item["quote"])) for item in notes]
    else:
        focus = choose_exercise(words)
        items = replay_items(words, focus, content, visual) if focus else []
    guide.frame(1, 2 if items else 1, bool(notes))
    if focus:
        guide.first(focus)
    else:
        guide.label(100, "Recording check")
        guide.text(135, "No timed speech to review", 26, "Helvetica-Bold")
        guide.text(205, "Play the recording and check that the microphone is audible. Check the presenter start time, then try a short recording before processing the full talk.", height=100)
    if items:
        guide.pdf.showPage()
        guide.frame(2, 2, bool(notes))
        guide.replay(items)
    guide.pdf.save()
    return path
