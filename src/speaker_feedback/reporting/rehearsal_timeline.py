"""Compact chronological rehearsal guide. Presentation only; no new scoring."""
from pathlib import Path
import math
from xml.sax.saxutils import escape

INK="#142D40"
TEAL="#006F66"
MUTED="#496172"
RULE="#CEDDDC"

def _time(seconds):
    # Round to tenths and carry correctly at a minute/hour boundary.
    n=max(0,round(float(seconds)*10))
    m,r=divmod(n,600)
    return f"{m:02d}:{r/10:04.1f}"

def _text(value):
    return " ".join(str(value or "").split())

def _short(value,limit=420):
    s=_text(value)
    if len(s)<=limit:
        return s
    # Only applied to unusually long user-provided excerpts/titles.
    return (s[:limit-3].rsplit(" ",1)[0] or s[:limit-3])+"..."

def timeline_entries(focus, items, review=None):
    """One list, ordered by numeric source start time, with priority as metadata."""
    rows=[]
    if focus:
        evidence=_text(focus.get("text"))
        detail=_text(focus.get("why"))
        # The existing coaching recommendation stays unchanged. Avoid printing
        # both a marked-up pause example and a cue that already states the pause.
        example=focus.get("example") if focus.get("kind")!="Delivery cue" else None
        rows.append(dict(start=focus["start"],end=focus["end"],title=focus["headline"],
                         source="Transcript",evidence=evidence,detail=detail,action=focus["cue"],
                         example=example,keep=focus.get("keep"),check=focus.get("check"),priority=True))
    for item in items:
        rows.append(dict(start=item["start"],end=item["end"],title=item["title"],
                         source="Transcript",evidence=item.get("text"),action=item.get("cue"),priority=False))
    if review:
        from .multimodal_review import selected_prompts
        for p in selected_prompts(review):
            rows.append(dict(start=p["start"],end=p["end"],title=p["title"],source="Slide + speech" if "overlap" in p["evidence"] else "OCR",
                             evidence=p["evidence"],detail=p["example"],action=p["action"],priority=False))
    for row in rows:
        a,b=float(row["start"]),float(row["end"])
        if not (math.isfinite(a) and math.isfinite(b) and 0<=a<=b):
            raise ValueError("Invalid coaching interval")
    return sorted(rows,key=lambda p:(float(p["start"]),float(p["end"]),not p["priority"]))

def write_timeline_pdf(path, title, entries, *, has_screen_review=False, screen_triggers=False, editor_reviewed=False):
    """Fit natural-height chronological cards to as few pages as possible."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    boldfont=font.with_name("DejaVuSans-Bold.ttf")
    normal,bold="Helvetica","Helvetica-Bold"
    if font.is_file() and boldfont.is_file():
        for name,file in (("PRISMTimeline",font),("PRISMTimelineBold",boldfont)):
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name,str(file)))
        normal,bold="PRISMTimeline","PRISMTimelineBold"

    def style(name,size,leading,color=INK,weight=False,after=0):
        return ParagraphStyle(name,fontName=bold if weight else normal,fontSize=size,leading=leading,
                              textColor=HexColor(color),spaceAfter=after,splitLongWords=1)
    styles={
        "head":style("head",23,28,weight=True,after=5),
        "subtitle":style("subtitle",11,15,MUTED,after=8),
        "small":style("small",9,12,MUTED,after=5),
        "time":style("time",10,13,TEAL,True,3),
        "tag":style("tag",8.6,11,MUTED,False,3),
        "priority":style("priority",8.8,12,TEAL,True,4),
        "title":style("title",12.4,15.5,INK,True,3),
        "evidence":style("evidence",10.1,13.7,MUTED,False,3),
        "action":style("action",10.5,14.2,INK,True,2),
        "example":style("example",10,13.3,MUTED,False,2),
    }
    def p(value,key):
        return Paragraph(escape(_text(value)),styles[key])
    story=[p("Your rehearsal plan","head"),
           p(_short(title,160),"subtitle"),
           p("Replay in time order. Start practice with the marked priority, if available; change one thing at a time.","small"),
           Spacer(1,4)]
    if not entries:
        story += [Spacer(1,12),p("Check the recording","title"),
                  p("No reliable timed excerpt was selected. Check the audio, presenter start and transcription before trying again.","evidence")]
    # Explicit source labels distinguish transcript evidence from model-generated
    # notes. Actual timings are not presented as a ranked list.
    for row in entries:
        left=[p(_time(row["start"])+" - "+_time(row["end"]),"time")]
        if row["priority"]:left.append(p("Practice priority","priority"))
        left.append(p(row["source"],"tag"))
        body=[p(_short(row["title"],150),"title")]
        if row.get("evidence"):
            label="Transcript: " if row["source"]=="Transcript" else "Evidence: "
            body.append(p(label+_short(row["evidence"]),"evidence"))
        # Retain the observation behind the priority and the limitations on
        # OCR evidence, rather than silently turning a review trigger into a verdict.
        if row.get("detail"):
            body.append(p(_short(row["detail"],330),"evidence"))
        if row.get("keep"):
            body.append(p("Keep: "+_short(row["keep"],250),"evidence"))
        if row.get("action"):
            body.append(p("Try: "+_short(row["action"],400),"action"))
        if row.get("example"):
            body.append(p("Practice wording: "+_short(row["example"],300),"example"))
        if row.get("check"):
            body.append(p("Check: "+_short(row["check"],220),"example"))
        table=Table([[left,body]],colWidths=[95,A4[0]-2*38-12-95],hAlign="LEFT")
        table.setStyle(TableStyle([
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("LEFTPADDING",(0,0),(-1,-1),0),("RIGHTPADDING",(0,0),(0,0),10),
            ("RIGHTPADDING",(1,0),(1,0),0),
            ("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8),
            ("LINEABOVE",(0,0),(-1,0),.6,HexColor(RULE)),
            ("BACKGROUND",(0,0),(0,0),HexColor("#EEF5F2") if row["priority"] else HexColor("#F7F9F9")),
        ]))
        story.append(table)
    if has_screen_review:
        if not screen_triggers:
            story.extend([Spacer(1,9),p("No slide/speech review trigger was selected. This is not proof of good slide design or delivery.","small")])
        story.extend([Spacer(1,4),p("Slide prompts are preliminary. Phrase overlap does not prove reading; OCR counts do not measure readability. See the technical report for detailed evidence.","small")])
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=38,leftMargin=38,topMargin=57,bottomMargin=49)
    def page(canvas,doc):
        canvas.saveState()
        canvas.setTitle(_short(title,160)+" | PRISM rehearsal plan")
        canvas.setFillColor(HexColor(TEAL));canvas.rect(0,A4[1]-6,A4[0],6,fill=1,stroke=0)
        canvas.setFont(bold,12);canvas.drawString(38,A4[1]-33,"PRISM")
        canvas.setStrokeColor(HexColor(RULE));canvas.line(38,A4[1]-43,A4[0]-38,A4[1]-43)
        canvas.line(38,37,A4[0]-38,37)
        canvas.setFont(normal,8);canvas.setFillColor(HexColor(MUTED))
        mode="Editor-reviewed notes" if editor_reviewed else "Automated practice notes"
        canvas.drawString(38,23,mode+" | Verify transcript and footage before acting.")
        canvas.drawRightString(A4[0]-38,23,str(doc.page))
        canvas.restoreState()
    doc.build(story,onFirstPage=page,onLaterPages=page)
    return Path(path)
