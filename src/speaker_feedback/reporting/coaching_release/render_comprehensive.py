"""Local executive guide + detailed chronological exercises + evidence coverage.
No images are fetched; only original OCR crops under the authorized asset root.
"""
from pathlib import Path
from xml.sax.saxutils import escape
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,KeepTogether,Image,PageBreak
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader

W,H=A4; M=40; CW=W-2*M-12
INK="#18333C"; TEAL="#14685B"; MUTED="#53676D"; LIGHT="#EAF4EF"; LINE="#D0DEDA"; GOLD="#8A5421"; GOLD_BG="#FFF4E5"
def stamp(s):
    m,n=divmod(max(0,round(float(s))),60);return f"{m:02d}:{n:02d}"
def precise(s):
    m,n=divmod(max(0,round(float(s)*10)),600);return f"{m:02d}:{n/10:04.1f}"
def interval(a,b):
    if stamp(a)==stamp(b): return f"{precise(a)}–{precise(b)}" if precise(a)!=precise(b) else f"{precise(a)} (+{b-a:.2f}s)"
    return f"{stamp(a)}–{stamp(b)}"
def render(path,plan,asset_root,title="Your presentation"):
    regular,bold="Helvetica","Helvetica-Bold"
    font=Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if font.is_file() and font.with_name("DejaVuSans-Bold.ttf").is_file():
        regular,bold="PRISMReview","PRISMReviewBold"
        for name,f in ((regular,font),(bold,font.with_name("DejaVuSans-Bold.ttf"))):
            if name not in pdfmetrics.getRegisteredFontNames():pdfmetrics.registerFont(TTFont(name,str(f)))
        pdfmetrics.registerFontFamily(regular,normal=regular,bold=bold,italic=regular,boldItalic=bold)
    def sty(name,size,leading,color=INK,weight=False,after=0):
        return ParagraphStyle(name,fontName=bold if weight else regular,fontSize=size,leading=leading,textColor=HexColor(color),spaceAfter=after,keepWithNext=name=="h2")
    st={"h":sty("h",24,29,weight=True,after=5),"h2":sty("h2",19,23,weight=True,after=6),
        "title":sty("title",12.3,16,weight=True,after=5),"body":sty("body",10.1,14,after=4),
        "small":sty("small",8.7,12,MUTED,after=3),"label":sty("label",9,12,TEAL,True,3),
        "warning":sty("warning",9,12,GOLD,True,3),"quote":sty("quote",9.5,13,MUTED,after=4),
        "metric":sty("metric",17,21,TEAL,True,2),"cell":sty("cell",8.5,11,after=0),
        "tablehead":sty("tablehead",8.5,11,"#FFFFFF",True)}
    def clean(s):return escape(" ".join(str(s).split()))
    def p(s,k="body"):return Paragraph(clean(s),st[k])
    def field(label,s,k="body"):return Paragraph(f"<b>{clean(label)}</b> {clean(s)}",st[k])
    def table(data,widths,header=True):
        t=Table(data,colWidths=widths,repeatRows=1 if header else 0,hAlign="LEFT")
        style=[("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),3.5),
               ("BOTTOMPADDING",(0,0),(-1,-1),3.5),("LEFTPADDING",(0,0),(-1,-1),7),
               ("RIGHTPADDING",(0,0),(-1,-1),7),("LINEBELOW",(0,0),(-1,-1),.35,HexColor(LINE))]
        if header:style.extend([("BACKGROUND",(0,0),(-1,0),HexColor(TEAL)),("ROWBACKGROUNDS",(0,1),(-1,-1),[HexColor("#FFFFFF"),HexColor("#F5F8F6")])])
        else:style.append(("BACKGROUND",(0,0),(-1,-1),HexColor(LIGHT)))
        t.setStyle(TableStyle(style));return t
    def row(vals):return [p(s,"cell") for s in vals]
    def head(vals):return [p(s,"tablehead") for s in vals]
    def image_for(e,maxw=210,maxh=108):
        try:
            path=Path(e["image_path"]).resolve(strict=True)
            if not path.is_relative_to(Path(asset_root).resolve()) or not path.is_file():return None
            iw,ih=ImageReader(str(path)).getSize();f=min(maxw/iw,maxh/ih)
            if not iw or not ih:return None
            img=Image(str(path),width=iw*f,height=ih*f);img.hAlign="LEFT";return img
        except (OSError,ValueError,TypeError,KeyError):return None
    def quote(q):
        return field(f"ASR {precise(q['start'])}–{precise(q['end'])}:",q["text"],"quote")
    entries=plan["entries"];ids=plan["priority_ids"]
    byid={e["id"]:e for e in entries}
    total=plan["duration_sec"]-plan["presenter_start_sec"]
    compare=sum(e["kind"]=="source_comparison" for e in entries)
    retained=sum(e["kind"].startswith("retain_") for e in entries)
    practice=len(entries)-compare-retained
    eligible=sum(w["eligible"] for w in plan["rate_windows"])
    comparable=sum(v["status"]=="Comparable OCR" for v in plan["screen_ledger"])
    # Explicitly separate executive view from chronological detail. Fixed-size summary
    # excludes raw long quotes; no forced number of findings.
    story=[p("Rehearsal guide","h"),p(title,"small"),
           p(f"Presenter interval {precise(plan['presenter_start_sec'])}–{precise(plan['duration_sec'])}  •  {stamp(total)} analysed","label")]
    metrics=[(str(len(entries)),"review and practice items"),(f"{plan['recognized_units']:,}","recognized word units"),
             (str(plan["screen_candidates"]) if plan["screen_available"] else "N/A","retained screen candidates" if plan["screen_available"] else "screen analysis not run")]
    story.append(table([[[p(v,"metric"),p(k,"small")] for v,k in metrics]],[CW/3]*3,False))
    upgraded="coaching_version" in plan
    if upgraded:
        optional=sum(e.get("coaching_role")=="optional_follow_up" for e in entries)
        followups=sum(e.get("skill_role")=="follow_up" and e.get("coaching_role")=="practice" for e in entries)
        story.append(Spacer(1,9))
        if compare:
            story.append(p("Verify before rehearsing","h2"))
            for i in plan["verification_ids"][:2]:
                e=byid[i]
                roles=list(dict.fromkeys(c.get("role","wording") for c in e["comparisons"]))
                story.append(field(f"#{i} · {interval(e['start'],e['end'])}:",f"Check {', '.join(roles)} against the slide and audio. This is not a confirmed speaking error."))
            if compare>2:story.append(p(f"{compare-2} further source checks in chronological detail.","small"))
        story.extend([p("Practice these skills","h2"),
            p(f"{len(plan['skill_groups'])} skills represented · {followups} related examples · {optional} optional pace comparisons · {retained} standalone examples to keep.","small")])
        if not ids:story.append(p("No high-priority practice cue was selected. Review any examples to keep, optional comparisons or source checks in the details."))
        for i in sorted(ids,key=lambda i:byid[i]["start"]):
            e=byid[i]
            short=e["skill_goal"]
            if e.get("practice_blocks") and len(e["practice_blocks"])>=3:
                short=f"Rehearse the {len(e['practice_blocks'])} source blocks as speaking notes, then explain them in your own verified words."
            elif e["kind"]=="relative_pace":
                v=e["aggregate"];short=f"{v['units_per_min']:.0f} vs {e['median_wpm']:.0f} recognized units/min. Compare clarity in two takes."
            story.extend([p(f"#{i} · {interval(e['start'],e['end'])} | {e['skill']}","title"),p(short)])
        if len(plan["skill_groups"])>len(ids):
            story.append(p("Other practice or optional examples are available in the details.","small"))
    else:
        story.extend([Spacer(1,11),p("Start here","h2"),
            p(f"Source checks: {compare} • Rehearsal items: {practice} • Standalone examples to retain: {retained}. Verify discrepancies before applying advice.","body")])
        if not ids:story.append(p("No high-priority correction or practice item was selected. Any lower-priority check or example to retain appears in the details."))
        for i in sorted(ids,key=lambda i:byid[i]["start"]):
            e=byid[i]
            story.extend([p(f"#{i} · {interval(e['start'],e['end'])} | {e['title']}","title"),p(e["action"],"small")])
    if plan.get("strength_notes"):
        story.append(p(f"Keep the existing structure in {len(plan['strength_notes'])} exercises; each is marked in the detail pages. These are observed features, not validated performance ratings.","small"))
    def section_table():
        tdata=[head(["Time","Recognized units","Retained screen time","Items"])]
        for sec in plan["sections"]:
            tdata.append(row([interval(sec["start"],sec["end"]),sec["word_units"],
                "Not assessed" if sec["screen_sec"] is None else f"{sec['screen_sec']:.1f}s",
                ", ".join("#"+str(i) for i in sec["finding_ids"]) or "None selected"]))
        return table(tdata,[CW*.22,CW*.22,CW*.28,CW*.28])
    short_timeline=len(plan["sections"])<=6
    if short_timeline:
        story.extend([Spacer(1,6),p("Where to replay","h2"),section_table()])
    story.extend([Spacer(1,8),p("Coverage and limits","h2"),
          p(f"Pace: {eligible}/{len(plan['rate_windows'])} windows comparable. " +
            (f"Screen text: {comparable}/{plan['screen_candidates']} retained candidates eligible for text checks." if plan["screen_available"] else "Screen analysis was unavailable."),
            "body"),
          p("All presenter time is represented in the coverage ledger. No supported item does not mean a section is good or error-free. This preview does not assess gaze, expression, gesture, validated speech intelligibility, or overall presentation quality.","small"),
          p("Use the detail pages to replay exact moments. The separate technical report is unchanged.","small")])
    if entries:
        compact=len(entries)==1 and len(plan["sections"])<=3
        story.append(Spacer(1,9) if compact else PageBreak())
        story.extend([p("Replay and rehearse","h2" if compact else "h"),p("Chronological detail • timestamps refer to the original recording","small")])
        if upgraded:story.append(p("Numbered source blocks are exact automatic transcript excerpts, not corrected sentences. Verify names and figures, then practise in your own words.","small"))
    for e in entries:
        kind=e["kind"]
        label="VERIFY SOURCE" if kind=="source_comparison" else "REVIEW SCREEN" if kind=="screen_overlap" else "KEEP / VERIFY" if kind.startswith("retain_") else "TRY / COMPARE"
        if upgraded:
            if e.get("coaching_role")=="optional_follow_up":label="OPTIONAL COMPARISON"
            elif e.get("skill_role")=="follow_up":label="RELATED PRACTICE"
        block=[p(f"#{e['id']}   {precise(e['start'])}–{precise(e['end'])}  |  {label}"+("  |  PRIORITY" if e["priority"] else ""),
                 "warning" if kind=="source_comparison" else "label"),p(e["title"],"title"),p(e["observation"],"small" if upgraded and kind.startswith("delivery_") else "body")]
        if upgraded and e.get("practice_with"):
            block.append(p(f"Related skill: {e['skill']} · main exercise #{e['practice_with']}.","small"))
        elif not upgraded and e.get("repeat_of"):
            block.append(p(f"Same practice skill as item #{e['repeat_of']}; apply it here using this passage’s evidence.","small"))
        if kind=="source_comparison":
            # Direct side-by-side text comparison, not a long repeated passage for each label.
            seen=set();source_parts=[]
            for c in e["comparisons"]:
                source_parts.append(field(f"Slide OCR ({c.get('role','wording')}):",c["ocr"],"quote"))
                source_parts.append(field("ASR wording:",c["asr"],"quote"))
                source_parts.append(p(c["note"],"small"))
            im=image_for(e,maxw=190,maxh=112)
            if im is not None:
                vis=[im,p(f"OCR crop: {precise(e['frame_time'])}; replay full recording to verify.","small")]
                t=Table([[source_parts,vis]],colWidths=[CW-204,204],hAlign="LEFT")
                t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),0),
                    ("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),1),("BOTTOMPADDING",(0,0),(-1,-1),1)]))
                if len(e["comparisons"])<=3:block.append(t)
                else:block.extend(source_parts+vis)
            else:
                block.extend(source_parts)
                block.append(p(f"Representative frame: {precise(e['frame_time'])}; crop unavailable.","small"))
            for c in e["comparisons"]:
                q=c["quote"];key=(q["start"],q["end"],q["text"])
                if key not in seen:block.append(quote(q));seen.add(key)
        elif e.get("quote") and not (e.get("left") and e.get("right")) and not e.get("practice_blocks"):block.append(quote(e["quote"]))
        if kind=="screen_overlap":
            block.append(field("Shared OCR phrase (normalized):",e["match"],"quote"))
            if e.get("follow"):block.append(quote(e["follow"]))
        if e.get("practice_blocks"):
            for n,q in enumerate(e["practice_blocks"],1):
                label=e.get("practice_labels",[""]*len(e["practice_blocks"]))[n-1]
                block.append(field(f"{n}. {label} · {precise(q['start'])}–{precise(q['end'])}:",q["text"],"quote"))
            if e.get("keep"):block.append(field("Preserve:",e["keep"],"small"))
        elif e.get("left") and e.get("right"):
            block.append(field(f"Block 1 · ASR {precise(e['left']['start'])}–{precise(e['left']['end'])}:",e["left"]["text"],"quote"))
            block.append(field(f"Block 2 · ASR {precise(e['right']['start'])}–{precise(e['right']['end'])}:",e["right"]["text"],"quote"))
            if e.get("keep"):block.append(field("Keep:",e["keep"],"small"))
        # Preserve original crop, never generate or use slides elsewhere. Visual size
        # is sufficient for context; use original video to read small characters.
        if kind=="screen_overlap":
            im=image_for(e)
            if im is not None:
                block.extend([im,p(f"OCR crop from {precise(e['frame_time'])}; replay full video for verification.","small")])
            else:block.append(p(f"Representative frame: {precise(e['frame_time'])}; crop unavailable in local assets.","small"))
        # Related later examples share the same listening test; avoid duplicated boilerplate.
        check=e["check"] if upgraded or not e.get("repeat_of") else f"Use the same listener check as item #{e['repeat_of']} with this passage."
        block.extend([field("Try:",e["action"]),field("Check:",check,"small"),Spacer(1,6)])
        # Source checks with many pairs may need more than one page. Don't KeepTogether
        # huge blocks; prevent orphaned headings but allow long evidence to split.
        if len(e.get("comparisons",[]))>3:
            story.append(KeepTogether(block[:3]));story.extend(block[3:])
        else:story.append(KeepTogether(block))
    story.append(PageBreak())
    story.extend([p("Technical appendix","h"),p("Full presentation coverage: inspection ledger, not a scorecard. Every interval is represented, including gaps and the final partial window.","small")])
    if not short_timeline:
        story.extend([section_table(),Spacer(1,10)])
    story.extend([p("Speaking-rate windows","h2"),
        p("Units/min describes the number of recognized word units divided by elapsed recording time; it is not a measured acoustic speaking rate. A final window of at least 20s can be compared to the full-window median; shorter or sparse windows are not compared. Faster is not necessarily worse.","small")])
    med=plan["rate_window_median"]
    if med is not None:story.append(p(f"Median among comparable windows: {med:.0f} units/min.","label"))
    tdata=[head(["Time","Units","Units/min","Comparison"])]
    for v in plan["rate_windows"]:
        tdata.append(row([interval(v["start"],v["end"]),v["units"],f"{v['wpm']:.0f}",
            ("Faster review (partial)" if v["partial"] else "Faster review") if v["faster"] else ("Comparable (partial)" if v["partial"] else "Comparable") if v["eligible"] else "Partial window" if v["reason"]=="partial_window" else "Sparse/uncertain"]))
    story.append(table(tdata,[CW*.27,CW*.15,CW*.22,CW*.36]))
    if len(plan["rate_windows"])>=18 and plan["screen_available"]:story.append(PageBreak())
    else:story.append(Spacer(1,12))
    story.extend([p("Screen evidence","h2"),
        p("OCR counts include possible overlays and duplicates. Counts are not a finding of dense slides. Phrase overlap is literal, not semantic alignment or evidence of reading.","small")])
    if not plan["screen_available"]:story.append(p("Screen evidence unavailable or not analysed in this replay."))
    elif not plan["screen_ledger"]:story.append(p("No screen ledger entries."))
    else:
        tdata=[head(["Time / candidate","Evidence","Text tokens","Phrase overlap"])]
        for v in plan["screen_ledger"]:
            why={"no_presenter_speech":"No presenter speech","missing_representative_frame":"Frame unavailable",
            "uncertain_screen_candidate":"Uncertain screen","no_usable_ocr":"No usable OCR",
            "unknown_or_low_ocr_confidence":"OCR confidence limited","too_little_speech_for_overlap":"Limited speech for overlap"}.get(v.get("review_reason"),v["status"])
            tdata.append(row([interval(v["start"],v["end"])+(f" / {v['slide_id']}" if v["slide_id"] is not None else ""),
                why, str(v.get("ocr_tokens")) if v.get("ocr_tokens") is not None else "—",
                f"{v['overlap_fraction']:.0%}" if v.get("overlap_fraction") is not None else "—"]))
        story.append(table(tdata,[CW*.29,CW*.35,CW*.17,CW*.19]))
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=M,rightMargin=M,topMargin=48,bottomMargin=43,
        title="PRISM | Rehearsal guide",author="PRISM local preview")
    def footer(c,doc):
        c.saveState();c.setFillColor(HexColor(TEAL));c.rect(0,H-5,W,5,fill=1,stroke=0)
        c.setFont(bold,11);c.drawString(M,H-27,"PRISM")
        c.setFont(regular,8);c.setFillColor(HexColor(MUTED));c.drawRightString(W-M,H-27,"Presentation coach • local preview")
        c.setStrokeColor(HexColor(LINE));c.line(M,H-35,W-M,H-35);c.line(M,32,W-M,32)
        c.drawString(M,21,"Evidence-led rehearsal | Review source before deciding")
        c.drawRightString(W-M,21,f"{doc.page}");c.restoreState()
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return Path(path)
