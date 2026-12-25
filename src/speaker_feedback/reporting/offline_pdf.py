"""Evidence PDF; no service calls."""
from pathlib import Path
from xml.sax.saxutils import escape
import re

def norm(s):return ' '.join(re.findall(r'[^\W_]+',(s or '').casefold()))
def description_status(text,limit,ocr,speech):
    n=norm(text)
    if not n or n=='no description' or limit:return '', 'unavailable'
    if n in {norm(ocr),norm(speech)}:return '', 'withheld_duplicate_source'
    return text.strip(),'generated_unverified'

def format_time(seconds):
    mins,secs=divmod(float(seconds),60)
    return f'{int(mins):02d}:{secs:05.2f}'

def write_evidence_pdf(path,records,overview,*,multimodal_review=None):
    # A new offline evidence appendix, not an imitation of a proprietary UI.
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from PIL import Image as PILImage
    styles=getSampleStyleSheet()
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    fontpath=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    regular='Helvetica'; bold='Helvetica-Bold'
    if fontpath.is_file():
        pdfmetrics.registerFont(TTFont('PRISMDejaVu',str(fontpath)))
        regular='PRISMDejaVu'
        boldpath=fontpath.with_name('DejaVuSans-Bold.ttf')
        if boldpath.is_file():
            pdfmetrics.registerFont(TTFont('PRISMDejaVuBold',str(boldpath)))
            bold='PRISMDejaVuBold'
    dark=HexColor('#152D3B');teal=HexColor('#146B73')
    styles.add(ParagraphStyle('PTitle',parent=styles['Title'],fontName=bold,fontSize=23,leading=27,textColor=dark,spaceAfter=12))
    styles.add(ParagraphStyle('PHead',parent=styles['Heading2'],fontName=bold,fontSize=12,leading=16,textColor=teal,spaceBefore=8,spaceAfter=5))
    styles.add(ParagraphStyle('PBody',parent=styles['BodyText'],fontName=regular,fontSize=10.3,leading=14,spaceAfter=7,splitLongWords=1))
    styles.add(ParagraphStyle('PSmall',parent=styles['BodyText'],fontName=regular,fontSize=9,leading=12,textColor=HexColor('#50616B'),spaceAfter=7))
    story=[]
    def p(s,style='PBody'):
        # Escape markup from OCR and ASR. This report is English-only.
        return Paragraph(escape(str(s or '')).replace('\n','<br/>'),styles[style])
    def field(label,value):
        heading=p(label,'PHead')
        heading.keepWithNext=True
        story.extend([heading,p(value)])
    story += [p('PRISM | Presentation evidence','PTitle'),p(overview['title'],'PHead'),
              p('Local slide and speech analysis. Review the original recording before changing a presentation. Model outputs are not human-verified judgments.','PSmall')]
    for a,b in [
        ('Recording duration',format_time(overview['duration_sec'])),
        ('Presenter start',format_time(overview['presenter_start_sec'])),
        ('Slide candidates',f"{overview['raw_count']} candidates; {overview['forwarded_count']} retained by selected analysis mode"),
        ('Localization mode',overview['localization_note']),
        ('OCR backend',overview['ocr_backend']),
        ('Speech units',f"{overview['recognized_units']} recognized; {overview['assigned_units']} assigned to retained candidate intervals; {overview['unassigned_units']} outside candidate intervals"),
        ('Analysis scope','OCR, image-only visual description, timestamped speech, and local rehearsal suggestions. Facial emotion, gaze and gesture inference are not run in this offline path.'),
        ('Reading the evidence','OCR comes from the displayed image; visual description is separately generated from that image; spoken words come from ASR timestamps. Empty or unresolved evidence is marked, not replaced by another source.')
    ]:field(a,b)
    # Use the actual page frame geometry to budget space for the image.
    # The sum of individual spaces is conservative (ReportLab merges some).
    # Never truncate evidence or force long speech onto a single page.
    frame_width=A4[0]-80-12
    frame_height=A4[1]-38-51-12
    def block_height(block):
        return sum(f.wrap(frame_width,frame_height)[1]+f.getSpaceBefore()+f.getSpaceAfter() for f in block)
    for row in records:
        story.append(PageBreak())
        candidate_offset=len(story)
        story += [p(f"Candidate {row['slide_id']} | {format_time(row['start_time'])} - {format_time(row['end_time'])}",'PTitle'),
            p('Screen interval (candidate, not a unique slide identity).','PSmall')]
        pic_index=None
        if row.get('image_path'):
            with PILImage.open(row['image_path']) as im:w,h=im.size
            scale=min(455/w,226/h)
            pic=Image(row['image_path'],width=w*scale,height=h*scale)
            pic.hAlign='LEFT'
            pic_index=len(story)
            story += [pic,Spacer(1,5),p('Representative frame: '+format_time(row['ocr_best_time']),'PSmall')]
        field('OCR | visible words',row['ocr_text'] or 'Unavailable - no usable text was extracted.')
        story.append(p('OCR source: '+str(row['ocr_backend'] or 'unavailable')+'; text may contain extra screen content.','PSmall'))
        field('Visual description | image-only model',row['description'] or 'Unavailable or withheld.')
        story.append(p('Description status: '+row['description_status']+'; inspect the frame to verify.','PSmall'))
        field('Speech | timestamp-assigned ASR',row['speech_text'] or 'No assigned speech in this interval.')
        story.append(p(f"{row['assigned_word_units']} speech units. Speech from other intervals is not inserted.",'PSmall'))
        field('Evidence review | local rule',row['local_review'])
        if pic_index is not None:
            block=story[candidate_offset:]
            excess=max(0,block_height(block)-frame_height+10)
            image=story[pic_index]
            # Respect the aspect ratio. If long text still needs continuation,
            # leave a readable image instead of shrinking everything to fit.
            target_height=max(min(150,image.drawHeight),image.drawHeight-excess)
            if target_height < image.drawHeight:
                ratio=target_height/image.drawHeight
                image.drawWidth *= ratio
                image.drawHeight=target_height
    if overview['unassigned_units']:
        story.append(PageBreak())
        story += [p('Speech outside slide candidates','PTitle'),p('This speech remains separate; a lack of visible slides does not imply a lack of presentation content.','PSmall')]
        for passage in overview['outside_passages']:
            field(format_time(passage['start'])+' - '+format_time(passage['end']),passage['text'])
    if multimodal_review and multimodal_review.get('candidates'):
        story.append(PageBreak())
        story += [p('Slide and speech review | Diagnostics','PTitle'),
                  p('Preliminary heuristic review triggers, not human-validated accuracy or judgments. Exact phrase overlap uses normalized tokens; multiple matches are counted once per speech position. OCR counts may include duplicated content and overlays.','PSmall')]
        rules=multimodal_review['rules']
        field('Fixed review rules',
              f"Minimum OCR confidence {rules['min_ocr_confidence']:.2f}; "
              f"exact {rules['phrase_tokens']}-token informative phrases; "
              f"minimum {rules['min_speech_tokens']} spoken tokens, {rules['min_matched_speech_tokens']} matched tokens and {rules['min_speech_overlap_fraction']:.0%} coverage. "
              f"Text-load prompt: {rules['text_load_word_trigger']} OCR tokens and {rules['text_load_distinct_word_trigger']} distinct tokens. "
              "These are unvalidated review thresholds, not universal quality standards.")
        for row in multimodal_review['candidates']:
            overlap=(f"{row['matched_speech_tokens']}/{row['speech_tokens']} ({row['overlap_fraction']:.0%})"
                     if row['overlap_fraction'] is not None else 'not assessed')
            confidence=(f"{row['ocr_confidence']:.3f}" if row['ocr_confidence'] is not None else 'unknown')
            value=(f"OCR: {row['ocr_tokens']} tokens, {row['ocr_distinct_tokens']} distinct; confidence: {confidence}. "
                   f"Speech phrase overlap: {overlap}. Review triggers: overlap {row['redundancy']}; text load {row['text_load']}.")
            if row['reason']:
                value += " Limitation: " + row['reason'].replace('_',' ') + "."
            field(f"Candidate {row['slide_id']} | {format_time(row['start_time'])} - {format_time(row['end_time'])}",value)
    def footer(canvas,doc):
        canvas.setStrokeColor(teal);canvas.line(40,39,A4[0]-40,39)
        canvas.setFont('Helvetica',8);canvas.setFillColor(dark)
        canvas.drawString(40,25,'PRISM | Offline evidence review')
        canvas.drawRightString(A4[0]-40,25,str(doc.page))
    doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=38,bottomMargin=51)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    if Path(path).stat().st_size<=1000: raise RuntimeError('PDF creation failed')

