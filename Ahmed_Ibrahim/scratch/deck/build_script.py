import json
import os
import datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "fyp1", "05_proposal_drafts",
                                    "Ternary_Diagnostic_FYP1_Presentation_Script_Final.docx"))
NOTES = json.load(open(os.path.join(HERE, "slides_notes.json"), encoding="utf-8"))
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
GREY = RGBColor(0x59, 0x59, 0x59)

doc = Document()
for sec in doc.sections:
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = Inches(1.0)
    sec.left_margin = sec.right_margin = Inches(1.0)


def fonts(rpr):
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if qn(a) in rf.attrib:
            del rf.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


fonts(doc.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr")))
for name, size, bold, before, after in (("Normal", 12, False, 0, 6), ("Heading 1", 14, True, 18, 8),
                                        ("Heading 2", 12, True, 14, 4), ("List Bullet", 12, False, 0, 3)):
    s = doc.styles[name]
    s.font.name, s.font.size, s.font.bold = FONT, Pt(size), bold
    s.font.color.rgb = BLACK
    fonts(s.element.get_or_add_rPr())
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    s.paragraph_format.line_spacing = 1.2
    if name.startswith("Heading"):
        s.paragraph_format.keep_with_next = True

cp = doc.core_properties
cp.author = cp.last_modified_by = "Ahmed Ibrahim"
cp.title = "Ternary-Diagnostic: FYP-1 Proposal Defense Presentation Script"
cp.comments = ""
cp.created = cp.modified = datetime.datetime(2026, 9, 29, 10, 0, 0)

SUCC_PBDR = ("w:shd", "w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr")


def insert_before(parent, el, succ):
    for tag in succ:
        nxt = parent.find(qn(tag))
        if nxt is not None:
            nxt.addprevious(el)
            return
    parent.append(el)


def bottom_rule(p, sz=6, color="000000"):
    pbdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", str(sz)), ("w:space", "4"), ("w:color", color)):
        b.set(qn(k), v)
    pbdr.append(b)
    insert_before(p._p.get_or_add_pPr(), pbdr, SUCC_PBDR)


def shade_para(p, fill="F2F2F2", border="808080"):
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    for edge, space in (("top", 4), ("left", 6), ("bottom", 4), ("right", 6)):
        e = OxmlElement(f"w:{edge}")
        for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:space", str(space)), ("w:color", border)):
            e.set(qn(k), v)
        pbdr.append(e)
    insert_before(pPr, pbdr, SUCC_PBDR)
    shd = OxmlElement("w:shd")
    for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", fill)):
        shd.set(qn(k), v)
    insert_before(pPr, shd, SUCC_PBDR[1:])


def para(text="", bold=False, italic=False, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    if text:
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = color
    return p


def cell_shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", fill)):
        shd.set(qn(k), v)
    insert_before(tcPr, shd, ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark"))


def table(headers, rows, widths, size=10.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.paragraphs[0].add_run(h).bold = True
        cell_shade(c, "E7E6E6")
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].paragraphs[0].add_run(str(v))
    for row in t.rows:
        for i, c in enumerate(row.cells):
            c.width = Inches(widths[i])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.size = Pt(size)
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ------------------------------------------------------------------ title
p = para("TERNARY-DIAGNOSTIC", bold=True, size=18, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
p = para("FYP-1 Proposal Defense (G1): Presentation Script and Speaker Roles", size=13,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
p = para("Malik Muhammad Hassaan (460233)  ·  Furqan Ahmad Basra (462974)  ·  Ahmed Ibrahim (464503)", size=11,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
p = para("Advisor: Muhammad Khuram Shahzad  ·  Co-Advisor: Syed Imran Ali  ·  NUST SEECS", size=11,
         align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
bottom_rule(p)

total = sum(n["minutes"] for n in NOTES)
para(f"This script goes with the deck Ternary_Diagnostic_FYP1_Defense_Deck.pptx ({len(NOTES)} slides). The spoken "
     f"text for each slide is also stored in the speaker notes of the deck. The planned speaking time is about "
     f"{total:.1f} minutes, which leaves room within a 15 to 20 minute slot. Every number below matches the final "
     "proposal document.")

doc.add_paragraph("Speaker Plan", style="Heading 1")
speakers = {}
for n in NOTES:
    d = speakers.setdefault(n["presenter"], {"slides": [], "min": 0})
    d["slides"].append(n["n"])
    d["min"] += n["minutes"]
table(["Speaker", "Slides", "Time (min)"],
      [[k, ", ".join(map(str, v["slides"])), f"{v['min']:.2f}".rstrip("0").rstrip(".")] for k, v in speakers.items()],
      [2.4, 2.6, 1.5])

doc.add_paragraph("Key Numbers Everyone Must Know", style="Heading 1")
table(["Item", "Value to use"], [
    ["Total model size", "About 3.51 MB, against 40.06 MB in 32-bit floating point (about 11.4 times smaller)"],
    ["Per component", "Audio 0.88 MB, chest X-ray 1.04 MB, clinical text 0.81 MB, integration 0.78 MB"],
    ["Text encoder", "3.16M parameters, about 789 KB; 32-token vocabulary, up to 16 tokens; 6 layers, 256-D, 4 heads"],
    ["Image encoder", "8 blocks, 192-D, 3 heads; 16 × 16 patches (196 tokens) from a 224 × 224 image"],
    ["Audio encoder", "16 kHz, 5-second windows; SincNet with 80 filters; 3 ternary residual CNN blocks; 4 bidirectional Mamba-3 blocks"],
    ["Text teacher", "Bio_ClinicalBERT, about 110M parameters, about 440 MB"],
    ["Targets", "Size under 4 MB; macro-F1 drop at most 5 points; pneumonia sensitivity drop at most 3 points; ICBHI score within 5 points; beat concatenation in all 6 incomplete combinations; under 500 ms per patient on a CPU-only laptop"],
    ["Datasets", "ICBHI 2017 (920 recordings, 126 subjects); KAUH (112 adults); ChestX-ray14 (112,120 images, 30,805 patients); paediatric CXR (5,856 images); MIMIC-IV-ED (over 400,000 visits)"],
    ["Context", "740,180 child pneumonia deaths in 2019 (WHO); 61% of Pakistanis rural, about 148 million; more than 5,400 BHUs"],
    ["BitNet figures", "71.4-fold lower matrix-multiplication energy is the BitNet authors' estimate; bitnet.cpp reports 1.37 to 6.17 times faster CPU inference"],
    ["Do not say", "42% to 84% (TIMCI), sub-15 ms, 2.7 GB VRAM, 600 times smaller, 89.1% or 87.8% F1, 2.14 MB, 6-layer ViT, 2.56M parameters, world's first"],
], [1.6, 4.9])

doc.add_paragraph("Slide-by-Slide Script", style="Heading 1")
first_names = {"Ahmed Ibrahim": "Ahmed", "Malik Muhammad Hassaan": "Hassaan", "Furqan Ahmad Basra": "Furqan"}
TOPIC = {4: "our problem statement and research questions", 6: "our proposed solution and architecture",
         10: "the chest X-ray branch", 11: "the clinical text branch", 12: "how the system handles missing inputs",
         13: "our datasets and baselines", 15: "our measurable targets", 16: "feasibility, risks and ethics",
         17: "our timeline", 18: "our team roles and impact"}
for k, n in enumerate(NOTES):
    doc.add_paragraph(f"Slide {n['n']}: {n['title']}", style="Heading 2")
    p = para(f"Presenter: {n['presenter']}  ·  About {n['minutes']:g} min", italic=True, size=11,
             align=WD_ALIGN_PARAGRAPH.LEFT, after=4, color=GREY)
    p.paragraph_format.keep_with_next = True
    para(n["notes"])
    if k + 1 < len(NOTES) and NOTES[k + 1]["presenter"] != n["presenter"]:
        nxt = NOTES[k + 1]
        para(f"Handover: “I will now hand over to {first_names[nxt['presenter']]}, who will present "
             f"{TOPIC[nxt['n']]}.”", italic=True, size=11, align=WD_ALIGN_PARAGRAPH.LEFT, after=8)

doc.add_paragraph("Prepared Answers for Likely Questions", style="Heading 1")
QA = [
    ("Why ternary weights instead of simple 8-bit quantization?", "Furqan",
     "8-bit post-training quantization is one of our baselines. Ternary weights take 2 bits instead of 8 and turn "
     "multiplications into additions, subtractions or skips. We will measure the accuracy cost against both the "
     "full-precision model and the 8-bit version, so the trade-off is shown by our own results."),
    ("Your datasets come from different patients. How can fusion be valid?", "Furqan",
     "We never build artificial patients for training the encoders. Alignment is done at the level of classes "
     "through shared prototypes, fusion weights are trained on class-consistent pseudo-sets, and the calibrated "
     "prediction of each branch is kept as a fallback. We state this limitation with every fused result; "
     "patient-level validation needs paired data and is future work."),
    ("Why not use Mel-spectrograms like most papers?", "Furqan",
     "Fixed spectrogram windows can blur very short events such as crackles, while SincNet learns its filter "
     "cut-offs from the raw waveform. We still compare against a log-Mel spectrogram with ResNet-18 and against "
     "the published AST and Patch-Mix results, so the choice is tested, not assumed."),
    ("Why is the text model so small?", "Ahmed",
     "The input is a structured checklist of at most 16 tokens from a 32-token vocabulary, so a six-layer, "
     "256-dimensional model is enough. It is distilled from the 12-layer Bio_ClinicalBERT teacher and occupies "
     "about 789 KB. We compare it with fine-tuned Bio_ClinicalBERT and with XGBoost on the same fields."),
    ("MIMIC-IV-ED is adult emergency data from the United States. How does it fit rural Pakistan?", "Ahmed",
     "That is a real limitation, and we state it. We use adult thresholds, choose variables that follow WHO IMCI "
     "and TIMCI, report results per dataset and make no claims beyond the populations represented. Paediatric "
     "danger signs such as chest indrawing need paediatric data and are future work."),
    ("Why not use a large language model such as GPT or Meerkat?", "Ahmed",
     "Even Meerkat, a small medical model, has 7 to 8 billion parameters and needs several gigabytes. Cloud models "
     "need internet and send patient data off the device, and free-text generation adds hallucination risk. Our "
     "system gives structured probabilities, confidence and evidence only."),
    ("How did you arrive at 3.5 MB?", "Hassaan",
     "It is computed from the layer sizes: ternary weights at 2 bits, 8-bit layers at 1 byte and 16-bit layers "
     "at 2 bytes. That gives 0.88 MB for audio, 1.04 MB for the chest X-ray encoder, 0.81 MB for text and 0.78 MB "
     "for the integration layer, 3.51 MB in total against 40.06 MB in full precision."),
    ("What if the ternary models lose too much accuracy?", "Hassaan",
     "We reduce the risk with distillation from full-precision teachers, a gradual switch to ternary weights and "
     "higher precision for sensitive layers. The thresholds are fixed in advance, and if a branch misses them we "
     "will report it honestly and compare with the 8-bit baseline."),
    ("What will you show at G2?", "Hassaan",
     "A minimum viable solution: the three quantized encoders, each giving its own diagnosis, combined by "
     "averaging and running offline in a local interface, together with the SRS, SDS, test plan and the GitHub "
     "repository."),
    ("How is this different from BitMedViT?", "Hassaan",
     "BitMedViT applies ternary weights to medical images only. We combine three modalities, handle any "
     "combination of missing inputs, and use a raw-waveform audio encoder and a structured clinical text encoder."),
    ("Where is the coding effort?", "Furqan",
     "Custom BitLinear and BitConv1d layers with the straight-through estimator, SincNet and Mamba-3 blocks in "
     "plain PyTorch, the clinical tokenizer, the distillation pipelines, the fusion module, the offline "
     "application and the benchmarking scripts."),
    ("Is the system safe to use on patients?", "Ahmed",
     "It is decision support only and is not clinically validated within the FYP. Every output is meant for "
     "review by a health worker, conflicting evidence raises a warning, and only de-identified public data is "
     "used."),
]
for i, (q, who, a) in enumerate(QA, start=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"Q{i}. {q}")
    r.bold = True
    r = p.add_run(f"   ({who})")
    r.italic = True
    r.font.color.rgb = GREY
    a_p = para(a, after=6)
    shade_para(a_p)

for s in doc.sections:
    fp = s.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for kind, txt in (("begin", None), (None, " PAGE "), ("separate", None), (None, "1"), ("end", None)):
        run = fp.add_run()
        if kind:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            run._r.append(fc)
        elif txt == " PAGE ":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            run._r.append(it)
        else:
            run.text = txt
        run.font.size = Pt(10)

doc.save(OUT)
print("saved", OUT, "| slides:", len(NOTES), "| questions:", len(QA))
