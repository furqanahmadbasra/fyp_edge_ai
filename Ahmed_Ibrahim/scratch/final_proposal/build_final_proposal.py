import os
import re
import datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.table import _Cell
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "fyp1", "05_proposal_drafts",
                                    "Ternary_Diagnostic_Detailed_Design_for_G2.docx"))
FONT = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
J = WD_ALIGN_PARAGRAPH.JUSTIFY
C = WD_ALIGN_PARAGRAPH.CENTER
L = WD_ALIGN_PARAGRAPH.LEFT
R = WD_ALIGN_PARAGRAPH.RIGHT


# ---------------------------------------------------------------- model size figures
def lin(i, o, bias=False):
    return i * o + (o if bias else 0)


text_tern = 6 * (4 * lin(256, 256) + lin(256, 512) + lin(512, 256))
text_int8 = 32 * 256
text_fp16 = 6 * (2 * 2 * 256) + 2 * 256

vis_tern = 8 * (4 * lin(192, 192) + lin(192, 768) + lin(768, 192))
vis_int8 = (16 * 16 * 192 + 192) + 192 + 197 * 192 + lin(192, 256, True)
vis_fp16 = 8 * (2 * 2 * 192) + 2 * 192 + 2 * 192

cnn = (80 * 96 * 7 + 96 * 96 * 5 + 80 * 96) + (96 * 128 * 5 + 128 * 128 * 3 + 96 * 128) \
    + (128 * 192 * 3 + 192 * 192 * 3 + 128 * 192)
aud_tern = cnn + lin(192, 256) + 4 * (lin(256, 1024) + lin(512, 256))
aud_int8 = 4 * ((512 * 4 + 512) + lin(512, 48) + lin(16, 512, True)) \
    + lin(256, 64, True) + lin(64, 1, True) + lin(512, 256, True)
aud_fp16 = 160 + 2 * 80 + 2 * (2 * 96 + 2 * 128 + 2 * 192) + 4 * (512 * 16 + 512 + 256)

head = 2 * 256 + lin(256, 128, True) + lin(128, 4, True)
fus_int8 = 3 * (2 * lin(256, 256, True) + 2 * 256) \
    + lin(256, 384, True) + lin(384, 256, True) + 2 * 256 \
    + 4 * 256 + head + 3 * head + 3 * (lin(256 + 8, 64, True) + lin(64, 1, True))

BRANCHES = [
    ("Audio encoder", aud_tern, aud_int8, aud_fp16),
    ("Chest radiograph encoder", vis_tern, vis_int8, vis_fp16),
    ("Clinical text encoder", text_tern, text_int8, text_fp16),
    ("Integration layer and heads", 0, fus_int8, 0),
]


def params(t, i, f):
    return t + i + f


def deployed_bytes(t, i, f):
    return t / 4 + i + 2 * f


def fp32_bytes(t, i, f):
    return 4 * params(t, i, f)


TOTAL_P = sum(params(*b[1:]) for b in BRANCHES)
TOTAL_TERN = sum(b[1] for b in BRANCHES)
ENC_P = sum(params(*b[1:]) for b in BRANCHES[:3])
TOTAL_DEP = sum(deployed_bytes(*b[1:]) for b in BRANCHES)
TOTAL_FP32 = sum(fp32_bytes(*b[1:]) for b in BRANCHES)
RATIO = TOTAL_FP32 / TOTAL_DEP
TERN_PCT = 100 * TOTAL_TERN / ENC_P
TEXT_P = params(text_tern, text_int8, text_fp16)
TEXT_KIB = deployed_bytes(text_tern, text_int8, text_fp16) / 1024


def mb(x):
    return f"{x / 1e6:.2f} MB"


def mparams(x):
    return f"{x / 1e6:.2f} M"


# ---------------------------------------------------------------- references
REFS = {
    "who_pneu": "World Health Organization, “Pneumonia in children,” Fact sheet, Nov. 2022. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/pneumonia",
    "who_copd": "World Health Organization, “Chronic obstructive pulmonary disease (COPD),” Fact sheet, 2024. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)",
    "pbs2023": "Pakistan Bureau of Statistics, *7th Population and Housing Census 2023: The Digital Census, Final Results*. Islamabad, Pakistan, 2023.",
    "pes2025": "Finance Division, Government of Pakistan, “Health and nutrition,” in *Pakistan Economic Survey 2024–25*. Islamabad, Pakistan, 2025.",
    "hafke": "H. Hafke-Dys, A. Bręborowicz, P. Kleka, J. Kociński, and A. Biniakowski, “The accuracy of lung auscultation in the practice of physicians and medical students,” *PLoS ONE*, vol. 14, no. 8, Art. no. e0220606, 2019.",
    "chexnet": "P. Rajpurkar et al., “CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning,” arXiv preprint arXiv:1711.05225, 2017.",
    "vit": "A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2021.",
    "ast": "Y. Gong, Y.-A. Chung, and J. Glass, “AST: Audio spectrogram transformer,” in *Proc. Interspeech*, 2021, pp. 571–575.",
    "patchmix": "S. Bae et al., “Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification,” in *Proc. Interspeech*, 2023, pp. 5436–5440.",
    "clinicalbert": "E. Alsentzer et al., “Publicly available clinical BERT embeddings,” in *Proc. 2nd Clinical Natural Language Processing Workshop*, 2019, pp. 72–78.",
    "bitnet158": "S. Ma et al., “The era of 1-bit LLMs: All large language models are in 1.58 bits,” arXiv preprint arXiv:2402.17764, 2024.",
    "bitnetcpp": "J. Wang et al., “1-bit AI infra: Part 1.1, fast and lossless BitNet b1.58 inference on CPUs,” arXiv preprint arXiv:2410.16144, 2024.",
    "vit158": "Z. Yuan, R. Zhou, H. Wang, L. He, Y. Ye, and L. Sun, “ViT-1.58b: Mobile vision transformers in the 1-bit era,” arXiv preprint arXiv:2406.18051, 2024.",
    "bimamba": "S. Tang, L. Ma, H. Li, M. Sun, and Z. Shen, “Bi-Mamba: Towards accurate 1-bit state space models,” *Transactions on Machine Learning Research*, 2025.",
    "mlmm": "R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, “Deep multimodal learning with missing modality: A survey,” *Transactions on Machine Learning Research*; arXiv preprint arXiv:2409.07825, 2024.",
    "icbhi": "B. M. Rocha et al., “An open access database for the evaluation of respiratory sound classification algorithms,” *Physiological Measurement*, vol. 40, no. 3, Art. no. 035001, 2019.",
    "sincnet": "M. Ravanelli and Y. Bengio, “Speaker recognition from raw waveform with SincNet,” in *Proc. IEEE Spoken Language Technology Workshop (SLT)*, 2018, pp. 1021–1028.",
    "mamba": "A. Gu and T. Dao, “Mamba: Linear-time sequence modeling with selective state spaces,” arXiv preprint arXiv:2312.00752, 2023.",
    "mamba3": "A. Lahoti et al., “Mamba-3: Improved sequence modeling using state space principles,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2026.",
    "cxr14": "X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, “ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2097–2106.",
    "kermany": "D. S. Kermany et al., “Identifying medical diagnoses and treatable diseases by image-based deep learning,” *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.",
    "bitmedvit": "M. Walczak, U. Kallakuri, E. Humes, X. Lin, and T. Mohsenin, “BitMedViT: Ternary-quantized vision transformer for medical AI assistants on the edge,” in *Proc. IEEE/ACM Int. Conf. Computer-Aided Design (ICCAD)*, 2025.",
    "meerkat": "H. Kim et al., “Small language models learn enhanced reasoning skills from medical textbooks,” *npj Digital Medicine*, vol. 8, 2025, doi: 10.1038/s41746-025-01653-8.",
    "hinton": "G. Hinton, O. Vinyals, and J. Dean, “Distilling the knowledge in a neural network,” arXiv preprint arXiv:1503.02531, 2015.",
    "tinybert": "X. Jiao et al., “TinyBERT: Distilling BERT for natural language understanding,” in *Findings of the Association for Computational Linguistics: EMNLP 2020*, 2020, pp. 4163–4174.",
    "imci": "World Health Organization, *Integrated Management of Childhood Illness: Chart Booklet*. Geneva, Switzerland: WHO, 2014.",
    "timci": "F. Beynon et al., “The Tools for Integrated Management of Childhood Illness (TIMCI) study protocol: A multi-country mixed-method evaluation of pulse oximetry and clinical decision support algorithms,” *Global Health Action*, vol. 17, no. 1, Art. no. 2326253, 2024.",
    "ste": "Y. Bengio, N. Léonard, and A. Courville, “Estimating or propagating gradients through stochastic neurons for conditional computation,” arXiv preprint arXiv:1308.3432, 2013.",
    "bitnet": "H. Wang et al., “BitNet: Scaling 1-bit transformers for large language models,” arXiv preprint arXiv:2310.11453, 2023.",
    "horowitz": "M. Horowitz, “Computing’s energy problem (and what we can do about it),” in *Proc. IEEE Int. Solid-State Circuits Conf. (ISSCC)*, 2014, pp. 10–14.",
    "acosta": "J. N. Acosta, G. J. Falcone, P. Rajpurkar, and E. J. Topol, “Multimodal biomedical AI,” *Nature Medicine*, vol. 28, no. 9, pp. 1773–1784, 2022.",
    "moddrop": "N. Neverova, C. Wolf, G. Taylor, and F. Nebout, “ModDrop: Adaptive multi-modal gesture recognition,” *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 38, no. 8, pp. 1692–1706, 2016.",
    "deepsets": "M. Zaheer, S. Kottur, S. Ravanbakhsh, B. Póczos, R. Salakhutdinov, and A. Smola, “Deep sets,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.",
    "protonet": "J. Snell, K. Swersky, and R. Zemel, “Prototypical networks for few-shot learning,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.",
    "resnet": "K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770–778.",
    "xgboost": "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.",
    "guo": "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in *Proc. Int. Conf. Machine Learning (ICML)*, 2017, pp. 1321–1330.",
    "vicreg": "A. Bardes, J. Ponce, and Y. LeCun, “VICReg: Variance-invariance-covariance regularization for self-supervised learning,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2022.",
    "mixup": "H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, “mixup: Beyond empirical risk minimization,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2018.",
    "kauh": "M. Fraiwan, L. Fraiwan, B. Khassawneh, and A. Ibnian, “A dataset of lung sounds recorded from the chest wall using an electronic stethoscope,” *Data in Brief*, vol. 35, Art. no. 106913, 2021.",
    "mimiced": "A. Johnson, L. Bulgarelli, T. Pollard, L. A. Celi, R. Mark, and S. Horng, “MIMIC-IV-ED (version 2.2),” PhysioNet, 2023, doi: 10.13026/5ntk-km72.",
    "clahe": "K. Zuiderveld, “Contrast limited adaptive histogram equalization,” in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.",
    "pytorch": "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, pp. 8024–8035.",
    "who_ethics": "World Health Organization, *Ethics and Governance of Artificial Intelligence for Health: WHO Guidance*. Geneva, Switzerland: WHO, 2021.",
}
CITED = []


def _cite(match):
    keys = [k.strip().lstrip("@") for k in match.group(1).split(";")]
    nums = []
    for k in keys:
        if k not in REFS:
            raise KeyError(f"unknown reference key: {k}")
        if k not in CITED:
            CITED.append(k)
        nums.append(CITED.index(k) + 1)
    nums = sorted(set(nums))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"[{nums[i]}]–[{nums[j]}]")
        else:
            parts.extend(f"[{n}]" for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(parts)


def resolve(text):
    return re.sub(r"\[(@[^\]]+)\]", _cite, text).replace("'", "’")


# ---------------------------------------------------------------- document and styles
doc = Document()


def clean_rfonts(rpr):
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if qn(a) in rfonts.attrib:
            del rfonts.attrib[qn(a)]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(a), FONT)


clean_rfonts(doc.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr")))


def get_style(name):
    try:
        return doc.styles[name]
    except KeyError:
        return doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)


def style_setup(name, size, bold=False, italic=False, before=0, after=6, spacing=1.5,
                keep_next=False, align=None):
    s = get_style(name)
    f = s.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = BLACK
    clean_rfonts(s.element.get_or_add_rPr())
    pf = s.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = spacing
    pf.keep_with_next = keep_next
    if align is not None:
        pf.alignment = align
    return s


style_setup("Normal", 12, after=6, spacing=1.5, align=J)
style_setup("Heading 1", 12, bold=True, before=18, after=6, spacing=1.15, keep_next=True, align=L)
style_setup("Heading 2", 12, bold=True, before=12, after=4, spacing=1.15, keep_next=True, align=L)
style_setup("Heading 3", 12, bold=True, italic=True, before=8, after=3, spacing=1.15, keep_next=True, align=L)
style_setup("Caption", 11, before=4, after=10, spacing=1.0, align=C)
style_setup("List Bullet", 12, after=3, spacing=1.5, align=J)

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(1.0)
sec.left_margin = sec.right_margin = Inches(1.25)
sec.footer_distance = Inches(0.5)
TEXT_W = 6.0

cp = doc.core_properties
cp.author = "Ahmed Ibrahim"
cp.last_modified_by = "Ahmed Ibrahim"
cp.title = "Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare"
cp.subject = "Final Year Project Proposal"
cp.keywords = "ternary quantization; multimodal learning; missing modality; respiratory triage"
cp.comments = ""
cp.category = ""
cp.created = cp.modified = datetime.datetime(2026, 9, 29, 10, 0, 0)
cp.revision = 1

# ---------------------------------------------------------------- helpers
TOKEN = re.compile(r"(\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\})")


def add_rich(par, text, size=None, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("*") and part.endswith("*") and len(part) > 1:
            r = par.add_run(part[1:-1])
            r.italic = True
        elif part.startswith("_{"):
            r = par.add_run(part[2:-1])
            r.font.subscript = True
        elif part.startswith("^{"):
            r = par.add_run(part[2:-1])
            r.font.superscript = True
        else:
            r = par.add_run(part)
        if size:
            r.font.size = Pt(size)
        if bold:
            r.bold = True
        if italic:
            r.italic = True
    return par


def add_field(par, instr, result="", bold=False, size=None):
    def fld(kind):
        run = par.add_run()
        fc = OxmlElement("w:fldChar")
        fc.set(qn("w:fldCharType"), kind)
        run._r.append(fc)
        return run

    runs = [fld("begin")]
    r = par.add_run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    r._r.append(it)
    runs.append(r)
    runs.append(fld("separate"))
    res = par.add_run(result)
    runs.append(res)
    runs.append(fld("end"))
    for run in runs:
        if bold:
            run.bold = True
        if size:
            run.font.size = Pt(size)


def para(text, align=J, after=6, keep_next=False, size=None, italic=False, spacing=None):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = keep_next
    if spacing is not None:
        p.paragraph_format.line_spacing = spacing
    add_rich(p, resolve(text), size=size, italic=italic)
    return p


def h1(text):
    p = doc.add_paragraph(style="Heading 1")
    p.add_run(text)
    return p


def h2(text):
    p = doc.add_paragraph(style="Heading 2")
    p.add_run(text)
    return p


def h3(text):
    p = doc.add_paragraph(style="Heading 3")
    p.add_run(text)
    return p


def bullets(items):
    for k, it in enumerate(items):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(8 if k == len(items) - 1 else 3)
        add_rich(p, resolve(it))


def numbered(items):
    for k, it in enumerate(items, start=1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Inches(0.35)
        pf.first_line_indent = Inches(-0.35)
        pf.tab_stops.add_tab_stop(Inches(0.35))
        pf.space_after = Pt(8 if k == len(items) else 3)
        add_rich(p, f"{k}.\t" + resolve(it))


COUNTERS = {"Figure": 0, "Table": 0}


def caption(kind, text, keep_next=False):
    COUNTERS[kind] += 1
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.keep_with_next = keep_next
    if kind == "Table":
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
    r = p.add_run(kind + " ")
    r.bold = True
    add_field(p, f" SEQ {kind} \\* ARABIC ", str(COUNTERS[kind]), bold=True)
    r = p.add_run(": ")
    r.bold = True
    add_rich(p, text)
    return COUNTERS[kind]


def next_num(kind):
    return COUNTERS[kind] + 1


def figure(path, width, text):
    p = doc.add_paragraph()
    p.alignment = C
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    shape = p.add_run().add_picture(path, width=Inches(width))
    shape._inline.docPr.set("descr", text)
    caption("Figure", text)


def row_props(row, header=False):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if header:
        trPr.append(OxmlElement("w:tblHeader"))


def shade(cell, fill="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    for tag in ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark"):
        nxt = tcPr.find(qn(tag))
        if nxt is not None:
            nxt.addprevious(shd)
            return
    tcPr.append(shd)


def set_widths(t, widths):
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(round(w * 1440))))
    for row in t.rows:
        idx = 0
        for tc in row._tr.tc_lst:
            span = tc.grid_span
            _Cell(tc, t).width = Inches(sum(widths[idx:idx + span]))
            idx += span


def cell_text(cell, text, bold=False, size=10, align=L, keep_next=False):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    lines = str(text).split("\n")
    first = cell.paragraphs[0]
    for k, line in enumerate(lines):
        p = first if k == 0 else cell.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.space_before = Pt(1)
        pf.space_after = Pt(1)
        pf.line_spacing = 1.0
        pf.keep_with_next = keep_next
        add_rich(p, resolve(line), size=size, bold=bold)


def table(headers, rows, widths, size=10, aligns=None, bold_last=False, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    n = len(rows)
    # short tables stay on one page; longer ones keep only the header and first rows with the caption
    keep_rows = n - 1 if n <= 5 else 2
    for i, h in enumerate(headers):
        cell_text(t.rows[0].cells[i], h, bold=True, size=size, align=C, keep_next=True)
    row_props(t.rows[0], header=True)
    for ri, r in enumerate(rows):
        cells = t.add_row().cells
        last = ri == n - 1
        bold = (bold_last and last) or ri in bold_rows
        for i, v in enumerate(r):
            a = aligns[i] if aligns else L
            cell_text(cells[i], v, size=size, align=a, keep_next=ri < keep_rows, bold=bold)
        row_props(t.rows[-1])
    set_widths(t, widths)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)
    spacer.paragraph_format.line_spacing = 1.0
    return t


EQ = [0]


def equation(text):
    EQ[0] += 1
    p = doc.add_paragraph()
    p.alignment = L
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    pf.space_before = Pt(2)
    pf.space_after = Pt(8)
    add_rich(p, "\t" + text + "\t(" + str(EQ[0]) + ")")
    return EQ[0]


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def set_page_numbering(section, fmt):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        cols = sectPr.find(qn("w:cols"))
        if cols is not None:
            cols.addprevious(pg)
        else:
            sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), "1")


def page_number_footer(section, fmt):
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    fp.alignment = R
    fp.paragraph_format.line_spacing = 1.0
    fp.paragraph_format.space_after = Pt(0)
    add_field(fp, " PAGE ", "1", size=11)
    set_page_numbering(section, fmt)


def centered(text, size=12, bold=False, before=0, after=0):
    p = doc.add_paragraph()
    p.alignment = C
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.15
    add_rich(p, text, size=size, bold=bold)
    return p


def labelled_line(label, value, before=0):
    p = doc.add_paragraph()
    p.alignment = C
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(label)
    r.bold = True
    p.add_run(value)


def toc_field(instr):
    p = doc.add_paragraph()
    p.alignment = L
    add_field(p, instr, "Right-click and choose Update Field to build this list.")


# ================================================================= TITLE PAGE
centered("TERNARY-DIAGNOSTIC: 1.58-BIT MULTIMODAL EDGE INTELLIGENCE FOR RURAL HEALTHCARE",
         size=16, bold=True, before=60)
centered("Final Year Project Proposal", before=36)
centered("by", before=4)
centered("Malik Muhammad Hassaan (460233)", bold=True, before=24)
centered("Furqan Ahmad Basra (462974)", bold=True, before=4)
centered("Ahmed Ibrahim (464503)", bold=True, before=4)
labelled_line("Advisor: ", "Muhammad Khuram Shahzad", before=54)
labelled_line("Co-Advisor: ", "Syed Imran Ali", before=6)
centered("School of Electrical Engineering and Computer Science", before=190)
centered("National University of Sciences and Technology")
centered("Islamabad, Pakistan")
centered("(2026)", before=4)

# ================================================================= FRONT MATTER
front = doc.add_section(WD_SECTION.NEW_PAGE)
page_number_footer(front, "lowerRoman")

h1("ABSTRACT")
para("Pneumonia and chronic obstructive pulmonary disease (COPD) remain among the leading causes of "
     "preventable death in low- and middle-income countries. In rural Pakistan, first contact with the "
     "health system usually takes place at a Basic Health Unit or Rural Health Centre, where specialist "
     "support, imaging and internet access are often unavailable. Most published diagnostic models for these "
     "conditions are large, depend on a network connection and expect every input to be present, which makes "
     "them unsuitable for such facilities. This project proposes Ternary-Diagnostic, an offline respiratory "
     "triage system intended to run on an ordinary laptop. The system accepts any combination of three inputs: "
     "a stethoscope recording, a chest radiograph and a short clinical checklist of vital signs and symptoms. "
     "Each input is handled by a separate encoder whose weights are restricted to the values −1, 0 and +1, "
     "following the 1.58-bit scheme of BitNet b1.58, with 8-bit activations. The audio encoder works directly "
     "on the raw waveform using a SincNet front end, a ternary convolutional network and a state-space sequence "
     "model; the image encoder is a compact ternary vision transformer; and the text encoder is a six-layer "
     "ternary transformer distilled from Bio_ClinicalBERT. The encoders map their inputs into a shared "
     "256-dimensional space, and an availability-aware fusion module combines whichever inputs are present, "
     "weighted by an estimate of how reliable each one is. The output is limited to probabilities over four "
     "classes (normal, pneumonia, COPD and other respiratory abnormality), a confidence score and a summary of "
     "the evidence from each modality. The complete model is estimated at about "
     f"{TOTAL_DEP / 1e6:.1f} MB, more than ten times smaller than the same model in 32-bit floating point, "
     "and the target is to classify a patient in under half a second on a CPU.")
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(6)
r = p.add_run("Keywords: ")
r.bold = True
p.add_run("ternary quantization, multimodal learning, missing modalities, respiratory triage, "
          "edge computing, knowledge distillation")

page_break()
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(10)
r = p.add_run("TABLE OF CONTENTS")
r.bold = True
toc_field(' TOC \\o "1-2" \\h \\z \\u ')

page_break()
h1("LIST OF FIGURES")
toc_field(' TOC \\h \\z \\c "Figure" ')
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(18)
h1("LIST OF TABLES")
toc_field(' TOC \\h \\z \\c "Table" ')

# ================================================================= MAIN BODY
body = doc.add_section(WD_SECTION.NEW_PAGE)
page_number_footer(body, "decimal")

# ---------------------------------------------------------------- 1
h1("1. INTRODUCTION")
h2("1.1 Background")
para("Respiratory disease remains one of the main causes of preventable death worldwide. The World Health "
     "Organization reports that pneumonia killed 740,180 children under the age of five in 2019, which is "
     "14 percent of all deaths in that age group [@who_pneu]. Chronic obstructive pulmonary disease (COPD) "
     "accounts for more than three million further deaths each year, mostly among adults [@who_copd]. For "
     "both conditions the outcome depends heavily on how early the illness is recognised and whether the "
     "patient is referred in time, and the burden falls most heavily on low- and middle-income countries, "
     "where diagnostic services are concentrated in cities.")
para("Pakistan illustrates the problem clearly. According to the 2023 census, about 61 percent of the "
     "population, close to 148 million people, lives in rural areas [@pbs2023]. For most of them the first "
     "point of care is one of the more than 5,400 Basic Health Units (BHUs) in the country [@pes2025] or a "
     "Rural Health Centre (RHC), typically staffed by a medical officer, dispensers and lady health workers. "
     "Chest radiography, specialist review and dependable internet access are often not available at this "
     "level, so the decision to treat locally or refer to a district hospital rests mainly on a short "
     "clinical examination.")
para("Auscultation, the main bedside tool for assessing the lungs, is difficult to perform reliably. In a "
     "study of 185 physicians and medical students who listened to recorded paediatric respiratory sounds, "
     "participants had clear difficulty in recognising and describing the sounds, and only pulmonologists "
     "performed markedly better than the other groups [@hafke]. At a busy rural facility, where one worker "
     "may see many patients in a day, the examination is also short, which adds to the chance that early "
     "pneumonia is missed or that a viral illness is treated with antibiotics.")
h2("1.2 The Challenge")
para("Machine learning has produced accurate models for each of the data sources involved. Convolutional "
     "networks and vision transformers classify chest radiographs [@chexnet; @vit], spectrogram-based networks "
     "detect crackles and wheezes in lung sounds [@ast; @patchmix], and clinical language models such as "
     "Bio_ClinicalBERT interpret triage notes [@clinicalbert]. These systems, however, were designed for "
     "hospital conditions. They usually contain tens to hundreds of millions of parameters stored in 32-bit "
     "floating point, are often deployed as cloud services, and assume that every input they were trained on "
     "will be available when a prediction is made. None of these assumptions holds in a rural clinic, where "
     "the computer is an ordinary laptop, the network is unreliable, patient data should not leave the "
     "facility, and a radiograph may simply not exist for most patients.")
para("Two recent lines of research make it possible to address this gap. The first is extreme low-bit "
     "quantization. BitNet b1.58 showed that transformer weights can be restricted to the three values "
     "{−1, 0, +1}, which turns most multiplications into additions and subtractions, while matching "
     "full-precision language models at sufficient scale [@bitnet158]. Optimised CPU kernels for such models "
     "have since been released [@bitnetcpp], and the same idea has been applied to vision transformers "
     "[@vit158] and to state-space models [@bimamba]. The second line concerns multimodal learning with "
     "missing modalities, where a model has to give useful predictions even when some of its inputs are "
     "absent [@mlmm].")
h2("1.3 Focus of this Project")
para("This project brings the two lines of work together for respiratory triage. The challenge is to build "
     "one diagnostic system that uses ternary weights in its encoders so that it can run offline on "
     "commodity hardware, that combines lung sounds, chest radiographs and clinical signs, and that still "
     "gives useful output when one or two of these inputs are missing. A further constraint is that the "
     "system has to be trained on separate public datasets, because no public dataset records all three "
     "modalities for the same patients.")

# ---------------------------------------------------------------- 2
h1("2. PROBLEM STATEMENT")
h2("2.1 Unmet Need or Problem")
para("Frontline staff in rural primary care need an objective, low-cost aid that helps them tell "
     "pneumonia apart from COPD and from other respiratory conditions at the first visit, so that seriously "
     "ill patients are referred in time and antibiotics are not prescribed without need. Such an aid must "
     "work without internet access, run on computers that clinics already have or can afford, keep all "
     "patient data on the device, and remain usable when only part of the clinical picture is available.")
para("The scale of the problem follows from the figures above. Pneumonia alone causes about one in seven "
     "deaths of children under five worldwide [@who_pneu], and most of Pakistan's population depends on "
     "facilities where imaging and specialist opinion are limited. Existing AI models do not meet the "
     "constraints just listed. A single Bio_ClinicalBERT model has about 110 million parameters, roughly "
     "440 MB in 32-bit floating point [@clinicalbert], and the Audio Spectrogram Transformer and ViT-Base "
     "each have more than 80 million parameters [@ast; @vit]. Running three such models together on a clinic "
     "laptop with no server connection is not practical, and none of them is designed to handle missing "
     "inputs.")
para("Stated concisely, the problem is the absence of an offline, low-cost diagnostic aid that tolerates "
     "missing inputs and can help frontline workers in rural primary care distinguish pneumonia, COPD and "
     "other respiratory abnormalities from normal findings, using whatever combination of lung sounds, chest "
     "radiographs and clinical signs is available at the visit.")
para("As a research problem, two questions remain open. First, it is not known whether ternary weights, "
     "which have been validated mainly on language modelling and natural-image benchmarks "
     "[@bitnet158; @vit158], can preserve diagnostic accuracy on clinical audio, radiographs and structured "
     "clinical data. Second, it is not known how such encoders are best combined when they are trained on "
     "disjoint datasets and when inputs are missing at the time of prediction.")
h2("2.2 Who Needs It")
para("The users and beneficiaries of the system fall into the following groups.", keep_next=True)
bullets([
    "Frontline health workers at BHUs and RHCs, including medical officers, dispensers and lady health "
    "workers, who make triage and referral decisions without specialist support. Pakistan has more than "
    "5,400 BHUs in addition to its RHCs [@pes2025], each of which is a potential site of use.",
    "Patients in rural and underserved areas, about 148 million people in Pakistan [@pbs2023], who would "
    "benefit from earlier recognition of serious illness and from fewer unnecessary journeys to district "
    "hospitals.",
    "Provincial health departments, district health authorities and non-governmental programmes, which "
    "could add a low-cost offline tool to existing digital health initiatives without paying for cloud "
    "services.",
    "Researchers working on medical AI for low-resource settings, on low-bit neural networks and on "
    "multimodal learning with missing modalities. The project provides an evaluation of ternary encoders "
    "outside language modelling, which is where most of the existing evidence comes from.",
])

# ---------------------------------------------------------------- 3
h1("3. LITERATURE REVIEW")
h2("3.1 Respiratory Sound Analysis")
para("The ICBHI 2017 Respiratory Sound Database is the most widely used public benchmark for lung sound "
     "analysis [@icbhi]. It contains 920 recordings from 126 subjects, with 6,898 respiratory cycles "
     "annotated for crackles and wheezes and a diagnosis for each subject. Most work on this dataset "
     "converts the audio into log-Mel spectrograms and applies image models. The Audio Spectrogram "
     "Transformer (AST) adapted a vision transformer to spectrograms [@ast], and Patch-Mix contrastive "
     "learning on top of AST reported an ICBHI score of 62.37 percent, among the strongest published "
     "results [@patchmix]. These models are accurate but large, since AST is built on a ViT-Base backbone.")
para("Spectrograms also fix the window length and frequency scale in advance. The Mel scale was designed "
     "around human speech perception, and short-time Fourier analysis with windows of tens of milliseconds "
     "averages over brief events such as crackles. SincNet offers an alternative in which the first layer "
     "consists of band-pass filters whose cut-off frequencies are learned directly from the raw waveform, "
     "with only two parameters per filter [@sincnet]. For modelling longer temporal structure, selective "
     "state-space models such as Mamba process a sequence in time linear in its length [@mamba], and "
     "Mamba-3 improves their modelling quality and inference efficiency further [@mamba3]. We did not find "
     "prior work that combines a raw-waveform front end, ternary convolutions and a quantized state-space "
     "model for respiratory diagnosis.")
h2("3.2 Chest Radiograph Classification")
para("Large public datasets have driven progress in radiograph analysis. NIH ChestX-ray14 contains 112,120 "
     "frontal radiographs from 30,805 patients labelled with fourteen findings [@cxr14], and the paediatric "
     "dataset of Kermany et al. contains 5,856 radiographs labelled as normal, bacterial pneumonia or viral "
     "pneumonia [@kermany]. CheXNet, a 121-layer DenseNet trained on ChestX-ray14, reported radiologist-level "
     "performance for pneumonia detection [@chexnet], and vision transformers are now widely used for the "
     "same task [@vit]. These models are normally run in full precision on a GPU.")
para("Two recent studies are closer to the setting of this project. ViT-1.58b applied ternary weights and "
     "8-bit activations to vision transformers and reported accuracy comparable to full precision on "
     "CIFAR-10 and ImageNet-1k [@vit158]. BitMedViT applied ternary quantization with task-aware "
     "distillation to twelve MedMNIST datasets, reporting 86 percent diagnostic accuracy against 89 percent "
     "for the best full-precision models while reducing model size by a factor of 43, and demonstrated "
     "deployment on an embedded GPU [@bitmedvit]. Neither study combines radiographs with other clinical "
     "inputs.")
h2("3.3 Clinical Text and Small Language Models")
para("Bio_ClinicalBERT is a BERT model further pre-trained on clinical notes from MIMIC-III and remains a "
     "common starting point for clinical text classification [@clinicalbert]. More recently, the Meerkat "
     "models showed that 7- and 8-billion-parameter language models trained on reasoning paths derived "
     "from medical textbooks can outperform much larger open models on medical question answering "
     "[@meerkat]. Although described as small, such models still need several gigabytes of memory. "
     "Knowledge distillation [@hinton] and layer-wise methods such as TinyBERT [@tinybert] compress BERT-style "
     "models into much smaller students, but these students are normally kept in floating point.")
para("In the rural setting considered here, the text input is not a long clinical note but a short "
     "structured record of vital signs and danger signs. This is the form of assessment used in the WHO "
     "Integrated Management of Childhood Illness (IMCI) guidelines [@imci] and in the TIMCI study, which is "
     "introducing pulse oximetry and digital clinical decision-support algorithms into primary care "
     "facilities in India, Kenya, Senegal and Tanzania [@timci]. A compact encoder for this kind of "
     "structured input has not, to our knowledge, been studied under ternary quantization.")
h2("3.4 Low-Bit Quantization")
para("Quantization reduces the number of bits used to store weights and activations. Post-training "
     "quantization to 8 bits is standard practice, but reducing precision much further after training "
     "usually causes large losses in accuracy. Extreme quantization therefore relies on quantization-aware "
     "training, in which the model is trained with the quantized forward pass and gradients are passed "
     "through the rounding step with the straight-through estimator [@ste]. BitNet trained transformers "
     "with binary weights [@bitnet], and BitNet b1.58 extended this to ternary weights scaled by the mean "
     "absolute value of each weight matrix, with 8-bit activations [@bitnet158]. At 3 billion parameters "
     "BitNet b1.58 matched the perplexity of a full-precision LLaMA model while running 2.71 times faster "
     "and using 3.55 times less GPU memory, and its authors estimate a 71.4-fold reduction in the arithmetic "
     "energy of matrix multiplication on 7 nm hardware.")
para("The bitnet.cpp framework later reported inference speed-ups of 1.37 to 5.07 times on ARM CPUs and "
     "2.37 to 6.17 times on x86 CPUs, with energy reductions of 55.4 to 70.0 percent on ARM [@bitnetcpp]. "
     "Bi-Mamba showed that Mamba models remain accurate when their large linear projections are binarized "
     "while the state-space parameters are kept at higher precision [@bimamba]. Model size matters "
     "independently of arithmetic: reading a 32-bit value from off-chip DRAM costs about 640 pJ, compared "
     "with 3.7 pJ for a 32-bit floating-point multiplication and 0.03 pJ for an 8-bit integer addition in a "
     "45 nm process [@horowitz].")
h2("3.5 Multimodal Fusion with Missing Modalities")
para("Multimodal medical AI aims to combine complementary sources of information in a single prediction "
     "[@acosta]. A recent survey of multimodal learning with missing modalities notes that many methods "
     "assume complete inputs during training and testing and degrade when a modality is absent [@mlmm]. "
     "Common remedies include modality dropout during training [@moddrop], imputation of missing features, "
     "and architectures that operate only on the inputs that are present. Set-based architectures such as "
     "Deep Sets provide a principled way of handling a variable number of inputs [@deepsets], and "
     "prototype-based learning provides a way of aligning representations at the level of classes "
     "[@protonet]. A particular difficulty in the present setting is that the public audio, radiograph and "
     "text datasets come from different patients, so no training example contains all three modalities.")
h2("3.6 Summary of Research Gaps")
para(f"Table {next_num('Table')} summarises the main existing approaches, their limitations for rural "
     "edge use and the direction taken in this project.", keep_next=True)
caption("Table", "Existing approaches and the gap addressed by this project", keep_next=True)
table(["Area", "Representative work", "Limitation for rural edge use", "Direction in this project"], [
    ["Lung sound classification", "Log-Mel CNNs, AST, Patch-Mix [@ast; @patchmix]",
     "Large full-precision models; fixed spectrogram front end",
     "Raw-waveform SincNet with ternary CNN and state-space model"],
    ["Chest radiographs", "CheXNet, ViT; ViT-1.58b, BitMedViT [@chexnet; @vit158; @bitmedvit]",
     "Single modality; quantized models not combined with other inputs",
     "Ternary ViT used as one branch of a multimodal system"],
    ["Clinical text", "Bio_ClinicalBERT, Meerkat [@clinicalbert; @meerkat]",
     "110 million to 8 billion parameters; designed for free text",
     "Six-layer ternary encoder for structured triage data"],
    ["Low-bit networks", "BitNet b1.58, bitnet.cpp, Bi-Mamba [@bitnet158; @bitnetcpp; @bimamba]",
     "Evaluated mainly on language and natural images",
     "Applied to clinical audio, radiographs and structured data"],
    ["Multimodal fusion", "Concatenation, modality dropout, imputation [@mlmm; @moddrop]",
     "Assumes complete or patient-paired data",
     "Availability-aware set fusion trained on unpaired datasets"],
], [1.15, 1.6, 1.6, 1.65], size=10)
para("Taken together, these studies show that each component of the proposed system has been examined on "
     "its own, but not in combination, and not for respiratory triage under the constraints of rural "
     "primary care.")

# ---------------------------------------------------------------- 4
h1("4. PROJECT OVERVIEW AND GOAL")
h2("4.1 Goal and Objectives")
para("The goal of the project is to design, implement and evaluate an offline respiratory triage system "
     "that combines up to three clinical inputs using ternary-weight neural networks, and to measure how "
     "much accuracy is lost, and how much memory and computation are saved, compared with full-precision "
     "alternatives. The specific objectives are:", keep_next=True)
numbered([
    "To build three encoders, for stethoscope audio, chest radiographs and clinical checklists, with ternary "
    "weights and 8-bit activations, each producing a 256-dimensional embedding.",
    "To define a common four-class label set and align the three encoders in a shared representation space "
    "using only unpaired public datasets.",
    "To develop a fusion module that gives a valid prediction for all seven non-empty combinations of the "
    "three inputs.",
    "To package the system as an offline application for a CPU-only laptop and evaluate it against the "
    "baselines and targets defined in Sections 4.5 and 4.6.",
])
h2("4.2 Proposed Solution and Final Output")
para("The final output is a software system, delivered with its source code and trained model files, that "
     "runs entirely on a laptop without a network connection. A health worker enters whatever information "
     "is available for the patient: a recording from an electronic stethoscope, a digital chest radiograph "
     "if one exists, and a short checklist of age group, vital signs and symptoms that takes less than a "
     "minute to complete. The system returns probabilities for the four classes, an overall confidence "
     "score, the prediction of each available modality on its own, and a warning when the modalities "
     "disagree. It does not generate free text, and it is intended as decision support rather than a "
     "replacement for clinical judgement.")
para("The hardware components are a commodity laptop, an electronic stethoscope and a pulse oximeter. A "
     "CPU-only laptop is the deployment target; GPUs are used only for training. The software components "
     "are the three quantized encoders, the integration layer, a local graphical interface built with "
     "Gradio or Streamlit, and scripts for training, evaluation and benchmarking. The product would be "
     "packaged as an installable offline application with the model files included.")
h2("4.3 Scope")
para("The following items are within the scope of the project:", keep_next=True)
bullets([
    "Four target classes: normal, pneumonia (including other acute lower respiratory tract infection), "
    "COPD, and other respiratory abnormality.",
    "Three input modalities: stethoscope audio, frontal chest radiographs and a structured clinical "
    "checklist.",
    "Ternary weights with 8-bit activations in the encoders, trained by quantization-aware training, with "
    "a small number of sensitive layers kept at 8-bit or 16-bit precision.",
    "Offline inference on commodity laptops, evaluated on public, de-identified datasets.",
])
para("The following items are outside the scope of the project:", keep_next=True)
bullets([
    "Microcontrollers and other devices with less than about 2 MB of RAM, which cannot hold the "
    "activations of the encoders.",
    "Generation of free-text diagnoses or treatment advice, which would add hallucination risk and model "
    "size.",
    "Collection of new patient data and prospective clinical validation, which require ethical approval "
    "and a timeline beyond that of the project.",
    "Replacement of clinical judgement. The system is a triage aid and every output is intended for "
    "review by a health worker.",
])
h2("4.4 Value Proposition")
para("Compared with existing solutions, the proposed system differs in four respects. It runs offline on "
     "low-cost hardware, so it can be used where there is no network and no patient data leaves the "
     "clinic. Its encoders are stored in ternary form, which makes the complete model more than ten times "
     "smaller than its full-precision equivalent and replaces most multiplications with additions. It "
     "accepts incomplete inputs by design rather than failing when a radiograph or recording is missing. "
     "Finally, it reports the evidence from each modality and flags disagreement, instead of giving a single "
     "unexplained label. In research terms, the project is expected to provide, to our knowledge, the first "
     "evaluation of ternary encoders across clinical audio, radiographs and structured clinical data within "
     "one system.")
h2("4.5 Baseline Systems")
para(f"The proposed system is compared with the baselines listed in Table {next_num('Table')}. Each "
     "baseline is trained and tested on the same patient-level splits as the proposed model.",
     keep_next=True)
caption("Table", "Baseline systems used for comparison", keep_next=True)
table(["Aspect", "Baseline", "Purpose of the comparison"], [
    ["Numerical precision", "The same architecture in 32-bit floating point (the teacher model)",
     "Measures the accuracy lost through ternary quantization"],
    ["Numerical precision", "8-bit post-training quantization of the full-precision model",
     "Compares with the standard compression method"],
    ["Audio", "Log-Mel spectrogram with ResNet-18 [@resnet]; published AST and Patch-Mix results "
              "[@ast; @patchmix]", "Compares the raw-waveform design with spectrogram models"],
    ["Chest radiographs", "Full-precision ResNet-18 and DenseNet-121 [@resnet; @chexnet]",
     "Compares the ternary ViT with standard convolutional networks"],
    ["Clinical data", "Fine-tuned Bio_ClinicalBERT [@clinicalbert]; gradient-boosted trees (XGBoost) on "
                      "the same triage fields [@xgboost]",
     "Compares with a large clinical language model and a strong tabular method"],
    ["Fusion", "Concatenation with zero imputation; averaging of the available unimodal probabilities",
     "Compares availability-aware fusion with common strategies for missing data"],
], [1.25, 2.55, 2.2], size=10)
h2("4.6 Measurable Objectives and Success Criteria")
para(f"Table {next_num('Table')} lists the metrics and the thresholds that define success. Test splits "
     "are fixed before any model is trained and are used only for final reporting.", keep_next=True)
caption("Table", "Measurable objectives, metrics and success thresholds", keep_next=True)
table(["Objective", "Metric", "Reference point", "Success threshold"], [
    ["Model size", "Size on disk of the deployable model", f"Same architecture in FP32 ({mb(TOTAL_FP32)})",
     "Under 4 MB in total and at least ten times smaller than FP32"],
    ["Multiplication-free encoders", "Share of encoder weights that are ternary", "FP32 model",
     "At least 90 percent"],
    ["Accuracy retention", "Macro-F1 of each branch on its test split", "FP32 version of the branch",
     "Drop of no more than 5 percentage points"],
    ["Clinical safety", "Sensitivity for pneumonia", "FP32 version of the branch",
     "Drop of no more than 3 percentage points"],
    ["Audio benchmark", "ICBHI score on the official split", "FP32 audio model; published results "
     "[@patchmix]", "Within 5 points of the FP32 audio model"],
    ["Missing inputs", "Macro-F1 for each of the seven input combinations",
     "Zero-imputation concatenation; best available single branch",
     "Better than concatenation in all six incomplete combinations, and never worse than the best single "
     "available branch"],
    ["Latency", "End-to-end inference time per patient", "Not applicable",
     "Under 500 ms on a CPU-only laptop"],
    ["Calibration", "Expected calibration error", "Uncalibrated model", "Lower after temperature scaling"],
], [1.2, 1.55, 1.55, 1.7], size=10)
h2("4.7 Alignment with the UN Sustainable Development Goals")
para(f"The project contributes to the Sustainable Development Goals shown in Table {next_num('Table')}.",
     keep_next=True)
caption("Table", "Alignment with the UN Sustainable Development Goals", keep_next=True)
table(["Goal", "Relevant target", "Contribution of the project"], [
    ["SDG 3: Good Health and Well-being", "3.2 End preventable deaths of newborns and children under "
     "five; 3.8 Universal health coverage",
     "Supports earlier recognition and referral of pneumonia and COPD at the primary care level"],
    ["SDG 9: Industry, Innovation and Infrastructure", "9.5 Enhance scientific research and "
     "technological capability", "Develops and evaluates low-bit multimodal models that run without "
     "cloud infrastructure"],
    ["SDG 10: Reduced Inequalities", "Reduction of inequality of access to services",
     "Brings a diagnostic aid to rural facilities that lack specialists and imaging"],
], [1.7, 2.0, 2.3], size=10)

# ---------------------------------------------------------------- 5
h1("5. PROJECT DEVELOPMENT METHODOLOGY AND ARCHITECTURE")
para(f"The system is organised into three modality encoders, an integration layer and a prediction head, "
     f"as shown in Figure {next_num('Figure')}. Each encoder converts one raw input into a fixed-length "
     "embedding. The integration layer places these embeddings in a common space, determines which inputs "
     "are present and how far each can be trusted, and fuses them into a single patient representation. "
     f"The prediction head produces the final output. The work is divided into the modules listed in "
     f"Table {next_num('Table')}, each with its own deliverable.")
caption("Table", "Project modules and deliverables", keep_next=True)
table(["Module", "Description", "Deliverable"], [
    ["M0: Data and label ontology", "Dataset access, cleaning, patient-level splits and mapping of "
     "labels to the four classes", "Curated datasets and label-mapping document"],
    ["M1: Audio encoder", "SincNet front end, ternary 1D CNN and bidirectional state-space model",
     "Full-precision and ternary audio encoders"],
    ["M2: Chest radiograph encoder", "Ternary vision transformer with distillation",
     "Full-precision and ternary image encoders"],
    ["M3: Clinical text encoder", "Clinical tokenizer, teacher fine-tuning and distilled ternary student",
     "Tokenizer, teacher model and ternary text encoder"],
    ["M4: Integration and fusion", "Projectors, shared adapter, prototypes, reliability heads and "
     "availability-aware fusion", "Trained integration layer"],
    ["M5: Application and evaluation", "Offline interface, benchmarking and reporting",
     "Demonstration application and evaluation report"],
], [1.6, 2.7, 1.7], size=10)
figure(os.path.join(HERE, "fig1_architecture.png"), 5.9,
       "High-level architecture of the proposed Ternary-Diagnostic system")

h2("5.1 Datasets and Common Label Ontology")
para(f"All training and testing uses public, de-identified datasets, summarised in Table "
     f"{next_num('Table')}. No new patient data is collected.", keep_next=True)
caption("Table", "Datasets used in the project", keep_next=True)
table(["Modality", "Dataset", "Content", "Access", "Role"], [
    ["Audio", "ICBHI 2017 [@icbhi]", "920 recordings from 126 subjects; 6,898 annotated cycles; eight "
     "diagnoses", "Open download", "Training and testing on the official split"],
    ["Audio", "KAUH lung sounds [@kauh]", "Recordings from 112 adults (35 healthy, 77 with one of seven "
     "conditions)", "Open (Mendeley Data)", "Additional training data; class balance"],
    ["Radiograph", "NIH ChestX-ray14 [@cxr14]", "112,120 frontal images from 30,805 patients; 14 "
     "findings", "Open download", "Training and testing, including emphysema and other findings"],
    ["Radiograph", "Paediatric CXR [@kermany]", "5,856 images: normal, bacterial and viral pneumonia",
     "Open download", "Paediatric pneumonia training and testing"],
    ["Clinical data", "MIMIC-IV-ED v2.2 [@mimiced]", "Over 400,000 emergency visits with triage vital "
     "signs, chief complaint and ICD codes", "Credentialed (PhysioNet)",
     "Teacher fine-tuning, student distillation and testing"],
], [0.85, 1.2, 1.75, 1.0, 1.2], size=9.5)
para("The datasets use different labelling conventions: ICBHI and KAUH give a diagnosis per subject, "
     "ChestX-ray14 gives radiological findings extracted from reports, and MIMIC-IV-ED gives ICD discharge "
     f"codes. A shared classifier therefore needs a common label set, defined in Table {next_num('Table')}. "
     "The mapping is chosen so that every class is represented in every modality. In MIMIC-IV-ED the normal "
     "class consists of visits with a respiratory complaint but no respiratory diagnosis; in the other "
     "datasets it consists of healthy subjects or images without findings. Heart failure in KAUH is not a "
     "respiratory diagnosis and is excluded.", keep_next=True)
caption("Table", "Mapping of dataset labels to the four target classes", keep_next=True)
table(["Class", "Audio (ICBHI, KAUH)", "Radiograph (ChestX-ray14, paediatric CXR)",
       "Clinical data (MIMIC-IV-ED, ICD-10)"], [
    ["0: Normal", "Healthy; normal breathing", "No Finding; Normal",
     "Respiratory complaint with no J-chapter diagnosis"],
    ["1: Pneumonia", "Pneumonia, LRTI (ICBHI); pneumonia (KAUH)", "Pneumonia, Consolidation; bacterial "
     "and viral pneumonia", "J12–J18, J22"],
    ["2: COPD", "COPD", "Emphysema", "J43–J44"],
    ["3: Other respiratory", "URTI, bronchiectasis, bronchiolitis, asthma (ICBHI); asthma, bronchitis, "
     "pleural effusion, lung fibrosis (KAUH)", "Effusion, Infiltration, Atelectasis, Fibrosis",
     "Other J-chapter codes, e.g. J00–J06, J20–J21, J45–J47, J90"],
], [1.05, 1.75, 1.6, 1.6], size=9.5)
para("Equivalent ICD-9 codes are used for older MIMIC-IV-ED visits. All splits are made at patient level, "
     "and all windows cut from one audio recording stay in the same split, so that near-identical samples "
     "cannot appear in both training and testing. The datasets also cover different populations: the "
     "paediatric radiographs come from children aged one to five, KAUH and MIMIC-IV-ED contain adults, and "
     "ICBHI contains both. Results are therefore reported per dataset, and no claim is made beyond the "
     "populations represented.")

h2("5.2 Ternary Quantization Scheme")
para("All ternary layers use the BitLinear formulation of BitNet b1.58 [@bitnet158]. For a weight matrix "
     "*W* with *n* × *m* entries, a scale *γ* is computed as the mean absolute weight, and every weight is "
     "divided by *γ*, rounded and clipped to the nearest value in {−1, 0, +1} (Equation 1). The activations "
     "entering each ternary layer are quantized to 8-bit integers per token using their largest absolute "
     "value (Equation 2). The matrix product is then computed with integer additions and subtractions only, "
     "and the result is rescaled once using the two scale factors.", keep_next=True)
equation("*γ* = (1/*nm*) Σ_{i,j} |*W*_{ij}|,      *W̃* = RoundClip(*W* / (*γ* + *ε*), −1, 1)")
equation("*x̃* = Clip(Round(127 · *x* / max|*x*|), −128, 127)")
para("Rounding has zero gradient almost everywhere, so training uses the straight-through estimator "
     "[@ste]: in the backward pass the rounding step is treated as the identity within the clipping range. "
     "The optimiser therefore updates a full-precision copy of every weight, and the ternary values are "
     "recomputed in each forward pass. After training only the ternary values and one scale factor per "
     "matrix are kept. Ternary weights are stored at 2 bits each, the packed format used by the bitnet.cpp "
     "CPU kernels [@bitnetcpp].")
para("A small number of layers are deliberately kept at higher precision because they hold few parameters "
     "but have a strong effect on accuracy: the SincNet cut-off frequencies, normalisation layers, the "
     "patch and token embeddings, the state-space recurrence parameters and the whole integration layer. "
     "This follows the practice of ViT-1.58b and Bi-Mamba [@vit158; @bimamba].")

h2("5.3 Audio Encoder")
para("Recordings are resampled to 16 kHz, the DC offset is removed and the amplitude is normalised. Each "
     "recording is divided into 5-second windows of 80,000 samples with 50 percent overlap. Training "
     "augmentation consists of random cropping, small time shifts, gain changes, added background noise and "
     "waveform-level mixing of two windows together with their labels [@mixup]. Stronger transformations "
     "that could remove short adventitious sounds are avoided.")
para("The first layer is a SincNet convolution with 80 band-pass filters of 251 samples (about 15.7 ms) and "
     "a stride of 10 [@sincnet]. Its cut-off frequencies are initialised on the Mel scale and learned during "
     "training. Because each filter has only two parameters that define its shape, this layer is kept in "
     "16-bit floating point. It is followed by an absolute value, normalisation and a nonlinearity. Three "
     "residual one-dimensional convolution blocks with ternary weights then extract local patterns such as "
     "crackle bursts and the onset of wheezes. The channel count grows from 80 to 96, 128 and 192, and each "
     "block halves the time resolution, so that a 5-second window is reduced to 1,000 steps. A linear layer "
     "maps each step to a 256-dimensional token.")
para("Structure across breathing cycles is modelled by four selective state-space blocks following the "
     "Mamba-3 design [@mamba3], which builds on the original Mamba architecture [@mamba], with a state "
     "dimension of 16 and an expansion factor of 2. Because the whole recording is available before "
     "classification, each block is applied to the sequence in both directions with shared weights, and the "
     "two outputs are averaged. As in Bi-Mamba [@bimamba], the large input and output projections are "
     "ternary while the recurrence parameters remain at 8-bit or 16-bit precision. The blocks are written "
     "directly in PyTorch without custom CUDA kernels, so they run on Windows laptops and on CPUs.")
para("Attentive statistical pooling computes attention weights over the 1,000 steps and returns the "
     "weighted mean and standard deviation, which are projected to the 256-dimensional audio embedding "
     "*z*_{a}. An auxiliary classifier on *z*_{a} predicts the four classes directly, and a second auxiliary "
     "head predicts the presence of crackles and wheezes on ICBHI cycles, which gives the audio features "
     "additional supervision.")

h2("5.4 Chest Radiograph Encoder")
para("Radiographs are converted to a single channel, contrast is standardised with contrast-limited adaptive "
     "histogram equalisation (CLAHE) [@clahe], and images are resized to 224 × 224 pixels. Augmentation is "
     "limited to small rotations, translations and contrast changes, which do not produce anatomically "
     "implausible images.")
para("Each image is divided into 196 patches of 16 × 16 pixels, which are embedded into 192 dimensions "
     "together with a class token and position embeddings; this embedding layer is kept at 8-bit precision. "
     "The backbone is a vision transformer [@vit] with 8 blocks, 3 attention heads and an MLP expansion "
     "ratio of 4. As in ViT-1.58b [@vit158], the query, key, value, output and MLP projections use ternary "
     "weights with 8-bit activations, while layer normalisation, the attention softmax and the residual "
     "additions stay at higher precision. The final class token is normalised and projected from 192 to 256 "
     "dimensions to give the image embedding *z*_{i}, and an auxiliary head predicts the four classes. The "
     "student is trained by distillation from a full-precision teacher of the same design pre-trained on "
     "ChestX-ray14, an approach that BitMedViT used to recover accuracy lost to ternarisation "
     "[@bitmedvit].")

h2("5.5 Clinical Text Encoder")
para("The clinical branch works on a short structured record rather than on free text, because a health "
     "worker at a BHU records vital signs and a few symptoms rather than a narrative note. The choice of "
     "variables follows the WHO IMCI guidance and the TIMCI protocol, both of which base triage on "
     "respiratory rate, oxygen saturation, fever and danger signs [@imci; @timci]. The training data from "
     "MIMIC-IV-ED consist of adult emergency visits, so the thresholds are set for adults. Paediatric danger "
     "signs such as chest indrawing are not recorded in that dataset and are left for future work with "
     "paediatric data.")
para("Each record is converted into at most 16 tokens drawn from a fixed vocabulary of 32 tokens, listed "
     f"in Table {next_num('Table')}. Every numeric vital sign becomes one token for the band into which it "
     "falls, and complaint keywords are detected in the chief-complaint text using a short list of synonyms "
     "and abbreviations; for example, SOB and dyspnoea both map to shortness of breath. A missing field "
     "produces no token. Because each token already identifies its field, no positional embeddings are used "
     "and the encoder treats the record as an unordered set.", keep_next=True)
caption("Table", "Vocabulary of the clinical tokenizer", keep_next=True)
table(["Group", "Tokens", "Count"], [
    ["Special", "[PAD]", "1"],
    ["Age group", "18–39, 40–64, 65 years or older", "3"],
    ["Sex", "female, male", "2"],
    ["Respiratory rate (breaths/min)", "below 12, 12–20, 21–29, 30 or above", "4"],
    ["Oxygen saturation (SpO_{2})", "94% or above, 90–93%, below 90%", "3"],
    ["Temperature", "below 36.0 °C, 36.0–37.9 °C, 38.0 °C or above", "3"],
    ["Heart rate (beats/min)", "below 60, 60–100, above 100", "3"],
    ["Systolic blood pressure (mmHg)", "below 90, 90–139, 140 or above", "3"],
    ["Complaints and danger signs", "cough, shortness of breath, fever, chest pain, wheeze, sputum, "
     "haemoptysis, sore throat, confusion", "9"],
    ["Other", "other complaint", "1"],
    ["Total", "", "32"],
], [2.0, 3.3, 0.7], size=10, aligns=[L, L, C], bold_last=True)
para("Tokens are mapped to 256-dimensional vectors through an embedding table stored as 8-bit integers "
     "(32 × 256 entries, 8 KB). The encoder has six transformer layers with a hidden size of 256, four "
     "attention heads and a feed-forward size of 512, and all of its projection matrices are BitLinear "
     "layers. The output states of the tokens that are present are averaged (masked mean pooling) to give "
     f"the text embedding *z*_{{t}}. The encoder has about {TEXT_P / 1e6:.2f} million parameters, of which "
     f"{text_tern / 1e6:.2f} million are ternary, and occupies about {TEXT_KIB:.0f} KiB.")
para("The teacher is Bio_ClinicalBERT, which has 12 layers, 768 hidden units and about 110 million "
     "parameters [@clinicalbert]. It is fine-tuned for the four-class task on a text version of each triage "
     "record that keeps the raw vital-sign values and the original chief complaint, for example: “Age 67, "
     "male. Respiratory rate 26, SpO2 91%, temperature 38.4 °C, heart rate 108, systolic BP 132. Chief "
     "complaint: cough, fever, SOB.” The student and the teacher therefore see different tokenisations of "
     "the same record, so token-by-token matching of hidden states is not possible. Distillation instead "
     "combines a soft-label term [@hinton] with matching of pooled layer representations, in which student "
     "layer *l* is aligned with teacher layer 2*l* through a learnable projection *W*_{l} from 256 to 768 "
     "dimensions, in the spirit of TinyBERT [@tinybert]. The loss is given in Equation 3, where *p*_{t} and "
     "*p*_{s} are the teacher and student output distributions softened with temperature *T*, and *h̄* "
     "denotes a pooled layer representation. The projections *W*_{l} are used only during training.",
     keep_next=True)
equation("*L*_{text} = *L*_{CE} + *λ*_{1}*T*^{2} KL(*p*_{t} ‖ *p*_{s}) + *λ*_{2} Σ_{l=1..6} "
         "‖*W*_{l}*h̄*_{s}^{(l)} − *h̄*_{t}^{(2l)}‖^{2}")
para("The text cohort is drawn from MIMIC-IV-ED, which contains over 400,000 emergency department visits "
     "to Beth Israel Deaconess Medical Center, with triage vital signs, chief complaints and discharge "
     "diagnosis codes held in separate tables [@mimiced]. Visits are selected when the chief complaint "
     "contains a respiratory keyword or a respiratory ICD code is recorded, and labels are assigned with the "
     "mapping in Section 5.1. The data are split 70/15/15 by patient identifier, and the exact size of the "
     "cohort will be reported once extraction is complete. Access requires PhysioNet credentialing, which "
     "includes a short course in research ethics; the openly available MIMIC-IV-ED demo subset will be used "
     "to build the pipeline while access is being arranged.")

h2("5.6 Shared Semantic Alignment")
para("Giving the three embeddings the same dimension does not make them comparable, because audio, images "
     "and clinical records have very different statistics. Each embedding therefore passes through its own "
     "projector (two linear layers of 256 units with GELU, layer normalisation and L2 normalisation) and "
     "then through a shared semantic adapter (256 to 384 to 256 units with a residual connection) whose "
     "weights are common to all modalities. Four learnable class prototypes *p*_{c}, one for each class, "
     "are kept in the shared space.")
para("Because the datasets do not share patients, training never combines an audio sample, a radiograph "
     "and a clinical record into one artificial patient. Training instead alternates between "
     "single-modality batches, and each batch updates its own encoder and projector together with the "
     "shared adapter, the prototypes and the shared classifier. Alignment therefore takes place at the level "
     "of classes: pneumonia sounds, pneumonia radiographs and pneumonia records are all drawn towards the "
     "same prototype. The alignment loss (Equation 4) combines the shared classification loss, the "
     "prototype loss of Equation 5 [@protonet], the auxiliary unimodal losses, and variance and covariance "
     "terms that stop the embeddings from collapsing to a constant [@vicreg]. Prototype alignment is "
     "therefore a training objective and not a separate module at inference time.", keep_next=True)
equation("*L*_{align} = *L*_{shared} + *λ*_{p}*L*_{proto} + *λ*_{u} Σ_{m} *L*_{m} + "
         "*λ*_{v}(*L*_{var} + *L*_{cov})")
equation("*L*_{proto} = −log [ exp(sim(*e*, *p*_{y})/*τ*) / Σ_{c=1..4} exp(sim(*e*, *p*_{c})/*τ*) ]")

h2("5.7 Availability-Aware Fusion")
para("At inference the set *S* of available modalities can be any of the seven non-empty subsets of "
     "{audio, image, text}. An availability mask records which inputs are present, and missing inputs are "
     "left out rather than replaced by zeros or synthetic values.")
para("For each available modality a small reliability head with two linear layers receives the embedding, "
     "the entropy of the unimodal prediction and simple quality measures: estimated signal-to-noise ratio, "
     "clipping and duration for audio; exposure and contrast for radiographs; and the fraction of fields "
     "present for the clinical record. It outputs a score *r*_{m}. The heads are trained on validation data "
     "to predict whether the corresponding unimodal prediction is correct. Fusion weights are obtained by a "
     "softmax over the available modalities only, and the fused embedding is their weighted sum "
     "(Equation 6). Because this is a weighted sum over a set, it does not depend on the order of the "
     "inputs and accepts one, two or three members, in line with the Deep Sets principle [@deepsets].",
     keep_next=True)
equation("*α*_{m} = exp(*r*_{m}) / Σ_{j∈S} exp(*r*_{j}),        *e*_{fused} = Σ_{m∈S} *α*_{m}*e*_{m}")
para("The final prediction combines the classifier output on the fused embedding with a weighted average of "
     "the calibrated unimodal logits (Equation 7). Each unimodal output is calibrated with its own "
     "temperature [@guo], since a confidence of 0.9 from the audio branch need not mean the same as 0.9 from "
     "the image branch, and the weight *β* is chosen on validation data. The second term acts as a "
     "safeguard: if the learned fusion behaves poorly for a particular subset, the prediction still rests on "
     "the calibrated evidence of the individual branches.", keep_next=True)
equation("*ℓ*_{final} = *β* *C*(*e*_{fused}) + (1 − *β*) Σ_{m∈S} *α*_{m}*ℓ*_{m}")
para("When two available branches predict different classes with high confidence, for example a normal "
     "radiograph together with strong crackles in the audio, the output includes a conflict warning so that "
     "the case is reviewed by a clinician. To train the fusion weights, class-consistent pseudo-sets are "
     "formed by drawing an audio sample, a radiograph and a clinical record with the same label from "
     "different patients, and random members are removed through modality dropout [@moddrop]. Some "
     "pseudo-sets deliberately combine conflicting evidence so that the model does not learn that all "
     "branches always agree. These pseudo-sets are a form of weak supervision and are not real multimodal "
     "patient records; this limitation is stated alongside all fused results.")

h2("5.8 Training Procedure and Model Size")
para(f"Training follows the five phases shown in Figure {next_num('Figure')}. Quantization is introduced "
     "gradually: each student starts from the weights of its full-precision counterpart where the "
     "architectures match, is trained briefly in full precision and then switches to ternary weights. The "
     "encoders are largely frozen during alignment and fusion training, and the complete model receives a "
     "short final round of quantization-aware fine-tuning before export.")
para(f"Table {next_num('Table')} gives the parameter counts and storage requirements computed from the layer "
     f"configurations described above. About {TERN_PCT:.0f} percent of the encoder weights are ternary. The "
     f"deployable model is estimated at {mb(TOTAL_DEP)}, compared with {mb(TOTAL_FP32)} for the same "
     f"architecture in 32-bit floating point, a reduction of about {RATIO:.1f} times. For comparison, a "
     "single Bio_ClinicalBERT model occupies roughly 440 MB.", keep_next=True)
caption("Table", "Estimated parameters and storage of each component", keep_next=True)
rows = []
for name, t, i, f in BRANCHES:
    p_ = params(t, i, f)
    rows.append([name, mparams(p_), f"{100 * t / p_:.1f}%", mb(fp32_bytes(t, i, f)),
                 mb(deployed_bytes(t, i, f))])
rows.append(["Total", mparams(TOTAL_P), f"{100 * TOTAL_TERN / TOTAL_P:.1f}%", mb(TOTAL_FP32), mb(TOTAL_DEP)])
table(["Component", "Parameters", "Ternary share", "FP32 size", "Deployed size"], rows,
      [2.2, 1.0, 0.9, 0.95, 0.95], size=10, aligns=[L, C, C, C, C], bold_last=True)
para("Ternary weights are counted at 2 bits, 8-bit layers at 1 byte and 16-bit layers at 2 bytes per "
     "parameter; 1 MB is taken as 10^{6} bytes.", size=10, spacing=1.0, after=8)
figure(os.path.join(HERE, "fig2_training.png"), 5.2, "Training workflow from full-precision teachers to "
       "the deployable model")

h2("5.9 Tools and Technologies")
para(f"The tools selected for the project and the reasons for choosing them are listed in Table "
     f"{next_num('Table')}.", keep_next=True)
caption("Table", "Tools and technologies with justification", keep_next=True)
table(["Tool", "Use in the project", "Reason for the choice"], [
    ["Python 3.10+, PyTorch 2.x [@pytorch]", "All models, custom BitLinear and BitConv1d layers, "
     "training and CPU inference", "Allows custom autograd functions for the straight-through estimator "
     "and runs on Windows without custom kernels"],
    ["torchaudio, torchvision, OpenCV", "Audio loading and resampling; image transforms and CLAHE",
     "Standard, well-tested preprocessing libraries"],
    ["Hugging Face Transformers", "Loading and fine-tuning Bio_ClinicalBERT", "Provides the pre-trained "
     "teacher weights"],
    ["pandas, NumPy, scikit-learn, XGBoost", "Processing of MIMIC-IV-ED tables, metrics and the tabular "
     "baseline", "Mature tools for tabular clinical data"],
    ["Gradio or Streamlit", "Local graphical interface for the demonstration", "Runs in a local browser "
     "without an internet connection"],
    ["Git and GitHub; TensorBoard", "Version control and experiment tracking", "Required for the G2 "
     "repository review; tracking works offline"],
    ["Hardware", "Team laptops with NVIDIA GPUs for training; a CPU-only laptop for deployment tests",
     "Matches the intended deployment setting"],
], [1.7, 2.15, 2.15], size=10)

h2("5.10 Evaluation Plan and Approaches to be Compared")
para("Each unimodal branch is evaluated on the held-out test split of its own dataset using macro-averaged "
     "F1, per-class sensitivity and specificity and one-versus-rest AUROC. The audio branch also reports "
     "the ICBHI score on the official split so that it can be compared with published work "
     "[@icbhi; @patchmix]. The fusion module is evaluated on class-consistent pseudo-sets built only from "
     "test-split samples, separately for each of the seven input combinations. Calibration is measured with "
     "expected calibration error. System measurements include model size on disk, peak memory and CPU "
     "latency per patient (median and 95th percentile over 1,000 runs on a CPU-only laptop), together with "
     "an estimate of arithmetic energy from operation counts. All experiments are repeated with three "
     "random seeds and reported as mean and standard deviation, with bootstrap 95 percent confidence "
     "intervals for macro-F1.")
para("The following approaches will be compared:", keep_next=True)
bullets([
    "Full precision, 8-bit post-training quantization and ternary quantization-aware training for each "
    "branch.",
    "The SincNet raw-waveform front end against log-Mel spectrogram input for the audio branch.",
    "Mamba-3 blocks against the original Mamba blocks in the audio encoder.",
    "Distillation of the text encoder with and without layer-wise matching of representations.",
    "Reliability-weighted fusion against concatenation with zero imputation and against simple averaging "
    "of unimodal predictions.",
    "Fusion training with and without modality dropout.",
])

h2("5.11 Ethical Considerations and Responsible AI")
bullets([
    "All data come from public, de-identified research datasets. MIMIC-IV-ED is used under the PhysioNet "
    "data use agreement, which prohibits sharing the data and any attempt at re-identification.",
    "No new patient data are collected and no human participants are involved during the project.",
    "All processing takes place on the local device, so patient information is never transmitted over a "
    "network.",
    "The system is positioned as decision support for triage. It does not prescribe treatment, every output "
    "is intended for review by a health worker, and conflicting evidence is flagged for clinical review, in "
    "line with the WHO guidance on the ethics and governance of AI for health [@who_ethics].",
    "The datasets are imbalanced (most ICBHI recordings come from patients with COPD) and differ in age "
    "range. Class-balanced training and per-class metrics are used, and results are reported separately "
    "for age groups and sex where this information is available.",
    "Limitations, in particular the use of pseudo-sets rather than patient-paired data for fusion, are "
    "reported with the results. Clinical validation is outside the scope of the project.",
])

h2("5.12 Risks and Mitigation")
para(f"The main technical risks and the planned responses are summarised in Table {next_num('Table')}.",
     keep_next=True)
caption("Table", "Technical risks and mitigation", keep_next=True)
table(["Risk", "Impact", "Mitigation"], [
    ["Small audio datasets (126 ICBHI subjects) lead to overfitting", "High",
     "Waveform mixing and augmentation, merging with KAUH, patient-level splits and early stopping"],
    ["Ternary training is unstable or loses too much accuracy", "High",
     "Distillation from full-precision teachers, gradual switch to ternary weights and higher precision "
     "for sensitive layers"],
    ["Mamba-3 blocks are difficult to train under quantization", "Medium",
     "Use the original Mamba block, which Bi-Mamba has shown to tolerate low-bit projections"],
    ["Noisy labels in ChestX-ray14, which were extracted from reports", "Medium",
     "Use of the paediatric dataset for pneumonia, label smoothing and reporting per dataset"],
    ["Differences in population between datasets", "Medium",
     "Per-dataset reporting and no claims beyond the populations represented"],
    ["No patient-paired multimodal data", "Medium",
     "Class-level alignment, pseudo-sets clearly described as such, and a fallback to calibrated "
     "unimodal evidence"],
    ["Delay in PhysioNet credentialing", "Low",
     "Ethics course completed early; pipeline developed on the open MIMIC-IV-ED demo subset"],
    ["CPU latency target is not met", "Low",
     "Profiling, fewer state-space blocks or shorter windows, and packed 2-bit kernels"],
], [2.3, 0.7, 3.0], size=10, aligns=[L, C, L])

# ---------------------------------------------------------------- 6
h1("6. PROJECT MILESTONES AND DELIVERABLES")
para("The schedule follows the stage-gate structure of the FYDP SOP: the Proposal Defense (G1) in Weeks 3 to "
     "4 of Semester 7, the Minimum Viable Solution and documentation evaluation (G2) at the end of "
     "Semester 7 and start of Semester 8, the Industrial Evaluation (G3) in Week 12 of Semester 8, and the "
     "Complete Project Defense (G4) in Week 16 of Semester 8. Progress reports are submitted on TMS every "
     f"30 days. The milestones are listed in Table {next_num('Table')} and the schedule in "
     f"Table {next_num('Table') + 1}. The minimum viable solution consists of the three quantized encoders, "
     "each producing its own diagnosis, combined by averaging the available predictions and running offline "
     "in a local interface.", keep_next=True)
caption("Table", "Project milestones and deliverables", keep_next=True)
table(["No.", "Period", "Deliverables", "Evaluation", "Lead"], [
    ["M1", "Sem 7, Weeks 1–4", "Literature review, requirements, dataset access and label ontology; "
     "proposal document and presentation", "G1 Proposal Defense", "All members"],
    ["M2", "Sem 7, Weeks 5–9", "Data pipelines for all datasets; full-precision teachers and baselines; "
     "baseline report", "Monthly TMS report", "Each member for own branch"],
    ["M3", "Sem 7, Weeks 10–14", "BitLinear and BitConv1d layers; quantization-aware training and "
     "distillation of the three encoders; size and accuracy report", "Monthly TMS report",
     "Each member for own branch"],
    ["M4", "Sem 7, Weeks 15–17", "Minimum viable solution; SRS, SDS and test plan; GitHub repository",
     "G2 submission", "All members"],
    ["M5", "Sem 8, Weeks 1–2", "Presentation of the minimum viable solution and documentation",
     "G2 evaluation", "All members"],
    ["M6", "Sem 8, Weeks 3–8", "Projectors, shared adapter, prototypes, reliability heads and "
     "availability-aware fusion", "Monthly TMS report", "All members"],
    ["M7", "Sem 8, Weeks 9–11", "Evaluation over seven input combinations, ablations, calibration, CPU "
     "latency and energy measurements; offline application", "Monthly TMS report", "All members"],
    ["M8", "Sem 8, Week 12", "Demonstration of the working system to industry evaluators",
     "G3 Industrial Evaluation", "All members"],
    ["M9", "Sem 8, Weeks 13–16", "Final report, reproducibility guide and draft research paper",
     "G4 Complete Project Defense", "All members"],
], [0.45, 1.05, 2.5, 1.0, 1.0], size=9.5, aligns=[C, L, L, L, L])

caption("Table", "Gantt chart of project activities", keep_next=True)
periods = ["W1–4", "W5–8", "W9–12", "W13–17", "W1–4", "W5–8", "W9–12", "W13–16"]
activities = [
    ("Literature review and proposal", [0]),
    ("Dataset access, cleaning and label ontology", [0, 1]),
    ("Full-precision teachers and baselines", [1, 2]),
    ("Ternary layers, quantization-aware training and distillation", [2, 3]),
    ("MVS integration, SRS, SDS and test plan", [3]),
    ("Shared alignment and prototype learning", [4, 5]),
    ("Reliability heads and availability-aware fusion", [5, 6]),
    ("Evaluation, ablations and benchmarking", [6, 7]),
    ("Offline application interface", [3, 6]),
    ("Final report and defense preparation", [7]),
    ("Monthly progress reports on TMS", list(range(8))),
]
gates = {0: "G1", 3: "G2", 4: "G2", 6: "G3", 7: "G4"}
g = doc.add_table(rows=2, cols=9)
g.style = doc.styles["Table Grid"]
g.alignment = WD_TABLE_ALIGNMENT.CENTER
g.autofit = False
top = g.rows[0].cells
top[0].merge(g.rows[1].cells[0])
cell_text(g.rows[0].cells[0], "Activity", bold=True, size=9.5, align=C, keep_next=True)
m1 = top[1].merge(top[4])
cell_text(m1, "FYDP-I (Semester 7)", bold=True, size=9.5, align=C, keep_next=True)
m2 = top[5].merge(top[8])
cell_text(m2, "FYDP-II (Semester 8)", bold=True, size=9.5, align=C, keep_next=True)
for k, lab in enumerate(periods):
    cell_text(g.rows[1].cells[k + 1], lab, bold=True, size=8.5, align=C, keep_next=True)
row_props(g.rows[0], header=True)
row_props(g.rows[1], header=True)
all_rows = activities + [("Gate evaluations", None)]
for ri, (name, span) in enumerate(all_rows):
    cells = g.add_row().cells
    last = ri == len(all_rows) - 1
    cell_text(cells[0], name, size=9.5, keep_next=not last, bold=last)
    for k in range(8):
        if span is None:
            cell_text(cells[k + 1], gates.get(k, ""), bold=True, size=9.5, align=C, keep_next=not last)
        else:
            cell_text(cells[k + 1], "", size=9.5, keep_next=not last)
            if k in span:
                shade(cells[k + 1])
    row_props(g.rows[-1])
set_widths(g, [2.4] + [0.45] * 8)
para("Shaded cells show the planned period of each activity; G1 to G4 mark the gate evaluations defined in "
     "the FYDP SOP.", size=10, spacing=1.0, after=10, align=L)

# ---------------------------------------------------------------- 7
h1("7. WORK DIVISION")
para("Each member owns one modality branch from data preparation to its quantized encoder, and the "
     "integration layer, evaluation and application are shared. Each member also reviews the code of the "
     "other two branches, so that every member understands the complete code base, as required for the "
     f"final defense. The division is shown in Table {next_num('Table')}.", keep_next=True)
caption("Table", "Division of work among group members", keep_next=True)
table(["Member (Reg. No.)", "Responsibility", "Main tasks"], [
    ["Malik Muhammad Hassaan\n(460233)", "Chest radiograph branch",
     "• Radiograph preprocessing and CLAHE\n• Full-precision teacher on ChestX-ray14\n• Ternary vision "
     "transformer and distillation\n• Image quality features for the reliability head\n• Radiograph "
     "baselines (ResNet-18, DenseNet-121)"],
    ["Furqan Ahmad Basra\n(462974)", "Audio branch",
     "• Waveform preprocessing, windowing and augmentation\n• SincNet front end and ternary 1D CNN\n"
     "• Bidirectional state-space blocks and pooling\n• Audio quality features for the reliability head\n"
     "• Spectrogram baselines and ICBHI evaluation"],
    ["Ahmed Ibrahim\n(464503)", "Clinical text branch",
     "• MIMIC-IV-ED cohort extraction and label mapping\n• Clinical tokenizer and 32-token vocabulary\n"
     "• Fine-tuning of the Bio_ClinicalBERT teacher\n• Ternary student and distillation\n• XGBoost and "
     "Bio_ClinicalBERT baselines"],
    ["All members", "Shared modules",
     "• Common label ontology and patient-level splits\n• Shared adapter, prototypes and fusion module\n"
     "• Offline application and CPU benchmarking\n• SRS, SDS, test plan and final report"],
], [1.7, 1.3, 3.0], size=10)

# ---------------------------------------------------------------- 8
h1("8. COSTING")
para("Development relies on hardware already owned by the group, open-source software and datasets that are "
     "free for research use, so the development cost is low. The template also asks for the cost of the "
     "final product; this is given as the indicative cost of equipping one clinic. Prices are estimates and "
     f"will be confirmed before any purchase. Both are shown in Table {next_num('Table')}.", keep_next=True)
caption("Table", "Estimated development cost and indicative cost of one deployment unit", keep_next=True)
table(["Item", "Description", "Estimated cost (PKR)"], [
    ["A. Development", "", ""],
    ["Computing hardware", "Team laptops with NVIDIA GPUs (already owned)", "0"],
    ["Datasets", "ICBHI, KAUH, ChestX-ray14, paediatric CXR, MIMIC-IV-ED (free for research)", "0"],
    ["Software", "Python, PyTorch and other open-source tools", "0"],
    ["Cloud GPU (contingency)", "Google Colab Pro for up to four months if local GPUs are insufficient",
     "12,000"],
    ["Documentation", "Printing and binding of reports and the open-house poster", "8,000"],
    ["Subtotal A", "", "20,000"],
    ["B. One deployment unit (indicative)", "", ""],
    ["Laptop", "CPU-only laptop, Intel Core i5 class with 8 GB RAM (or an existing clinic computer)",
     "110,000 – 160,000"],
    ["Electronic stethoscope", "Entry-level digital stethoscope with recording support",
     "60,000 – 120,000"],
    ["Pulse oximeter", "Fingertip pulse oximeter", "3,000 – 6,000"],
    ["Software", "Ternary-Diagnostic application", "0"],
    ["Subtotal B", "Per clinic (63,000 – 126,000 where a computer is already available)",
     "173,000 – 286,000"],
], [1.75, 3.0, 1.25], size=10, aligns=[L, L, R], bold_rows=(0, 6, 7, 12))

# ---------------------------------------------------------------- 9
h1("9. REFERENCES")
for n, key in enumerate(CITED, start=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.45)
    pf.first_line_indent = Inches(-0.45)
    pf.tab_stops.add_tab_stop(Inches(0.45))
    pf.line_spacing = 1.0
    pf.space_after = Pt(6)
    p.alignment = L
    add_rich(p, f"[{n}]\t" + REFS[key].replace("'", "’"), size=11)

unused = [k for k in REFS if k not in CITED]
if unused:
    print("WARNING: references defined but never cited:", unused)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("saved:", OUT)
print(f"references cited: {len(CITED)}  figures: {COUNTERS['Figure']}  tables: {COUNTERS['Table']}  "
      f"equations: {EQ[0]}")
print(f"size: deployed {mb(TOTAL_DEP)}  fp32 {mb(TOTAL_FP32)}  ratio {RATIO:.1f}x  "
      f"ternary share of encoders {TERN_PCT:.1f}%  text {TEXT_P:,} params / {TEXT_KIB:.0f} KiB")
