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
# Computed from the implemented model (implementation/ternary_diagnostic), so the report and the code agree.
import sys  # noqa: E402

sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "implementation")))
from ternary_diagnostic.config import ExperimentConfig  # noqa: E402
from ternary_diagnostic.models import TernaryDiagnostic, system_size_report  # noqa: E402

SIZE_REPORT = system_size_report(TernaryDiagnostic(ExperimentConfig()))
_total = SIZE_REPORT.total()
TOTAL_DEP = _total.deployed_bytes
TOTAL_FP32 = _total.fp32_bytes
RATIO = TOTAL_FP32 / TOTAL_DEP
TEXT_MB = SIZE_REPORT.groups["Clinical text encoder"].deployed_bytes / 1e6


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
    "mlmm": "R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, “Deep multimodal learning with missing modality: A survey,” *Transactions on Machine Learning Research*, 2026; arXiv preprint arXiv:2409.07825.",
    "unpaired": "S. Gupta, S. Sundaram, C. Wang, S. Jegelka, and P. Isola, “Better together: Leveraging unpaired multimodal data for stronger unimodal models,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2026.",
    "kimkim": "D. Kim and T. Kim, “Missing modality prediction for unpaired multimodal learning via joint embedding of unimodal models,” in *Proc. European Conf. Computer Vision (ECCV)*, 2024, pp. 171–187.",
    "muse": "Z. Wu, A. Dadu, N. Tustison, B. Avants, M. Nalls, J. Sun, and F. Faghri, “Multimodal patient representation learning with missing modalities and labels,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2024.",
    "respllm": "Y. Zhang, T. Xia, A. Saeed, and C. Mascolo, “RespLLM: Unifying audio and text with multimodal LLMs for generalized respiratory health prediction,” in *Proc. 4th Machine Learning for Health Symposium*, PMLR, vol. 259, 2025, pp. 1053–1066.",
    "multisense": "D. Jayakody, P. Thenahandi, and C. Dommanige, “MultiSense-Pneumo: A multimodal learning framework for pneumonia screening in resource-constrained settings,” arXiv preprint arXiv:2605.02207, 2026.",
    "mfitn": "M. Jagadish and S. N. Mohanty, “MFITN-E2NetGA: A transformer-based multi-level fusion framework for multi-class respiratory disease classification from lung sounds,” *Connection Science*, vol. 37, no. 1, Art. no. 2587472, 2025, doi: 10.1080/09540091.2025.2587472.",
    "nmfcrnn": "B. Han, W. Quan, B. Matuszewski, and D. Corbett, “Respiratory disease classification using NMF-enhanced log-Mel spectrograms and convolutional recurrent neural networks,” *Sensors*, vol. 26, no. 13, Art. no. 4268, 2026, doi: 10.3390/s26134268.",
    "ternarybert": "W. Zhang, L. Hou, Y. Yin, L. Shang, X. Chen, X. Jiang, and Q. Liu, “TernaryBERT: Distillation-aware ultra-low bit BERT,” in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2020, pp. 509–521.",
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
h1_style = style_setup("Heading 1", 14, bold=True, before=24, after=10, spacing=1.15, keep_next=True, align=L)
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
    for old in tcPr.findall(qn("w:shd")):
        tcPr.remove(old)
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


def _insert(parent, el, successors):
    for tag in successors:
        nxt = parent.find(qn(tag))
        if nxt is not None:
            nxt.addprevious(el)
            return el
    parent.append(el)
    return el


PPR_AFTER_PBDR = ("w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
                  "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
                  "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
                  "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
                  "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange")
TBLPR_AFTER_BORDERS = ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook", "w:tblCaption",
                       "w:tblDescription", "w:tblPrChange")
TCPR_AFTER_BORDERS = ("w:shd", "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign",
                      "w:hideMark")


def border_el(tag, val="single", sz=4, color="000000", space=0):
    el = OxmlElement(tag)
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), str(space))
    el.set(qn("w:color"), color)
    return el


def para_borders(pPr, **edges):
    old = pPr.find(qn("w:pBdr"))
    if old is not None:
        pPr.remove(old)
    pbdr = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        if edge in edges:
            sz, color, space = edges[edge]
            pbdr.append(border_el(f"w:{edge}", sz=sz, color=color, space=space))
    _insert(pPr, pbdr, PPR_AFTER_PBDR)


def para_shade(pPr, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    _insert(pPr, shd, PPR_AFTER_PBDR[1:])


def table_borders(t, top, bottom, inside_h, left=None, right=None, inside_v=None):
    b = OxmlElement("w:tblBorders")
    for edge, spec in (("top", top), ("left", left), ("bottom", bottom), ("right", right),
                       ("insideH", inside_h), ("insideV", inside_v)):
        if spec is None:
            b.append(border_el(f"w:{edge}", val="nil"))
        else:
            b.append(border_el(f"w:{edge}", sz=spec[0], color=spec[1]))
    _insert(t._tbl.tblPr, b, TBLPR_AFTER_BORDERS)


def table_cell_margins(t, top=45, bottom=45, left=100, right=100):
    m = OxmlElement("w:tblCellMar")
    for edge, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        m.append(el)
    _insert(t._tbl.tblPr, m, ("w:tblLook", "w:tblCaption", "w:tblDescription", "w:tblPrChange"))


def cell_bottom_border(cell, sz=8, color="000000"):
    tcPr = cell._tc.get_or_add_tcPr()
    for old in tcPr.findall(qn("w:tcBorders")):
        tcPr.remove(old)
    b = OxmlElement("w:tcBorders")
    b.append(border_el("w:bottom", sz=sz, color=color))
    _insert(tcPr, b, TCPR_AFTER_BORDERS)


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


def table(headers, rows, widths, size=10, aligns=None, bold_last=False, bold_rows=(), keep_all=False):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    n = len(rows)
    # short tables stay on one page; longer ones keep only the header and first rows with the caption
    keep_rows = n - 1 if (n <= 5 or keep_all) else 2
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
    table_borders(t, top=(12, "000000"), bottom=(12, "000000"), inside_h=(4, "BFBFBF"))
    table_cell_margins(t)
    for c in t.rows[0].cells:
        cell_bottom_border(c, 8, "000000")
        shade(c, "E7E6E6")
    for ri in range(n):
        if ri in bold_rows or (bold_last and ri == n - 1):
            for c in t.rows[ri + 1].cells:
                shade(c, "F2F2F2")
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


def running_header(section):
    section.header.is_linked_to_previous = False
    hp = section.header.paragraphs[0]
    for pos in (3.25, 6.5):
        hp.paragraph_format.tab_stops.add_tab_stop(Inches(pos), WD_TAB_ALIGNMENT.CLEAR)
    hp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    hp.paragraph_format.space_after = Pt(0)
    hp.paragraph_format.line_spacing = 1.0
    for k, txt in enumerate(("Ternary-Diagnostic: FYP-1 Proposal", "\t", "NUST SEECS")):
        r = hp.add_run(txt)
        r.font.size = Pt(9)
        r.italic = k == 0
        r.font.color.rgb = RGBColor(0x59, 0x59, 0x59)
    para_borders(hp._p.get_or_add_pPr(), bottom=(4, "808080", 4))


def callout(label, text):
    # one paragraph per line; identical borders make Word draw a single box around them
    lines = resolve(text).split("\n")
    for k, line in enumerate(lines):
        p = doc.add_paragraph()
        p.alignment = J
        pf = p.paragraph_format
        pf.left_indent = Inches(0.15)
        pf.right_indent = Inches(0.15)
        pf.space_before = Pt(6 if k == 0 else 0)
        pf.space_after = Pt(12 if k == len(lines) - 1 else 3)
        pf.line_spacing = 1.3
        pf.keep_with_next = k < len(lines) - 1
        pPr = p._p.get_or_add_pPr()
        para_borders(pPr, top=(4, "808080", 5), left=(4, "808080", 7), bottom=(4, "808080", 5),
                     right=(4, "808080", 7))
        para_shade(pPr, "F2F2F2")
        if k == 0:
            r = p.add_run(label + " ")
            r.bold = True
        add_rich(p, line)


def toc_field(instr):
    p = doc.add_paragraph()
    p.alignment = L
    add_field(p, instr, "Right-click and choose Update Field to build this list.")


OUT = os.path.normpath(os.path.join(HERE, "..", "..", "fyp1", "05_proposal_drafts",
                                    "Ternary_Diagnostic_FYP1_Proposal_Final_v2.docx"))
TEX_DIR = OUT.replace("_Final_v2.docx", "_Final_v2_LaTeX")
TEX_OUT = os.path.join(TEX_DIR, "main.tex")


# ================================================================= clickable links (Word and PDF)
# Citations jump to their reference; "Table 3", "Figure 1", "Equation 1" and "Section 4.4" jump to their
# target; URLs, DOIs and arXiv identifiers open in a browser. Links keep the black text of the template.
from docx.opc.constants import RELATIONSHIP_TYPE as _RT  # noqa: E402

CITE_MARK = re.compile(r"\x01(\d+)\x02")
LINK = re.compile(r"(\x01\d+\x02|https?://\S+|arXiv:\d{4}\.\d{4,5}|doi: 10\.\S+"
                  r"|\b(?:Table|Figure|Equation) \d+\b|\bSection \d+(?:\.\d+)?\b)")
_BOOKMARK_ID = [0]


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
            parts.append(f"\x01{nums[i]}\x02–\x01{nums[j]}\x02")
        else:
            parts.extend(f"\x01{n}\x02" for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(parts)


def add_bookmark(par, name):
    _BOOKMARK_ID[0] += 1
    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(_BOOKMARK_ID[0]))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(_BOOKMARK_ID[0]))
    ppr = par._p.find(qn("w:pPr"))
    if ppr is not None:
        ppr.addnext(start)
    else:
        par._p.insert(0, start)
    par._p.append(end)


def _link_target(token):
    m = CITE_MARK.fullmatch(token)
    if m:
        return f"[{m.group(1)}]", ("anchor", f"ref_{m.group(1)}")
    if token.startswith("http"):
        return token, ("url", token)
    if token.startswith("arXiv:"):
        return token, ("url", "https://arxiv.org/abs/" + token[len("arXiv:"):])
    if token.startswith("doi: "):
        return token, ("url", "https://doi.org/" + token[len("doi: "):])
    kind, number = token.split(" ")
    return token, ("anchor", f"{kind}_{number.replace('.', '_')}")


def add_link(par, text, target, size=None, bold=False, italic=False):
    kind, value = target
    link = OxmlElement("w:hyperlink")
    if kind == "anchor":
        link.set(qn("w:anchor"), value)
    else:
        link.set(qn("r:id"), par.part.relate_to(value, _RT.HYPERLINK, is_external=True))
    link.set(qn("w:history"), "1")
    run = par.add_run(text)
    if size:
        run.font.size = Pt(size)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    link.append(run._r)
    par._p.append(link)


def _add_plain(par, text, size, bold, italic):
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


def add_rich(par, text, size=None, bold=False, italic=False):
    for piece in LINK.split(text):
        if not piece:
            continue
        if LINK.fullmatch(piece):
            label, target = _link_target(piece)
            add_link(par, label, target, size, bold, italic)
        else:
            _add_plain(par, piece, size, bold, italic)
    return par


_caption_plain = caption
_h1_plain, _h2_plain = h1, h2
_equation_plain = equation
_SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)?)\.?\s")


def caption(kind, text, keep_next=False):
    number = _caption_plain(kind, text, keep_next)
    add_bookmark(doc.paragraphs[-1], f"{kind}_{number}")
    return number


def _section_bookmark(par, text):
    m = _SECTION_NUMBER.match(text)
    if m:
        add_bookmark(par, "Section_" + m.group(1).replace(".", "_"))
    return par


def h1(text):
    return _section_bookmark(_h1_plain(text), text)


def h2(text):
    return _section_bookmark(_h2_plain(text), text)


def equation(text):
    number = _equation_plain(text)
    add_bookmark(doc.paragraphs[-1], f"Equation_{number}")
    return number



# ================================================================= LaTeX mirror
# Each helper also writes its LaTeX equivalent, so the .tex file has exactly the same content as the docx.
from tex_emitter import TexDoc  # noqa: E402

TEX = TexDoc()
EQ_TEX = {
    1: r"\gamma = \frac{1}{nm}\sum_{i,j} \lvert W_{ij} \rvert, \qquad "
       r"\widetilde{W} = \mathrm{RoundClip}\!\left(\frac{W}{\gamma + \varepsilon}, -1, 1\right)",
    2: r"\tilde{x} = \mathrm{Clip}\!\left(\mathrm{Round}\!\left(\frac{127\, x}{\max \lvert x \rvert}"
       r"\right), -128, 127\right)",
}
KEYWORDS_TEX = ("\\vspace{6pt}\\textbf{Keywords:} ternary quantization, multimodal learning, missing "
                "modalities, respiratory triage, edge computing\n")
BODY_START_TEX = "\\clearpage\n\\pagenumbering{arabic}\n"
_ALIGN = {J: "J", C: "C", L: "L", R: "R"}
_docx = {"para": para, "h1": h1, "h2": h2, "h3": h3, "bullets": bullets, "numbered": numbered,
         "caption": caption, "figure": figure, "table": table, "equation": equation,
         "page_break": page_break, "callout": callout, "toc_field": toc_field}


def para(text, align=J, after=6, keep_next=False, size=None, italic=False, spacing=None):
    TEX.para(text, _ALIGN[align], size, italic)
    return _docx["para"](text, align, after, keep_next, size, italic, spacing)


def h1(text):
    TEX.heading(1, text)
    return _docx["h1"](text)


def h2(text):
    TEX.heading(2, text)
    return _docx["h2"](text)


def h3(text):
    TEX.heading(3, text)
    return _docx["h3"](text)


def bullets(items):
    TEX.bullets(items)
    return _docx["bullets"](items)


def numbered(items):
    TEX.numbered(items)
    return _docx["numbered"](items)


def caption(kind, text, keep_next=False):
    TEX.caption(kind, text)
    return _docx["caption"](kind, text, keep_next)


def figure(path, width, text):
    TEX.figure(os.path.basename(path), width, text)
    TEX.in_figure = True
    try:
        return _docx["figure"](path, width, text)
    finally:
        TEX.in_figure = False


def table(headers, rows, widths, size=10, aligns=None, bold_last=False, bold_rows=(), keep_all=False):
    TEX.table(headers, rows, widths, size, [_ALIGN[a] for a in aligns] if aligns else None, bold_last,
              bold_rows)
    return _docx["table"](headers, rows, widths, size, aligns, bold_last, bold_rows, keep_all)


def equation(text):
    number = _docx["equation"](text)
    TEX.equation(EQ_TEX[number])
    return number


def page_break():
    TEX.page_break()
    return _docx["page_break"]()


def callout(label, text):
    TEX.callout(label, text)
    return _docx["callout"](label, text)


def toc_field(instr):
    if '\\c "Figure"' in instr:
        TEX.raw("\\listoffigures\n")
    elif '\\c "Table"' in instr:
        TEX.raw("\\listoftables\n")
    else:
        TEX.raw("\\tableofcontents\n")
    return _docx["toc_field"](instr)


def write_tex():
    # Overleaf-ready folder: main.tex plus the figure it includes.
    import shutil
    os.makedirs(TEX_DIR, exist_ok=True)
    shutil.copy(os.path.join(HERE, "fig1_architecture.png"), os.path.join(TEX_DIR, "fig1_architecture.png"))
    with open(TEX_OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(TEX.render(
            "TERNARY-DIAGNOSTIC: 1.58-BIT MULTIMODAL EDGE INTELLIGENCE FOR RURAL HEALTHCARE",
            ["Malik Muhammad Hassaan (460233)", "Furqan Ahmad Basra (462974)", "Ahmed Ibrahim (464503)"],
            "Muhammad Khuram Shahzad", "Syed Imran Ali", "Keywords",
            [(key, REFS[key]) for key in CITED], cp.title))
    print("saved:", TEX_OUT)


para_borders(h1_style.element.get_or_add_pPr(), bottom=(6, "000000", 4))

# ================================================================= TITLE PAGE
title_p = centered("TERNARY-DIAGNOSTIC: 1.58-BIT MULTIMODAL EDGE INTELLIGENCE FOR RURAL HEALTHCARE",
                   size=16, bold=True, before=60)
para_borders(title_p._p.get_or_add_pPr(), top=(18, "000000", 10), bottom=(6, "000000", 10))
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
running_header(front)

h1("ABSTRACT")
para("Pneumonia and chronic obstructive pulmonary disease (COPD) are among the leading causes of "
     "preventable death in low- and middle-income countries. In rural Pakistan, patients are first seen at "
     "Basic Health Units and Rural Health Centres, where specialists, imaging and internet access are often "
     "unavailable, while existing diagnostic models are large, depend on a network connection and expect "
     "every input to be present. This project proposes Ternary-Diagnostic, an offline respiratory triage "
     "system for an ordinary laptop. It accepts any combination of a stethoscope recording, a chest "
     "radiograph and a short clinical checklist. Each input is processed by a separate encoder whose weights "
     "are restricted to −1, 0 and +1 using the 1.58-bit scheme of BitNet b1.58, and an availability-aware "
     "fusion module combines whichever inputs are present. The output is limited to probabilities over four "
     "classes (normal, pneumonia, COPD and other respiratory abnormality), a confidence score and the "
     "evidence from each modality. The complete model is estimated at about "
     f"{TOTAL_DEP / 1e6:.1f} MB, more than ten times smaller than its full-precision equivalent, and the "
     "target is to classify a patient in under half a second on a CPU.")
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(6)
r = p.add_run("Keywords: ")
r.bold = True
p.add_run("ternary quantization, multimodal learning, missing modalities, respiratory triage, "
          "edge computing")
TEX.raw(KEYWORDS_TEX)

page_break()
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(12)
p.paragraph_format.line_spacing = 1.15
para_borders(p._p.get_or_add_pPr(), bottom=(6, "000000", 4))
r = p.add_run("TABLE OF CONTENTS")
r.bold = True
r.font.size = Pt(14)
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
TEX.raw(BODY_START_TEX)

# ---------------------------------------------------------------- 1
h1("1. INTRODUCTION")
para("Respiratory disease remains one of the main causes of preventable death worldwide. Pneumonia killed "
     "740,180 children under the age of five in 2019, which is 14 percent of all deaths in that age group "
     "[@who_pneu], and chronic obstructive pulmonary disease (COPD) causes more than three million deaths "
     "each year [@who_copd]. In both conditions the outcome depends heavily on early recognition and timely "
     "referral. In Pakistan about 61 percent of the population, close to 148 million people, lives in rural "
     "areas [@pbs2023], where the first point of care is usually one of more than 5,400 Basic Health Units "
     "(BHUs) [@pes2025] or a Rural Health Centre (RHC). These facilities are typically staffed by a medical "
     "officer, dispensers and lady health workers, and rarely have radiography, specialist support or a "
     "dependable internet connection.")
para("At this level the decision to treat or refer rests largely on a short clinical examination. "
     "Auscultation, the main bedside tool for the lungs, is difficult to perform reliably: in a study of 185 "
     "physicians and medical students, only pulmonologists recognised recorded respiratory sounds markedly "
     "better than the other groups [@hafke]. Machine learning models that classify chest radiographs "
     "[@chexnet], lung sounds [@patchmix] and clinical notes [@clinicalbert] already exist, but they were "
     "designed for hospitals. They contain tens to hundreds of millions of 32-bit parameters, are often run "
     "as cloud services, and assume that every input is available when a prediction is made.")
para("Two recent lines of research make it possible to close this gap. BitNet b1.58 showed that neural "
     "network weights can be restricted to the three values {−1, 0, +1}, which replaces most multiplications "
     "with additions and greatly reduces memory [@bitnet158], while work on multimodal learning with missing "
     "modalities studies models that remain useful when some inputs are absent [@mlmm], and recent work shows "
     "that unpaired data from other modalities can strengthen the representation of each modality "
     "[@unpaired]. This project "
     "combines the two for respiratory triage. The aim is a single system that runs offline on a laptop, "
     "combines lung sounds, chest radiographs and clinical signs, and still works when one or two of these "
     "inputs are missing, while being trained only on separate public datasets.")

# ---------------------------------------------------------------- 2
h1("2. PROBLEM STATEMENT")
h2("2.1 Unmet Need or Problem")
para("Frontline staff in rural primary care need an objective, low-cost aid that helps them tell pneumonia "
     "apart from COPD and other respiratory conditions at the first visit, so that seriously ill patients are "
     "referred in time and antibiotics are not prescribed without need. The aid must work without internet "
     "access, run on hardware that clinics can afford, keep patient data on the device, and remain usable "
     "when only part of the clinical picture is available.")
para("Existing models do not meet these constraints. Bio_ClinicalBERT alone has about 110 million "
     "parameters, roughly 440 MB in 32-bit floating point [@clinicalbert], and the Audio Spectrogram "
     "Transformer and ViT-Base each exceed 80 million parameters [@ast; @vit]. Three such models cannot run "
     "together on a clinic laptop without a server, and none of them is designed for missing inputs.",
     keep_next=True)
callout("Problem statement.", "There is no offline, low-cost diagnostic aid that tolerates missing inputs and "
        "helps frontline workers distinguish pneumonia, COPD and other respiratory abnormalities from normal "
        "findings, using whatever combination of lung sounds, chest radiographs and clinical signs is "
        "available at the visit.")
para("As a research problem, two questions remain open. Ternary weights have so far been validated mainly "
     "on language and natural-image benchmarks [@bitnet158; @vit158], and combining separate single-modality "
     "datasets into a model that handles missing modalities has been identified as future work in unpaired "
     "multimodal learning [@unpaired]:", keep_next=True)
callout("Research questions.", "RQ1: Can ternary-weight encoders preserve diagnostic accuracy on clinical "
        "audio, chest radiographs and structured clinical data?\nRQ2: How should such encoders be fused when "
        "they are trained on disjoint datasets and inputs are missing at test time?")
h2("2.2 Who Needs It")
bullets([
    "Frontline health workers at the more than 5,400 BHUs and the RHCs of Pakistan [@pes2025], who make "
    "triage and referral decisions without specialist support.",
    "About 148 million rural residents [@pbs2023], who would benefit from earlier recognition of serious "
    "illness and fewer unnecessary journeys to district hospitals.",
    "Provincial health departments and non-governmental programmes, which could add a low-cost offline tool "
    "to existing digital health initiatives without paying for cloud services.",
    "Researchers in medical AI for low-resource settings and in low-bit neural networks, since the project "
    "evaluates ternary encoders outside language modelling, where most existing evidence comes from.",
])

# ---------------------------------------------------------------- 3
h1("3. LITERATURE REVIEW")
h2("3.1 Modality-Specific Diagnosis")
para("The ICBHI 2017 database is the standard public benchmark for lung sounds, with 920 recordings from 126 "
     "subjects and 6,898 annotated respiratory cycles [@icbhi]. Most methods convert the audio into log-Mel "
     "spectrograms and apply image models; Patch-Mix contrastive learning with the Audio Spectrogram "
     "Transformer reported an ICBHI score of 62.37 percent on the official 60/40 split, in which no patient "
     "appears in both the training and the test set [@ast; @patchmix], but such models are large and fix the "
     "time and frequency resolution in advance. Recent disease-level classifiers are heavier still: "
     "MFITN-E2NetGA fuses MFCC, Mel-spectrogram and cochleogram features with a transformer before an enhanced "
     "EfficientNetV2 classifier [@mfitn], and Han et al. separate heart sounds with non-negative matrix "
     "factorisation before a convolutional recurrent network [@nmfcrnn]. Both report disease-level accuracy "
     "above 96 percent, but such figures are not comparable with the official benchmark. Han et al., for "
     "example, split their data by recording, so recordings of the same subject can appear in both training "
     "and test sets, and they name subject-independent evaluation and compression for digital stethoscopes "
     "and edge devices as future work [@nmfcrnn]. This project therefore uses patient-level splits, reports "
     "the official ICBHI score, and compares against results obtained on the official split. As an "
     "alternative to fixed spectrograms, SincNet learns band-pass filters directly "
     "from the raw waveform with two parameters per filter [@sincnet], and selective state-space models such "
     "as Mamba and Mamba-3 model long sequences in linear time [@mamba; @mamba3].")
para("For chest radiographs, NIH ChestX-ray14 with 112,120 images [@cxr14] and the paediatric dataset of "
     "Kermany et al. with 5,856 images [@kermany] support models such as CheXNet [@chexnet]. ViT-1.58b showed "
     "that vision transformers with ternary weights and 8-bit activations stay close to full precision on "
     "ImageNet-1k [@vit158], and BitMedViT reported 86 percent accuracy on MedMNIST with a 43-fold smaller "
     "model [@bitmedvit]. Neither combines radiographs with other clinical inputs.")
para("For clinical text, Bio_ClinicalBERT is the usual starting point [@clinicalbert], and the Meerkat models "
     "showed that 7- to 8-billion-parameter models trained on medical textbooks outperform larger open models "
     "on medical questions [@meerkat], although they still need several gigabytes of memory. At a rural "
     "facility, however, the text input is a short structured record of vital signs and danger signs, as in "
     "the WHO IMCI guidelines [@imci] and the TIMCI study of pulse oximetry and decision support in primary "
     "care [@timci].")
h2("3.2 Low-Bit Quantization")
para("Extreme quantization relies on quantization-aware training with the straight-through estimator "
     "[@ste]. TernaryBERT showed that distillation-aware training keeps a ternary BERT model close to its "
     "full-precision accuracy [@ternarybert]. BitNet b1.58 uses ternary weights scaled by their mean absolute value together with 8-bit "
     "activations. At 3 billion parameters it matched a full-precision LLaMA model while running 2.71 times "
     "faster with 3.55 times less memory, and its authors estimate a 71.4-fold reduction in the energy of "
     "matrix multiplication [@bitnet158]. The bitnet.cpp kernels reported speed-ups of 1.37 to 5.07 times on "
     "ARM and 2.37 to 6.17 times on x86 CPUs [@bitnetcpp], and Bi-Mamba showed that Mamba models tolerate "
     "low-bit projections when the state-space parameters keep higher precision [@bimamba].")
h2("3.3 Multimodal Fusion with Missing Modalities")
para("Multimodal medical AI combines complementary sources of evidence [@acosta], but many methods assume "
     "complete inputs and degrade when a modality is missing [@mlmm]. Common remedies include modality "
     "dropout during training [@moddrop] and set-based architectures that accept a variable number of inputs "
     "[@deepsets], and patient representations have been learned from clinical data in which both "
     "modalities and labels are missing [@muse]. Learning without paired data is a more recent direction. "
     "Gupta et al. showed that sharing weights across modalities lets unpaired data from one modality improve "
     "the representation of another, and named the combination of separate single-modality datasets with "
     "missing modalities as future work [@unpaired]; Kim and Kim start from separately pre-trained unimodal "
     "models and predict the embedding of a missing modality at inference [@kimkim]. In the present setting "
     "the public audio, radiograph and text datasets come from different patients, so no training example "
     "contains all three modalities.")
para("For respiratory health, RespLLM combines respiratory audio with demographics, medical history and "
     "symptoms inside a multimodal large language model [@respllm], and MultiSense-Pneumo combines cough "
     "audio, speech, a symptom questionnaire and chest radiographs for laptop-class hardware, using fusion "
     "weights set by hand [@multisense]. Neither combines lung auscultation, chest radiographs and structured "
     "clinical signs in a compact model with learned, availability-aware fusion.")
h2("3.4 Research Gap")
para(f"Table {next_num('Table')} summarises the main approaches and the gap addressed by this project. Each "
     "component has been studied on its own, but not in combination and not for respiratory triage under "
     "the constraints of rural primary care.", keep_next=True)
caption("Table", "Existing approaches and the gap addressed by this project", keep_next=True)
table(["Area", "Representative work", "Limitation for rural edge use", "Direction in this project"], [
    ["Lung sound classification", "Log-Mel CNNs, AST, Patch-Mix; multi-representation pipelines "
     "[@ast; @patchmix; @mfitn; @nmfcrnn]",
     "Large full-precision models; fixed spectrogram front end; high accuracy often reported on "
     "recording-level splits",
     "Raw-waveform SincNet with ternary CNN and state-space model"],
    ["Chest radiographs", "CheXNet; ViT-1.58b, BitMedViT [@chexnet; @vit158; @bitmedvit]",
     "Single modality; quantized models not combined with other inputs",
     "Ternary ViT used as one branch of a multimodal system"],
    ["Clinical text", "Bio_ClinicalBERT, Meerkat [@clinicalbert; @meerkat]",
     "110 million to 8 billion parameters; designed for free text",
     "Six-layer ternary encoder for structured triage data"],
    ["Low-bit networks", "BitNet b1.58, TernaryBERT, bitnet.cpp, Bi-Mamba "
     "[@bitnet158; @ternarybert; @bitnetcpp; @bimamba]",
     "Evaluated mainly on language and natural images",
     "Applied to clinical audio, radiographs and structured data"],
    ["Multimodal fusion", "Concatenation, modality dropout, unpaired learning [@mlmm; @moddrop; @unpaired]",
     "Assumes complete or patient-paired data; unpaired learning leaves missing modalities to future work",
     "Availability-aware set fusion trained on unpaired datasets"],
    ["Multimodal respiratory AI", "RespLLM, MultiSense-Pneumo [@respllm; @multisense]",
     "Large language model without radiographs, or cough audio with fixed fusion weights",
     "Auscultation, radiographs and clinical signs in one ternary model with learned reliability weights"],
], [1.15, 1.6, 1.6, 1.65], size=10)

# ---------------------------------------------------------------- 4
h1("4. PROJECT OVERVIEW AND GOAL")
h2("4.1 Goal and Objectives")
para("The goal of the project is to design, implement and evaluate an offline respiratory triage system that "
     "combines up to three clinical inputs using ternary-weight neural networks. The objectives are:",
     keep_next=True)
numbered([
    "To build three encoders, for stethoscope audio, chest radiographs and clinical checklists, with ternary "
    "weights and 8-bit activations.",
    "To align the three encoders in a shared four-class representation space using only unpaired public "
    "datasets.",
    "To develop a fusion module that gives a valid prediction for all seven combinations of available "
    "inputs.",
    "To deliver an offline application for a CPU-only laptop and evaluate it against the baselines and "
    "targets in Section 4.4.",
])
h2("4.2 Proposed Solution and Value Proposition")
para("The final output is software, delivered with its source code and trained model files, that runs "
     "entirely on a laptop without a network connection. A health worker enters whatever is available for "
     "the patient: an electronic stethoscope recording, a digital chest radiograph and a short checklist of "
     "age group, vital signs and symptoms. The system returns probabilities for four classes (normal, "
     "pneumonia, COPD and other respiratory abnormality), a confidence score, the prediction of each "
     "available modality, and a warning when the modalities disagree. It is packaged as an installable "
     "offline application. The hardware is a commodity CPU-only laptop, an electronic stethoscope and a pulse "
     "oximeter; GPUs are used only for training.")
para("The value of the solution lies in four properties. It runs offline, so no patient data leaves the "
     "clinic. Its encoders are stored in ternary form, which makes the model more than ten times smaller than "
     "its full-precision equivalent. It accepts incomplete inputs by design. Finally, it shows the evidence "
     "behind each prediction instead of a single unexplained label.")
h2("4.3 Scope")
para("Within the scope of the project:", keep_next=True, after=2)
bullets([
    "Four target classes and three input modalities, with ternary weights and 8-bit activations in the "
    "encoders.",
    "Offline inference on commodity laptops, evaluated on public, de-identified datasets.",
    "Structured outputs only: class probabilities, confidence and per-modality evidence.",
])
para("Outside the scope of the project:", keep_next=True, after=2)
bullets([
    "Microcontrollers and other devices with less than about 2 MB of RAM.",
    "Free-text generation of diagnoses or treatment advice, which would add hallucination risk.",
    "Collection of new patient data and clinical trials. The system supports clinical judgement and does "
    "not replace it.",
])
h2("4.4 Baselines and Measurable Targets")
para(f"The system is compared with the baselines in Table {next_num('Table')}, all trained and tested on the "
     f"same patient-level splits, and success is judged against the thresholds in Table "
     f"{next_num('Table') + 1}.", keep_next=True)
caption("Table", "Baseline systems used for comparison", keep_next=True)
table(["Aspect", "Baseline", "Purpose of the comparison"], [
    ["Numerical precision", "The same architecture in 32-bit floating point (teacher), and 8-bit "
     "post-training quantization of it", "Measures the accuracy lost through ternary quantization"],
    ["Audio", "Log-Mel spectrogram with ResNet-18 [@resnet]; published AST and Patch-Mix results "
              "[@ast; @patchmix]", "Raw-waveform design against spectrogram models"],
    ["Chest radiographs", "Full-precision ResNet-18 and DenseNet-121 [@resnet; @chexnet]",
     "Ternary ViT against standard convolutional networks"],
    ["Clinical data", "Fine-tuned Bio_ClinicalBERT [@clinicalbert]; XGBoost on the same triage fields "
                      "[@xgboost]", "Large clinical model and strong tabular method"],
    ["Fusion", "Concatenation with zero imputation; averaging of the available predictions",
     "Common strategies for missing data"],
], [1.25, 2.55, 2.2], size=10)
caption("Table", "Measurable targets and success thresholds", keep_next=True)
table(["Objective", "Metric", "Reference point", "Success threshold"], [
    ["Model size", "Size on disk of the deployable model", f"Same architecture in FP32 ({mb(TOTAL_FP32)})",
     "Under 4 MB and at least ten times smaller than FP32"],
    ["Accuracy retention", "Macro-F1 of each branch on its test split", "FP32 version of the branch",
     "Drop of no more than 5 percentage points"],
    ["Clinical safety", "Sensitivity for pneumonia", "FP32 version of the branch",
     "Drop of no more than 3 percentage points"],
    ["Audio benchmark", "ICBHI score on the official split", "FP32 audio model; published results "
     "[@patchmix]", "Within 5 points of the FP32 audio model"],
    ["Missing inputs", "Macro-F1 for each of the seven input combinations",
     "Zero-imputation concatenation; best single branch",
     "Better than concatenation in all six incomplete combinations and never worse than the best available "
     "branch"],
    ["Latency", "Inference time per patient", "Not applicable", "Under 500 ms on a CPU-only laptop"],
], [1.2, 1.55, 1.55, 1.7], size=10)
h2("4.5 Alignment with the UN Sustainable Development Goals")
para(f"The project contributes to the Sustainable Development Goals listed in Table {next_num('Table')}.",
     keep_next=True)
caption("Table", "Alignment with the UN Sustainable Development Goals", keep_next=True)
table(["Goal", "Relevant target", "Contribution of the project"], [
    ["SDG 3: Good Health and Well-being", "3.2 End preventable deaths of children under five; 3.8 Universal "
     "health coverage", "Supports earlier recognition and referral of pneumonia and COPD in primary care"],
    ["SDG 9: Industry, Innovation and Infrastructure", "9.5 Enhance scientific research and technological "
     "capability", "Develops low-bit multimodal models that run without cloud infrastructure"],
    ["SDG 10: Reduced Inequalities", "Reduction of inequality of access to services",
     "Brings a diagnostic aid to rural facilities that lack specialists and imaging"],
], [1.7, 2.0, 2.3], size=10)

# ---------------------------------------------------------------- 5
h1("5. PROJECT DEVELOPMENT METHODOLOGY AND ARCHITECTURE")
para(f"The system consists of three modality encoders, an integration layer and a prediction head "
     f"(Figure {next_num('Figure')}). Each encoder turns one raw input into a 256-dimensional embedding. The "
     "integration layer aligns the embeddings, determines which inputs are present and how far each can be "
     "trusted, and fuses them; the prediction head gives the final output. The work is divided into the "
     f"modules listed in Table {next_num('Table')}.", keep_next=True)
figure(os.path.join(HERE, "fig1_architecture.png"), 5.0,
       "High-level architecture of the proposed Ternary-Diagnostic system")
caption("Table", "Project modules and deliverables", keep_next=True)
table(["Module", "Deliverable"], [
    ["M0: Data and label ontology", "Curated datasets, patient-level splits and label mapping"],
    ["M1: Audio encoder", "Full-precision and ternary audio encoders"],
    ["M2: Chest radiograph encoder", "Full-precision and ternary image encoders"],
    ["M3: Clinical text encoder", "Clinical tokenizer, teacher model and ternary text encoder"],
    ["M4: Integration and fusion", "Shared space, reliability heads and fusion module"],
    ["M5: Application and evaluation", "Offline demonstration application and evaluation report"],
], [2.2, 3.8], size=10, keep_all=True)

h2("5.1 Datasets and Label Ontology")
para(f"All work uses the public, de-identified datasets in Table {next_num('Table')}; no new patient data is "
     "collected.", keep_next=True)
caption("Table", "Datasets used in the project", keep_next=True)
table(["Modality", "Dataset", "Content", "Access"], [
    ["Audio", "ICBHI 2017 [@icbhi]", "920 recordings from 126 subjects; eight diagnoses", "Open download"],
    ["Audio", "KAUH lung sounds [@kauh]", "Recordings from 112 adults: healthy and seven conditions",
     "Open (Mendeley Data)"],
    ["Radiograph", "NIH ChestX-ray14 [@cxr14]", "112,120 frontal images from 30,805 patients; 14 findings",
     "Open download"],
    ["Radiograph", "Paediatric CXR [@kermany]", "5,856 images: normal, bacterial and viral pneumonia",
     "Open download"],
    ["Clinical data", "MIMIC-IV-ED v2.2 [@mimiced]", "Over 400,000 emergency visits with triage vital signs, "
     "chief complaint and ICD codes", "Credentialed (PhysioNet)"],
], [1.0, 1.55, 2.35, 1.1], size=10)
para("The datasets label patients in different ways: ICBHI and KAUH give a diagnosis per subject, "
     "ChestX-ray14 gives findings extracted from reports, and MIMIC-IV-ED gives ICD discharge codes. Each "
     "label is therefore mapped to four common classes: normal, pneumonia (including other acute lower "
     "respiratory infection), COPD (including emphysema), and other respiratory abnormality such as asthma or "
     "bronchitis, so that every class is represented in every modality. Splits are made at patient level, "
     "and results are reported per dataset because the populations differ in age. Access to MIMIC-IV-ED "
     "requires PhysioNet credentialing, and its open demo subset will be used until access is granted.")

h2("5.2 Modality Encoders")
para("All encoders use the BitLinear scheme of BitNet b1.58 [@bitnet158]. For a weight matrix *W* with "
     "*n* × *m* entries, the weights are divided by their mean absolute value *γ* and rounded to the nearest "
     "value in {−1, 0, +1} (Equation 1), and the activations entering each layer are quantized to 8-bit "
     "integers using their largest absolute value (Equation 2). Matrix products then need only integer "
     "additions and subtractions, followed by a single rescaling.", keep_next=True)
equation("*γ* = (1/*nm*) Σ_{i,j} |*W*_{ij}|,      *W̃* = RoundClip(*W* / (*γ* + *ε*), −1, 1)")
equation("*x̃* = Clip(Round(127 · *x* / max|*x*|), −128, 127)")
para("Training uses the straight-through estimator with a full-precision copy of the weights [@ste]. After "
     "training only the ternary values are kept, stored at 2 bits each. A few layers that hold few parameters "
     "but strongly "
     "affect accuracy, such as normalisation, embeddings and the integration layer, stay at 8-bit or 16-bit "
     "precision [@vit158; @bimamba]. Each encoder also has its own classifier, so that it can give a "
     "prediction when it is the only input available.")
para("*Audio encoder.* Recordings are resampled to 16 kHz and cut into 5-second windows. A SincNet layer with "
     "80 learnable band-pass filters [@sincnet] is followed by three ternary residual 1D convolution blocks "
     "that detect short events such as crackles and reduce each window to 1,000 steps. Four bidirectional "
     "state-space blocks following Mamba-3 [@mamba3] model the breathing cycle, and attentive statistical "
     "pooling produces the audio embedding.")
para("*Chest radiograph encoder.* Radiographs are standardised with CLAHE [@clahe] and resized to 224 × 224 "
     "pixels. A vision transformer with 16 × 16 patches, 8 blocks, 192 dimensions and 3 heads uses ternary "
     "attention and MLP weights as in ViT-1.58b [@vit158], and is trained by distillation from a "
     "full-precision teacher pre-trained on ChestX-ray14, following the approach of BitMedViT [@bitmedvit].")
para("*Clinical text encoder.* Each triage record is converted into at most 16 tokens from a 32-token "
     "vocabulary covering age group, sex, banded vital signs (respiratory rate, oxygen saturation, "
     "temperature, heart rate and blood pressure) and key complaints such as cough, shortness of breath and "
     "fever. The variables follow WHO IMCI and TIMCI [@imci; @timci], with adult thresholds because "
     "MIMIC-IV-ED contains adult visits. A six-layer ternary transformer with 256 dimensions and 4 heads, "
     "followed by masked mean pooling, produces the text embedding. It is distilled from a fine-tuned "
     "Bio_ClinicalBERT teacher using soft labels and matching of pooled layer representations "
     f"[@hinton; @tinybert], and occupies about {TEXT_MB:.2f} MB.")

h2("5.3 Multimodal Integration and Fusion")
para("Each embedding passes through its own projector and a shared adapter into a common 256-dimensional "
     "space. Because the datasets do not share patients, training never creates artificial patients. It "
     "alternates single-modality batches and draws samples of the same class from all modalities towards a "
     "shared class prototype [@protonet], so that alignment takes place at the level of classes.")
para("At inference an availability mask records which of the seven possible input combinations is present, "
     "and missing inputs are left out rather than replaced by zeros. A small reliability head scores each "
     "available input from its embedding, its prediction entropy and simple quality measures, and the fused "
     "embedding is the reliability-weighted average of the available embeddings, which accepts one, two or "
     "three inputs [@deepsets]. The final prediction also takes into account the calibrated predictions of "
     "the individual branches [@guo], and a conflict warning is raised when branches disagree strongly. The "
     "fusion weights are trained on class-consistent pseudo-sets formed from different patients with "
     "modality dropout [@moddrop]. Since these are not real multimodal records, this limitation will be "
     "stated with all fused results.")

h2("5.4 Training and Evaluation Strategy")
para("Training proceeds in five phases: full-precision teachers and baselines for each modality; ternary "
     "students trained by quantization-aware training and distillation; shared alignment; calibration and "
     "reliability estimation; and fusion training followed by a short final quantization-aware fine-tuning. "
     f"Computed from the implemented architecture, the deployable model occupies {mb(TOTAL_DEP)}, compared "
     f"with {mb(TOTAL_FP32)} for the same architecture in 32-bit floating point, a reduction of "
     f"{RATIO:.1f} times.")
para("Each branch is evaluated on the held-out test split of its own dataset using macro-F1, per-class "
     "sensitivity and specificity, and AUROC; the audio branch also reports the ICBHI score for comparison "
     "with published work [@icbhi]. The fused system is evaluated separately for each of the seven input "
     "combinations, latency is measured on a CPU-only laptop, and all experiments are repeated with three "
     "random seeds.")

h2("5.5 Tools and Technologies")
para("The system is implemented in Python with PyTorch [@pytorch], which supports custom ternary layers and "
     "runs on Windows and on CPUs; the state-space blocks are written in plain PyTorch to avoid custom GPU "
     "kernels. torchaudio, torchvision and OpenCV handle preprocessing, Hugging Face Transformers provides "
     "the Bio_ClinicalBERT teacher, pandas, scikit-learn and XGBoost support data handling and baselines, "
     "Gradio or Streamlit provides the offline interface, and Git with GitHub is used for version control.")

h2("5.6 Ethical Considerations and AI Compliance")
bullets([
    "Only public, de-identified datasets are used, and MIMIC-IV-ED is used under the PhysioNet data use "
    "agreement.",
    "All processing takes place on the local device, so no patient data is transmitted.",
    "The system is decision support: every output is intended for review by a health worker, in line with "
    "the WHO guidance on the ethics and governance of AI for health [@who_ethics].",
    "Class imbalance and differences between datasets are handled with class-balanced training and "
    "per-class, per-dataset reporting.",
])

h2("5.7 Risks and Mitigation")
para(f"The main technical risks and the planned responses are listed in Table {next_num('Table')}.",
     keep_next=True)
caption("Table", "Technical risks and mitigation", keep_next=True)
table(["Risk", "Impact", "Mitigation"], [
    ["Small audio datasets lead to overfitting", "High",
     "Augmentation, merging with KAUH and patient-level splits"],
    ["Ternary training is unstable or loses accuracy", "High",
     "Distillation from full-precision teachers and a gradual switch to ternary weights"],
    ["Mamba-3 blocks are difficult to quantize", "Medium", "Fall back to the original Mamba block"],
    ["No patient-paired multimodal data", "Medium",
     "Class-level alignment and fallback to calibrated unimodal predictions"],
    ["Delay in PhysioNet access", "Low", "Early ethics course and development on the open demo subset"],
], [2.3, 0.7, 3.0], size=10, aligns=[L, C, L])

# ---------------------------------------------------------------- 6
h1("6. PROJECT MILESTONES AND DELIVERABLES")
para("The schedule follows the stage gates of the FYDP SOP: the G1 Proposal Defense in Weeks 3 to 4 of "
     "Semester 7, the G2 evaluation of the minimum viable solution and documentation at the end of "
     "Semester 7 and start of Semester 8, the G3 Industrial Evaluation in Week 12 of Semester 8, and the G4 "
     "Complete Project Defense in Week 16 of Semester 8. Progress reports are submitted on TMS every 30 days. "
     "The minimum viable solution consists of the three quantized encoders, each giving its own diagnosis, "
     f"combined by averaging and running offline in a local interface. The milestones are listed in Table "
     f"{next_num('Table')} and the schedule in Table {next_num('Table') + 1}.", keep_next=True)
caption("Table", "Project milestones and deliverables", keep_next=True)
table(["No.", "Period", "Deliverables", "Evaluation"], [
    ["M1", "Sem 7, Weeks 1–4", "Proposal, dataset access and label ontology", "G1 Proposal Defense"],
    ["M2", "Sem 7, Weeks 5–12", "Full-precision teachers and baselines; ternary encoders",
     "Monthly TMS reports"],
    ["M3", "Sem 7, Weeks 13–17", "Minimum viable solution; SRS, SDS and test plan; GitHub repository",
     "G2 submission and evaluation"],
    ["M4", "Sem 8, Weeks 1–8", "Shared alignment, reliability heads and availability-aware fusion",
     "Monthly TMS reports"],
    ["M5", "Sem 8, Weeks 9–11", "Evaluation, CPU benchmarking and offline application",
     "Monthly TMS reports"],
    ["M6", "Sem 8, Week 12", "Demonstration to industry evaluators", "G3 Industrial Evaluation"],
    ["M7", "Sem 8, Weeks 13–16", "Final report and reproducibility guide", "G4 Complete Project Defense"],
], [0.5, 1.35, 2.75, 1.4], size=10, aligns=[C, L, L, L])

caption("Table", "Gantt chart of project activities", keep_next=True)
note = para("Coloured cells show the planned period of each activity by phase: planning (blue), model "
            "development (green), integration, evaluation and application (orange), documentation (gold) and "
            "progress reporting (grey). G1 to G4 mark the gate evaluations defined in the FYDP SOP.", size=10, spacing=1.0, after=6, align=C, keep_next=True, italic=True)
periods =["W1–4", "W5–8", "W9–12", "W13–17", "W1–4", "W5–8", "W9–12", "W13–16"]
activities = [
    ("Literature review and proposal", [0]),
    ("Dataset access and label ontology", [0, 1]),
    ("Full-precision teachers and baselines", [1, 2]),
    ("Ternary encoders (QAT and distillation)", [2, 3]),
    ("MVS, SRS, SDS and test plan", [3]),
    ("Alignment, reliability heads and fusion", [4, 5, 6]),
    ("Evaluation and CPU benchmarking", [6, 7]),
    ("Offline application interface", [3, 6]),
    ("Final report and defense preparation", [7]),
    ("Monthly progress reports on TMS", list(range(8))),
]
gates = {0: "G1", 3: "G2", 4: "G2", 6: "G3", 7: "G4"}
PHASE_COLOURS = {"planning": "2E75B6", "development": "70AD47", "integration": "ED7D31",
                 "documentation": "FFC000", "reporting": "A6A6A6"}
GATE_FILL = "FFE699"
GANTT_COLOURS = {
    "Literature review and proposal": PHASE_COLOURS["planning"],
    "Dataset access and label ontology": PHASE_COLOURS["planning"],
    "Full-precision teachers and baselines": PHASE_COLOURS["development"],
    "Ternary encoders (QAT and distillation)": PHASE_COLOURS["development"],
    "MVS, SRS, SDS and test plan": PHASE_COLOURS["documentation"],
    "Alignment, reliability heads and fusion": PHASE_COLOURS["integration"],
    "Evaluation and CPU benchmarking": PHASE_COLOURS["integration"],
    "Offline application interface": PHASE_COLOURS["integration"],
    "Final report and defense preparation": PHASE_COLOURS["documentation"],
    "Monthly progress reports on TMS": PHASE_COLOURS["reporting"],
}
g = doc.add_table(rows=2, cols=9)
g.style = doc.styles["Table Grid"]
g.alignment = WD_TABLE_ALIGNMENT.CENTER
g.autofit = False
top = g.rows[0].cells
top[0].merge(g.rows[1].cells[0])
cell_text(g.rows[0].cells[0], "Activity", bold=True, size=9.5, align=C, keep_next=True)
cell_text(top[1].merge(top[4]), "FYDP-I (Semester 7)", bold=True, size=9.5, align=C, keep_next=True)
cell_text(top[5].merge(top[8]), "FYDP-II (Semester 8)", bold=True, size=9.5, align=C, keep_next=True)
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
                shade(cells[k + 1], GANTT_COLOURS[name])
    row_props(g.rows[-1])
set_widths(g, [2.4] + [0.45] * 8)
table_borders(g, top=(12, "000000"), bottom=(12, "000000"), inside_h=(4, "A6A6A6"),
              left=(4, "A6A6A6"), right=(4, "A6A6A6"), inside_v=(4, "A6A6A6"))
table_cell_margins(g, top=30, bottom=30, left=60, right=60)
for ri in (0, 1):
    for c in g.rows[ri].cells:
        shade(c, "E7E6E6")
for k, c in enumerate(g.rows[-1].cells):
    shade(c, GATE_FILL if (k - 1) in gates else "F2F2F2")
sp = doc.add_paragraph()
sp.paragraph_format.space_after = Pt(4)
sp.paragraph_format.line_spacing = 1.0
TEX.gantt(periods, activities, gates, ("FYDP-I (Semester 7)", "FYDP-II (Semester 8)"), GANTT_COLOURS,
          GATE_FILL)

# ---------------------------------------------------------------- 7
h1("7. WORK DIVISION")
para("Each member owns one modality branch from data preparation to its quantized encoder, while the "
     "integration layer, evaluation and application are shared. Each member also reviews the code of the "
     "other two branches so that the whole team understands the complete code base. The division is shown "
     f"in Table {next_num('Table')}.", keep_next=True)
caption("Table", "Division of work among group members", keep_next=True)
table(["Member (Reg. No.)", "Responsibility", "Main tasks"], [
    ["Malik Muhammad Hassaan\n(460233)", "Chest radiograph branch",
     "• Radiograph preprocessing and CLAHE\n• Full-precision teacher and ternary vision transformer\n"
     "• Radiograph baselines and image quality features"],
    ["Furqan Ahmad Basra\n(462974)", "Audio branch",
     "• Waveform preprocessing and augmentation\n• SincNet, ternary 1D CNN and state-space blocks\n"
     "• Spectrogram baselines and ICBHI evaluation"],
    ["Ahmed Ibrahim\n(464503)", "Clinical text branch",
     "• MIMIC-IV-ED cohort and clinical tokenizer\n• Bio_ClinicalBERT teacher and ternary student\n"
     "• XGBoost and Bio_ClinicalBERT baselines"],
    ["All members", "Shared modules",
     "• Label ontology, shared space and fusion module\n• Offline application and CPU benchmarking\n"
     "• SRS, SDS, test plan and final report"],
], [1.7, 1.3, 3.0], size=10)

# ---------------------------------------------------------------- 8
h1("8. COSTING")
para("Development uses hardware already owned by the group, open-source software and datasets that are free "
     "for research use. The cost of the final product is given as the indicative cost of equipping one "
     "clinic; these prices are estimates and will be confirmed before any purchase. Both are shown in Table "
     f"{next_num('Table')}.", keep_next=True)
caption("Table", "Estimated development cost and indicative cost of one deployment unit", keep_next=True)
table(["Item", "Description", "Estimated cost (PKR)"], [
    ["A. Development", "", ""],
    ["Hardware and software", "Team laptops (already owned) and open-source tools", "0"],
    ["Datasets", "Public research datasets", "0"],
    ["Cloud GPU (contingency)", "Google Colab Pro for up to four months", "12,000"],
    ["Documentation", "Printing, binding and open-house poster", "8,000"],
    ["Subtotal A", "", "20,000"],
    ["B. One deployment unit (indicative)", "", ""],
    ["Laptop", "CPU-only, Intel Core i5 class, 8 GB RAM, or an existing clinic computer",
     "110,000 – 160,000"],
    ["Electronic stethoscope", "Entry-level digital stethoscope with recording support", "60,000 – 120,000"],
    ["Pulse oximeter", "Fingertip pulse oximeter", "3,000 – 6,000"],
    ["Subtotal B", "Per clinic; 63,000 – 126,000 if a computer is already available", "173,000 – 286,000"],
], [1.75, 3.0, 1.25], size=10, aligns=[L, L, R], bold_rows=(0, 5, 6, 10))

# ---------------------------------------------------------------- 9
_docx["h1"]("9. REFERENCES")  # the LaTeX template writes its own heading
for n, key in enumerate(CITED, start=1):
    p = doc.add_paragraph()
    add_bookmark(p, f"ref_{n}")
    pf = p.paragraph_format
    pf.left_indent = Inches(0.45)
    pf.first_line_indent = Inches(-0.45)
    pf.tab_stops.add_tab_stop(Inches(0.45))
    pf.line_spacing = 1.0
    pf.space_after = Pt(6)
    p.alignment = L
    add_rich(p, f"[{n}]\t" + REFS[key].replace("'", "’"), size=11)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("saved:", OUT)
write_tex()
print(f"references cited: {len(CITED)}  figures: {COUNTERS['Figure']}  tables: {COUNTERS['Table']}")
