"""Builds Key_Papers_Summary.docx: one section per paper with its details, aim, main-block architecture
diagram, results and limitations. Every number below was checked against the paper itself (arXiv full
text, publisher record or open-access PDF)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "Key_Papers_Summary_and_Architectures.docx")
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

COLOURS = {"input": "#E7E6E6", "pre": "#DDEBF7", "model": "#E2EFDA", "train": "#FFF2CC", "out": "#FCE4D6"}

# ================================================================= diagrams


def _box(ax, x, y, w, h, title, sub, kind):
    import textwrap

    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=COLOURS[kind], ec="#404040", lw=1.0))
    title = "\n".join(textwrap.wrap(title, 22))
    sub = "\n".join(textwrap.wrap(sub, 26)) if sub else ""
    ax.text(x + w / 2, y + h * (0.68 if sub else 0.5), title, ha="center", va="center", fontsize=8.4,
            fontweight="bold", linespacing=1.1)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=7.0, color="#262626",
                linespacing=1.1)


def _arrow(ax, x1, y1, x2, y2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, lw=1.1,
                                 color="#404040", linestyle=ls, shrinkA=0, shrinkB=0))


def flow(name, blocks, per_row=4, side=None, legend=True):
    """blocks: list of (title, subtitle, kind). Rows run left to right; the last block of a row
    connects down to the first block of the next row. side: optional (index, title, subtitle, kind)
    drawn below block `index` and connected with a dashed arrow (training-only parts)."""
    rows = [blocks[i:i + per_row] for i in range(0, len(blocks), per_row)]
    w, h, gx, gy = 2.05, 1.05, 0.5, 0.6
    width = per_row * w + (per_row - 1) * gx
    extra = 1.25 if side else 0.0
    height = len(rows) * h + (len(rows) - 1) * gy + extra + (0.45 if legend else 0)
    fig, ax = plt.subplots(figsize=(width * 0.92, height * 0.92))
    ax.set_xlim(-0.1, width + 0.1)
    ax.set_ylim(-0.1 - extra - (0.45 if legend else 0), len(rows) * h + (len(rows) - 1) * gy + 0.1)
    ax.axis("off")
    pos = []
    for r, row in enumerate(rows):
        y = (len(rows) - 1 - r) * (h + gy)
        for c, (title, sub, kind) in enumerate(row):
            x = c * (w + gx)
            _box(ax, x, y, w, h, title, sub, kind)
            pos.append((x, y))
            if c > 0:
                _arrow(ax, x - gx, y + h / 2, x, y + h / 2)
        if r > 0:
            px, py = pos[sum(len(rr) for rr in rows[:r]) - 1]
            nx, ny = pos[sum(len(rr) for rr in rows[:r])]
            mid = py - gy / 2
            ax.plot([px + w / 2, px + w / 2, nx + w / 2], [py, mid, mid], color="#404040", lw=1.1)
            _arrow(ax, nx + w / 2, mid, nx + w / 2, ny + h)
    if side:
        idx, title, sub, kind = side
        bx, by = pos[idx]
        sy = -extra + 0.1
        _box(ax, bx, sy, w, h * 0.9, title, sub, kind)
        _arrow(ax, bx + w / 2, by, bx + w / 2, sy + h * 0.9, ls="--")
    if legend:
        items = [("input", "Input / data"), ("pre", "Pre-processing"), ("model", "Model"),
                 ("train", "Training only"), ("out", "Output")]
        ly = ax.get_ylim()[0] + 0.12
        for k, (kind, label) in enumerate(items):
            lx = k * (width / 5)
            ax.add_patch(FancyBboxPatch((lx, ly), 0.22, 0.2, boxstyle="square,pad=0", fc=COLOURS[kind],
                                        ec="#404040", lw=0.6))
            ax.text(lx + 0.3, ly + 0.1, label, va="center", fontsize=7.2)
    path = os.path.join(FIG, name + ".png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def taxonomy(name):
    """Taxonomy of Wu et al. (Figure 2 of the survey), redrawn."""
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.set_xlim(0, 10.9)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    _box(ax, 3.55, 5.25, 3.8, 0.75, "Multimodal learning with missing modality (MLMM)", "", "input")
    groups = [
        (0.2, "Data processing aspect", [
            ("Modality imputation", ["Modality composition", "Modality generation"]),
            ("Representation-focused", ["Coordinated representation", "Representation composition",
                                        "Representation generation"]),
        ], "pre"),
        (5.55, "Strategy design aspect", [
            ("Architecture-focused", ["Attention-based", "Distillation-based", "Graph-learning-based",
                                      "Multimodal LLMs"]),
            ("Model combinations", ["Ensemble", "Dedicated training", "Discrete scheduler"]),
        ], "model"),
    ]
    for gx, gname, subs, kind in groups:
        _box(ax, gx + 0.75, 4.05, 3.6, 0.7, gname, "", kind)
        _arrow(ax, 5.45, 5.25, gx + 2.55, 4.75)
        for k, (sname, leaves) in enumerate(subs):
            sx = gx + k * 2.65
            _box(ax, sx, 2.85, 2.45, 0.75, sname, "", kind)
            _arrow(ax, gx + 2.55, 4.05, sx + 1.22, 3.6)
            for j, leaf in enumerate(leaves):
                ly = 2.15 - j * 0.55
                ax.text(sx + 0.15, ly, "• " + leaf, fontsize=7.6, va="center")
    path = os.path.join(FIG, name + ".png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


# ================================================================= paper content (all checked)
PAPERS = [
    {
        "key": "patchmix", "short": "Patch-Mix contrastive learning with AST (ICBHI benchmark)", "ref": "[7]",
        "title": "Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound "
                 "Classification",
        "authors": "S. Bae, J.-W. Kim, W.-Y. Cho, H. Baek, S. Son, B. Lee, C. Ha, K. Tae, S. Kim and S.-Y. Yun",
        "year": "2023", "venue": "Proc. Interspeech 2023", "link": "https://arxiv.org/abs/2305.14032",
        "aim": "That models pre-trained on large image and audio collections (ImageNet and AudioSet) transfer "
               "to lung-sound classification despite scarce medical data, and that mixing patches between "
               "samples (Patch-Mix) with a matching contrastive loss further improves the official ICBHI "
               "score.",
        "blocks": [("Respiratory cycle", "ICBHI 2017 recording", "input"),
                   ("Resample + fix length", "16 kHz, 8 s per cycle", "pre"),
                   ("Mel-spectrogram", "time × frequency image", "pre"),
                   ("Patch embedding", "split into patches", "model"),
                   ("Patch-Mix", "swap patches between samples", "train"),
                   ("AST encoder", "ViT, ImageNet + AudioSet pre-trained", "model"),
                   ("Classifier", "normal / crackle / wheeze / both", "out")],
        "fig_width": 5.2,
        "side": (5, "Patch-Mix contrastive loss", "projector on encoder output, training only", "train"),
        "results": [
            "Official ICBHI 4-class task (patient-wise 60/40 split): specificity 81.66%, sensitivity 43.07%, "
            "ICBHI score 62.37%, 4.08 points above the previous best.",
            "2-class evaluation: score 68.71%.",
            "Pre-training matters: ResNet-18 trained from scratch reached only a 50.41% score in their table.",
        ],
        "stated": ["The paper has no separate limitations section."],
        "ours": ["Large full-precision ViT-scale model that needs ImageNet and AudioSet pre-training and a GPU.",
                 "Sensitivity of 43% means most abnormal cycles are still missed.",
                 "Fixed spectrogram front end; audio only."],
        "use": "Official benchmark reference for our audio branch: we report the ICBHI score on the same "
               "split (Tables 2 and 3 of the proposal).",
    },
    {
        "key": "han", "short": "NMF-enhanced log-Mel spectrograms with a CRNN", "ref": "[17]",
        "title": "Respiratory Disease Classification Using NMF-Enhanced Log-Mel Spectrograms and Convolutional "
                 "Recurrent Neural Networks",
        "authors": "B. Han, W. Quan, B. Matuszewski and D. Corbett",
        "year": "2026", "venue": "Sensors (MDPI), vol. 26, no. 13, Art. 4268", "link": "https://doi.org/10.3390/s26134268",
        "aim": "That suppressing heart sounds and noise with non-negative matrix factorisation (NMF) before the "
               "spectrogram, followed by a convolutional recurrent network, gives accurate and balanced "
               "classification of seven respiratory diseases.",
        "blocks": [("Lung recordings", "ICBHI 2017 + CWLS (KAUH)", "input"),
                   ("Signal preparation", "mono, 4 kHz, 50-1800 Hz band-pass", "pre"),
                   ("NMF enhancement", "lung/heart dictionaries from HLS-CMDS", "pre"),
                   ("Log-Mel spectrogram", "resized to 64 × 38", "pre"),
                   ("3 CNN blocks", "local spectro-temporal features", "model"),
                   ("2 BiGRU layers", "128 and 64 units per direction", "model"),
                   ("Attention pooling", "128-D disease representation", "model"),
                   ("Classifier", "7 diseases", "out")],
        "results": ["96.14 ± 0.50% accuracy and 94.05 ± 1.21% macro-F1 on the seven-class "
                    "ICBHI + CWLS cohort, the best of the models they compared."],
        "stated": ["Data were split at the recording level, so 'multiple recordings from the same subject may "
                   "still appear in different subsets'; strict subject-independent splitting is future work.",
                   "Future work: compression for 'resource-constrained devices, such as digital stethoscopes "
                   "and edge-computing platforms'."],
        "ours": ["Accuracy is disease-level on a recording-level split, so it is not comparable with the "
                 "official patient-independent ICBHI score.",
                 "Heavy multi-stage pipeline (NMF + CRNN) in full precision; audio only."],
        "use": "Motivation in Section 3.1: a recent heavy pipeline that names edge compression as future work. "
               "Not a numerical baseline.",
    },
    {
        "key": "chexnet", "short": "CheXNet (DenseNet-121 on ChestX-ray14)", "ref": "[6]",
        "title": "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning",
        "authors": "P. Rajpurkar, J. Irvin, K. Zhu, B. Yang, H. Mehta et al. (Stanford University)",
        "year": "2017", "venue": "arXiv preprint arXiv:1711.05225", "link": "https://arxiv.org/abs/1711.05225",
        "aim": "That a 121-layer convolutional network trained on ChestX-ray14 can detect pneumonia from "
               "frontal chest radiographs at a level exceeding practising radiologists.",
        "blocks": [("Frontal chest X-ray", "ChestX-ray14, >100,000 images", "input"),
                   ("Resize + normalise", "224 × 224, ImageNet statistics", "pre"),
                   ("DenseNet-121", "121 layers, ImageNet pre-trained", "model"),
                   ("Sigmoid output", "pneumonia probability (14 in the extension)", "out")],
        "results": ["F1 0.435 for pneumonia versus 0.387 for the average of four radiologists on 420 test "
                    "images, a statistically significant difference.",
                    "Extended to all 14 ChestX-ray14 findings with state-of-the-art results on each."],
        "stated": ["Only frontal radiographs were used, although up to 15% of accurate diagnoses require the "
                   "lateral view.",
                   "Neither the model nor the radiologists could use the patient history."],
        "ours": ["About 8.0 M parameters (31.9 MB) in FP32, image only, and trained and run on a GPU.",
                 "Labels of ChestX-ray14 are extracted from reports and therefore noisy."],
        "use": "DenseNet-121 is one of our radiograph baselines (Table 2).",
    },
    {
        "key": "resnet", "short": "Deep residual networks (ResNet)", "ref": "[38]",
        "title": "Deep Residual Learning for Image Recognition",
        "authors": "K. He, X. Zhang, S. Ren and J. Sun (Microsoft Research)",
        "year": "2016", "venue": "Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)",
        "link": "https://arxiv.org/abs/1512.03385",
        "aim": "That very deep networks become easy to optimise when layers learn a residual function added to "
               "an identity shortcut (y = F(x) + x), which removes the 'degradation' problem where deeper "
               "plain networks get worse.",
        "blocks": [("Image", "224 × 224", "input"),
                   ("Stem", "7x7 conv, 64, stride 2 + max pool", "model"),
                   ("4 residual stages", "64-128-256-512 channels, y = F(x) + x", "model"),
                   ("Global average pooling", "", "model"),
                   ("Fully connected + softmax", "class scores", "out")],
        "per_row": 5,
        "results": ["An ensemble of residual nets reached 3.57% top-5 error on ImageNet and won ILSVRC 2015 "
                    "classification.",
                    "Depths up to 152 layers; the 34-layer model needs 3.6 billion FLOPs, 18% of VGG-19.",
                    "Also won ImageNet detection and localisation and COCO detection and segmentation in 2015."],
        "stated": ["The paper has no separate limitations section."],
        "ours": ["ResNet-18 has 11.7 M parameters (46.8 MB) in full precision.",
                 "General-purpose image model; image only."],
        "use": "ResNet-18 is a baseline for radiographs and, on log-Mel spectrograms, for audio (Table 2).",
    },
    {
        "key": "vit", "short": "Vision Transformer (ViT)", "ref": "[13]",
        "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        "authors": "A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai et al. (Google Research)",
        "year": "2021", "venue": "Int. Conf. Learning Representations (ICLR)", "link": "https://arxiv.org/abs/2010.11929",
        "aim": "That a pure transformer applied directly to a sequence of image patches, without convolutions, "
               "matches or beats convolutional networks when pre-trained on enough data.",
        "blocks": [("Image", "", "input"),
                   ("Split into 16 × 16 patches", "linear patch embedding", "pre"),
                   ("+ class token + position embeddings", "", "model"),
                   ("Transformer encoder × L", "LayerNorm, multi-head attention, MLP", "model"),
                   ("MLP head on class token", "class scores", "out")],
        "per_row": 5,
        "results": ["Best model (pre-trained on JFT-300M): 88.55% on ImageNet, 90.72% ImageNet-ReaL, 94.55% "
                    "CIFAR-100 and 77.63% on the 19-task VTAB suite.",
                    "Sizes: ViT-Base 12 layers / 86 M parameters, ViT-Large 307 M, ViT-Huge 632 M."],
        "stated": ["Trained on mid-sized datasets such as ImageNet alone, ViT is a few points below comparable "
                   "ResNets because transformers 'lack some of the inductive biases' of CNNs; it needs large-"
                   "scale pre-training."],
        "ours": ["ViT-Base is 86.6 M parameters, about 346 MB in FP32, far beyond a clinic CPU budget."],
        "use": "The architecture behind our ternary radiograph encoder (via ViT-1.58b) and the example of a "
               "large full-precision model in Section 2.1.",
    },
    {
        "key": "clinicalbert", "short": "Clinical BERT (Bio_ClinicalBERT)", "ref": "[8]",
        "title": "Publicly Available Clinical BERT Embeddings",
        "authors": "E. Alsentzer, J. R. Murphy, W. Boag, W.-H. Weng, D. Jin, T. Naumann and M. B. A. McDermott",
        "year": "2019", "venue": "Proc. 2nd Clinical Natural Language Processing Workshop (at NAACL 2019)",
        "link": "https://arxiv.org/abs/1904.03323",
        "aim": "That BERT models further pre-trained on clinical notes outperform general and biomedical "
               "models on clinical language tasks, and to release them publicly (none existed before).",
        "blocks": [("BERT-Base / BioBERT", "starting weights", "input"),
                   ("Continued pre-training", "about 2 M MIMIC-III notes", "train"),
                   ("Clinical BERT", "Bio_ClinicalBERT, discharge-summary BERT", "model"),
                   ("Fine-tuning", "MedNLI, i2b2 2010 / 2012, de-ID tasks", "out")],
        "results": ["New state of the art on MedNLI: 82.7% accuracy versus 73.5% before.",
                    "Improvements on the i2b2 2010 and 2012 named-entity tasks over general and biomedical "
                    "embeddings."],
        "stated": ["No advanced architectures were tried on top of the embeddings.",
                   "MIMIC contains intensive-care notes from a single institution (BIDMC).",
                   "No improvement on the two de-identification tasks."],
        "ours": ["About 110 M parameters (BERT-Base), roughly 440 MB in FP32; designed for free text, while "
                 "rural triage records are short and structured."],
        "use": "Teacher of our ternary text encoder and the large-model baseline for clinical data (Table 2).",
    },
    {
        "key": "bitnet", "short": "BitNet b1.58 (ternary weights)", "ref": "[9]",
        "title": "The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits",
        "authors": "S. Ma, H. Wang, L. Ma, L. Wang, W. Wang, S. Huang, L. Dong, R. Wang, J. Xue and F. Wei "
                   "(Microsoft Research)",
        "year": "2024", "venue": "arXiv preprint arXiv:2402.17764", "link": "https://arxiv.org/abs/2402.17764",
        "aim": "That a language model whose every weight is ternary {-1, 0, +1} matches a full-precision model "
               "of the same size and training data while being far cheaper in latency, memory and energy.",
        "blocks": [("Input activations", "", "input"),
                   ("8-bit quantisation", "per-token absmax", "pre"),
                   ("Ternary weights", "absmean scale, round to {-1, 0, +1}", "model"),
                   ("Matrix product", "additions and subtractions", "model"),
                   ("Rescale", "one multiply per output", "out")],
        "per_row": 5,
        "results": ["From 3 B parameters it matches FP16 LLaMA: at 3 B, perplexity 9.91 versus 10.04, 3.55× "
                    "less memory and 2.71× lower latency.",
                    "71.4× less arithmetic energy for matrix multiplication on 7 nm chips (energy model)."],
        "stated": ["The paper has no separate limitations section."],
        "ours": ["Smaller models lag full precision: at 700 M, perplexity 12.87 versus 12.33.",
                 "Evaluated on language only; trained from scratch with quantisation-aware training."],
        "use": "The quantisation scheme used in all our encoders (Equations 1 and 2 of the proposal).",
    },
    {
        "key": "mlmm", "short": "Survey of multimodal learning with missing modality", "ref": "[10]",
        "title": "Deep Multimodal Learning with Missing Modality: A Survey",
        "authors": "R. Wu, H. Wang, H.-T. Chen and G. Carneiro",
        "year": "2026 (arXiv 2024)", "venue": "Transactions on Machine Learning Research (TMLR)",
        "link": "https://arxiv.org/abs/2409.07825",
        "aim": "To review deep-learning methods that stay useful when some modalities are missing during "
               "training or testing, organised in a taxonomy of methods, applications and datasets.",
        "results": ["Taxonomy with two aspects (figure above): data processing and strategy design.",
                    "In severe cases, up to 90% of the samples may have missing modalities.",
                    "Evaluation protocols differ widely between studies (definitions of missing rates, "
                    "train-test settings, pre-processing)."],
        "stated": ["Open challenges they list include methods that cannot handle incomplete training datasets "
                   "and the training time and GPU resources needed by many methods."],
        "ours": ["A survey: it reports no new experiments of its own."],
        "use": "Backs the missing-modality problem and RQ2 (Sections 1 and 3.3).",
        "fig_width": 6.3,
    },
]

# ================================================================= document


def set_font(run, size=None, bold=None, italic=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Times New Roman")
    run.font.color.rgb = RGBColor(0, 0, 0)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def para(doc, text, size=10.5, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=3):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.08
    set_font(p.add_run(text), size, bold, italic)
    return p


def heading(doc, text, size, before=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    set_font(p.add_run(text), size, True)
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.08
        set_font(p.add_run(it), 10.5)


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def add_hyperlink(par, url):
    rid = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                             is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rid)
    run = par.add_run(url)
    set_font(run, 10)
    run.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    run.underline = True
    link.append(run._r)
    par._p.append(link)


def details_table(doc, paper):
    rows = [("Title", paper["title"]), ("Authors", paper["authors"]), ("Year", paper["year"]),
            ("Venue", paper["venue"]), ("Link", None), ("In our proposal", paper["ref"])]
    t = doc.add_table(rows=0, cols=2)
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for label, value in rows:
        cells = t.add_row().cells
        cells[0].width, cells[1].width = Inches(1.3), Inches(5.2)
        shade(cells[0], "E7E6E6")
        set_font(cells[0].paragraphs[0].add_run(label), 10, True)
        if value is None:
            add_hyperlink(cells[1].paragraphs[0], paper["link"])
        else:
            set_font(cells[1].paragraphs[0].add_run(value), 10)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(1.0)
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)

    p = para(doc, "Key Papers Behind the Ternary-Diagnostic Baselines", 18, True, align=WD_ALIGN_PARAGRAPH.CENTER,
             after=2)
    para(doc, "Summary, main-block architecture, results and limitations of each paper cited in the "
              "baseline slides", 11, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=10)
    para(doc, "How to read this document. Every title, year, venue, link and number below was checked against "
              "the paper itself (arXiv full text, the publisher record or the open-access PDF). The "
              "architecture diagrams are simplified redrawings that show only the main blocks. "
              "\"Limitations stated by the authors\" are taken from the papers; \"Gap for our project\" is our "
              "own assessment. Reference numbers match the FYP-1 proposal.", 10, italic=True)

    para(doc, "Papers covered", 12, True, after=2)
    for k, paper in enumerate(PAPERS, 1):
        para(doc, f"{k}. {paper['short']} - {paper['venue'].split(',')[0]}, {paper['year']}", 11, after=1,
             align=WD_ALIGN_PARAGRAPH.LEFT)

    for k, paper in enumerate(PAPERS, 1):
        # The heading itself starts the page, so a full page never leaves an empty page behind it.
        heading(doc, f"{k}. {paper['short']}", 15, before=0).paragraph_format.page_break_before = True
        details_table(doc, paper)
        heading(doc, "What the paper sets out to show", 12)
        para(doc, paper["aim"])
        heading(doc, "Architecture (main blocks)", 12)
        if paper["key"] == "mlmm":
            path = taxonomy("mlmm")
            caption = "Taxonomy of missing-modality methods, redrawn from Figure 2 of the survey."
        else:
            path = flow(paper["key"], paper["blocks"], paper.get("per_row", 4), paper.get("side"))
            caption = "Simplified main-block diagram, redrawn from the paper's description."
        pic = doc.add_paragraph()
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.space_after = Pt(0)
        pic.add_run().add_picture(path, width=Inches(paper.get("fig_width", 5.9)))
        para(doc, caption, 9, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=4)
        heading(doc, "Main results", 12)
        bullets(doc, paper["results"])
        heading(doc, "Limitations stated by the authors", 12)
        bullets(doc, paper["stated"])
        heading(doc, "Gap for our project (our assessment)", 12)
        bullets(doc, paper["ours"])
        heading(doc, "How we use it", 12)
        para(doc, paper["use"])

    doc.core_properties.title = "Key Papers Behind the Ternary-Diagnostic Baselines"
    doc.core_properties.author = "Ahmed Ibrahim"
    doc.save(OUT)
    print("saved:", OUT)


if __name__ == "__main__":
    build()
