"""Creates build_g1_proposal_v2.py from build_g1_proposal.py: verified content changes, model sizes taken from
the implementation, a new output name, and LaTeX hooks. The original builder and document are not modified."""

from pathlib import Path

HERE = Path(__file__).parent
s = (HERE / "build_g1_proposal.py").read_text(encoding="utf-8")


def sub(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:100])
    s = s.replace(old, new)


# ---------------------------------------------------------------- 1. sizes from the implementation
start = s.index("# ---------------------------------------------------------------- model size figures")
end = s.index("def mb(x):")
s = s[:start] + '''# ---------------------------------------------------------------- model size figures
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


''' + s[end:]

# ---------------------------------------------------------------- 2. references (all verified on the web)
sub('''    "mlmm": "R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, “Deep multimodal learning with missing modality: A survey,” *Transactions on Machine Learning Research*; arXiv preprint arXiv:2409.07825, 2024.",''',
    '''    "mlmm": "R. Wu, H. Wang, H.-T. Chen, and G. Carneiro, “Deep multimodal learning with missing modality: A survey,” *Transactions on Machine Learning Research*, 2026; arXiv preprint arXiv:2409.07825.",
    "unpaired": "S. Gupta, S. Sundaram, C. Wang, S. Jegelka, and P. Isola, “Better together: Leveraging unpaired multimodal data for stronger unimodal models,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2026.",
    "kimkim": "D. Kim and T. Kim, “Missing modality prediction for unpaired multimodal learning via joint embedding of unimodal models,” in *Proc. European Conf. Computer Vision (ECCV)*, 2024, pp. 171–187.",
    "muse": "Z. Wu, A. Dadu, N. Tustison, B. Avants, M. Nalls, J. Sun, and F. Faghri, “Multimodal patient representation learning with missing modalities and labels,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2024.",
    "respllm": "Y. Zhang, T. Xia, A. Saeed, and C. Mascolo, “RespLLM: Unifying audio and text with multimodal LLMs for generalized respiratory health prediction,” in *Proc. 4th Machine Learning for Health Symposium*, PMLR, vol. 259, 2025, pp. 1053–1066.",
    "multisense": "D. Jayakody, P. Thenahandi, and C. Dommanige, “MultiSense-Pneumo: A multimodal learning framework for pneumonia screening in resource-constrained settings,” arXiv preprint arXiv:2605.02207, 2026.",
    "mfitn": "M. Jagadish and S. N. Mohanty, “MFITN-E2NetGA: A transformer-based multi-level fusion framework for multi-class respiratory disease classification from lung sounds,” *Connection Science*, vol. 37, no. 1, Art. no. 2587472, 2025, doi: 10.1080/09540091.2025.2587472.",
    "nmfcrnn": "B. Han, W. Quan, B. Matuszewski, and D. Corbett, “Respiratory disease classification using NMF-enhanced log-Mel spectrograms and convolutional recurrent neural networks,” *Sensors*, vol. 26, no. 13, Art. no. 4268, 2026, doi: 10.3390/s26134268.",
    "ternarybert": "W. Zhang, L. Hou, Y. Yin, L. Shang, X. Chen, X. Jiang, and Q. Liu, “TernaryBERT: Distillation-aware ultra-low bit BERT,” in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2020, pp. 509–521.",''')

# ---------------------------------------------------------------- 3. content changes
# 3.1 audio: recent heavy disease-level pipelines as motivation, and why the official patient split matters.
# Claims about Han et al. are taken from their paper (recording-level split, future work); claims about
# MFITN-E2NetGA from its abstract. Neither is used as a numerical baseline.
sub('''     "Transformer reported an ICBHI score of 62.37 percent [@ast; @patchmix], but such models are large and "
     "fix the time and frequency resolution in advance. SincNet instead learns band-pass filters directly "''',
    '''     "Transformer reported an ICBHI score of 62.37 percent on the official 60/40 split, in which no patient "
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
     "alternative to fixed spectrograms, SincNet learns band-pass filters directly "''')
sub('''    ["Lung sound classification", "Log-Mel CNNs, AST, Patch-Mix [@ast; @patchmix]",
     "Large full-precision models; fixed spectrogram front end",''',
    '''    ["Lung sound classification", "Log-Mel CNNs, AST, Patch-Mix; multi-representation pipelines "
     "[@ast; @patchmix; @mfitn; @nmfcrnn]",
     "Large full-precision models; fixed spectrogram front end; high accuracy often reported on "
     "recording-level splits",''')
sub('''     "with additions and greatly reduces memory [@bitnet158], while work on multimodal learning with missing "
     "modalities studies models that remain useful when some inputs are absent [@mlmm]. This project "''',
    '''     "with additions and greatly reduces memory [@bitnet158], while work on multimodal learning with missing "
     "modalities studies models that remain useful when some inputs are absent [@mlmm], and recent work shows "
     "that unpaired data from other modalities can strengthen the representation of each modality "
     "[@unpaired]. This project "''')

sub('''para("As a research problem, two questions remain open, since ternary weights have so far been validated "
     "mainly on language and natural-image benchmarks [@bitnet158; @vit158]:", keep_next=True)''',
    '''para("As a research problem, two questions remain open. Ternary weights have so far been validated mainly "
     "on language and natural-image benchmarks [@bitnet158; @vit158], and combining separate single-modality "
     "datasets into a model that handles missing modalities has been identified as future work in unpaired "
     "multimodal learning [@unpaired]:", keep_next=True)''')

sub('''para("Extreme quantization relies on quantization-aware training with the straight-through estimator "
     "[@ste]. BitNet b1.58 uses''',
    '''para("Extreme quantization relies on quantization-aware training with the straight-through estimator "
     "[@ste]. TernaryBERT showed that distillation-aware training keeps a ternary BERT model close to its "
     "full-precision accuracy [@ternarybert]. BitNet b1.58 uses''')

sub('''para("Multimodal medical AI combines complementary sources of evidence [@acosta], but many methods assume "
     "complete inputs and degrade when a modality is missing [@mlmm]. Common remedies include modality "
     "dropout during training [@moddrop] and set-based architectures that accept a variable number of inputs "
     "[@deepsets]. In the present setting the public audio, radiograph and text datasets come from different "
     "patients, so no training example contains all three modalities.")''',
    '''para("Multimodal medical AI combines complementary sources of evidence [@acosta], but many methods assume "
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
     "clinical signs in a compact model with learned, availability-aware fusion.")''')

sub('''    ["Low-bit networks", "BitNet b1.58, bitnet.cpp, Bi-Mamba [@bitnet158; @bitnetcpp; @bimamba]",''',
    '''    ["Low-bit networks", "BitNet b1.58, TernaryBERT, bitnet.cpp, Bi-Mamba "
     "[@bitnet158; @ternarybert; @bitnetcpp; @bimamba]",''')
sub('''    ["Multimodal fusion", "Concatenation, modality dropout [@mlmm; @moddrop]",
     "Assumes complete or patient-paired data",
     "Availability-aware set fusion trained on unpaired datasets"],''',
    '''    ["Multimodal fusion", "Concatenation, modality dropout, unpaired learning [@mlmm; @moddrop; @unpaired]",
     "Assumes complete or patient-paired data; unpaired learning leaves missing modalities to future work",
     "Availability-aware set fusion trained on unpaired datasets"],
    ["Multimodal respiratory AI", "RespLLM, MultiSense-Pneumo [@respllm; @multisense]",
     "Large language model without radiographs, or cough audio with fixed fusion weights",
     "Auscultation, radiographs and clinical signs in one ternary model with learned reliability weights"],''')

sub('''     f"[@hinton; @tinybert], and occupies about {TEXT_KIB:.0f} KB.")''',
    '''     f"[@hinton; @tinybert], and occupies about {TEXT_MB:.2f} MB.")''')

sub('''     f"The deployable model is estimated at {mb(TOTAL_DEP)}, compared with {mb(TOTAL_FP32)} for the same "
     "architecture in 32-bit floating point.")''',
    '''     f"Computed from the implemented architecture, the deployable model occupies {mb(TOTAL_DEP)}, compared "
     f"with {mb(TOTAL_FP32)} for the same architecture in 32-bit floating point, a reduction of "
     f"{RATIO:.1f} times.")''')

sub('''os.path.join(HERE, "..", "..", "fyp1", "05_proposal_drafts",
                                    "Ternary_Diagnostic_FYP1_Proposal_Final.docx"))''',
    '''os.path.join(HERE, "..", "..", "fyp1", "05_proposal_drafts",
                                    "Ternary_Diagnostic_FYP1_Proposal_Final_v2.docx"))
TEX_DIR = OUT.replace("_Final_v2.docx", "_Final_v2_LaTeX")
TEX_OUT = os.path.join(TEX_DIR, "main.tex")''')

# ---------------------------------------------------------------- 4. LaTeX hooks
LINKS = (HERE / "v2_links.py.txt").read_text(encoding="utf-8")
HOOKS = (HERE / "v2_latex_hooks.py.txt").read_text(encoding="utf-8")
anchor = '''para_borders(h1_style.element.get_or_add_pPr(), bottom=(6, "000000", 4))'''
sub(anchor, LINKS + "\n" + HOOKS + "\n" + anchor)
sub('''for n, key in enumerate(CITED, start=1):
    p = doc.add_paragraph()''', '''for n, key in enumerate(CITED, start=1):
    p = doc.add_paragraph()
    add_bookmark(p, f"ref_{n}")''')

sub('''p.add_run("ternary quantization, multimodal learning, missing modalities, respiratory triage, "
          "edge computing")''',
    '''p.add_run("ternary quantization, multimodal learning, missing modalities, respiratory triage, "
          "edge computing")
TEX.raw(KEYWORDS_TEX)''')
sub('''body = doc.add_section(WD_SECTION.NEW_PAGE)
page_number_footer(body, "decimal")''',
    '''body = doc.add_section(WD_SECTION.NEW_PAGE)
page_number_footer(body, "decimal")
TEX.raw(BODY_START_TEX)''')
sub('''sp = doc.add_paragraph()
sp.paragraph_format.space_after = Pt(4)
sp.paragraph_format.line_spacing = 1.0

# ---------------------------------------------------------------- 7''',
    '''sp = doc.add_paragraph()
sp.paragraph_format.space_after = Pt(4)
sp.paragraph_format.line_spacing = 1.0
TEX.gantt(periods, activities, gates, ("FYDP-I (Semester 7)", "FYDP-II (Semester 8)"))

# ---------------------------------------------------------------- 7''')
# Gantt chart: bars coloured by project phase (the rest of the document stays black)
sub('''note = para("Shaded cells show the planned period of each activity; G1 to G4 mark the gate evaluations "
            "defined in the FYDP SOP.",''',
    '''note = para("Coloured cells show the planned period of each activity by phase: planning (blue), model "
            "development (green), integration, evaluation and application (orange), documentation (gold) and "
            "progress reporting (grey). G1 to G4 mark the gate evaluations defined in the FYDP SOP.",''')
sub('''gates = {0: "G1", 3: "G2", 4: "G2", 6: "G3", 7: "G4"}''',
    '''gates = {0: "G1", 3: "G2", 4: "G2", 6: "G3", 7: "G4"}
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
}''')
sub('''            if k in span:
                shade(cells[k + 1])''',
    '''            if k in span:
                shade(cells[k + 1], GANTT_COLOURS[name])''')
sub('''for c in g.rows[-1].cells:
    shade(c, "F2F2F2")''',
    '''for k, c in enumerate(g.rows[-1].cells):
    shade(c, GATE_FILL if (k - 1) in gates else "F2F2F2")''')
sub('''TEX.gantt(periods, activities, gates, ("FYDP-I (Semester 7)", "FYDP-II (Semester 8)"))''',
    '''TEX.gantt(periods, activities, gates, ("FYDP-I (Semester 7)", "FYDP-II (Semester 8)"), GANTT_COLOURS,
          GATE_FILL)''')

sub('''h1("9. REFERENCES")''', '''_docx["h1"]("9. REFERENCES")  # the LaTeX template writes its own heading''')
sub('''print("saved:", OUT)''', '''print("saved:", OUT)
write_tex()''')

(HERE / "build_g1_proposal_v2.py").write_text(s, encoding="utf-8")
print("build_g1_proposal_v2.py written")
