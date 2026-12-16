import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_presentation():
    prs = Presentation()
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Color Palette
    COLOR_PRIMARY = RGBColor(27, 54, 93)      # Deep Navy #1B365D
    COLOR_SECONDARY = RGBColor(75, 107, 148)  # Slate Blue #4B6B94
    COLOR_ACCENT = RGBColor(200, 70, 50)      # Crimson accent for danger/highlight
    COLOR_BG_CARD = RGBColor(245, 247, 250)   # Light Gray-Blue #F5F7FA
    COLOR_TEXT = RGBColor(34, 34, 34)         # Charcoal Text
    COLOR_MUTED = RGBColor(110, 110, 110)     # Gray
    COLOR_WHITE = RGBColor(255, 255, 255)

    blank_layout = prs.slide_layouts[6] # Blank slide layout

    def append_run(paragraph, text, font_size=None, bold=False, color=None):
        run = paragraph.add_run()
        run.text = text
        if font_size:
            run.font.size = font_size
        run.font.bold = bold
        if color:
            run.font.color.rgb = color
        return run

    def add_header(slide, title, category="TERNARY-DIAGNOSTIC | FYP-1 PROPOSAL DEFENSE"):
        # Category label
        tb_cat = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.5), Inches(0.4))
        p_cat = tb_cat.text_frame.paragraphs[0]
        p_cat.text = category.upper()
        p_cat.font.name = 'Calibri'
        p_cat.font.size = Pt(11)
        p_cat.font.bold = True
        p_cat.font.color.rgb = COLOR_SECONDARY

        # Title
        tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.5), Inches(0.8))
        p_title = tb_title.text_frame.paragraphs[0]
        p_title.text = title
        p_title.font.name = 'Calibri'
        p_title.font.size = Pt(24)
        p_title.font.bold = True
        p_title.font.color.rgb = COLOR_PRIMARY

        # Thin accent bar
        shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.5), Inches(11.7), Inches(0.04))
        shape.fill.solid()
        shape.fill.fore_color.rgb = COLOR_SECONDARY
        shape.line.fill.background()

    def add_card(slide, left, top, width, height, bg_color=COLOR_BG_CARD, border_color=None):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = bg_color
        if border_color:
            shape.line.color.rgb = border_color
            shape.line.width = Pt(1.5)
        else:
            shape.line.fill.background()
        return shape

    # ==================== SLIDE 1: TITLE SLIDE ====================
    slide1 = prs.slides.add_slide(blank_layout)
    bg_bar = slide1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.5), Inches(7.5))
    bg_bar.fill.solid()
    bg_bar.fill.fore_color.rgb = COLOR_PRIMARY
    bg_bar.line.fill.background()

    tb_inst = slide1.shapes.add_textbox(Inches(1.2), Inches(0.8), Inches(11), Inches(0.6))
    p = tb_inst.text_frame.paragraphs[0]
    p.text = "NATIONAL UNIVERSITY OF SCIENCES AND TECHNOLOGY (NUST) | SEECS"
    p.font.name = 'Calibri'
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY

    tb_title = slide1.shapes.add_textbox(Inches(1.2), Inches(1.4), Inches(11), Inches(2.0))
    p = tb_title.text_frame.paragraphs[0]
    p.text = "TERNARY-DIAGNOSTIC"
    p.font.name = 'Calibri'
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY

    p2 = tb_title.text_frame.add_paragraph()
    p2.text = "1.58-Bit Multimodal Edge Intelligence for Rural Healthcare"
    p2.font.name = 'Calibri'
    p2.font.size = Pt(22)
    p2.font.color.rgb = COLOR_SECONDARY
    p2.font.bold = True

    p3 = tb_title.text_frame.add_paragraph()
    p3.text = "Final Year Project Proposal Defense (FYP-1) | Academic Year 2025-2026"
    p3.font.name = 'Calibri'
    p3.font.size = Pt(14)
    p3.font.color.rgb = COLOR_MUTED

    add_card(slide1, Inches(1.2), Inches(3.8), Inches(11.0), Inches(2.8), COLOR_BG_CARD, COLOR_SECONDARY)
    tb_team = slide1.shapes.add_textbox(Inches(1.5), Inches(3.9), Inches(10.4), Inches(2.6))
    tf = tb_team.text_frame
    p_th = tf.paragraphs[0]
    p_th.text = "PROJECT TEAM & MODALITY LEADERSHIP"
    p_th.font.name = 'Calibri'
    p_th.font.size = Pt(13)
    p_th.font.bold = True
    p_th.font.color.rgb = COLOR_PRIMARY

    members = [
        ("Ahmed Ibrahim", "Text & Clinical Symptoms Modality Subsystem Lead", "1.58-Bit Distilled Ternary Transformer, 32-Token Clinical Tokenizer, TIMCI Protocol"),
        ("Malik Muhammad Hassaan", "Vision Modality Subsystem Lead", "Quantized Vision Transformer (ViT-1.58b), Chest X-Ray Preprocessing, CLAHE Contrast"),
        ("Furqan Ahmad Basra", "Audio Modality Subsystem Lead", "SincNet Acoustic Bandpass Front-End, Ternary 1D CNN, Bidirectional Mamba-3 State-Space")
    ]
    for name, role, details in members:
        p_m = tf.add_paragraph()
        p_m.space_before = Pt(8)
        append_run(p_m, f"* {name} ", Pt(11), bold=True, color=COLOR_PRIMARY)
        append_run(p_m, f"({role}): ", Pt(10.5), bold=True, color=COLOR_SECONDARY)
        append_run(p_m, details, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 2: CLINICAL PROBLEM ====================
    slide2 = prs.slides.add_slide(blank_layout)
    add_header(slide2, "The Rural Healthcare Crisis in Pakistan: The Diagnostic Gap", "Clinical Problem Domain (PLO 1 & 6)")

    stats = [
        ("60,000+", "Annual Pediatric Deaths", "Pneumonia remains the #1 infectious killer of children under 5 in Pakistan.", Inches(0.8)),
        ("< 1 per 150k", "Rural Specialist Density", "Severe shortage of radiologists & pulmonologists across 5,000+ Basic Health Units.", Inches(4.8)),
        ("42% vs 84%", "Triage Sensitivity Gap", "Unassisted rural doctors miss >50% of severe pneumonia; structured triage doubles detection.", Inches(8.8))
    ]
    for num, lbl, desc, left in stats:
        add_card(slide2, left, Inches(1.8), Inches(3.7), Inches(2.2), COLOR_BG_CARD)
        tb = slide2.shapes.add_textbox(left + Inches(0.2), Inches(1.9), Inches(3.3), Inches(2.0))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = num
        p.font.name = 'Calibri'
        p.font.size = Pt(32)
        p.font.bold = True
        p.font.color.rgb = COLOR_PRIMARY
        p_lbl = tf.add_paragraph()
        p_lbl.text = lbl
        p_lbl.font.bold = True
        p_lbl.font.size = Pt(12)
        p_lbl.font.color.rgb = COLOR_SECONDARY
        p_desc = tf.add_paragraph()
        p_desc.text = desc
        p_desc.font.size = Pt(10)
        p_desc.font.color.rgb = COLOR_TEXT

    add_card(slide2, Inches(0.8), Inches(4.3), Inches(11.7), Inches(2.5), COLOR_BG_CARD, COLOR_PRIMARY)
    tb_bot = slide2.shapes.add_textbox(Inches(1.0), Inches(4.4), Inches(11.3), Inches(2.3))
    tf_b = tb_bot.text_frame
    p = tf_b.paragraphs[0]
    p.text = "FIELD REALITY AT BASIC HEALTH UNITS (BHUs) & RURAL HEALTH CENTERS (RHCs)"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_PRIMARY

    bullets = [
        ("High Patient Volume & Time Deficit: ", "Dispensers and medical officers examine 60-100 distressed patients daily, spending under 2 minutes per patient."),
        ("Absence of Diagnostic Hardware: ", "Over 85% of rural clinics lack functional X-ray machines, digital stethoscopes, or laboratory facilities."),
        ("Catastrophic Delays & Antibiotic Resistance: ", "Patients must travel 40-80 km to district hospitals for basic chest imaging, while empirical antibiotic over-prescription drives antimicrobial resistance (AMR).")
    ]
    for b_title, b_text in bullets:
        p = tf_b.add_paragraph()
        p.space_before = Pt(4)
        append_run(p, f"* {b_title}", Pt(10.5), bold=True, color=COLOR_SECONDARY)
        append_run(p, b_text, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 3: EDGE VS CLOUD ====================
    slide3 = prs.slides.add_slide(blank_layout)
    add_header(slide3, "Why Cloud AI Fails in Rural Clinics: The Edge Imperative", "Technical Motivation (PLO 3 & 5)")

    add_card(slide3, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), COLOR_BG_CARD, COLOR_ACCENT)
    tb_c1 = slide3.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(5.2), Inches(4.8))
    tf_c1 = tb_c1.text_frame
    p = tf_c1.paragraphs[0]
    p.text = "THE FATAL FLAWS OF CLOUD MEDICAL AI"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_ACCENT

    cloud_flaws = [
        ("Zero Internet Reliability: ", "Rural clinics experience routine cellular outages and zero 4G coverage. Cloud APIs fail immediately."),
        ("High Latency & Streaming Overhead: ", "Uploading 30MB DICOM X-rays or uncompressed lung audio incurs 5-20 second delays—unusable in triage."),
        ("Data Sovereignty & Privacy Violations: ", "Streaming confidential patient records across external cloud servers breaches medical ethics and local laws."),
        ("Prohibitive Recurring Costs: ", "Pay-per-token API subscriptions are unsustainable for resource-starved public healthcare budgets.")
    ]
    for title, desc in cloud_flaws:
        p = tf_c1.add_paragraph()
        p.space_before = Pt(8)
        append_run(p, f"[FAIL] {title}", Pt(10.5), bold=True, color=COLOR_ACCENT)
        append_run(p, desc, Pt(10), color=COLOR_TEXT)

    add_card(slide3, Inches(6.9), Inches(1.8), Inches(5.6), Inches(5.0), COLOR_BG_CARD, COLOR_PRIMARY)
    tb_c2 = slide3.shapes.add_textbox(Inches(7.1), Inches(1.9), Inches(5.2), Inches(4.8))
    tf_c2 = tb_c2.text_frame
    p = tf_c2.paragraphs[0]
    p.text = "THE TERNARY-DIAGNOSTIC EDGE ADVANTAGE"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_PRIMARY

    edge_adv = [
        ("100% Offline Execution: ", "Runs locally on standard clinic laptops or budget PCs with zero internet dependency."),
        ("Sub-15ms Diagnostic Latency: ", "Real-time inference executed directly on edge hardware, enabling instant triage."),
        ("Complete Patient Data Privacy: ", "Patient data never leaves the clinic workstation; zero cloud exposure or data leaks."),
        ("Zero Subscription Cost: ", "Self-contained model deployed with zero recurring server or API costs.")
    ]
    for title, desc in edge_adv:
        p = tf_c2.add_paragraph()
        p.space_before = Pt(8)
        append_run(p, f"[PASS] {title}", Pt(10.5), bold=True, color=COLOR_PRIMARY)
        append_run(p, desc, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 4: RESEARCH NOVELTY & OBJECTIVES ====================
    slide4 = prs.slides.add_slide(blank_layout)
    add_header(slide4, "Project Goals, Research Questions & Value Proposition", "Project Goals & Scope (PLO 3 & 6)")

    goals = [
        ("Core Research Hypothesis", "Can extreme 1.58-bit ternary quantization {-1, 0, +1} and knowledge distillation compress multimodal clinical transformers to sub-1MB memory without catastrophic loss in diagnostic representation fidelity?"),
        ("Tri-Modal Edge Novelty", "First medical AI framework to unite raw audio (SincNet+Mamba), vision (ViT-1.58b), and clinical symptoms under unified ternary quantization."),
        ("Availability-Aware Robustness", "Dynamic set-based fusion that gracefully handles missing modalities across all 7 input combinations, maintaining safe triage even when X-ray or audio is absent."),
        ("Edge Budget Guarantee", "The complete tri-modal system executes within <2.7 GB peak VRAM on commodity laptop GPUs with sub-15ms inference latency.")
    ]
    for idx, (title, desc) in enumerate(goals):
        top = Inches(1.8 + idx * 1.3)
        add_card(slide4, Inches(0.8), top, Inches(11.7), Inches(1.15), COLOR_BG_CARD, COLOR_PRIMARY)
        tb = slide4.shapes.add_textbox(Inches(1.0), top + Inches(0.1), Inches(11.3), Inches(0.95))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        append_run(p, f"{idx+1}. {title}: ", Pt(11.5), bold=True, color=COLOR_PRIMARY)
        append_run(p, desc, Pt(10.5), color=COLOR_TEXT)

    # ==================== SLIDE 5: SYSTEM ARCHITECTURE ====================
    slide5 = prs.slides.add_slide(blank_layout)
    add_header(slide5, "End-to-End System Architecture: Tri-Modal Pipeline", "System Architecture (PLO 3)")

    branches = [
        ("AUDIO BRANCH (Furqan)", "Raw 16-kHz Stethoscope Audio\n* SincNet Bandpass (80 filters)\n* Ternary Residual 1D CNN\n* Bidirectional Mamba-3\n* Attentive Pooling\n-> 256-D Audio Vector", Inches(0.8)),
        ("VISION BRANCH (Hassaan)", "Chest X-Ray (224x224)\n* 16x16 Patch Projection\n* Quantized ViT-1.58b Encoder\n* Multi-Head Self-Attention\n* CLS-Token Pooling\n-> 256-D Visual Vector", Inches(4.8)),
        ("TEXT BRANCH (Ahmed)", "32-Token Clinical Checklist\n* INT8 Embedding Table (8 KB)\n* 6-Layer Ternary Transformer\n* Knowledge Distillation\n* Masked Mean Pooling\n-> 256-D Text Vector", Inches(8.8))
    ]
    for title, desc, left in branches:
        add_card(slide5, left, Inches(1.8), Inches(3.7), Inches(2.7), COLOR_BG_CARD, COLOR_SECONDARY)
        tb = slide5.shapes.add_textbox(left + Inches(0.15), Inches(1.9), Inches(3.4), Inches(2.5))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.bold = True
        p.font.size = Pt(11)
        p.font.color.rgb = COLOR_PRIMARY
        for line in desc.split('\n'):
            p_l = tf.add_paragraph()
            p_l.text = line
            p_l.font.size = Pt(9.5)
            p_l.font.color.rgb = COLOR_TEXT

    add_card(slide5, Inches(0.8), Inches(4.7), Inches(11.7), Inches(2.1), COLOR_BG_CARD, COLOR_PRIMARY)
    tb_int = slide5.shapes.add_textbox(Inches(1.0), Inches(4.8), Inches(11.3), Inches(1.9))
    tf_int = tb_int.text_frame
    p = tf_int.paragraphs[0]
    p.text = "SHARED SEMANTIC ALIGNMENT & AVAILABILITY-AWARE SET FUSION"
    p.font.bold = True
    p.font.size = Pt(11.5)
    p.font.color.rgb = COLOR_PRIMARY

    int_steps = [
        ("Modality Projectors & Semantic Adapter: ", "Three 256->256 heads project unimodal features into a common metric space."),
        ("Class-Prototype Alignment: ", "Learned disease prototypes (Normal, Pneumonia, COPD, Other) enforce semantic clustering across datasets."),
        ("Dynamic Set Fusion & Reliability Weighting: ", "Modality availability mask + signal reliability heads weight available inputs and trigger conflict warnings.")
    ]
    for st, sd in int_steps:
        p = tf_int.add_paragraph()
        p.space_before = Pt(3)
        append_run(p, f"* {st}", Pt(10), bold=True, color=COLOR_SECONDARY)
        append_run(p, sd, Pt(9.5), color=COLOR_TEXT)

    # ==================== SLIDE 6: STAGE 0 LABEL ONTOLOGY ====================
    slide6 = prs.slides.add_slide(blank_layout)
    add_header(slide6, "Stage 0: Common Diagnostic Target & Dataset Alignment", "Clinical Label Ontology (PLO 1 & 2)")

    add_card(slide6, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0), COLOR_BG_CARD)
    tb_ont = slide6.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(11.3), Inches(4.8))
    tf_o = tb_ont.text_frame
    p = tf_o.paragraphs[0]
    p.text = "WHY DISJOINT DATASETS REQUIRE A SHARED 4-CLASS ONTOLOGY"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_PRIMARY

    p_sub = tf_o.add_paragraph()
    p_sub.text = "Public clinical datasets originate from different institutions with heterogeneous labels: audio labels crackles/wheezes, X-rays label consolidation/opacity, and text uses ICD-9/10 codes. We establish four clinically standardized target classes:"
    p_sub.font.size = Pt(10)
    p_sub.font.color.rgb = COLOR_MUTED

    classes = [
        ("Class 0: Healthy / Normal", "Audio: Normal lung sounds (no adventitious sounds) | Vision: Clear lung fields, normal cardiothoracic ratio | Text: Normal vitals, zero respiratory danger signs"),
        ("Class 1: Pneumonia (Acute)", "Audio: Focal crackles / crepitations (alveolar fluid) | Vision: Lobar consolidation / patchy infiltration | Text: High fever + tachypnea + chest indrawing"),
        ("Class 2: COPD (Chronic)", "Audio: Expiratory wheezes / prolonged expiration | Vision: Hyperinflation, flattened diaphragms | Text: Chronic cough >2wks + exertional dyspnea"),
        ("Class 3: Other Abnormality", "Audio: Stridor, rhonchi, pleural friction rub | Vision: Atelectasis, pleural effusion, pneumothorax | Text: Acute bronchitis, asthma exacerbation")
    ]
    for c_title, c_desc in classes:
        p_c = tf_o.add_paragraph()
        p_c.space_before = Pt(8)
        append_run(p_c, f"* {c_title}: ", Pt(10.5), bold=True, color=COLOR_PRIMARY)
        append_run(p_c, c_desc, Pt(9.5), color=COLOR_TEXT)

    # ==================== SLIDE 7: AUDIO BRANCH ====================
    slide7 = prs.slides.add_slide(blank_layout)
    add_header(slide7, "Audio Modality Subsystem: Raw Waveform SincNet & Mamba-3", "Acoustic Modality Lead: Furqan Ahmad Basra (PLO 3 & 5)")

    a_steps = [
        ("1. Raw 16-kHz Preprocessing", "Windowed into 5s respiratory cycles; eliminates lossy Mel-spectrogram conversion."),
        ("2. SincNet Bandpass Filters", "80 parameterized sinc bandpass filters (kernel=251) learning acoustic cutoff frequencies directly."),
        ("3. Ternary 1D CNN", "3 residual 1D convolutional blocks with weights in {-1, 0, +1}; slashes feature channels 80->192."),
        ("4. Bidirectional Mamba-3", "4 mixed-precision state-space blocks; forward & reverse passes capture temporal cycles with linear O(T) complexity.")
    ]
    for idx, (st, sd) in enumerate(a_steps):
        top = Inches(1.8 + idx * 1.3)
        add_card(slide7, Inches(0.8), top, Inches(11.7), Inches(1.15), COLOR_BG_CARD, COLOR_SECONDARY)
        tb = slide7.shapes.add_textbox(Inches(1.0), top + Inches(0.1), Inches(11.3), Inches(0.95))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        append_run(p, f"{st}: ", Pt(11), bold=True, color=COLOR_PRIMARY)
        append_run(p, sd, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 8: VISION BRANCH ====================
    slide8 = prs.slides.add_slide(blank_layout)
    add_header(slide8, "Vision Modality Subsystem: Quantized Vision Transformer", "Vision Modality Lead: Malik Muhammad Hassaan (PLO 3 & 5)")

    v_steps = [
        ("1. Image Standardization & CLAHE", "224x224 single-channel radiograph with Contrast Limited Adaptive Histogram Equalization."),
        ("2. Patch Projection (16x16)", "Linear projection divides radiograph into 196 visual tokens of dimension 256."),
        ("3. Quantized ViT-1.58b Encoder", "6-layer Vision Transformer; all attention (Wq, Wk, Wv, Wo) and MLP layers use ternary weights {-1, 0, +1}."),
        ("4. CLS-Token Pooling & Auxiliary Head", "Final [CLS] token generates 256-D visual embedding; auxiliary head enables standalone evaluation.")
    ]
    for idx, (st, sd) in enumerate(v_steps):
        top = Inches(1.8 + idx * 1.3)
        add_card(slide8, Inches(0.8), top, Inches(11.7), Inches(1.15), COLOR_BG_CARD, COLOR_PRIMARY)
        tb = slide8.shapes.add_textbox(Inches(1.0), top + Inches(0.1), Inches(11.3), Inches(0.95))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        append_run(p, f"{st}: ", Pt(11), bold=True, color=COLOR_PRIMARY)
        append_run(p, sd, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 9: TEXT BRANCH ====================
    slide9 = prs.slides.add_slide(blank_layout)
    add_header(slide9, "Text Modality Subsystem: 1.58-Bit Distilled Transformer", "Text Modality Lead: Ahmed Ibrahim (PLO 3 & 5)")

    t_steps = [
        ("1. 32-Token Clinical Vocabulary", "Derived from WHO/TIMCI protocol: Age groups, chief complaints (fever, cough), danger signs (chest indrawing, stridor)."),
        ("2. INT8 Quantized Embedding (8 KB)", "32x256 lookup table in 8-bit integer precision; prevents semantic collapse while taking <1% memory budget."),
        ("3. 6-Layer 1.58-Bit Ternary Student", "2.56M ternary parameters packed into ~788 KB; all multiplications replaced with integer addition/subtraction."),
        ("4. Distillation from ClinicalBERT", "Distills dark knowledge from 110M Bio_ClinicalBERT teacher via 2:1 layer mapping and Straight-Through Estimators (STE).")
    ]
    for idx, (st, sd) in enumerate(t_steps):
        top = Inches(1.8 + idx * 1.3)
        add_card(slide9, Inches(0.8), top, Inches(11.7), Inches(1.15), COLOR_BG_CARD, COLOR_SECONDARY)
        tb = slide9.shapes.add_textbox(Inches(1.0), top + Inches(0.1), Inches(11.3), Inches(0.95))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        append_run(p, f"{st}: ", Pt(11), bold=True, color=COLOR_PRIMARY)
        append_run(p, sd, Pt(10), color=COLOR_TEXT)

    # ==================== SLIDE 10: DISTILLATION MECHANISM ====================
    slide10 = prs.slides.add_slide(blank_layout)
    add_header(slide10, "Knowledge Distillation & Ternary Quantization Math", "Algorithmic Depth & Coding Contribution (PLO 3 & 4)")

    add_card(slide10, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0), COLOR_BG_CARD, COLOR_PRIMARY)
    tb_d1 = slide10.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(5.2), Inches(4.8))
    tf_d1 = tb_d1.text_frame
    p = tf_d1.paragraphs[0]
    p.text = "TEACHER-STUDENT DISTILLATION PIPELINE"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_PRIMARY

    dist_points = [
        ("Offline Heavy Teacher: ", "Bio_ClinicalBERT (12 layers, 110M params, 440 MB FP32) achieves 89.1% F1 on MIMIC-IV-ED triage."),
        ("Compact Edge Student: ", "Our 6-layer ternary transformer (~788 KB, 3.14M weights in W1.58A8)."),
        ("2:1 Layer Feature Mapping: ", "Student Layer 1 matches Teacher Layer 2; Layer 6 matches Layer 12 via hidden MSE loss."),
        ("Soft-Target Probability Transfer: ", "KL-Divergence loss transfers subtle clinical co-occurrence patterns to student."),
        ("Teacher Discarded: ", "After training converges, heavy teacher is completely discarded; only 788 KB student runs on edge.")
    ]
    for t, d in dist_points:
        p = tf_d1.add_paragraph()
        p.space_before = Pt(6)
        append_run(p, f"* {t}", Pt(10), bold=True, color=COLOR_SECONDARY)
        append_run(p, d, Pt(9.5), color=COLOR_TEXT)

    add_card(slide10, Inches(6.9), Inches(1.8), Inches(5.6), Inches(5.0), COLOR_BG_CARD, COLOR_SECONDARY)
    tb_d2 = slide10.shapes.add_textbox(Inches(7.1), Inches(1.9), Inches(5.2), Inches(4.8))
    tf_d2 = tb_d2.text_frame
    p = tf_d2.paragraphs[0]
    p.text = "1.58-BIT BITLINEAR QUANTIZATION MATH"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_SECONDARY

    math_points = [
        ("Symmetric Absmean Weight Scaling: ", "W_scaled = Clip(Round(W / gamma), -1, +1), where gamma = mean(|W|)."),
        ("8-Bit Activation Quantization: ", "X_quant = Clip(Round(X * (127 / max(|X|))), -128, +127)."),
        ("Multiplication-Free Matrix Ops: ", "Integer addition and subtraction replace slow floating-point multipliers."),
        ("Straight-Through Estimator (STE): ", "Allows backpropagation gradients to pass directly through non-differentiable Round() step."),
        ("2-Bit Memory Packing: ", "4 ternary weights packed per byte (0.25 bytes/param), achieving 600x storage compression.")
    ]
    for t, d in math_points:
        p = tf_d2.add_paragraph()
        p.space_before = Pt(6)
        append_run(p, f"* {t}", Pt(10), bold=True, color=COLOR_PRIMARY)
        append_run(p, d, Pt(9.5), color=COLOR_TEXT)

    # ==================== SLIDE 11: DYNAMIC SET FUSION ====================
    slide11 = prs.slides.add_slide(blank_layout)
    add_header(slide11, "Availability-Aware Dynamic Set Fusion: 7 Modality Combinations", "Multimodal Fusion Innovation (PLO 3 & 6)")

    add_card(slide11, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0), COLOR_BG_CARD)
    tb_f = slide11.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(11.3), Inches(4.8))
    tf_f = tb_f.text_frame
    p = tf_f.paragraphs[0]
    p.text = "ROBUST DIAGNOSTICS UNDER ARBITRARY SENSOR DROPOUT"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_PRIMARY

    cases = [
        ("Unimodal Triage (Cases 1 - 3)", "Audio Only (Stethoscope screening) | X-Ray Only (Remote radiograph review) | Text Only (LHW community symptom screening)."),
        ("Bimodal Triage (Cases 4 - 6)", "Audio + Vision (Clinic with stethoscope & X-ray) | Audio + Text (Frontline BHU exam) | Vision + Text (Tele-radiology review)."),
        ("Tri-Modal Triage (Case 7)", "Audio + Vision + Text: Complete multimodal examination providing maximum diagnostic confidence."),
        ("Reliability-Weighted Set Pooling", "z_fused = sum(w_i * z_i) / sum(w_i). Unreliable/noisy signals (e.g. poor audio SNR) are automatically down-weighted."),
        ("Clinical Conflict Warning Trigger", "When modalities diverge (e.g. X-ray normal but lung audio exhibits heavy crackles), system alerts doctor for human review.")
    ]
    for c_title, c_desc in cases:
        p = tf_f.add_paragraph()
        p.space_before = Pt(6)
        append_run(p, f"* {c_title}: ", Pt(10.5), bold=True, color=COLOR_SECONDARY)
        append_run(p, c_desc, Pt(9.5), color=COLOR_TEXT)

    # ==================== SLIDE 12: EDGE GPU BUDGET ====================
    slide12 = prs.slides.add_slide(blank_layout)
    add_header(slide12, "Edge Hardware Feasibility: GPU Memory & Latency Budget", "Modern Tool Usage & Feasibility (PLO 3 & 5)")

    add_card(slide12, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0), COLOR_BG_CARD)
    tb_b = slide12.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(11.3), Inches(4.8))
    tf_b = tb_b.text_frame
    p = tf_b.paragraphs[0]
    p.text = "PROVEN COMPATIBILITY WITH COMMODITY 4GB / 6GB LAPTOP GPUS"
    p.font.bold = True
    p.font.size = Pt(12)
    p.font.color.rgb = COLOR_PRIMARY

    budget_items = [
        ("Vision Modality (ViT-1.58b): ", "~1,400 MB Peak VRAM | ~8.5 ms Latency (Largest consumer; fully budgeted)"),
        ("Audio Modality (SincNet+Mamba): ", "~750 MB Peak VRAM | ~4.2 ms Latency (Linear complexity; zero OOM risk)"),
        ("Text Modality (1.58-Bit Student): ", "< 1.0 MB Peak VRAM (~788 KB) | < 1.8 ms Latency (Zero GPU memory contention)"),
        ("Multimodal Fusion & Classifiers: ", "~120 MB Peak VRAM | ~0.5 ms Latency (Lightweight projection & prototype scoring)"),
        ("CUDA Context & OS Overhead: ", "~450 MB VRAM (Fixed runtime allocation)"),
        ("TOTAL TRI-MODAL SYSTEM: ", "~2,721 MB Peak VRAM (<2.7 GB) | ~15.0 ms End-to-End Latency")
    ]
    for bi, bd in budget_items:
        p = tf_b.add_paragraph()
        p.space_before = Pt(6)
        col = COLOR_PRIMARY if "TOTAL" in bi else COLOR_SECONDARY
        append_run(p, f"* {bi}", Pt(10.5), bold=True, color=col)
        append_run(p, bd, Pt(10), bold=("TOTAL" in bi), color=COLOR_TEXT)

    p_note = tf_b.add_paragraph()
    p_note.space_before = Pt(12)
    p_note.text = "Result: On a standard 4GB laptop GPU, over 1.3 GB of safety headroom remains. Zero out-of-memory risk."
    p_note.font.italic = True
    p_note.font.size = Pt(10)
    p_note.font.color.rgb = COLOR_PRIMARY

    # ==================== SLIDE 13: WORK BREAKDOWN ====================
    slide13 = prs.slides.add_slide(blank_layout)
    add_header(slide13, "Work Division & Individual Module Ownership", "Individual & Team Work (PLO 9)")

    w_cards = [
        ("AHMED IBRAHIM", "Text Modality Lead", "* TIMCI 32-token symptom tokenizer\n* Bio_ClinicalBERT teacher fine-tuning\n* Custom 6-layer 1.58-bit transformer\n* INT8 embedding table & 2:1 distillation\n* Text reliability head & sub-1.8ms runtime", Inches(0.8)),
        ("MALIK M. HASSAAN", "Vision Modality Lead", "* Chest radiograph CLAHE normalization\n* Patch embedding (16x16) projection\n* Quantized ViT-1.58b architecture\n* Pretraining on ChestX-ray14 & CheXpert\n* Radiographic quality reliability head", Inches(4.8)),
        ("FURQAN A. BASRA", "Audio Modality Lead", "* Raw 16-kHz audio cycle preprocessing\n* SincNet front-end (80 bandpass filters)\n* Ternary residual 1D CNN blocks\n* Bidirectional Mamba-3 state-space model\n* Acoustic SNR reliability head", Inches(8.8))
    ]
    for title, role, desc, left in w_cards:
        add_card(slide13, left, Inches(1.8), Inches(3.7), Inches(5.0), COLOR_BG_CARD, COLOR_PRIMARY)
        tb = slide13.shapes.add_textbox(left + Inches(0.15), Inches(1.9), Inches(3.4), Inches(4.8))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = COLOR_PRIMARY
        p_r = tf.add_paragraph()
        p_r.text = role
        p_r.font.bold = True
        p_r.font.size = Pt(10)
        p_r.font.color.rgb = COLOR_SECONDARY
        for line in desc.split('\n'):
            p_l = tf.add_paragraph()
            p_l.space_before = Pt(4)
            p_l.text = line
            p_l.font.size = Pt(9.5)
            p_l.font.color.rgb = COLOR_TEXT

    # ==================== SLIDE 14: UN SDGS ====================
    slide14 = prs.slides.add_slide(blank_layout)
    add_header(slide14, "Alignment with UN Sustainable Development Goals", "Sustainability & Environment (PLO 7 - Rubric Criterion 9)")

    sdgs = [
        ("SDG 3: Good Health & Well-Being", "Target 3.2 & 3.8", "End preventable child deaths from pneumonia; provide automated clinical decision support to 5,000+ underserved Basic Health Units.", Inches(0.8), Inches(1.8)),
        ("SDG 9: Industry & Innovation", "Target 9.5 & 9.c", "Pioneers 1.58-bit ternary transformers operating under sub-1MB constraints, eliminating dependence on expensive cloud servers.", Inches(6.9), Inches(1.8)),
        ("SDG 10: Reduced Inequalities", "Target 10.2", "Bridges the severe rural-urban diagnostic divide by bringing specialist-grade screening to off-grid clinics without internet.", Inches(0.8), Inches(4.3)),
        ("SDG 12 & 13: Green AI Action", "Target 12.2 & 13.3", "Eliminates floating-point multiplications, reducing matrix computation energy by 71x in compliance with sustainable Green AI standards.", Inches(6.9), Inches(4.3))
    ]
    for title, target, desc, left, top in sdgs:
        add_card(slide14, left, top, Inches(5.6), Inches(2.3), COLOR_BG_CARD, COLOR_PRIMARY)
        tb = slide14.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), Inches(5.2), Inches(2.0))
        tf = tb.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.bold = True
        p.font.size = Pt(11.5)
        p.font.color.rgb = COLOR_PRIMARY
        p_tar = tf.add_paragraph()
        p_tar.text = target
        p_tar.font.bold = True
        p_tar.font.size = Pt(10)
        p_tar.font.color.rgb = COLOR_SECONDARY
        p_desc = tf.add_paragraph()
        p_desc.space_before = Pt(4)
        p_desc.text = desc
        p_desc.font.size = Pt(9.5)
        p_desc.font.color.rgb = COLOR_TEXT

    # ==================== SLIDE 15: CONCLUSION ====================
    slide15 = prs.slides.add_slide(blank_layout)
    add_header(slide15, "Summary of Contributions & Proposal Defense Conclusion", "Project Summary (PLO 1 - 10)")

    add_card(slide15, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0), COLOR_BG_CARD, COLOR_PRIMARY)
    tb_c = slide15.shapes.add_textbox(Inches(1.0), Inches(1.9), Inches(11.3), Inches(4.8))
    tf_c = tb_c.text_frame
    p = tf_c.paragraphs[0]
    p.text = "CORE CONTRIBUTIONS OF TERNARY-DIAGNOSTIC"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_PRIMARY

    concl_points = [
        ("Novel Architecture: ", "First 1.58-bit ternary multimodal edge framework uniting raw audio (SincNet+Mamba), vision (ViT-1.58b), and clinical text."),
        ("Extreme Quantization Math: ", "Eliminates multiplications via ternary weights {-1, 0, +1}, cutting matrix energy by 71x and memory by 600x."),
        ("Missing Modality Safety: ", "Dynamic set-based fusion maintains clinical safety across all 7 modality combinations."),
        ("100% Offline Edge Feasibility: ", "Complete system runs within <2.7 GB VRAM on a 4GB laptop GPU with sub-15ms latency and zero cloud costs."),
        ("High-Impact Societal Alignment: ", "Directly addresses UN SDGs 3, 9, 10, and Green AI standards, bridging Pakistan's rural diagnostic divide.")
    ]
    for ct, cd in concl_points:
        p = tf_c.add_paragraph()
        p.space_before = Pt(8)
        append_run(p, f"[PASS] {ct}", Pt(11), bold=True, color=COLOR_PRIMARY)
        append_run(p, cd, Pt(10.5), color=COLOR_TEXT)

    p_qa = tf_c.add_paragraph()
    p_qa.space_before = Pt(16)
    p_qa.alignment = PP_ALIGN.CENTER
    append_run(p_qa, "Thank You! We Welcome Questions from the Evaluation Committee.", Pt(14), bold=True, color=COLOR_SECONDARY)

    # Save Presentation
    target_pptx = 'fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Defense_Presentation.pptx'
    prs.save(target_pptx)
    print(f"Successfully generated PowerPoint presentation at: {target_pptx}")

    root_pptx = 'Ternary_Diagnostic_FYP1_Defense_Presentation.pptx'
    prs.save(root_pptx)
    print(f"Successfully mirrored PowerPoint presentation to: {root_pptx}")

if __name__ == '__main__':
    create_presentation()
