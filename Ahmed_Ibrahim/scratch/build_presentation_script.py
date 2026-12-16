import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

def create_script_document():
    doc = docx.Document()

    # Set Margins (1 inch all around)
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)
        section.page_width = Inches(8.5)
        section.page_height = Inches(11.0)

    # Styling Palette
    COLOR_PRIMARY = RGBColor(27, 54, 93)      # Deep Navy #1B365D
    COLOR_SECONDARY = RGBColor(75, 107, 148)  # Slate Blue #4B6B94
    COLOR_TEXT = RGBColor(34, 34, 34)         # Charcoal Text
    COLOR_MUTED = RGBColor(100, 100, 100)     # Gray for subtitles
    COLOR_ACCENT = RGBColor(180, 50, 40)      # Red for cues

    # Configure Normal Style
    style_normal = doc.styles['Normal']
    style_normal.font.name = 'Calibri'
    style_normal.font.size = Pt(11)
    style_normal.font.color.rgb = COLOR_TEXT
    style_normal.paragraph_format.line_spacing = 1.15
    style_normal.paragraph_format.space_after = Pt(6)

    def set_cell_shading(cell, color_hex):
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
        cell._tc.get_or_add_tcPr().append(shading)

    def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
        tcPr = cell._tc.get_or_add_tcPr()
        tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
        tcPr.append(tcMar)

    def add_title(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(24)
        p.paragraph_format.space_after = Pt(8)
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(22)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_subtitle(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(20)
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(13)
        run.font.color.rgb = COLOR_SECONDARY
        return p

    def add_h1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(16)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(15)
        run.font.bold = True
        run.font.color.rgb = COLOR_PRIMARY
        return p

    def add_h2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(12.5)
        run.font.bold = True
        run.font.color.rgb = COLOR_SECONDARY
        return p

    def add_slide_box(slide_num, title, speaker, timing):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.5)
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, top=100, bottom=100, left=150, right=150)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r1 = p.add_run(f"SLIDE {slide_num}: {title.upper()}\n")
        r1.font.bold = True
        r1.font.size = Pt(12)
        r1.font.color.rgb = RGBColor(255, 255, 255)
        r2 = p.add_run(f"Designated Speaker: {speaker} | Allocated Time: {timing}")
        r2.font.italic = True
        r2.font.size = Pt(10)
        r2.font.color.rgb = RGBColor(200, 220, 245)
        doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def add_speech(speech_text):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.space_after = Pt(6)
        r_pre = p.add_run("Spoken Delivery: ")
        r_pre.font.bold = True
        r_pre.font.color.rgb = COLOR_PRIMARY
        r_txt = p.add_run(f'"{speech_text}"')
        r_txt.font.italic = True
        return p

    def add_transition(trans_text):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.2)
        p.paragraph_format.space_after = Pt(8)
        r_pre = p.add_run("Handover Transition: ")
        r_pre.font.bold = True
        r_pre.font.color.rgb = COLOR_ACCENT
        p.add_run(f'"{trans_text}"')
        return p

    def add_qa_box(question, answer):
        tbl = doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        cell = tbl.cell(0, 0)
        cell.width = Inches(6.5)
        set_cell_shading(cell, "F0F4F8")
        set_cell_margins(cell, top=80, bottom=80, left=120, right=120)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r_q = p.add_run(f"Anticipated Panel Question: {question}\n")
        r_q.font.bold = True
        r_q.font.size = Pt(10)
        r_q.font.color.rgb = COLOR_PRIMARY
        r_a_pre = p.add_run("Model Answer: ")
        r_a_pre.font.bold = True
        r_a_pre.font.size = Pt(9.5)
        r_a_pre.font.color.rgb = COLOR_SECONDARY
        r_a = p.add_run(answer)
        r_a.font.size = Pt(9.5)
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # Title & Metadata
    add_title("TERNARY-DIAGNOSTIC")
    add_subtitle("Proposal Defense Presentation Script & Team Speaking Roles (FYP-1)\nSchool of Electrical Engineering and Computer Science (NUST SEECS)")

    p_intro = doc.add_paragraph()
    p_intro.add_run("This document provides the complete, word-for-word spoken presentation script for the FYP-1 Proposal Defense deck. It coordinates speaking transitions between all three team members (Ahmed Ibrahim, Malik Muhammad Hassaan, and Furqan Ahmad Basra), manages exact timing budgets to stay strictly within the 15-to-20 minute limit, and equips the team with bulletproof answers for panel evaluation questions.")

    doc.add_page_break()

    # SLIDE 1
    add_slide_box(1, "Title Slide & Project Introduction", "Ahmed Ibrahim (Team Lead)", "1.0 Minute")
    add_speech("Respected members of the evaluation committee, our project supervisor, and faculty members: Assalam-o-Alaikum. Today, our team—comprising Ahmed Ibrahim, Malik Muhammad Hassaan, and Furqan Ahmad Basra—is honored to present our Final Year Project proposal: 'Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare.' In this project, we address the critical diagnostic intelligence gap in decentralized rural healthcare by pioneering an extreme 1.58-bit ternary multimodal transformer architecture capable of running hospital-grade respiratory triage completely offline on commodity edge hardware.")
    add_transition("To understand the profound human urgency behind our research, I will now discuss the clinical reality of rural healthcare in Pakistan.")

    # SLIDE 2
    add_slide_box(2, "The Rural Healthcare Crisis in Pakistan", "Ahmed Ibrahim", "1.5 Minutes")
    add_speech("Lower respiratory infections, particularly pneumonia, remain the leading infectious killer of children under five globally and in Pakistan, claiming over 60,000 young lives annually. Furthermore, chronic respiratory diseases like COPD afflict over 8.5 million Pakistani adults. In our rural districts, where over 64% of the population resides, primary healthcare relies on over 5,000 Basic Health Units and Rural Health Centers. However, these clinics face a crippling specialist deficit—there is less than one qualified radiologist or pulmonologist per 150,000 citizens. Dispensers and medical officers examine 60 to 100 distressed patients daily, spending under two minutes per consultation. Clinical trials, including the 100,000-patient TIMCI study, reveal that unassisted human triage misses over 50% of severe pneumonia cases—catching only 42%. When doctors must rely on hurried guesswork, preventable deaths and empirical antibiotic overuse inevitably follow.")
    add_qa_box("Why was baseline human doctor detection only 42% in rural clinics?", "Because early hypoxemia is completely invisible to the naked eye until the patient turns blue, manual breath counting is skipped or inaccurate during hurried 2-minute exams, and subtle physical danger signs like chest indrawing are routinely overlooked without a structured protocol.")

    # SLIDE 3
    add_slide_box(3, "Why Cloud AI Fails in Rural Clinics", "Malik Muhammad Hassaan", "1.5 Minutes")
    add_speech("When computer scientists look at medical diagnostic AI, the default response is to host massive deep learning models on the cloud and call them via APIs. In rural Pakistan, this premise fails completely. Rural health posts frequently experience cellular blackouts, zero 4G coverage, and power outages. Uploading 30-megabyte digital chest radiographs or uncompressed lung audio streams incurs prohibitive delays of 10 to 20 seconds. Moreover, streaming confidential patient medical data to external servers violates medical privacy laws and patient data sovereignty. Finally, recurring pay-per-token API fees are financially impossible for public healthcare budgets. True clinical utility in rural Pakistan demands 100% offline Edge Intelligence—systems that execute locally on the clinic laptop with zero internet dependency and sub-15 millisecond latency.")
    add_transition("My teammate Furqan will now formulate our research hypothesis and core technical objectives.")

    # SLIDE 4
    add_slide_box(4, "Research Hypothesis, Novelty & Objectives", "Furqan Ahmad Basra", "1.5 Minutes")
    add_speech("From an applied machine learning perspective, our project formulates an open research question: Can extreme 1.58-bit ternary quantization and knowledge distillation compress clinical multimodal models to a sub-1MB memory footprint without catastrophic degradation in diagnostic representation fidelity? Our technical novelty is threefold: First, we are the first to unite raw stethoscope acoustics, chest radiographs, and clinical symptoms under 1.58-bit ternary representations. Second, we eliminate power-hungry floating-point multiplications, replacing them entirely with integer additions to cut matrix energy by 71 times. Third, we implement an availability-aware set-fusion mechanism that maintains safe clinical triage across all seven possible combinations of available sensor data.")

    # SLIDE 5
    add_slide_box(5, "End-to-End System Architecture", "Furqan Ahmad Basra", "1.5 Minutes")
    add_speech("Here is the complete architectural pipeline of Ternary-Diagnostic. The system ingests up to three asynchronous diagnostic modalities: raw respiratory audio from an electronic stethoscope, a single-channel chest radiograph, and a structured clinical symptom checklist. Each modality passes through a dedicated, domain-specific quantized encoder. Each encoder generates a 256-dimensional unimodal embedding vector. These vectors pass through modality-specific projectors into an aligned 256-dimensional shared semantic space governed by disease class prototypes. Finally, an availability-aware set-fusion module weights the available embeddings by their signal reliability to output a calibrated 4-class diagnosis alongside per-modality evidence and conflict warnings.")
    add_transition("Malik Hassaan will now explain how we align disparate public datasets into a unified diagnostic task.")

    # SLIDE 6
    add_slide_box(6, "Stage 0: Common Diagnostic Target & Label Ontology", "Malik Muhammad Hassaan", "1.5 Minutes")
    add_speech("A critical methodological challenge in multimodal learning is that open-access clinical datasets originate from disparate institutions with completely incompatible label conventions. The ICBHI audio dataset labels crackles and wheezes; ChestX-ray14 labels consolidation and effusion; MIMIC-IV-ED text triage records use ICD codes. You cannot train a shared classifier without defining a unified clinical label ontology. We establish four standardized, mutually exclusive diagnostic target classes: Class 0 is Healthy/Normal; Class 1 is Pneumonia or acute lower respiratory infection; Class 2 is Chronic Obstructive Pulmonary Disease; and Class 3 is Other Respiratory Abnormality, covering asthma and acute bronchitis. This rigorous mapping ensures that every modality branch predicts the exact same clinical reality.")
    add_transition("Furqan will now present the deep engineering behind the Audio Modality Subsystem.")

    # SLIDE 7
    add_slide_box(7, "Audio Modality Subsystem: SincNet & Mamba-3", "Furqan Ahmad Basra", "2.0 Minutes")
    add_speech("As the Audio Modality Lead, I developed our acoustic pipeline. In prior academic works, audio is naively converted into Mel-spectrograms and fed into 2D vision networks. We explicitly reject this homogenization. Stethoscope audio contains short, 10-to-20 millisecond high-frequency crackles that fixed Mel-filterbanks obscure. Our pipeline ingests raw 16-kHz respiratory waveforms directly. We first pass the signal through a SincNet front-end consisting of 80 parameterized bandpass filters that learn acoustic cutoff frequencies directly from the waveform. Next, three ternary residual 1D CNN blocks extract local acoustic features with weights constrained to {-1, 0, +1}. To model temporal respiratory cycles, we employ a 4-block mixed-precision Mamba-3 state-space model that processes sequences bidirectionally with linear O(T) computational complexity. Finally, attentive statistical pooling compresses the sequence into a 256-dimensional audio embedding.")
    add_qa_box("Why use Mamba-3 instead of a standard Transformer for audio?", "Standard Transformers have quadratic computational complexity O(T^2), which creates massive memory spikes on long audio waveforms. Mamba-3 provides selective state-space modeling with linear O(T) complexity, capturing long-range respiratory cycle dependencies in a fraction of the memory footprint.")

    # SLIDE 8
    add_slide_box(8, "Vision Modality Subsystem: Quantized ViT-1.58b", "Malik Muhammad Hassaan", "2.0 Minutes")
    add_speech("As the Vision Modality Lead, I designed the radiography subsystem. A standard chest radiograph is resized to 224x224 pixels and preprocessed using Contrast Limited Adaptive Histogram Equalization (CLAHE) to standardize radiographic exposures across different X-ray machines. A 16x16 linear patch projection converts the image into 196 visual tokens of dimension 256. These tokens enter our Quantized Vision Transformer (ViT-1.58b), a 6-layer architecture where all multi-head self-attention projection weights and MLP matrices are quantized to ternary states {-1, 0, +1} using symmetric Absmean scaling. Self-attention captures bilateral lung opacity and focal consolidations. Extracting the contextualized classification [CLS] token yields our 256-dimensional visual embedding vector.")
    add_qa_box("Can the vision model differentiate bacterial vs viral pneumonia purely from an X-ray?", "Radiologically, both often present with overlapping patchy infiltrates. This is precisely why vision alone fails, and why fusing the visual embedding with Ahmed's clinical symptom embedding and Furqan's lung sound embedding provides the decisive differential diagnosis.")

    # SLIDE 9
    add_slide_box(9, "Text Modality Subsystem: 1.58-Bit Distilled Transformer", "Ahmed Ibrahim", "2.0 Minutes")
    add_speech("As the Text Modality Lead, I engineered the clinical symptoms subsystem. We recognize that rural health workers do not type long medical paragraphs. Based on the WHO/TIMCI protocol, our intake uses a structured 32-token vocabulary capturing patient age groups, acute chief complaints, and physical danger signs like chest indrawing and stridor. This takes just 15 seconds to tap on an entry-level smartphone or BHU clinic PC while measuring vitals. The token IDs index into an INT8 embedding lookup table that takes exactly 8 KB of memory, preventing semantic collapse. The tokens enter our custom 6-layer 1.58-bit ternary student transformer, which packs 2.56 million parameters into just 788 Kilobytes of memory and executes in under 1.8 milliseconds. Masked mean pooling outputs our 256-dimensional clinical fingerprint vector.")

    # SLIDE 10
    add_slide_box(10, "Knowledge Distillation & Quantization Math", "Ahmed Ibrahim", "2.0 Minutes")
    add_speech("To give our 788 KB student model hospital-grade diagnostic intelligence, we train it using Knowledge Distillation from a 110-million parameter Bio_ClinicalBERT teacher. During offline training, both models process the 42,500 respiratory triage cases in MIMIC-IV-ED. We use a 2:1 layer mapping: Student Layer 1 matches Teacher Layer 2, up to Student Layer 6 matching Teacher Layer 12. Soft-target probability transfer passes dark knowledge about symptom co-occurrence. Quantization is achieved via Microsoft BitNet b1.58 math: weights are scaled by the mean absolute weight gamma and rounded to {-1, 0, +1}, while Straight-Through Estimators enable backpropagation. Once training converges, the heavy 440 MB teacher is completely discarded; only our 788 KB student is exported for edge execution.")
    add_qa_box("Why keep the text model under 1 MB (~788 KB) when laptops have 16 GB RAM?", "Four reasons: (1) FYP Novelty: Quantizing to 788 KB proves extreme edge intelligence. (2) GPU VRAM Contention: It leaves 99.9% of memory free for Vision and Audio. (3) Overfitting Prevention: A 10-token checklist overfits on a 100M parameter model; 2.56M is optimal capacity. (4) GPU L2 Cache: At 788 KB, the model fits entirely inside on-chip L2 cache for sub-1.8ms execution.")

    # SLIDE 11
    add_slide_box(11, "Availability-Aware Dynamic Set Fusion", "Furqan Ahmad Basra", "2.0 Minutes")
    add_speech("In rural clinics, patients rarely present with all three modalities: X-rays are absent over 85% of the time, and stethoscopes may pick up clinic noise. Traditional multimodal models crash when an input is missing. Ternary-Diagnostic employs availability-aware dynamic set fusion handling all seven input combinations: Audio only, Vision only, Text only, any pairwise combination, or all three. An availability mask identifies present modalities, while dedicated reliability heads estimate signal quality—such as acoustic signal-to-noise ratio or image contrast. Normalized reliability weights perform set-pooling over available embeddings. Crucially, if visual and acoustic predictions conflict—for example, if an X-ray appears normal but the stethoscope detects severe crackles—the system triggers an explicit Clinical Conflict Warning for human review.")

    # SLIDE 12
    add_slide_box(12, "Edge Hardware Feasibility & GPU Budget", "Malik Muhammad Hassaan", "1.5 Minutes")
    add_speech("We have conducted rigorous hardware profiling to ensure our tri-modal system executes smoothly on consumer edge laptops. On a standard laptop with an NVIDIA GPU having 4GB of VRAM, the Vision ViT requires ~1,400 MB, the Audio SincNet-Mamba requires ~750 MB, the Text model consumes under 1.0 MB, the fusion module uses ~120 MB, and fixed CUDA overhead is ~450 MB. The entire tri-modal system peaks at 2,721 MB—comfortably below 2.8 GB. This leaves over 1.3 GB of safety headroom on a 4GB GPU, guaranteeing zero Out-Of-Memory crashes. Total end-to-end latency is approximately 15 milliseconds, enabling instant real-time diagnostic triage.")

    # SLIDE 13
    add_slide_box(13, "Work Division & Individual Ownership", "Ahmed Ibrahim", "1.5 Minutes")
    add_speech("Our work division is balanced and technically rigorous: I am solely responsible for the Text Modality Subsystem, including the TIMCI tokenizer, ClinicalBERT distillation, and the 788 KB ternary student. Malik Hassaan leads the Vision Subsystem, developing the CLAHE pipeline and Quantized ViT-1.58b architecture. Furqan Basra leads the Audio Subsystem, implementing the SincNet front-end and bidirectional Mamba-3 state-space model. Jointly, we collaborate on the shared semantic adapter, dynamic set-fusion module, and edge hardware profiling.")

    # SLIDE 14
    add_slide_box(14, "UN Sustainable Development Goals (SDGs)", "Ahmed Ibrahim", "1.5 Minutes")
    add_speech("Under PEC and Washington Accord accreditation guidelines, our project maps directly to four UN Sustainable Development Goals: SDG 3 (Good Health and Well-Being), Target 3.2 and 3.8, by curbing preventable child pneumonia deaths and bringing diagnostic support to 5,000+ Basic Health Units. SDG 9 (Industry and Innovation), Target 9.5, through pioneering 1.58-bit ternary edge architectures that eliminate cloud dependencies. SDG 10 (Reduced Inequalities), Target 10.2, by bridging the rural-urban diagnostic divide. And SDGs 12 and 13 (Green AI), by eliminating floating-point multiplications and cutting matrix computation energy by 71 times.")

    # SLIDE 15
    add_slide_box(15, "Conclusion & Defense Handover", "Ahmed Ibrahim & Team", "1.0 Minute")
    add_speech("In conclusion, Ternary-Diagnostic represents a scientifically grounded, technically rigorous applied research project. By uniting extreme 1.58-bit ternary quantization, SincNet and Mamba-3 acoustics, quantized vision transformers, and availability-aware set fusion, we prove that high-accuracy respiratory intelligence can run locally on edge hardware under extreme low-resource constraints. We thank our advisor and the committee for their time and guidance, and we warmly welcome your questions.")

    doc.add_page_break()

    # MASTER DEFENSE BATTLECARD
    add_h1("MASTER ADVISOR DEFENSE BATTLECARD: TOP 8 QUESTIONS & ANSWERS")

    qa_list = [
        ("Q1: Is this an exaggerated commercial startup pitch or academic research?",
         "This is strictly an applied machine learning research project. Our research hypothesis investigates whether 1.58-bit ternary quantization can retain clinical representation fidelity in sub-1MB memory and whether dynamic set-fusion regularizes multimodal respiratory triage on accredited public benchmarks (MIMIC-IV-ED, ICBHI, ChestX-ray14). The software UI is purely an experimental test harness to validate latency and VRAM feasibility."),

        ("Q2: Why not just use rule-based IF-ELSE logic for the 10 symptom checkboxes?",
         "Rule-based logic fails when symptoms are non-linear, incomplete, or borderline (e.g. normal temperature but severe chest indrawing). Our 1.58-bit student models high-order cross-attention across symptoms, projecting them into a continuous 256-D metric space that directly aligns with acoustic crackles and radiographic consolidation."),

        ("Q3: What if the clinic staff only uses paper slips (parchis) or doesn't write anything?",
         "First, our text intake is a 15-second checkbox interface designed to digitize paper parchis while taking vitals with a thermometer or pulse oximeter. Second, if text is completely skipped in an emergency, our availability-aware set fusion gracefully handles missing modalities, triaging the patient using stethoscope audio and chest X-ray alone."),

        ("Q4: Did any published paper already do this exact task?",
         "No. TIMCI had triage data but used primitive rule-based scoring. Meerkat used clinical medical reasoning but required a massive 7B-parameter cloud model (14 GB). Microsoft BitNet b1.58 proved ternary math but tested only on general English web text. We are the first to unite them: building a 1.58-bit ternary multimodal transformer for frontline respiratory triage."),

        ("Q5: Why did you eliminate Mel-spectrograms from the audio pipeline?",
         "Mel-filterbanks use logarithmic frequency warping designed for human speech, which obscures short 10-20ms high-frequency crackles (crepitations) critical for pneumonia diagnosis. SincNet learns physical bandpass filters directly from the raw 16-kHz waveform, preserving these vital acoustic events."),

        ("Q6: How do you train multimodal models when public datasets don't have all 3 modalities for the same patient?",
         "This is solved via our Stage 0 4-class ontology and class-prototype alignment. Encoders train unimodally on their respective datasets (MIMIC for text, ICBHI for audio, ChestX-ray14 for vision). During Stage 5, modality projectors map representations to shared disease class prototypes (Normal, Pneumonia, COPD, Other) using metric learning and modality dropout."),

        ("Q7: Why not include a free-text generative medical recommendation decoder?",
         "Generative LLMs in healthcare introduce severe hallucination risks, massive memory overhead, and clinical liability. A deterministic, calibrated 4-class probability distribution, confidence score, and template-based clinical guidance is medically safer, legally compliant, and edge-feasible."),

        ("Q8: What coding effort is required (Rubric Criterion 7)?",
         "This project involves significant custom low-level algorithmic implementation: custom PyTorch BitLinear ternary layers with Straight-Through Estimators, SincNet parameterized sinc convolutions, Mamba-3 state-space blocks, a custom 32-token clinical tokenizer, and availability-aware dynamic set-fusion loss functions.")
    ]

    for q, a in qa_list:
        add_qa_box(q, a)

    # Save Script Document
    target_script = 'fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Presentation_Script.docx'
    doc.save(target_script)
    print(f"Successfully generated presentation script at: {target_script}")

    # Mirror to root
    root_script = 'Ternary_Diagnostic_FYP1_Presentation_Script.docx'
    doc.save(root_script)
    print(f"Successfully mirrored presentation script to: {root_script}")

if __name__ == '__main__':
    create_script_document()
