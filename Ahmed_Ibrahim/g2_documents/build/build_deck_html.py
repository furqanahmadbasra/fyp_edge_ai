"""Mid Defense deck as a single self-contained HTML file (frontend-slides skill, Coral design system).

    python build_deck_html.py            # writes ../Ternary_Diagnostic_Mid_Defense_Coral.html

The deck runs offline: both fonts are embedded and every chart is drawn in HTML/CSS. Keys: arrows, space, PgUp/PgDn,
Home/End, N (speaker notes), F (full screen). `?print=1#7` shows slide 7 with animations off (used by export_deck.py).
Design: frontend-slides (github.com/zarazhangrui/frontend-slides, MIT), bold template "Coral".
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

from spec import REFS

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "archive" / "Ternary_Diagnostic_Mid_Defense_Coral.html"  # superseded by build_deck_daylight.py
TOTAL = 21

# ---------------------------------------------------------------- helpers

def esc(t: str) -> str:
    return html.escape(t, quote=False)


GAP = ["3 inputs", "1.58-bit, offline", "any subset"]


def foot(n: int, active: list[int], surface: str = "cream") -> str:
    """Footer: the gap tracker (left) and the slide counter (right). `surface` is what lies under the footer."""
    tags = "".join(f'<span class="gt{" on" if i in active else ""}">{GAP[i]}</span>' for i in range(3))
    return (f'<div class="foot {surface}"><div class="tracker"><b>Gap</b>{tags}</div>'
            f'<div class="count">{n:02d} / {TOTAL}</div></div>')


def head(eyebrow: str, title: str, x: int = 100, y: int = 72, w: int = 1720, dark: bool = False) -> str:
    cls = " dark" if dark else ""
    return (f'<div class="abs hd{cls}" style="left:{x}px;top:{y}px;width:{w}px">'
            f'<div class="eyebrow reveal">{eyebrow}</div><h2 class="title reveal">{title}</h2></div>')


def box(x, y, w, h, inner, cls="", style=""):
    return f'<div class="abs {cls}" style="left:{x}px;top:{y}px;width:{w}px;height:{h}px;{style}">{inner}</div>'


def src(text: str, dark: bool = False) -> str:
    return f'<div class="src{" dark" if dark else ""}">{text}</div>'


slides: list[tuple[str, str, str]] = []   # (surface class, inner html, speaker notes)


def add(surface: str, inner: str, notes: str) -> None:
    slides.append((surface, inner, notes))


# ================================================================ 1 cover
add("cream", f"""
<div class="abs" style="left:0;top:0;width:1120px;height:1080px;background:var(--cream)"></div>
<div class="abs coral hatch" style="left:1120px;top:0;width:800px;height:1080px"></div>
<div class="abs ink" style="left:0;top:0;width:1120px;height:120px"></div>
<div class="abs kick reveal" style="left:110px;top:38px">Mid Defense · NUST SEECS · December 2026</div>
<div class="abs bgnum" style="left:1170px;top:390px;font-size:330px">1.58</div>
<h1 class="abs cover reveal" style="left:104px;top:200px">Ternary<br><span>Diagnostic</span></h1>
<p class="abs lead reveal" style="left:110px;top:640px;width:900px">Respiratory triage from lung sounds, chest X-rays and triage
records, offline on a laptop.</p>
<div class="abs team reveal" style="left:110px;top:800px;width:980px;font-size:20px">
  <b>Malik Muhammad Hassaan</b> 460233 &nbsp;·&nbsp; <b>Ahmed Ibrahim</b> 464503 &nbsp;·&nbsp; <b>Furqan Ahmad Basra</b> 462974<br>
  Advisor Muhammad Khuram Shahzad &nbsp;·&nbsp; Co-Advisor Syed Imran Ali<br>Department of Computing, SEECS, NUST</div>
<div class="abs rise" style="left:1200px;top:120px;width:640px">
  <div class="stat ink-t" style="font-size:170px">3.44 MB</div>
  <div class="lab ink-t" style="margin-top:6px">the whole three-input model · 11.6× smaller than FP32</div></div>
<div class="abs ink rise" style="left:1200px;top:640px;width:640px;padding:46px 50px">
  <div class="eyebrow">The research gap</div>
  <p class="cream-t" style="font-size:38px;font-weight:600;line-height:1.3;margin-top:16px">No compact model diagnoses from
  whichever inputs a rural clinic has.</p></div>
""", "Presenter: Ahmed. Introduce the team and the one-line idea: a small offline model for respiratory triage that "
     "uses whichever inputs a rural clinic has. Every weight in our encoders is one of three values, -1, 0 or +1, which "
     "is why it is called 1.58-bit. The whole three-input system is 3.44 MB.")

# ================================================================ 2 the gap
cols = [
    ("01", "Uses all three inputs", "Closest: RespLLM (audio + text) [5], MultiSense-Pneumo (cough, speech, symptoms, "
     "X-ray) [6]. None joins auscultation, X-ray and triage data."),
    ("02", "Fits a laptop CPU, offline", "Closest: BitNet b1.58 [7], ViT-1.58b [8], BitMedViT [9]. Ternary, but one "
     "input each."),
    ("03", "Any subset, separate datasets", "Closest: unpaired learning, Gupta et al. [10]; Kim and Kim [11]. Missing "
     "inputs at test time left open."),
]
gapcols = "".join(f"""
<div class="abs gapcol" style="left:{100 + i * 590}px;top:670px;width:540px">
  <div class="bgnum" style="right:0;top:-40px;font-size:220px">{n}</div>
  <div class="coltitle reveal" style="position:relative">{t}</div>
  <p class="ink-t reveal" style="position:relative;font-size:26px;line-height:1.5;margin-top:18px">{b}</p></div>"""
                  for i, (n, t, b) in enumerate(cols))
add("ink", f"""
<div class="abs coral hatch" style="left:0;top:610px;width:1920px;height:470px"></div>
<div class="abs eyebrow reveal" style="left:100px;top:80px">The one research gap</div>
<h2 class="abs statement cream-t reveal" style="left:100px;top:130px;width:1720px">No compact model can diagnose from
<span class="coral-t">whichever</span> of lung sound, X-ray and triage record a clinic has, offline</h2>
<p class="abs reveal" style="left:100px;top:470px;width:1500px;font-size:30px;font-weight:300;color:var(--cream)">Each part
exists in the literature. No system has all three. Ternary-Diagnostic is built for the intersection.</p>
{gapcols}
{foot(2, [0, 1, 2], "coral")}
""", "Presenter: Ahmed. This is the one gap the whole project answers. Three properties exist separately in the "
     "literature: multimodal respiratory models, ternary or 1-bit models, and methods for missing or unpaired inputs. No "
     "published system has all three at once. The tags at the bottom of every slide show which part of this gap that "
     "slide addresses.")

# ================================================================ 3 why it matters
stats3 = [("740,000", "children under five died of pneumonia in 2019 [1]"),
          ("3M+", "deaths from COPD every year [2]"),
          ("61%", "of Pakistan's population lives in rural areas [3]")]
stat_html = "".join(f"""<div class="reveal" style="margin-bottom:46px"><div class="stat ink-t" style="font-size:150px">{n}</div>
<div class="lab ink-t">{l}</div></div>""" for n, l in stats3)
tiles = [("Lung sound", "A digital stethoscope recording, if a device is there"),
         ("Chest X-ray", "Only where a machine or a referral exists"),
         ("Triage record", "Age, vital signs and danger signs: nearly always"),
         ("No connection", "Cloud AI is not an option; the laptop must work alone")]
tile_html = "".join(f"""<div class="side reveal" style="position:absolute;left:{(i % 2) * 520}px;top:{(i // 2) * 210}px;
width:490px;height:180px"><div class="sv">{t}</div><div class="sl">{b}</div></div>""" for i, (t, b) in enumerate(tiles))
add("cream", f"""
<div class="abs coral hatch" style="left:0;top:0;width:700px;height:1080px"></div>
<div class="abs" style="left:90px;top:120px;width:560px">{stat_html}</div>
{head("Why the gap matters", "A rural clinic triages with no specialist, no radiologist and weak internet", x=790, y=110, w=1040)}
<p class="abs body reveal" style="left:790px;top:420px;width:1040px">Which inputs exist changes from visit to visit:</p>
<div class="abs" style="left:790px;top:500px;width:1040px;height:400px">{tile_html}</div>
<div class="src" style="left:790px;width:1030px">In a study of 185 physicians and students, only pulmonologists recognised recorded lung sounds markedly better [4].</div>
{foot(3, [0, 1, 2])}
""", "Presenter: Ahmed. The setting explains each part of the gap. Pneumonia and COPD are the two big respiratory "
     "killers. In rural Pakistan the first contact is a Basic Health Unit: no radiologist, no pulmonologist, unreliable "
     "internet. What is available changes per visit, so the tool must run offline and must not fail when an input is "
     "missing.")

# ================================================================ 4 gap map
def cell(v: str) -> str:
    return {"Yes": '<span class="yes">Yes</span>', "Partly": '<span class="part">Partly</span>',
            "No": '<span class="no">—</span>'}[v]


rows4 = [
    ("AST, Patch-Mix (audio) [12], [13]", "No", "No", "No", "87 M parameters, FP32"),
    ("CheXNet (X-ray) [14]", "No", "No", "No", "Server-class DenseNet-121"),
    ("ViT-1.58b, BitMedViT [8], [9]", "No", "Yes", "No", "Ternary, images only"),
    ("Bio_ClinicalBERT, Meerkat [15], [16]", "No", "No", "No", "110 M to 8 B parameters"),
    ("RespLLM [5]", "Partly", "No", "Partly", "Audio + text inside an LLM"),
    ("MultiSense-Pneumo [6]", "Partly", "Partly", "Partly", "Cough, not auscultation; hand-set weights"),
    ("Unpaired learning [10], [11]", "No", "No", "Partly", "Missing inputs at test time open"),
]
trs = "".join(f"<tr class='reveal'><td class='w'>{a}</td><td>{cell(b)}</td><td>{cell(c)}</td><td>{cell(d)}</td>"
              f"<td class='why'>{e}</td></tr>" for a, b, c, d, e in rows4)
trs += ("<tr class='ours reveal'><td class='w'>Ternary-Diagnostic</td><td><span class='yes'>Yes</span></td>"
        "<td><span class='yes'>Yes</span></td><td><span class='yes'>Yes</span></td>"
        "<td class='why'>Fusion learned on pseudo-sets (stated limitation)</td></tr>")
add("cream", f"""
{head("Evidence for the gap", "Existing work covers each part of the gap, never all three at once")}
<table class="abs grid" style="left:100px;top:330px;width:1720px">
<thead><tr><th style="width:470px">Work</th><th>3 inputs</th><th>1.58-bit, offline</th><th>Any subset</th>
<th style="width:520px">Why it falls short here</th></tr></thead><tbody>{trs}</tbody></table>
{src("Full comparison with 60 IEEE references: SRS and Literature Review, Section 7.7.")}
{foot(4, [0, 1, 2])}
""", "Presenter: Ahmed. Each row is a family of published work, scored on the three parts of the gap. Ternary vision "
     "transformers solve size but use images only. RespLLM and MultiSense-Pneumo are multimodal but large or use hand-set "
     "fusion weights. Unpaired learning addresses separate datasets but leaves missing inputs at test time open. Our row "
     "is the only one with all three. The limitation we state openly: our fusion is trained on pseudo-sets, because no "
     "dataset has all three inputs for the same patient.")

# ================================================================ 5 research questions
def rq(n, q, how, mark, ref, dark):
    t = "cream-t" if dark else "ink-t"
    return f"""<div class="bgnum{' light' if dark else ''}" style="right:50px;bottom:30px;font-size:260px">{n}</div>
<div class="eyebrow {'' if dark else 'ink-t'} reveal" style="position:relative">RQ{n[-1]} · {ref}</div>
<div class="coltitle {t} reveal" style="position:relative;margin-top:22px;font-size:66px;line-height:1.02">{q}</div>
<div class="reveal" style="position:relative;margin-top:36px"><div class="lab {t}" style="opacity:.75">Tested by</div>
<p class="{t}" style="font-size:28px;line-height:1.45;margin-top:8px">{how}</p></div>
<div class="reveal" style="position:relative;margin-top:26px"><div class="lab {t}" style="opacity:.75">Pass mark</div>
<p class="{t}" style="font-size:28px;line-height:1.45;margin-top:8px;font-weight:600">{mark}</p></div>"""


add("cream", f"""
<div class="abs coral hatch" style="left:0;top:0;width:960px;height:880px;padding:90px 80px 0 100px">{rq("01",
    "Do 1.58-bit encoders keep the accuracy of their FP32 teachers?",
    "The same split and metric code for the FP32 teacher and the ternary student, on lung sounds, X-rays and triage records",
    "Macro-F1 drop ≤ 5 points; pneumonia sensitivity drop ≤ 3 points", "NFR-03, NFR-04", False)}</div>
<div class="abs ink" style="left:960px;top:0;width:960px;height:880px;padding:90px 100px 0 80px">{rq("02",
    "How to fuse encoders from separate datasets when inputs are missing?",
    "All 7 input combinations against zero-imputation concatenation and a product of experts",
    "Above concatenation, and never below the best single branch", "NFR-05", True)}</div>
<div class="abs infobar" style="left:0;top:880px;width:1920px;height:200px">
  <div class="bartitle">Set by the clinic</div>
  <div class="barmeta">model &lt; 4 MB &nbsp;·&nbsp; answer &lt; 500 ms on a laptop CPU &nbsp;·&nbsp; 0 network calls
  &nbsp;·&nbsp; &lt; 2 GB memory</div></div>
{foot(5, [0, 1, 2])}
""", "Presenter: Ahmed. RQ1 is about the 1.58-bit part of the gap: can a ternary student keep the accuracy of a "
     "full-precision teacher on each kind of clinical input. RQ2 is about the missing-input part: how to fuse branches "
     "that never saw the same patient. Each has a numeric pass mark in the SRS. The bottom bar holds the deployment "
     "constraints that come from the clinic setting.")

# ================================================================ 6 requirements
def tag(text, kind):
    return f'<span class="st {kind}">{text}</span>'


req_rows = [("NFR-01 Size", "< 4 MB, ≥ 10× smaller", "3.44 MB, 11.6×", tag("Met", "met")),
            ("NFR-02 Latency", "Median < 500 ms", "462 ms (2 windows)", tag("Met", "met")),
            ("NFR-03 Accuracy kept", "Drop ≤ 5 points", "1.1 (text)", tag("Met · text", "met")),
            ("NFR-04 Pneumonia", "Drop ≤ 3 points", "7.0 (text) · D-07", tag("Not met", "bad")),
            ("NFR-05 Missing inputs", "Beat concatenation", "Code tested", tag("Pending", "pend")),
            ("NFR-07 Offline", "0 network calls", "0 in automated test", tag("Met", "met")),
            ("NFR-10 Memory", "< 2 GB", "425 MB", tag("Met", "met"))]
rtr = "".join(f"<tr class='reveal'><td class='w'>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>"
              for a, b, c, d in req_rows)
bigs = [("24", "functional requirements", "23 implemented, 1 partial"),
        ("13", "non-functional", "each with a numeric target"),
        ("10", "dated changes since the PD", "with reasons, SRS App. C")]
big_html = "".join(f"""<div class="side reveal" style="margin-bottom:18px;padding:18px 28px">
<div class="stat coral-t" style="font-size:80px">{n}</div><div class="sv" style="font-size:34px">{a}</div>
<div class="sl">{b}</div></div>""" for n, a, b in bigs)
add("cream", f"""
{head("Requirements", "The gap became 24 functional and 13 measurable non&#8209;functional requirements", w=1480)}
<div class="abs" style="left:100px;top:320px;width:470px">{big_html}</div>
<table class="abs grid" style="left:640px;top:330px;width:1180px">
<thead><tr><th>Requirement</th><th>Target</th><th>Measured, 4 Dec</th><th style="width:200px">Status</th></tr></thead>
<tbody>{rtr}</tbody></table>
{src("Every requirement has an ID, priority, source and verification method: SRS Sections 4 and 5.")}
{foot(6, [0, 1, 2])}
""", "Presenter: Ahmed. Every requirement has an ID, a priority, a source and a verification method. The table shows "
     "the measurable ones that map onto the gap. We report the failing one openly: the ternary text student loses 7 "
     "points of pneumonia sensitivity against a target of 3. It is defect D-07 with two fixes planned.")

# ================================================================ 7 change log
events = [("6 Oct", "Text data: MIMIC-IV-ED → NHAMCS", "MIMIC needs credentialed access; NHAMCS is open (CDC) [17]"),
          ("14 Oct", "Cleaner triage cohort", "A missing complaint revealed the label (defect D-06)"),
          ("26 Nov", "X-ray teacher pre-trained on ChestX-ray14", "112,120 images instead of a few thousand"),
          ("1 Dec", "One class order everywhere", "Audio chunks had pneumonia and COPD swapped (D-02)"),
          ("1 Dec", "Patient-level CV, leave-one-dataset-out", "Leakage and device bias in ICBHI [18], [19]"),
          ("4 Dec", "Latency stated for ≤ 2 audio windows", "Four windows took 1,176 ms (D-01)")]
ev_html = ""
for i, (d, t, why) in enumerate(events):
    cx = 300 + i * 264
    up = i % 2 == 0
    ev_html += f'<div class="tdot" style="left:{cx - 16}px;top:634px"></div>'
    ev_html += (f'<div class="abs date reveal" style="left:{cx - 110}px;top:{572 if up else 676}px;width:220px">{d}</div>')
    ev_html += (f'<div class="abs card reveal" style="left:{cx - 220}px;top:{320 if up else 728}px;width:440px;height:215px;padding:26px 32px">'
                f'<div class="ct" style="font-size:34px">{t}</div><p class="cx" style="font-size:23px;margin-top:10px">{why}</p></div>')
add("cream", f"""
{head("Changes since the Proposal Defense", "Ten dated changes since the Proposal Defense, each forced by evidence")}
<div class="tline" style="left:100px;top:646px;width:1720px"></div>
{ev_html}
<div class="src">Six of the ten shown; all ten with reasons: SRS Appendix C.</div>
{foot(7, [0, 2])}
""", "Presenter: Ahmed. The rubric asks for changes since the Proposal Defense. These six are the main ones; all ten, "
     "with reasons, are in SRS Appendix C. Each was forced by evidence: data access, a label leak, a defect found by a "
     "test, or a latency measurement.")

# ================================================================ 8 architecture
lanes = [("Lung sound", "WAV · 5 s windows", "SincNet → ternary CNN → bidirectional state-space", "2.27 M params · 0.74 MB"),
         ("Chest X-ray", "PNG or JPEG", "Ternary vision transformer, DeiT-Tiny shape", "3.70 M params · 1.06 MB"),
         ("Triage record", "≤ 16 tokens", "6-layer ternary transformer, distilled from Bio_ClinicalBERT",
          "3.17 M params · 0.81 MB")]
ln_html = ""
for i, (a, b, c, d) in enumerate(lanes):
    y = 330 + i * 200
    ln_html += box(100, y, 300, 160, f'<div class="sv">{a}</div><div class="sl">{b}</div>', "side reveal")
    ln_html += box(470, y, 640, 160, f'<div class="ct cream-t">{c}</div><div class="lab coral-t" style="margin-top:12px">{d}</div>',
                   "ink pad reveal")
    ln_html += box(1180, y + 20, 250, 120, '<div class="ct" style="font-size:30px;text-align:center">Projector +<br>reliability</div>',
                   "card2 reveal")
arrows = ""
for i in range(3):
    y = 410 + i * 200
    arrows += f'<line x1="402" y1="{y}" x2="462" y2="{y}"/><line x1="1112" y1="{y}" x2="1172" y2="{y}"/>'
    arrows += f'<line x1="1432" y1="{y}" x2="1492" y2="{min(max(y, 470), 620)}"/>'
arrows += '<line x1="1660" y1="772" x2="1660" y2="796"/>'
add("cream", f"""
{head("Architecture", "Three ternary encoders feed one availability-aware fusion, all on the laptop")}
<svg class="arrows" viewBox="0 0 1920 1080">{arrows}</svg>
{ln_html}
<div class="abs coral hatch reveal" style="left:1500px;top:330px;width:320px;height:440px;padding:36px 30px">
  <div class="bgnum" style="position:absolute;right:16px;bottom:-20px;font-size:200px">Σ</div>
  <div class="coltitle" style="position:relative;font-size:60px">Set fusion</div>
  <p class="ink-t" style="position:relative;font-size:24px;line-height:1.45;margin-top:14px">Weights from reliability. A missing
  branch is skipped, never zero-filled.</p></div>
<div class="abs ink reveal" style="left:1500px;top:800px;width:320px;height:160px;padding:20px 28px">
  <div class="ct cream-t" style="font-size:34px">Report</div>
  <p class="cream-t" style="font-size:20px;line-height:1.4;margin-top:6px">4 classes, confidence, each branch's view, conflict warning</p></div>
<div class="abs reveal" style="left:100px;top:950px;width:1350px;font-size:24px;color:var(--ink)"><b class="coral-t">Total 3.44 MB</b>
 &nbsp;·&nbsp; ternary weights, 8-bit activations in the encoders &nbsp;·&nbsp; fusion and heads 0.82 MB &nbsp;·&nbsp; CPU only</div>
{foot(8, [0, 1, 2])}
""", "Presenters: Furqan (audio lane), Hassaan (X-ray lane), Ahmed (text lane and fusion). Each input has its own "
     "ternary encoder. A projector maps each one to a shared space and a small head scores how reliable that branch is "
     "for this patient. Set fusion weights the branches that are present; a missing branch is skipped rather than filled "
     "with zeros. The report shows four-class probabilities, confidence, what each branch said and a conflict warning.")

# ================================================================ 9 decisions
decs = [("T", "Ternary training with distillation", "instead of INT8 post-training quantization",
         "11.6× smaller than FP32 overall. INT8 stays as a baseline, so the ternary claim is tested.", "1.58-bit"),
        ("S", "SincNet + state-space scan", "on the raw waveform, instead of a log-Mel transformer (AST, 87 M)",
         "Linear time in recording length; band-pass filters learned with few parameters [20].", "1.58-bit"),
        ("F", "Availability-aware set fusion", "instead of zero-imputation concatenation",
         "Any subset of inputs works; zeros are never presented to the model as evidence.", "any subset"),
        ("P", "Pseudo-sets from separate datasets", "instead of paired data, which does not exist",
         "Same-class samples from different patients; a product of experts checks the assumption.", "3 inputs + any subset")]
dec_html = "".join(f"""<div class="abs card reveal" style="left:{100 + (i % 2) * 880}px;top:{320 + (i // 2) * 320}px;width:840px;height:290px">
<div style="display:flex;gap:26px;align-items:flex-start"><div class="icon">{g}</div><div style="flex:1">
<div class="ct">{t}</div><div class="alt">{a}</div></div><div class="ptag">{p}</div></div>
<p class="cx" style="margin-top:22px;font-size:27px">{w}</p></div>""" for i, (g, t, a, w, p) in enumerate(decs))
add("cream", f"""
{head("Design decisions", "Each design choice answers one part of the gap, against a named alternative")}
{dec_html}
{src("Fifteen decisions with alternatives and reasons: SDS Section 8.")}
{foot(9, [0, 1, 2])}
""", "Presenter: Ahmed. Four of the fifteen recorded design decisions. Each names the alternative we rejected and keeps "
     "it as a baseline where possible, so the comparison is measured rather than taken on trust.")

# ================================================================ 10 RQ1 result
def bars(groups, series, vmax, h=440, fmt="{:.3f}", colors=("var(--coral-dark)", "var(--coral)"), bw=74):
    out = ""
    for label, vals in groups:
        bs = "".join(f'<div class="bar" style="height:{v / vmax * h:.0f}px;width:{bw}px;background:{colors[k]}">'
                     f'<span>{fmt.format(v)}</span></div>' for k, v in enumerate(vals))
        out += f'<div class="grp"><div class="bars" style="height:{h}px">{bs}</div><div class="gl">{label}</div></div>'
    legend = "".join(f'<span><i style="background:{colors[k]}"></i>{s}</span>' for k, s in enumerate(series))
    return f'<div class="legend">{legend}</div><div class="chart">{out}</div>'


chart10 = bars([("Macro-F1", (0.458, 0.447)), ("Accuracy", (0.511, 0.509)), ("AUROC", (0.771, 0.761)),
                ("Pneumonia recall", (0.523, 0.453))], ["FP32 teacher (Bio_ClinicalBERT)", "Ternary student"], 1.0, h=360)
add("cream", f"""
{head("Result · RQ1 on triage records", "The ternary text student stays within 1.1 macro-F1 points of its 110 M teacher", w=1080)}
<div class="abs reveal" style="left:100px;top:430px;width:1040px">{chart10}</div>
<div class="abs ink" style="left:1240px;top:0;width:680px;height:1080px;padding:110px 70px 0 70px">
  <div class="reveal"><div class="stat cream-t" style="font-size:130px">−1.1</div><div class="lab cream-t">points macro-F1 · target ≤ 5 · met</div></div>
  <div class="reveal" style="margin-top:56px"><div class="stat coral-t" style="font-size:130px">−7.0</div>
  <div class="lab cream-t">points pneumonia recall · target ≤ 3 · not met</div>
  <p class="cream-t" style="font-size:24px;line-height:1.5;margin-top:12px;opacity:.85">Defect D-07. Fix: class weighting and a
  pneumonia threshold chosen on validation data.</p></div>
  <div class="reveal" style="margin-top:50px"><div class="stat cream-t" style="font-size:130px">35×</div>
  <div class="lab cream-t">fewer parameters · 3.17 M against ~110 M</div></div></div>
<div class="src" style="width:1060px">NHAMCS emergency-department visits 2016–2022 [17], clean cohort of 14,127 visits, held-out test split. Audio and X-ray students: Colab runs in progress.</div>
{foot(10, [1], "split")}
""", "Presenter: Ahmed. First evidence for RQ1. On the clean NHAMCS cohort the ternary student is 1.1 macro-F1 points "
     "below its full-precision Bio_ClinicalBERT teacher, inside the 5-point target, with about 35 times fewer parameters. "
     "Pneumonia recall falls 7 points, outside the 3-point target; it is defect D-07 with two planned fixes. The absolute "
     "macro-F1 of about 0.45 shows that a triage record alone carries limited information, which is why the other two "
     "inputs matter.")

# ================================================================ 11 size and latency
st11 = [("3.44 MB", "deployed model"), ("11.6×", "smaller than FP32"), ("462 ms", "median, 2 audio windows"),
        ("425 MB", "peak memory")]
st11_html = "".join(f'<div class="reveal" style="width:410px"><div class="stat ink-t" style="font-size:120px">{n}</div>'
                    f'<div class="lab ink-t">{l}</div></div>' for n, l in st11)
size_chart = bars([("Audio", (9.11, 0.74)), ("X-ray", (14.78, 1.06)), ("Text", (12.66, 0.81)), ("Fusion, heads", (3.26, 0.82))],
                  ["FP32 (MB)", "Deployed (MB)"], 15.5, h=300, fmt="{:.2f}", colors=("var(--gray)", "var(--coral)"), bw=64)
lat = [("1 window", 275), ("2 windows", 462), ("4 windows", 1176), ("7 windows", 1862)]
lat_bars = "".join(f'<div class="grp"><div class="bars" style="height:300px"><div class="bar" style="height:{v / 1900 * 300:.0f}px;'
                   f'width:120px;background:{"var(--ink)" if v < 500 else "var(--coral)"}"><span>{v:,}</span></div></div>'
                   f'<div class="gl">{l}</div></div>' for l, v in lat)
target_y = 300 - 500 / 1900 * 300
lat_chart = (f'<div class="legend"><span><i style="background:var(--ink)"></i>within target</span><span><i style="background:'
             f'var(--coral)"></i>above 500 ms</span><span><i style="background:none;border-top:4px dashed var(--coral);height:0;align-self:center"></i>500 ms target</span></div><div class="chart" style="position:relative">{lat_bars}'
             f'<div class="target" style="top:{target_y + 0:.0f}px"></div></div>')
add("cream", f"""
<div class="abs coral hatch" style="left:0;top:0;width:1920px;height:400px"></div>
<div class="abs" style="left:100px;top:64px;width:1720px"><div class="eyebrow ink-t reveal">Result · deployment constraints</div>
<h2 class="title reveal" style="font-size:76px">The full three-branch system is 3.44 MB and answers in 462 ms on a laptop CPU</h2></div>
<div class="abs" style="left:100px;top:250px;width:1720px;display:flex;gap:30px">{st11_html}</div>
<div class="abs reveal" style="left:100px;top:470px;width:820px"><div class="lab">Model size per component</div>{size_chart}</div>
<div class="abs reveal" style="left:1000px;top:470px;width:820px"><div class="lab">Median latency (ms), full diagnosis, 6 threads</div>{lat_chart}</div>
{src("Measured 4 Dec 2026 on the team laptop with untrained weights (timing does not depend on weight values). Audio is capped at 2 windows (defect D-01).")}
{foot(11, [1])}
""", "Presenter: Ahmed. The deployment constraints are met with the deployment setting. The whole system is 3.44 MB, "
     "11.6 times smaller than the same model in FP32. A full diagnosis with two audio windows takes 462 ms median. With "
     "four windows it took 1,176 ms, so we logged defect D-01 and capped the audio at two windows. Peak memory is 425 MB "
     "against a 2 GB budget.")

# ================================================================ 12 evaluation design
add("cream", f"""
{head("Evaluation design", "We evaluate by patient, because splitting by breathing cycle turns 0.50 into 0.98")}
<div class="abs coral hatch reveal" style="left:100px;top:330px;width:540px;height:600px;padding:44px 46px">
  <div class="lab ink-t">Same model, two splits [18]</div>
  <div class="stat ink-t" style="font-size:150px;margin-top:20px;opacity:.45">0.98</div>
  <p class="ink-t" style="font-size:24px;line-height:1.4">macro-F1 when one patient's breathing cycles sit in both train and test</p>
  <div class="stat ink-t" style="font-size:150px;margin-top:26px">0.50</div>
  <p class="ink-t" style="font-size:24px;line-height:1.4">macro-F1 when the split is by patient</p></div>
<div class="abs card reveal" style="left:690px;top:330px;width:540px;height:600px;padding:44px 46px">
  <div class="lab coral-t">Device shortcut [19]</div>
  <div class="stat ink-t" style="font-size:150px;margin-top:20px">122/126</div>
  <p class="cx" style="font-size:26px">ICBHI patients were recorded on one device, so a model can learn the device instead of the disease.</p>
  <div class="lab coral-t" style="margin-top:34px">Our controls</div>
  <p class="cx" style="font-size:26px">One 100–2000 Hz band for every dataset, leave-one-dataset-out, a dataset probe and an adversarial head.</p></div>
<div class="abs ink reveal" style="left:1280px;top:330px;width:540px;height:600px;padding:44px 46px">
  <div class="lab coral-t">Audio baseline, FP32</div>
  <div class="stat cream-t" style="font-size:150px;margin-top:20px">0.570</div>
  <p class="cream-t" style="font-size:24px;line-height:1.45">macro-F1 · 3 classes · 193 patients · patient-grouped 5-fold cross-validation</p>
  <div style="display:flex;gap:40px;margin-top:36px"><div><div class="stat coral-t" style="font-size:80px">74.6%</div>
  <div class="lab cream-t">accuracy</div></div><div><div class="stat coral-t" style="font-size:80px">0.834</div>
  <div class="lab cream-t">AUROC</div></div></div>
  <p class="cream-t" style="font-size:22px;line-height:1.45;margin-top:26px;opacity:.8">The bar the ternary audio student must stay close to.</p></div>
{foot(12, [0, 1])}
""", "Presenter: Furqan. Why our audio numbers look lower than many papers. A 2026 benchmark showed the same model "
     "scoring 0.98 macro-F1 when breathing cycles of one patient are in both train and test, and 0.50 when the split is "
     "by patient. ICBHI also has a device shortcut: 122 of 126 patients were recorded on one device. So we evaluate by "
     "patient and test leave-one-dataset-out. Our FP32 audio baseline reaches 0.570 macro-F1 and 0.834 AUROC over 193 "
     "patients; this is the bar for the ternary audio student.")

# ================================================================ 13 testing
chain = [("Requirement", "NFR-07 · 0 network calls during a diagnosis"), ("Test case", "TC-S02 · system level"),
         ("Automated test", "test_inference_makes_no_network_connection"), ("Result", "Pass · JUnit report, 4 Dec 2026")]
chain_html = "".join(f"""<div class="side reveal" style="position:absolute;left:0;top:{i * 150}px;width:760px;height:118px;padding:20px 30px">
<div class="lab coral-t">{k}</div><div style="font-size:27px;margin-top:8px;color:var(--ink);font-weight:600">{v}</div></div>"""
                     for i, (k, v) in enumerate(chain))
chain_html += "".join(f'<div class="vline" style="left:380px;top:{118 + i * 150}px"></div>' for i in range(3))
squares = "".join(f'<i class="{"fx" if k < 8 else "op"}"></i>' for k in range(9))
add("cream", f"""
<div class="abs ink" style="left:0;top:0;width:560px;height:1080px;padding:100px 0 0 100px">
  <div class="eyebrow reveal">Executed 4 Dec 2026</div>
  <div class="reveal" style="margin-top:40px"><div class="stat cream-t" style="font-size:170px">227</div><div class="lab cream-t">automated tests</div></div>
  <div class="reveal" style="margin-top:40px"><div class="stat coral-t" style="font-size:170px">0</div><div class="lab cream-t">failures</div></div>
  <div class="reveal" style="margin-top:40px"><div class="stat cream-t" style="font-size:170px">62 s</div><div class="lab cream-t">full run on a laptop</div></div></div>
{head("Test strategy and traceability", "Every requirement traces to a test case, a test and a result", x=640, w=1180)}
<div class="abs" style="left:640px;top:340px;width:760px;height:600px">{chain_html}</div>
<div class="abs reveal" style="left:1470px;top:340px;width:350px">
  <div class="lab">9 defects logged</div><div class="sq">{squares}</div>
  <p class="cx" style="font-size:24px;margin-top:18px"><b class="coral-t">8 fixed</b>, each guarded by a test.
  <b>1 open:</b> D-07, pneumonia recall.</p>
  <p class="cx" style="font-size:22px;margin-top:24px">All 37 requirements map to test cases. Levels: unit, integration, system, evaluation.</p></div>
{foot(13, [0, 1, 2], "split")}
""", "Presenter: Ahmed. Traceability is automated: each test is mapped to a requirement ID, and the Test Plan tables are "
     "generated from the JUnit report, so they cannot drift from the code. The chain in the middle is one example: the "
     "offline requirement, its test case, the test that blocks every socket during a diagnosis, and the result. Nine "
     "defects are logged; eight are fixed and each fix is guarded by a test.")

# ================================================================ 14 MVS
works = ["All 7 input combinations, from WAV, PNG, JPEG and typed vital signs to the report, on a CPU",
         "Riskiest idea proven on one branch: the ternary text student is within 1.1 points of its teacher",
         "Three separately trained branches join into one package by a tested tool",
         "Size, latency, memory and offline targets met"]
works_html = "".join(f'<div class="reveal" style="display:flex;gap:24px;margin-bottom:34px"><div class="icon">✓</div>'
                     f'<p style="font-size:28px;line-height:1.4;color:var(--ink)">{w}</p></div>' for w in works)
steps = [("Run the text, X-ray and audio Colab notebooks", "Running", "pend"),
         ("Download the three student checkpoints", "Next", "pend"),
         ("build_mvs_package.py: join, average, reload", "Ready", "met"),
         ("Launch the local interface on 127.0.0.1", "Ready", "met"),
         ("Demo all 7 combinations with Wi-Fi off", "Planned", "pend")]
steps_html = "".join(f"""<div class="reveal" style="display:flex;align-items:center;gap:26px;margin-bottom:30px">
<div class="num">{i + 1}</div><p style="flex:1;font-size:27px;line-height:1.35;color:var(--cream)">{t}</p>{tag(s, k + " onink")}</div>"""
                     for i, (t, s, k) in enumerate(steps))
add("cream", f"""
{head("Minimum viable solution", "The MVS already runs end to end on real file formats", w=860)}
<div class="abs" style="left:100px;top:340px;width:820px"><div class="lab coral-t" style="margin-bottom:28px">Works today</div>{works_html}</div>
<div class="abs ink" style="left:1000px;top:0;width:920px;height:1080px;padding:100px 90px 0 80px">
  <div class="eyebrow reveal">Path to the live demonstration</div>
  <div class="coltitle cream-t reveal" style="margin:20px 0 44px;font-size:64px">Five steps, three done in code</div>{steps_html}</div>
<div class="src" style="width:860px">MVS as defined in the proposal: three quantized encoders, each giving its own diagnosis, combined by averaging, offline in a local interface.</div>
{foot(14, [0, 1, 2], "split")}
""", "Presenter: Ahmed. The full inference path already runs end to end from real file formats, for all seven "
     "combinations of inputs. The riskiest idea, a ternary encoder that keeps its teacher's accuracy, is proven on the "
     "text branch. The remaining steps are training runs on Colab; then one command joins the three students into the "
     "demo package, and that tool is already covered by an automated test.")

# ================================================================ 15 risks
risks = [("Ternary audio state-space model loses accuracy", "8-bit step-size and state projections; plain Mamba scan; full precision [21]",
          "Projection and scan option tests"),
         ("Learned fusion not ready in time", "Plain averaging of the branches (the MVS rule)", "MVS package test"),
         ("Latency above 500 ms", "Cap audio at 2 windows, or 1 on slow laptops", "Window-cap test; TC-P02"),
         ("Ternary model below its target", "INT8 post-training quantization of the teacher", "INT8 tests; baseline run"),
         ("Audio learns the dataset, not the disease", "Leave-one-dataset-out as headline; adversarial head",
          "Cross-validation and adversarial tests")]
rk = "".join(f"<tr class='reveal{' hot' if i == 0 else ''}'><td class='w'>{a}</td><td>{b}</td><td>{c}</td></tr>"
             for i, (a, b, c) in enumerate(risks))
add("cream", f"""
{head("Technical risk", "The riskiest part is the ternary audio state-space model, and every risk has a tested fallback")}
<table class="abs grid" style="left:100px;top:340px;width:1720px">
<thead><tr><th style="width:600px">Risk</th><th>Fallback</th><th style="width:470px">Fallback tested by</th></tr></thead>
<tbody>{rk}</tbody></table>
{src("Design risks and responses: SDS Section 11; remaining risks with tested fallbacks: Baseline Verification and MVS Report, Section 4.4.")}
{foot(15, [1, 2])}
""", "Presenter: Furqan. The riskiest component is the ternary audio state-space model, because published work shows "
     "that state-space scans are sensitive to low precision. Every risk has a fallback that is already implemented and "
     "covered by a test, so no single risk can stop the demonstration.")

# ================================================================ 16 progress
gx, gw, weeks = 740, 1080, 33
wk = gw / weeks
ms = [("M1 Proposal, data access, ontology", 0, 4, "done"), ("M2 Teachers, baselines, ternary encoders", 4, 12, "prog"),
      ("M3 MVS, SRS, SDS, test plan, repository", 12, 17, "prog"), ("M4 Alignment, reliability, fusion", 17, 25, "plan"),
      ("M5 Evaluation, CPU benchmark, app", 25, 28, "plan"), ("M6 Industrial evaluation", 28, 29, "plan"),
      ("M7 Final report, reproducibility guide", 29, 33, "plan")]
g_html = ""
for i, (name, a, b, k) in enumerate(ms):
    y = 400 + i * 68
    g_html += f'<div class="abs gname reveal" style="left:100px;top:{y}px;width:620px">{name}</div>'
    g_html += f'<div class="abs gbar {k} reveal" style="left:{gx + a * wk:.0f}px;top:{y + 4}px;width:{(b - a) * wk:.0f}px"></div>'
today = gx + 13 * wk
add("cream", f"""
{head("Planned against done", "M1 is done, M2 and M3 are in progress, and the Semester 8 code is already written")}
<div class="abs lab" style="left:{gx}px;top:345px;width:{17 * wk:.0f}px;text-align:center">Semester 7</div>
<div class="abs lab" style="left:{gx + 17 * wk:.0f}px;top:345px;width:{16 * wk:.0f}px;text-align:center">Semester 8</div>
<div class="abs" style="left:{gx + 17 * wk:.0f}px;top:340px;width:2px;height:560px;background:rgba(26,26,26,.15)"></div>
{g_html}
<div class="abs today" style="left:{today:.0f}px;top:380px;height:510px"></div>
<div class="abs lab coral-t" style="left:{today + 14:.0f}px;top:862px;width:300px">Today · week 13</div>
<div class="abs gleg" style="left:100px;top:930px"><span><i class="gbar done"></i>Done</span><span><i class="gbar prog"></i>In progress</span>
<span><i class="gbar plan"></i>Planned (code for M4 and M5 already written and tested)</span></div>
{foot(16, [0, 1, 2])}
""", "Presenter: Hassaan. Planned against done, from proposal Table 8. M1 is complete. M2 is done for text and the FP32 "
     "audio baseline; the X-ray and ternary audio runs are on Colab now, so M2 is late by about a week. M3 is this "
     "defense: documents and repository are done and the demo steps are under way. The fusion and benchmark code for "
     "Semester 8 is already written and tested. Re-planning: training moved to Colab after the laptop could no longer "
     "run PyTorch, and results are saved to Drive after every phase.")

# ================================================================ 17 contributions
team = [("FB", "Furqan Ahmad Basra", "Audio branch", "34 commits · 4 Oct to 3 Dec",
         ["Preprocessing for ICBHI, KAUH, BRACETS and TR", "FP32 SincNet-CNN-Mamba model, nine documented runs",
          "Patient-grouped cross-validation, ablations, data requests"]),
        ("MH", "Malik Muhammad Hassaan", "Chest X-ray branch", "2 commits · 36 files, 1,224 lines",
         ["Six-step pipeline: quality check, CLAHE, ternary ViT", "Manifests with patient-level splits: ChestX-ray14, Kermany, TBX11K",
          "Training loop and tests"]),
        ("AI", "Ahmed Ibrahim", "Text branch and integration", "13 commits · 24 Nov to 2 Dec",
         ["NHAMCS cohort, tokenizer, teacher and ternary student", "Quantization, fusion, export, engine, evaluation",
          "Colab notebooks and Mid Defense documents"])]
tm = "".join(f"""<div class="abs card reveal" style="left:{100 + i * 590}px;top:330px;width:540px;height:600px">
<div style="display:flex;gap:24px;align-items:center"><div class="icon big">{ini}</div><div>
<div class="ct" style="font-size:38px">{name}</div><div class="lab coral-t" style="margin-top:6px">{role}</div></div></div>
<div class="lab" style="margin-top:28px">{git}</div>
<ul class="dash">{''.join(f'<li>{x}</li>' for x in items)}</ul></div>""" for i, (ini, name, role, git, items) in enumerate(team))
add("cream", f"""
{head("Individual contribution", "Each member owns one branch, and all three meet in one integration package")}
{tm}
{src("Git history of the shared repository: branches main, image-pipeline and Ahmed-ibrahim. Shared class order and branch interface: SDS Section 6.1.")}
{foot(17, [0])}
""", "Each member speaks for 20 seconds about their own card. The branches meet at two agreed points: one class order "
     "(0 normal, 1 pneumonia, 2 COPD, 3 other) and the branch interface contract in the SDS. Commit counts differ "
     "because members commit at different granularity; the files and features listed are the substance.")

# ================================================================ 18 semester 8
nxt = [("01", "Train", "Audio and X-ray ternary students on Colab; fix D-07 on text", "1.58-bit"),
       ("02", "Fuse", "Learn reliability-weighted fusion on pseudo-sets", "3 inputs · any subset"),
       ("03", "Test", "All 7 input subsets against concatenation and a product of experts; leave-one-dataset-out", "any subset"),
       ("04", "Validate", "Clinician review of the report, live offline demo, final report", "all three")]
nx = ""
for i, (n, t, b, p) in enumerate(nxt):
    last = i == 3
    cls = "ink" if last else ("coral hatch" if i == 0 else "card")
    tc = "cream-t" if last else "ink-t"
    nx += f"""<div class="abs {cls} reveal" style="left:{100 + i * 440}px;top:330px;width:410px;height:560px;padding:40px 36px">
<div class="bgnum{' light' if last else ''}" style="position:absolute;right:20px;top:0;font-size:200px">{n}</div>
<div class="coltitle {tc}" style="position:relative;font-size:78px;margin-top:130px">{t}</div>
<p class="{tc}" style="position:relative;font-size:27px;line-height:1.45;margin-top:18px">{b}</p>
<div class="lab {'coral-t' if not i == 0 else 'ink-t'}" style="position:absolute;left:36px;bottom:36px">{p}</div></div>"""
add("cream", f"""
{head("Semester 8", "Semester 8 closes the gap: train, fuse, then test with every input missing in turn")}
{nx}
<div class="abs reveal" style="left:100px;top:920px;width:1720px;font-size:26px;color:var(--ink)"><b class="coral-t">Open items owned now:</b>
 defect D-07, a team agreement on the branch interface (TBD-5), a clinician review (TBD-4).</div>
{foot(18, [0, 1, 2])}
""", "Presenter: Furqan. Semester 8 has four steps, and each one closes part of the gap. The final test, with every input "
     "missing in turn, is the direct answer to RQ2.")

# ================================================================ 19 conclusions
concl = [("01", "One gap", "No compact model diagnoses from whichever of lung sound, X-ray and triage record a clinic has, offline."),
         ("02", "RQ1, first answer", "On triage records the ternary student stays within 1.1 macro-F1 points of its FP32 teacher."),
         ("03", "A working system", "3.44 MB, 462 ms, 425 MB, no network; 227 tests pass; RQ2 code is ready for Semester 8.")]
cc = "".join(f"""<div class="reveal" style="display:flex;gap:30px;margin-bottom:40px"><div class="stat coral-t" style="font-size:80px;width:110px">{n}</div>
<div><div class="ct cream-t" style="font-size:44px">{t}</div><p class="cream-t" style="font-size:27px;line-height:1.45;margin-top:6px;opacity:.9">{b}</p></div></div>"""
             for n, t, b in concl)
docs = ["SRS and Literature Review", "System Design Specification", "Test Plan", "Baseline Verification and MVS Report",
        "Version-controlled repository"]
add("ink", f"""
<div class="abs eyebrow reveal" style="left:100px;top:80px">Conclusions</div>
<h2 class="abs title cream-t reveal" style="left:100px;top:120px;width:1120px">One gap, two questions, and a working system on the way to answering both</h2>
<div class="abs" style="left:100px;top:420px;width:1100px">{cc}</div>
<div class="abs coral hatch" style="left:1300px;top:0;width:620px;height:1080px;padding:100px 70px 0 70px">
  <div class="lab ink-t reveal">Delivered for the Mid Defense</div>
  {''.join(f'<div class="side reveal" style="margin-top:20px;padding:20px 26px"><div class="sv" style="font-size:32px">{d}</div></div>' for d in docs)}
  <div class="coltitle reveal" style="margin-top:60px;font-size:96px">Questions</div></div>
{foot(19, [0, 1, 2], "split")}
""", "Presenter: Ahmed. Three conclusions: the gap, the first answer to RQ1, and a working system. This slide stays on "
     "screen during questions.")

# ================================================================ 20 references
cited = [1, 2, 3, 4, 42, 43, 25, 17, 18, 35, 36, 7, 8, 14, 19, 20, 23, 51, 52, 9, 30]   # in slide order [1]..[21]
assert len(cited) == 21
refs = "".join(f'<li><b>[{i}]</b> {esc(REFS[n - 1])}</li>' for i, n in enumerate(cited, 1))
add("cream", f"""
{head("References", "Sources cited on these slides", y=60)}
<ol class="refs abs" style="left:100px;top:250px;width:1720px">{refs}</ol>
{foot(20, [])}
""", "Reference list for the citations on the slides. The full list of 60 references is in the SRS.")

# ================================================================ 21 backup
add("ink", f"""
<div class="abs eyebrow reveal" style="left:100px;top:80px">Backup · how 1.58-bit weights work</div>
<h2 class="abs title cream-t reveal" style="left:100px;top:120px;width:1720px">Every weight becomes −1, 0 or +1 with one scale per matrix, so multiplication becomes addition</h2>
<div class="abs coral hatch reveal" style="left:100px;top:380px;width:900px;height:560px;padding:44px 50px">
  <div class="lab ink-t">Weights (absmean) [7]</div>
  <p class="eq">γ = mean |W| &nbsp;&nbsp; W̃ = RoundClip(W / (γ + ε), −1, +1)</p>
  <div class="lab ink-t" style="margin-top:34px">Activations (absmax, 8 bits per token)</div>
  <p class="eq">x̃ = Clip(round(x · 127 / max |x|), −128, 127)</p>
  <div class="lab ink-t" style="margin-top:34px">Training</div>
  <p class="eq" style="font-size:30px">Straight-through estimator; the FP32 teacher distils into the ternary student</p></div>
<div class="abs" style="left:1080px;top:380px;width:740px">
  {''.join(f'<div class="reveal" style="display:flex;gap:24px;margin-bottom:34px"><div class="icon">{g}</div><p class="cream-t" style="font-size:28px;line-height:1.4">{t}</p></div>' for g, t in [
      ("2", "Two bits per weight on disk (packed), against 32"),
      ("±", "A ternary dot product needs no multiplications: add where +1, subtract where −1, skip where 0"),
      ("%", "87.9 % of all parameters are ternary; fusion and heads stay in higher precision"),
      ("8", "Optional 8-bit step-size and state projections in the audio state-space blocks [21]")])}</div>
{foot(21, [1], "split")}
""", "Backup for questions on quantization. The scale gamma is the mean absolute weight of the matrix; every weight is "
     "divided by it and rounded to -1, 0 or +1. Activations use 8 bits per token. The straight-through estimator lets "
     "gradients pass the rounding during training.")

assert len(slides) == TOTAL, len(slides)

# ================================================================ CSS
fonts = {name: base64.b64encode((HERE / "fonts" / f"{name}.woff2").read_bytes()).decode() for name in ("BebasNeue", "Inter")}
BASE = (HERE / "viewport-base.css").read_text(encoding="utf-8")
CSS = """
/* === EMBEDDED FONTS (SIL Open Font License) === */
@font-face{font-family:'Bebas Neue';font-weight:400;font-style:normal;src:url(data:font/woff2;base64,__BEBAS__) format('woff2')}
@font-face{font-family:'Inter';font-weight:300 700;font-style:normal;src:url(data:font/woff2;base64,__INTER__) format('woff2')}

/* === THEME: Coral (three surfaces: coral, ink, cream) === */
:root{--coral:#E85D5D;--coral-dark:#D44A4A;--cream:#F5F0E8;--cream-dark:#E8E0D4;--ink:#1A1A1A;--gray:#6B6B6B;
--light-gray:#B0B0B0;--white:#FFFFFF;--stage-bg:#111;--slide-bg:var(--cream);--ease:cubic-bezier(.16,1,.3,1)}
*{margin:0;padding:0;box-sizing:border-box}
__BASE__
.slide{font-family:'Inter',sans-serif;color:var(--ink)}
.slide.s-cream{background:var(--cream)} .slide.s-ink{background:var(--ink)}
.abs{position:absolute}
.coral{background:var(--coral)} .ink{background:var(--ink)}
.hatch{overflow:hidden}
.hatch::before{content:"";position:absolute;inset:0;pointer-events:none;
 background:repeating-linear-gradient(45deg,transparent,transparent 20px,rgba(0,0,0,.06) 20px,rgba(0,0,0,.06) 40px)}
.pad{padding:26px 34px}

/* === TYPE === */
.kick{font-family:'Bebas Neue';font-size:40px;letter-spacing:6px;color:var(--cream)}
h1.cover{font-family:'Bebas Neue';font-weight:400;font-size:240px;line-height:.86;letter-spacing:4px}
h1.cover span{color:var(--coral)}
.lead{font-size:36px;line-height:1.45;color:#333}
.team{font-size:24px;line-height:1.75;color:var(--gray);border-top:5px solid var(--ink);padding-top:24px}
.team b{color:var(--ink);font-weight:600}
.eyebrow{font-weight:700;font-size:21px;letter-spacing:5px;text-transform:uppercase;color:var(--coral)}
.hd .title{margin-top:16px}
.title{font-family:'Bebas Neue';font-weight:400;font-size:88px;line-height:.98;letter-spacing:2px;color:var(--ink)}
.statement{font-family:'Bebas Neue';font-weight:400;font-size:118px;line-height:.95;letter-spacing:2px}
.coltitle{font-family:'Bebas Neue';font-size:56px;letter-spacing:2px;line-height:1;color:var(--ink)}
.stat{font-family:'Bebas Neue';line-height:.92;letter-spacing:2px}
.lab{font-weight:700;font-size:19px;letter-spacing:3px;text-transform:uppercase;color:var(--gray);line-height:1.4}
.body{font-size:30px;line-height:1.5;color:var(--ink)}
.bgnum{font-family:'Bebas Neue';line-height:.85;color:rgba(0,0,0,.12);letter-spacing:4px;pointer-events:none;position:absolute}
.bgnum.light{color:rgba(245,240,232,.10)}
.src{position:absolute;left:100px;bottom:96px;width:1720px;font-size:19px;color:var(--gray);line-height:1.4}
.src.dark{color:var(--light-gray)}

/* === COMPONENTS === */
.side{background:var(--white);border-left:6px solid var(--coral);padding:28px 32px}
.sv{font-family:'Bebas Neue';font-size:44px;letter-spacing:2px;line-height:1}
.sl{font-size:24px;line-height:1.45;color:var(--gray);margin-top:10px}
.card{background:var(--white);border-top:7px solid var(--coral);padding:36px 40px}
.card2{background:var(--white);border-top:6px solid var(--ink);display:flex;align-items:center;justify-content:center}
.ct{font-family:'Bebas Neue';font-size:42px;letter-spacing:2px;line-height:1.02;color:var(--ink)}
.cx{font-size:25px;line-height:1.5;color:var(--gray);margin-top:14px}
.alt{font-size:22px;color:var(--gray);margin-top:8px;line-height:1.4}
.ptag{font-weight:700;font-size:16px;letter-spacing:2px;text-transform:uppercase;color:var(--coral);white-space:nowrap;padding-top:6px}
.icon{width:64px;height:64px;flex:0 0 64px;background:var(--coral);color:var(--white);font-family:'Bebas Neue';font-size:38px;
 display:flex;align-items:center;justify-content:center}
.icon.big{width:96px;height:96px;flex-basis:96px;font-size:52px}
.num{width:58px;height:58px;flex:0 0 58px;border-radius:50%;background:var(--coral);color:var(--ink);font-family:'Bebas Neue';
 font-size:34px;display:flex;align-items:center;justify-content:center}
.gapcol .coltitle{font-size:60px}
.infobar{background:var(--cream);display:flex;align-items:center;gap:60px;padding:0 100px 50px}
.bartitle{font-family:'Bebas Neue';font-size:60px;letter-spacing:2px;white-space:nowrap}
.barmeta{font-weight:600;font-size:26px;letter-spacing:2px;text-transform:uppercase;color:var(--gray);line-height:1.5}
.st{display:inline-block;font-weight:700;font-size:18px;letter-spacing:2px;text-transform:uppercase;padding:9px 16px;white-space:nowrap}
.st.met{background:var(--ink);color:var(--cream)} .st.bad{background:var(--coral);color:var(--ink)}
.st.pend{background:transparent;color:var(--gray);outline:2px solid var(--gray);outline-offset:-2px}
.st.met.onink{background:var(--coral);color:var(--ink)} .st.pend.onink{color:var(--light-gray);outline-color:var(--light-gray)}
ul.dash{list-style:none;margin-top:22px}
ul.dash li{font-size:25px;line-height:1.45;color:var(--ink);padding-left:34px;position:relative;margin-bottom:16px}
ul.dash li::before{content:"";position:absolute;left:0;top:17px;width:18px;height:4px;background:var(--coral)}

/* tables */
table.grid{border-collapse:collapse;font-size:22px}
table.grid th{font-weight:700;font-size:17px;letter-spacing:3px;text-transform:uppercase;text-align:left;color:var(--cream);
 background:var(--ink);padding:14px 18px}
table.grid td{padding:10px 18px;border-bottom:2px solid var(--cream-dark);background:var(--white);vertical-align:middle;line-height:1.3}
table.grid td.w{font-weight:600}
table.grid td.why{color:var(--gray)}
table.grid tr.ours td{background:var(--ink);color:var(--cream);border-bottom:none}
table.grid tr.ours td.why{color:var(--coral)}
table.grid tr.hot td{background:#FBE3DF}
.yes,.part,.no{display:inline-block;min-width:110px;text-align:center;font-family:'Bebas Neue';font-size:27px;letter-spacing:2px;padding:2px 10px}
.yes{background:var(--coral);color:var(--ink)}
.part{color:var(--coral-dark);outline:3px solid var(--coral);outline-offset:-3px;
 background:repeating-linear-gradient(45deg,transparent,transparent 6px,rgba(232,93,93,.15) 6px,rgba(232,93,93,.15) 12px)}
.no{color:var(--light-gray)}

/* timeline */
.tline{position:absolute;height:6px;background:var(--ink)}
.tline::after{content:"";position:absolute;inset:0;background:repeating-linear-gradient(90deg,transparent 0 20px,var(--cream) 20px 30px)}
.tdot{position:absolute;width:32px;height:32px;border-radius:50%;background:var(--coral);border:6px solid var(--cream);z-index:2}
.date{font-family:'Bebas Neue';font-size:40px;letter-spacing:2px;text-align:center;color:var(--coral)}

/* charts */
.legend{display:flex;gap:34px;font-size:21px;font-weight:600;color:var(--ink);margin:14px 0 56px}
.legend i{display:inline-block;width:22px;height:22px;margin-right:10px;vertical-align:-3px}
.chart{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:4px solid var(--ink)}
.grp{display:flex;flex-direction:column;align-items:center}
.bars{display:flex;gap:10px;align-items:flex-end}
.bar{position:relative}
.bar span{position:absolute;bottom:100%;left:50%;transform:translateX(-50%);font-family:'Bebas Neue';font-size:32px;letter-spacing:1px;
 padding-bottom:6px;white-space:nowrap}
.gl{position:absolute;margin-top:0}
.grp .gl{position:static;font-weight:700;font-size:18px;letter-spacing:2px;text-transform:uppercase;color:var(--gray);margin-top:14px;
 transform:translateY(100%);height:0}
.chart{margin-bottom:60px}
.target{position:absolute;left:0;right:0;border-top:4px dashed var(--coral)}
.target em{position:absolute;left:0;top:-30px;font-style:normal;font-weight:700;font-size:18px;letter-spacing:2px;
 text-transform:uppercase;color:var(--coral)}

/* test chain, defects */
.vline{position:absolute;width:4px;height:32px;background:var(--coral)}
.sq{display:grid;grid-template-columns:repeat(3,96px);gap:12px;margin-top:20px}
.sq i{display:block;width:96px;height:96px}
.sq i.fx{background:var(--coral)} .sq i.op{background:var(--ink)}

/* gantt */
.gname{font-size:24px;font-weight:600;line-height:1.5}
.gbar{height:30px}
.gbar.done{background:var(--ink)}
.gbar.prog{background:var(--coral);background-image:repeating-linear-gradient(45deg,transparent 0 8px,rgba(0,0,0,.12) 8px 16px)}
.gbar.plan{background:var(--cream-dark)}
.today{width:0;border-left:4px dashed var(--coral)}
.gleg{display:flex;gap:40px;font-size:21px;font-weight:600}
.gleg i{display:inline-block;width:40px;height:20px;margin-right:12px;vertical-align:-3px}

/* architecture arrows */
svg.arrows{position:absolute;left:0;top:0;width:1920px;height:1080px;max-width:none;max-height:none;pointer-events:none}
svg.arrows line{stroke:var(--ink);stroke-width:4;marker-end:url(#tip)}

/* references, equations */
ol.refs{list-style:none;columns:2;column-gap:70px;font-size:18.5px;line-height:1.38;color:#333}
ol.refs li{break-inside:avoid;margin-bottom:11px}
ol.refs b{color:var(--coral-dark)}
.eq{font-family:'Inter';font-weight:600;font-size:31px;line-height:1.35;color:var(--ink);margin-top:12px}

/* footer: gap tracker + counter */
.foot{position:absolute;left:100px;right:100px;bottom:32px;height:40px;display:flex;justify-content:space-between;align-items:center;z-index:5}
.tracker{display:flex;gap:10px;align-items:center}
.tracker b{font-weight:700;font-size:16px;letter-spacing:4px;text-transform:uppercase;margin-right:8px;color:var(--coral)}
.gt{font-weight:700;font-size:15px;letter-spacing:2px;text-transform:uppercase;padding:8px 14px;color:var(--gray);
 outline:2px solid rgba(26,26,26,.18);outline-offset:-2px}
.gt.on{background:var(--coral);color:var(--ink);outline:none}
.count{font-family:'Bebas Neue';font-size:30px;letter-spacing:3px;color:var(--ink)}
.foot.coral .tracker b{color:var(--ink)} .foot.coral .gt{color:var(--ink);outline-color:rgba(0,0,0,.25)}
.foot.coral .gt.on{background:var(--ink);color:var(--coral)}
.foot.ink .gt{color:var(--light-gray);outline-color:rgba(245,240,232,.25)} .foot.ink .count{color:var(--cream)}
.foot.split .count{color:var(--cream)}

/* === ANIMATION: staggered reveal on the visible slide === */
.reveal,.rise{opacity:0;transition:opacity .7s var(--ease),transform .7s var(--ease)}
.reveal{transform:translateY(26px)} .rise{transform:translateY(60px)}
.slide.visible .reveal,.slide.visible .rise{opacity:1;transform:none}
body.print .reveal,body.print .rise{transition:none!important}

/* === CHROME OUTSIDE THE STAGE === */
.progress{position:fixed;left:0;bottom:0;height:4px;background:var(--coral);z-index:20;transition:width .4s var(--ease)}
.notes{position:fixed;left:0;right:0;bottom:0;max-height:34vh;overflow:auto;background:rgba(17,17,17,.94);color:#eee;
 font:16px/1.5 'Inter',sans-serif;padding:18px 26px;z-index:30;display:none}
.notes.show{display:block}
body.print .progress,body.print .notes{display:none}
/* === COLOUR UTILITIES (last, so they win) === */
.ink-t{color:var(--ink)} .cream-t{color:var(--cream)} .coral-t{color:var(--coral)}
/* hatch texture stays under the content of a striped region */
.hatch>*{position:relative;z-index:1} .hatch>.bgnum{position:absolute;z-index:0}
"""
CSS = CSS.replace("__BEBAS__", fonts["BebasNeue"]).replace("__INTER__", fonts["Inter"]).replace("__BASE__", BASE)

JS = """
/* === SLIDE CONTROLLER: keys, wheel, touch, hash, notes, print mode === */
(function(){
  const stage=document.getElementById('deckStage');
  const slides=[...document.querySelectorAll('.slide')];
  const notes=document.getElementById('notes'), bar=document.getElementById('progress');
  const params=new URLSearchParams(location.search);
  if(params.has('print')) document.body.classList.add('print');
  let cur=0, lock=false;
  function fit(){const s=Math.min(innerWidth/1920,innerHeight/1080);
    stage.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`;}
  function show(i){cur=Math.max(0,Math.min(i,slides.length-1));
    slides.forEach((s,k)=>{s.classList.toggle('active',k===cur);s.classList.remove('visible');});
    requestAnimationFrame(()=>requestAnimationFrame(()=>slides[cur].classList.add('visible')));
    bar.style.width=((cur+1)/slides.length*100)+'%';
    notes.textContent=`Slide ${cur+1} notes: `+(slides[cur].dataset.notes||'');
    history.replaceState(null,'','#'+(cur+1));}
  addEventListener('resize',fit); fit();
  addEventListener('keydown',e=>{
    if(['ArrowRight','ArrowDown','PageDown',' ','Enter'].includes(e.key)){e.preventDefault();show(cur+1);}
    else if(['ArrowLeft','ArrowUp','PageUp','Backspace'].includes(e.key)){e.preventDefault();show(cur-1);}
    else if(e.key==='Home')show(0); else if(e.key==='End')show(slides.length-1);
    else if(e.key==='n'||e.key==='N')notes.classList.toggle('show');
    else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}});
  addEventListener('wheel',e=>{if(lock)return;lock=true;setTimeout(()=>lock=false,600);show(cur+(e.deltaY>0?1:-1));},{passive:true});
  let x0=null; addEventListener('touchstart',e=>x0=e.touches[0].clientX,{passive:true});
  addEventListener('touchend',e=>{if(x0===null)return;const d=e.changedTouches[0].clientX-x0;if(Math.abs(d)>50)show(cur+(d<0?1:-1));x0=null;});
  addEventListener('click',e=>{if(e.target.closest('.notes'))return;show(cur+(e.clientX>innerWidth/3?1:-1));});
  show((parseInt(location.hash.slice(1))||1)-1);
})();
"""

body = ""
for i, (surface, inner, note) in enumerate(slides, 1):
    body += (f'\n<!-- ======================= SLIDE {i} ======================= -->\n'
             f'<section class="slide s-{"ink" if surface == "ink" else "cream"}" data-notes="{html.escape(note)}" '
             f'aria-label="Slide {i}">{inner}</section>')

doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Ternary-Diagnostic · Mid Defense</title>
<style>{CSS}</style></head>
<body>
<svg width="0" height="0" style="position:absolute"><defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5"
markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1A1A1A"/></marker></defs></svg>
<div class="deck-viewport"><main class="deck-stage" id="deckStage">{body}
</main></div>
<div class="progress" id="progress"></div><div class="notes" id="notes"></div>
<script>{JS}</script>
</body></html>"""
OUT.write_text(doc, encoding="utf-8")
print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB", len(slides), "slides")
