"""Mid Defense deck, "Daylight clinic" design, as one self-contained HTML file (frontend-slides skill).

    python build_deck_daylight.py        # writes ../Ternary_Diagnostic_Mid_Defense.html
    python export_deck.py                # PDF + picture PPTX from that file

Runs offline: Instrument Serif and Manrope are embedded (SIL Open Font License) and every chart is HTML/CSS/SVG.
Keys: arrows, space, PgUp/PgDn, Home/End, N (speaker notes), F (full screen). `?print=1#7` shows slide 7 without
animation (used by export_deck.py). Design: frontend-slides (github.com/zarazhangrui/frontend-slides, MIT).

Colour code used throughout: the three parts of the research gap each keep one colour.
  3 inputs = persimmon, 1.58-bit and offline = sun, any subset = mint.
"""

from __future__ import annotations

import base64
from datetime import date
import html
import math
import random
from pathlib import Path

from spec import CHANGES, REFS

N_CHANGES = len(CHANGES)

HERE = Path(__file__).resolve().parent
from paths import PRESENTATION  # noqa: E402

OUT = PRESENTATION / "Ternary_Diagnostic_Mid_Defense.html"
import re

# Citations on slides use spec.REFS numbers written as [§n]; they are renumbered in order of first appearance and the
# reference slides are generated from that order. Legacy [k] citations below (k = 1..21) map through LEGACY.
LEGACY = [1, 2, 3, 4, 42, 43, 25, 17, 18, 35, 36, 7, 8, 14, 19, 20, 23, 51, 52, 9, 30]

# ---------------------------------------------------------------- helpers
GAP = ["3 inputs", "1.58-bit, offline", "any subset"]
GK = ["p", "s", "m"]          # tint class per gap part
GKS = ["P", "S", "M"]         # solid class per gap part


def esc(t: str) -> str:
    return html.escape(t, quote=False)


def pill(text: str, kind: str, style: str = "") -> str:
    return f'<span class="pill {kind}" style="{style}">{text}</span>'


def foot(n: int, active: list[int]) -> str:
    """Footer: the gap tracker (which parts of the gap this slide answers) and the slide counter."""
    return f'<div class="foot"><div></div><div class="count">@@N@@<span> / @@T@@</span></div></div>'


def head(kicker: str, title: str, x: int = 120, y: int = 80, w: int = 1680, size: int = 80) -> str:
    return (f'<div class="abs" style="left:{x}px;top:{y}px;width:{w}px">'
            f'<div class="kicker reveal"><i></i>{kicker}</div>'
            f'<h2 class="title reveal" style="font-size:{size}px">{title}</h2></div>')


def src(text: str, x: int = 120, w: int = 1680) -> str:
    return f'<div class="src" style="left:{x}px;width:{w}px">{text}</div>'


SIM = "https://furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer/"   # GitHub Pages; the slides are opened from the portal
SIM_SHORT = "furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer"


def sim_btn(x: int, y: int, w: int, sub: str = SIM_SHORT) -> str:
    """Clickable box that opens the interactive simulation; export_deck.py turns it into a PowerPoint hyperlink."""
    return (f'<a class="abs simlink" style="left:{x}px;top:{y}px;width:{w}px;height:72px;" data-link="{SIM}" '
            f'href="{SIM}" target="_blank"><b>&#9654;&nbsp; Open the live simulation</b><span>{sub}</span></a>')


def copy_simulation() -> None:
    """Copy the pipeline explorer next to the deck, so the 2_Presentation folder works on any computer."""
    import shutil
    src_dir = Path(__file__).resolve().parents[3] / "pipeline_explorer"
    dst = PRESENTATION / "simulation"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src_dir, dst, ignore=shutil.ignore_patterns("tools", "README.md"))


def wave(seed: int, width: int = 1920, step: int = 6, amp: float = 1.0) -> tuple[str, float]:
    """A lung-sound-like trace: slow breathing envelope, a few tones and random crackles. Returns points and length."""
    random.seed(seed)
    pts, last, length = [], None, 0.0
    for x in range(0, width + 1, step):
        t = x / width
        env = 0.25 + 0.75 * abs(math.sin(t * math.pi * 3.2))
        y = sum(a * math.sin(t * f * 2 * math.pi + f) for f, a in ((9, 38), (23, 20), (51, 9)))
        if random.random() < 0.05:
            y += random.choice([-1, 1]) * random.uniform(60, 110)
        y *= env * amp
        if last:
            length += math.hypot(x - last[0], y - last[1])
        last = (x, y)
        pts.append(f"{x},{y:.1f}")
    return " ".join(pts), length


def wave_svg(seed, left, top, width, height, stroke="var(--pers)", sw=4, opacity=1.0, amp=1.0):
    pts, L = wave(seed, width, amp=amp)
    return (f'<svg class="wave abs" style="left:{left}px;top:{top}px;width:{width}px;height:{height}px;opacity:{opacity}" '
            f'viewBox="0 -130 {width} 260" preserveAspectRatio="none"><polyline points="{pts}" '
            f'style="stroke:{stroke};stroke-width:{sw};stroke-dasharray:{L:.0f};stroke-dashoffset:{L:.0f}"/></svg>')


slides: list[tuple[str, str]] = []   # (inner html, speaker notes)


def add(inner: str, notes: str) -> None:
    inner = re.sub(r"\[(\d+)\]", lambda m: f"[§{LEGACY[int(m.group(1)) - 1]}]", inner)
    slides.append((inner, notes))   # slide numbers are set when the deck order is assembled (see ORDER below)


def c(*nums: int) -> str:
    """Citation for spec.REFS numbers, renumbered later."""
    return ", ".join(f"[§{n}]" for n in nums)


# ================================================================ 1 cover
add(f"""
<div class="abs kicker kbig reveal" style="left:140px;top:120px"><i></i>Mid Defense · NUST SEECS · December 2026</div>
<h1 class="abs cover reveal" style="left:130px;top:190px">Ternary-<br><em>Diagnostic</em></h1>
<p class="abs reveal" style="left:140px;top:600px;width:1060px;font-size:34px;line-height:1.4;color:var(--body)">Listening,
looking and asking: respiratory triage from lung sounds, chest X-rays and triage records, offline in a 3.4 MB model.</p>
{wave_svg(4, 0, 800, 1920, 150)}
<div class="abs card reveal" style="right:130px;top:250px;width:600px;padding:44px 46px">
  <div class="lab mint-t">The research gap</div>
  <p class="serif" style="margin:16px 0 26px;font-size:46px;line-height:1.12">No compact model diagnoses from whichever inputs
  a rural clinic has.</p>
  <div class="chips">{pill("3 inputs", "p")}{pill("1.58-bit, offline", "s")}{pill("any subset", "m")}</div></div>
<div class="abs reveal" style="left:140px;bottom:30px;font-size:22px;line-height:1.6;color:var(--mute)">
  <b style="color:var(--ink)">Malik Muhammad Hassaan · Ahmed Ibrahim · Furqan Ahmad Basra</b><br>
  Advisor Muhammad Khuram Shahzad · Co-Advisor Syed Imran Ali · Department of Computing, SEECS, NUST</div>
<div class="abs tern reveal" style="right:140px;bottom:20px"><span>−1</span> <span>0</span> <span>+1</span></div>
""", "Presenter: Ahmed. Introduce the team and the one-line idea: a small offline model for respiratory triage that "
     "uses whichever inputs a rural clinic has. Every weight in our encoders is one of three values, -1, 0 or +1, which "
     "is why it is called 1.58-bit. The whole three-input system is 3.44 MB.")

# ================================================================ 2 the gap
venn = """<svg class="abs reveal" style="left:110px;top:400px;width:660px;height:540px" viewBox="0 0 660 540">
<circle cx="250" cy="205" r="178" fill="#F2643D" fill-opacity=".13" stroke="#F2643D" stroke-width="3"/>
<circle cx="410" cy="205" r="178" fill="#F4B43C" fill-opacity=".16" stroke="#E0A21F" stroke-width="3"/>
<circle cx="330" cy="345" r="178" fill="#1FA38A" fill-opacity=".13" stroke="#1FA38A" stroke-width="3"/>
<text x="150" y="150" class="vt">RespLLM,</text><text x="150" y="174" class="vt">MultiSense</text>
<text x="510" y="150" class="vt">BitNet,</text><text x="510" y="174" class="vt">ViT-1.58b</text>
<text x="330" y="455" class="vt">Unpaired</text><text x="330" y="479" class="vt">learning</text>
<circle cx="330" cy="252" r="44" fill="#1d1b2c"/>
<text x="330" y="262" class="vo">Ours</text>
</svg>"""
cols = [
    ("3 inputs", "Uses all three inputs", "Closest: RespLLM (audio + text) [5], MultiSense-Pneumo (cough, speech, symptoms, "
     "X-ray) [6]. None joins auscultation, X-ray and triage data."),
    ("1.58-bit, offline", "Fits a laptop CPU, offline", "Closest: BitNet b1.58 [7], ViT-1.58b [8], BitMedViT [9]. "
     "Ternary, but one input each."),
    ("any subset", "Any subset, separate datasets", "Closest: unpaired learning, Gupta et al. [10]; Kim and Kim [11]. "
     "Missing inputs at test time left open."),
]
rows2 = "".join(f"""<div class="abs card reveal" style="left:840px;top:{404 + i * 182}px;width:960px;height:166px;padding:24px 34px">
<div style="display:flex;gap:18px;align-items:center">{pill(p, GKS[i])}<div class="ct" style="font-size:38px">{t}</div></div>
<p class="cx" style="margin-top:10px;font-size:22px">{b}</p></div>""" for i, (p, t, b) in enumerate(cols))
add(f"""
{head("The one research gap", "No compact model can diagnose from <em>whichever</em> of lung sound, X-ray and triage record a clinic has, offline", size=78)}
<p class="abs reveal" style="left:120px;top:330px;width:1600px;font-size:28px;color:var(--mute)">Each part exists in the
literature. No system has all three. Ternary-Diagnostic is built for the intersection.</p>
{venn}
{rows2}
{foot(2, [0, 1, 2])}
""", "Presenter: Ahmed. This is the one gap the whole project answers. Three properties exist separately in the "
     "literature: multimodal respiratory models, ternary or 1-bit models, and methods for missing or unpaired inputs. No "
     "published system has all three at once. The coloured tags at the bottom of every slide show which part of this "
     "gap that slide addresses.")

# ================================================================ 3 why it matters
stats3 = [("740,000", "children under five died of pneumonia in 2019 [1]", "pers-t"),
          ("3M+", "deaths from COPD every year [2]", "ink-t"),
          ("61%", "of Pakistan's population lives in rural areas [3]", "mint-t")]
st3 = "".join(f"""<div class="reveal" style="padding:22px 0;border-top:{'0' if i == 0 else '2px solid var(--line)'}">
<div class="big {c}" style="font-size:104px">{n}</div><div class="lab" style="margin-top:6px">{l}</div></div>"""
              for i, (n, l, c) in enumerate(stats3))
tiles = [("Lung sound", "A digital stethoscope recording, if a device is there", "P", "♪"),
         ("Chest X-ray", "Only where a machine or a referral exists", "S", "◐"),
         ("Triage record", "Age, vital signs and danger signs: nearly always", "M", "✎"),
         ("No connection", "Cloud AI is not an option; the laptop must work alone", "K", "∅")]
tl3 = "".join(f"""<div class="abs card reveal" style="left:{(i % 2) * 505}px;top:{(i // 2) * 240}px;width:475px;height:215px;padding:30px 34px">
<div style="display:flex;gap:18px;align-items:center"><span class="dot {k}">{g}</span><div class="ct" style="font-size:40px">{t}</div></div>
<p class="cx" style="margin-top:14px">{b}</p></div>""" for i, (t, b, k, g) in enumerate(tiles))
add(f"""
{head("Why the gap matters", "A rural clinic triages with no specialist, no radiologist and <em>weak internet</em>", w=1560)}
<div class="abs" style="left:120px;top:330px;width:600px">{st3}</div>
<p class="abs reveal" style="left:820px;top:345px;width:980px;font-size:28px;color:var(--body)">Which inputs exist changes from visit to visit:</p>
<div class="abs" style="left:820px;top:410px;width:980px;height:470px">{tl3}</div>
{src("In a study of 185 physicians and students, only pulmonologists recognised recorded lung sounds markedly better [4].", x=820, w=980)}
{foot(3, [0, 1, 2])}
""", "Presenter: Ahmed. The setting explains each part of the gap. Pneumonia and COPD are the two big respiratory "
     "killers. In rural Pakistan the first contact is a Basic Health Unit: no radiologist, no pulmonologist, unreliable "
     "internet. What is available changes per visit, so the tool must run offline and must not fail when an input is "
     "missing.")


# ================================================================ 4 gap map
def cell(v: str, k: int) -> str:
    return {"Yes": pill("Yes", GKS[k], "min-width:104px;text-align:center"),
            "Partly": pill("Partly", GK[k], "min-width:104px;text-align:center"),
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
trs = "".join(f"<tr><td class='w'>{a}</td><td>{cell(b, 0)}</td><td>{cell(c, 1)}</td><td>{cell(d, 2)}</td>"
              f"<td class='why'>{e}</td></tr>" for a, b, c, d, e in rows4)
trs += (f"<tr class='ours'><td class='w'>Ternary-Diagnostic</td><td>{cell('Yes', 0)}</td><td>{cell('Yes', 1)}</td>"
        f"<td>{cell('Yes', 2)}</td><td class='why'>Fusion learned on pseudo-sets (stated limitation)</td></tr>")
add(f"""
{head("Evidence for the gap", "Existing work covers each part of the gap, <em>never all three</em> at once", size=72)}
<div class="abs tcard reveal" style="left:120px;top:250px;width:1680px">
<table class="grid"><thead><tr><th style="width:450px">Work</th><th>3 inputs</th><th>1.58-bit, offline</th><th>Any subset</th>
<th style="width:500px">Why it falls short here</th></tr></thead><tbody>{trs}</tbody></table></div>
{src("Full comparison with 60 IEEE references: SRS and Literature Review, Section 7.7.")}
{foot(4, [0, 1, 2])}
""", "Presenter: Ahmed. Each row is a family of published work, scored on the three parts of the gap. Ternary vision "
     "transformers solve size but use images only. RespLLM and MultiSense-Pneumo are multimodal but large or use hand-set "
     "fusion weights. Unpaired learning addresses separate datasets but leaves missing inputs at test time open. Our row "
     "is the only one with all three. The limitation we state openly: our fusion is trained on pseudo-sets, because no "
     "dataset has all three inputs for the same patient.")


# ================================================================ 5 breadth of the review
areas = [("Lung-sound analysis", 10, "var(--pers)"), ("Missing or unpaired inputs", 10, "var(--mint)"),
         ("Structured triage records", 8, "var(--pers)"), ("Chest radiographs", 7, "var(--pers)"),
         ("Extreme low-bit networks", 7, "var(--sun)"), ("Evaluation practice", 2, "var(--ink)"),
         ("Clinical context, datasets, tools, standards", 16, "#cfc6b8")]
area_rows = "".join(f"""<div class="reveal" style="display:flex;align-items:center;gap:18px;margin-bottom:17px">
<div style="width:330px;font-size:20px;font-weight:700;color:var(--ink);text-align:right;line-height:1.2">{a}</div>
<div style="flex:1;display:flex;align-items:center;gap:12px"><div style="height:30px;width:{n * 26}px;background:{col};border-radius:0 10px 10px 0"></div>
<b style="font-size:22px">{n}</b></div></div>""" for a, n, col in areas)
years = [("≤ 2015", 8), ("2016–20", 16), ("2021–23", 14), ("2024", 8), ("2025", 6), ("2026", 8)]
year_cols = "".join(f"""<div class="grp"><div class="bars" style="height:230px"><div class="bar" style="height:{n / 16 * 230:.0f}px;width:64px;
background:{'var(--mint)' if k >= 3 else '#cfc6b8'}"><span>{n}</span></div></div><div class="gl">{y}</div></div>""" for k, (y, n) in enumerate(years))
beyond = [("17", "benchmark papers on ICBHI and KAUH audited for patient leakage: 9 kept, 8 rejected", "pers-t"),
          ("6", "external lung-sound dataset groups investigated, with data requests prepared", "sun-d"),
          ("~30", "sources read in four pipeline research rounds and a verification pass", "mint-t"),
          ("14", "text-branch research notes on BitNet, distillation and clinical triage", "ink-t")]
beyond_html = "".join(f"""<div class="abs card reveal" style="left:{i * 430}px;top:0;width:400px;height:150px;padding:20px 28px;display:flex;gap:20px;align-items:center">
<div class="big {cl}" style="font-size:74px;min-width:96px;text-align:center">{n}</div><p style="font-size:19px;line-height:1.38;color:var(--body)">{t}</p></div>"""
                      for i, (n, t, cl) in enumerate(beyond))
add(f"""
{head("Literature review · breadth", "The review covers every part of the gap: <em>60 cited sources</em>, 22 of them from 2024–2026", size=72)}
<div class="abs card reveal" style="left:120px;top:300px;width:1000px;height:500px;padding:34px 40px">
  <div class="lab">Cited sources by review section (SRS Section 7)</div>
  <div style="margin-top:26px">{area_rows}</div>
  <div class="chips" style="margin-top:6px;padding-left:348px">{pill("3 inputs", "p", "font-size:15px;padding:5px 12px")}{pill("1.58-bit, offline", "s", "font-size:15px;padding:5px 12px")}{pill("any subset", "m", "font-size:15px;padding:5px 12px")}</div></div>
<div class="abs card reveal" style="left:1150px;top:300px;width:650px;height:500px;padding:34px 40px">
  <div class="lab">Cited sources by year</div>
  <div class="legend" style="margin:14px 0 46px"><span><i style="background:var(--mint)"></i>2024–2026: 22 of 60</span><span><i style="background:#cfc6b8"></i>foundations</span></div>
  <div class="chart">{year_cols}</div></div>
<div class="abs" style="left:120px;top:828px;width:1680px;height:150px">{beyond_html}</div>
{foot(0, [0, 1, 2])}
""", "Presenter: Ahmed. Evaluators asked how wide the study was. The literature review in the SRS cites 60 sources in six "
     "sections, one for each input, one for low-bit networks, one for missing inputs and one for evaluation practice; "
     "22 are from 2024 to 2026. The bottom row is work that does not show up as citations: Furqan audited 17 published "
     "ICBHI and KAUH results for patient leakage and rejected 8 of them, we investigated 6 external dataset groups, read "
     "about 30 sources in four pipeline research rounds, and wrote 14 research notes for the text branch.")

# ================================================================ 6 evolution of the review
stages = [("27 Sep", "14", "research notes", "BitNet b1.58, bitnet.cpp, Meerkat, TIMCI, the missing-modality survey",
           "A 16-token triage checklist and a ternary student distilled from a clinical teacher", "m"),
          ("28–29 Sep", "24→40", "references", "Audio, X-ray and clinical-text baselines; ternary vision and language models",
           "The three-part gap and the two research questions of the Proposal Defense", "p"),
          ("1 Oct", "48", "references, each verified", "Gupta et al. (ICLR 2026), Kim and Kim (ECCV 2024), RespLLM, MultiSense-Pneumo, TernaryBERT",
           "RQ2 grounded in unpaired learning; one paper excluded for claims its dataset cannot support", "m"),
          ("Oct–Dec", "17", "audio papers audited", "Every ICBHI and KAUH result checked for patient leakage: 9 kept, 8 rejected",
           "Only patient-level results are compared; 6 dataset groups investigated", "p"),
          ("1–2 Dec", "4+1", "research rounds", "Device confound, low-bit state-space models, small-data teachers, unpaired fusion",
           "Leave-one-dataset-out, 8-bit step-size option, patient-balanced sampling, product-of-experts baseline", "s"),
          ("4 Dec", "60", "references in the SRS", "Seven review sections; 22 sources from 2024–2026",
           "Every requirement names its source (SRS Sections 4, 5 and 7)", "m")]
st_html = ""
for i, (d, n, unit, read, chg, k) in enumerate(stages):
    x = i * 288
    st_html += f'<div class="tdot {k.upper()}" style="left:{x + 118}px;top:-15px"></div>'
    st_html += f"""<div class="abs card reveal" style="left:{x}px;top:36px;width:264px;height:560px;padding:26px 24px">
<div class="date" style="font-size:36px;text-align:left">{d}</div>
<div class="big" style="font-size:70px;margin-top:10px">{n}</div><div class="lab" style="margin-top:4px;font-size:14px">{unit}</div>
<div class="lab {'pers-t' if k == 'p' else ('sun-d' if k == 's' else 'mint-t')}" style="margin-top:20px;font-size:13px">Read</div>
<p style="font-size:18px;line-height:1.42;color:var(--body);margin-top:4px">{read}</p>
<div class="lab" style="margin-top:14px;font-size:13px;color:var(--ink)">Changed</div>
<p style="font-size:18px;line-height:1.42;color:var(--ink);font-weight:600;margin-top:4px">{chg}</p></div>"""
add(f"""
{head("Literature review · evolution", "The review grew in six rounds, <em>from 24 to 60 references</em>, and each round changed the design", size=70)}
<div class="tline" style="left:120px;top:322px;width:1680px"></div>
<div class="abs" style="left:120px;top:322px;width:1680px;height:620px">{st_html}</div>
{foot(0, [0, 1, 2])}
""", "Presenter: Ahmed. The review was not written once. It started with deep reading for the text branch in September, "
     "grew from 24 to 40 references for the Proposal Defense and to 48 verified references in proposal version 2. Furqan "
     "then audited every published ICBHI and KAUH result for patient leakage and kept only 9 of 17. In early December "
     "four research rounds and a verification pass on the whole pipeline led to the changes listed in the change log. The "
     "Mid Defense literature review has 60 references. Each card shows what we read and what it changed.")

# ================================================================ 7 literature to milestones
OW = {"FB": "P", "MH": "S", "AI": "M"}
def owners(*who):
    return "".join(f'<span class="dot {OW[w]} sm" style="font-size:12px;margin-right:6px">{w}</span>' for w in who)
mrows = [("M1", "Data access, ontology", f"MIMIC-IV-ED needs credentials {c(24)}; only ICBHI and KAUH give patient-level lung-sound diagnoses {c(5, 6)}",
          "NHAMCS for text; three audio sets (ICBHI, KAUH, BRACETS); ChestX-ray14, Kermany, TBX11K; one 4-class order", ("FB", "MH", "AI")),
         ("M2", "Teachers, ternary encoders", f"Ternary weights hold accuracy with distillation {c(25, 29, 17)}; low-bit state-space scans are fragile {c(31)}",
          "FP32 teacher first, then a ternary student per branch; 8-bit step-size option for audio", ("FB", "MH", "AI")),
         ("M3", "MVS, SRS, SDS, test plan", f"Patient leakage turns 0.50 into 0.98 {c(51)}; one device for 122 of 126 ICBHI patients {c(52)}",
          "Patient-grouped cross-validation, leave-one-dataset-out, test traceability", ("AI", "FB", "MH")),
         ("M4", "Alignment, reliability, fusion", f"Most multimodal models fail when an input is missing {c(34)}; set models and modality dropout {c(38, 37)}; unpaired learning {c(35, 36)}",
          "Availability-aware set fusion on pseudo-sets, product-of-experts baseline", ("AI", "FB", "MH")),
         ("M5", "Evaluation, CPU benchmark, app", f"Modern networks are over-confident {c(40)}; ternary kernels run fast on CPUs {c(27)}; few pneumonia patients {c(55)}",
          "Temperature scaling, CPU latency benchmark, exact intervals", ("AI", "FB", "MH")),
         ("M6", "Industrial evaluation", f"Rural triage follows IMCI checklists; TIMCI evaluates decision support in primary care {c(21, 22)}",
          "Clinician review of the report against the IMCI workflow", ("FB", "MH", "AI")),
         ("M7", "Final report", f"WHO guidance on ethics and governance of AI for health {c(49)}",
          "Reproducibility guide and stated limitations", ("FB", "MH", "AI"))]
mtr = "".join(f"<tr><td class='w'>{pill(m, 'K', 'font-size:15px;padding:4px 11px;margin-right:10px')}{t}</td><td>{f}</td>"
              f"<td style='color:var(--ink);font-weight:600'>{d}</td><td style='white-space:nowrap'>{owners(*o)}</td></tr>"
              for m, t, f, d, o in mrows)
add(f"""
{head("Literature review · milestones", "Every milestone, and who owns it, <em>comes from a finding in the review</em>", size=68)}
<div class="abs tcard reveal" style="left:120px;top:300px;width:1680px">
<table class="grid" style="font-size:19px"><thead><tr><th style="width:370px">Milestone</th><th>What the literature showed</th>
<th style="width:470px">What it set in our plan</th><th style="width:150px">Owners</th></tr></thead><tbody>{mtr}</tbody></table></div>
<div class="abs reveal" style="left:120px;top:922px;display:flex;gap:26px;align-items:center;font-size:19px;font-weight:600;color:var(--body)">
{owners("FB")}Furqan · audio {owners("MH")}Hassaan · X-ray {owners("AI")}Ahmed · text, fusion, integration</div>
{foot(0, [0, 1, 2])}
""", "Presenter: Ahmed. This is how the review turned into the plan. Each milestone in the proposal's Table 8 comes from a "
     "finding: data access from what each dataset allows, the teacher-then-ternary-student plan from BitNet and "
     "TernaryBERT, our evaluation protocol from the leakage and device-confound papers, the fusion design from the "
     "missing-modality literature, and the clinician review from IMCI and TIMCI. The first owner listed leads the "
     "milestone; the branch owners deliver their own encoder in M2.")

# ================================================================ 5 goal, objectives and the research question
OBJ = [("1", "Three ternary encoders: lung sound, chest X-ray, triage record", "Done: all three trained", "M"),
       ("2", "One 4-class output shared by all three branches", "Done: one class order", "M"),
       ("3", "A report from any of the 7 input combinations", "Done: averaging today", "M"),
       ("4", "An offline application, tested on an ordinary laptop", "Done: 272 tests", "M")]
obj = "".join(f"""<div class="reveal" style="display:flex;gap:20px;align-items:center;padding:20px 0;border-top:{'0' if i == 0 else '2px solid var(--line)'}">
<span class="dot {k}">{n}</span><p style="flex:1;font-size:25px;line-height:1.35;color:var(--ink)">{t}</p>{pill(st, "m", "font-size:15px;padding:5px 12px;white-space:nowrap")}</div>"""
              for i, (n, t, st, k) in enumerate(OBJ))
add(f"""
{head("Goal and objectives", "One goal: diagnose from <em>whichever inputs</em> a clinic has, offline", size=72)}
<div class="abs card reveal" style="left:120px;top:270px;width:800px;height:620px;padding:40px 48px">
  <div style="display:flex;justify-content:space-between;align-items:flex-start">
  <div style="display:flex;gap:12px;margin-top:14px">{pill("1.58-bit, offline", "S")}{pill("NFR-03", "g")}</div>
  <div class="big sun-t" style="font-size:52px;font-style:italic;line-height:1;opacity:.9;white-space:nowrap">Research question</div></div>
  <div class="serif" style="font-size:42px;line-height:1.15;margin-top:22px">Can ternary-weight encoders preserve diagnostic accuracy on clinical audio, chest radiographs and structured clinical data?</div>
  <div class="lab" style="margin-top:30px">Where we are now</div><p class="cx" style="margin-top:8px;font-size:24px;line-height:1.45">Yes so far: each ternary student is at most 1.1 macro-F1 points below its teacher. X-ray is on one seed.</p>
  <div class="lab" style="margin-top:20px">Pass mark</div><p style="margin-top:8px;font-size:24px;font-weight:700;color:var(--ink)">Macro-F1 drop of at most 5 points</p></div>
<div class="abs reveal" style="left:980px;top:270px;width:820px"><div class="lab" style="margin-bottom:6px">Objectives</div>{obj}</div>
{src("Scope: respiratory triage into four classes (normal, pneumonia, COPD, other respiratory) from lung sound, chest X-ray and triage record, on an ordinary laptop, offline. Decision support for a health worker, not a diagnosis (SRS 1.4, Table 12).")}
{foot(5, [0, 1, 2])}
""", "Goal and objectives.")


# ================================================================ 6 requirements
def tag(text, kind):
    return pill(text, {"met": "m", "bad": "P", "pend": "s"}[kind], "font-size:17px;padding:6px 14px")


req_rows = [("NFR-01 Size", "High", "< 4 MB, ≥ 10× smaller", "3.44 MB, 11.6×", tag("Met", "met")),
            ("NFR-02 Latency", "High", "Median < 500 ms", "462 ms (2 windows)", tag("Met", "met")),
            ("NFR-03 Accuracy kept", "High", "Drop ≤ 5 points", "1.1 (text) · none (audio, X-ray)", tag("Met · X-ray on one seed", "met")),
            ("NFR-04 Pneumonia", "High", "Drop ≤ 3 points", "7.0 text (p = 0.078) · weighted +7.0 · none (audio)", tag("Inconclusive · text", "pend")),
            ("NFR-05 Missing inputs", "High", "Beat concatenation", "Code tested", tag("Pending", "pend")),
            ("NFR-07 Offline", "High", "0 network calls", "0 in automated test", tag("Met", "met")),
            ("NFR-10 Memory", "Medium", "< 2 GB", "425 MB", tag("Met", "met"))]
rtr = "".join(f"<tr><td class='w'>{esc(a)}</td><td>{esc(pr)}</td><td>{esc(b)}</td><td>{esc(c)}</td><td>{d}</td></tr>" for a, pr, b, c, d in req_rows)
from spec import FR as _FR, NFR  # noqa: E402
_impl = sum(1 for r in _FR if "Implemented" in r)
bigs = [(str(len(_FR)), "functional requirements", f"{_impl} implemented (code and tests)", "pers-t"),
        ("13", "non-functional", "each with a numeric target", "sun-t"),
        (str(N_CHANGES), "changes since the PD", "with reasons, SRS App. C", "mint-t")]
big6 = "".join(f"""<div class="abs card reveal" style="left:0;top:{i * 200}px;width:460px;height:176px;padding:26px 32px;display:flex;gap:26px;align-items:center">
<div class="big {c}" style="font-size:110px;width:110px;text-align:center">{n}</div>
<div><div class="ct" style="font-size:34px">{a}</div><p class="cx" style="margin-top:6px;font-size:21px">{b}</p></div></div>"""
               for i, (n, a, b, c) in enumerate(bigs))
add(f"""
{head("Requirements", "The gap became 24 functional and 13 <em>measurable</em> non&#8209;functional requirements", w=1500)}
<div class="abs" style="left:120px;top:330px;width:460px;height:580px">{big6}</div>
<div class="abs tcard reveal" style="left:620px;top:330px;width:1180px">
<table class="grid"><thead><tr><th>Requirement</th><th>Priority</th><th>Target</th><th>Measured, 4–17 Dec</th><th style="width:170px">Status</th></tr></thead>
<tbody>{rtr}</tbody></table></div>
{src("Every requirement has an ID, priority, stakeholder source (SRS Table 3) and verification method; privacy, safety, legal and ethical constraints are each checked by a test (SRS Table 11). Size, latency and memory here: integration package (TC-P01 to P03); members' own pipelines: TC-P05.", x=620, w=1180)}
{foot(6, [0, 1, 2])}
""", "Presenter: Ahmed. Every requirement has an ID, a priority, a source and a verification method. The table shows "
     "the measurable ones that map onto the gap. We report the failing one openly: the ternary text student loses 7 "
     "points of pneumonia sensitivity against a target of 3. It is defect D-07: the gap is not significant (p = 0.078), and a pneumonia-weighted student meets the target. Where the requirements "
     "came from: SRS Table 3 maps each stakeholder to the requirements it produced. The constraints (no network, nothing stored, "
     "disclaimer, no diagnosis words, patient-disjoint splits) are each validated by an automated test: SRS Table 11.")

# ================================================================ 7 change log
events = [("6 Oct", "Text data: MIMIC-IV-ED → NHAMCS", "MIMIC needs credentialed access; NHAMCS is open (CDC) [17]", "P"),
          ("14 Oct", "Cleaner triage cohort", "A missing complaint revealed the label (defect D-06)", "M"),
          ("1 Dec", "One class order everywhere", "Audio chunks had pneumonia and COPD swapped (D-02)", "M"),
          ("4 Dec", "Latency stated for ≤ 2 audio windows", "Four windows took 1,176 ms (D-01)", "S"),
          ("7 Dec", "Audio: log-Mel + distillation", "From scratch SincNet was close; log-Mel is faster and suits distillation; 16 kHz exposed the hospital", "P"),
          ("16 Dec", "X-ray: teacher, then ternary student", "Pre-trained on ChestX-ray14; 'Others' learned; packed in 1.25 MB", "S")]
ev = ""
for i, (d, t, why, k) in enumerate(events):
    cx = 300 + i * 264
    up = i % 2 == 0
    ev += f'<div class="tdot {k}" style="left:{cx - 15}px;top:631px"></div>'
    ev += f'<div class="abs date reveal" style="left:{cx - 110}px;top:{566 if up else 672}px;width:220px">{d}</div>'
    ev += (f'<div class="abs card reveal" style="left:{cx - 220}px;top:{318 if up else 732}px;width:440px;height:212px;padding:26px 30px">'
           f'<div class="ct" style="font-size:34px">{t}</div><p class="cx" style="font-size:22px;margin-top:10px">{why}</p></div>')
add(f"""
{head("Changes since the Proposal Defense", f"{N_CHANGES} dated changes since the Proposal Defense, each <em>forced by evidence</em>")}
<div class="tline" style="left:120px;top:644px;width:1680px"></div>
{ev}
{src(f"Six of the {N_CHANGES} shown; the full change log, each entry with date, reason and affected requirements: SRS Appendix C.")}
{foot(7, [0, 2])}
""", f"Presenter: Ahmed. The rubric asks for changes since the Proposal Defense. These six are the main ones; all {N_CHANGES}, "
     "with reasons, are in SRS Appendix C. Each was forced by evidence: data access, a label leak, a defect found by a "
     "test, or a latency measurement.")

# ================================================================ 8 architecture
lanes = [("Lung sound", "WAV · 4 kHz · 5 s windows", "log-Mel → Conv1d stem → bidirectional Mamba, 1.58-bit", "1.21 M params · 0.438 MB", "♪", "P"),
         ("Chest X-ray", "PNG or JPEG", "Ternary vision transformer, distilled from a ChestX-ray14-pre-trained teacher", "3.70 M params · 1.25 MB", "◐", "S"),
         ("Triage record", "≤ 16 tokens", "6-layer ternary transformer, distilled from Bio_ClinicalBERT",
          "3.17 M params · 0.81 MB", "✎", "M")]
ln = ""
for i, (a, b, c, d, g, k) in enumerate(lanes):
    y = 300 + i * 190
    ln += (f'<div class="abs card reveal" style="left:120px;top:{y}px;width:310px;height:156px;padding:26px 28px">'
           f'<div style="display:flex;gap:14px;align-items:center"><span class="dot {k}">{g}</span><div class="ct" style="font-size:36px">{a}</div></div>'
           f'<p class="cx" style="margin-top:12px;font-size:21px">{b}</p></div>')
    ln += (f'<div class="abs dark reveal" style="left:490px;top:{y}px;width:620px;height:156px;padding:26px 34px">'
           f'<div class="serif" style="font-size:33px;line-height:1.12">{c}</div>'
           f'<div class="lab sun-t" style="margin-top:12px">{d}</div></div>')
    ln += (f'<div class="abs card reveal" style="left:1170px;top:{y + 28}px;width:250px;height:100px;padding:0;display:flex;'
           f'align-items:center;justify-content:center;text-align:center"><div style="font-weight:700;font-size:21px;line-height:1.3">'
           f'Projector +<br>reliability</div></div>')
arrows = ""
for i in range(3):
    y = 378 + i * 190
    arrows += f'<line x1="434" y1="{y}" x2="482" y2="{y}"/><line x1="1114" y1="{y}" x2="1162" y2="{y}"/>'
    arrows += f'<line x1="1424" y1="{y}" x2="1482" y2="{min(max(y, 420), 640)}"/>'
arrows += '<line x1="1645" y1="712" x2="1645" y2="744"/>'
add(f"""
{head("Architecture", "Three ternary encoders feed one <em>availability-aware</em> fusion, all on the laptop", size=74)}
<svg class="arrows" viewBox="0 0 1920 1080">{arrows}</svg>
{ln}
<div class="abs hot reveal" style="left:1490px;top:300px;width:310px;height:408px;padding:36px 32px">
  <div class="big" style="position:absolute;right:22px;bottom:4px;font-size:200px;opacity:.22">Σ</div>
  <div class="serif" style="font-size:56px;line-height:1">Fusion</div>
  <p style="font-size:21px;line-height:1.4;margin-top:14px"><b>Today (MVS):</b> average of the branches present.<br><b>Semester 8:</b> weights from reliability.<br>A missing branch is skipped, never zero-filled.</p></div>
<div class="abs dark reveal" style="left:1490px;top:752px;width:310px;height:188px;padding:24px 30px">
  <div class="serif" style="font-size:38px">Report</div>
  <p style="font-size:20px;line-height:1.4;margin-top:6px;color:var(--soft)">4 classes, confidence, each branch's view, conflict warning</p></div>
<div class="abs reveal" style="left:120px;top:890px;width:1320px;display:flex;gap:12px;flex-wrap:wrap;align-items:center">
  {pill("Total 3.44 MB", "P")}{pill("ternary weights, 8-bit activations in the encoders", "g")}{pill("fusion and heads 0.82 MB", "g")}{pill("CPU only", "g")}</div>
{src("Detailed design in the SDS: class diagram, sequence of one diagnosis, state and data-flow diagrams, each branch step by step (Section 5.11); every requirement mapped to a component (Section 9).", w=1320)}
{foot(8, [0, 1, 2])}
""", "Presenters: Furqan (audio lane), Hassaan (X-ray lane), Ahmed (text lane and fusion). Each input has its own "
     "ternary encoder. A projector maps each one to a shared space and a small head scores how reliable that branch is "
     "for this patient. Set fusion weights the branches that are present; a missing branch is skipped rather than filled "
     "with zeros. The report shows four-class probabilities, confidence, what each branch said and a conflict warning.")

# ================================================================ 9 decisions
decs = [("T", "Ternary training with distillation", "instead of INT8 post-training quantization",
         "Audio: 0.678 macro-F1 at 0.44 MB, against INT8 0.621 at 1.75 MB. INT8 stays a baseline, so the claim is tested.", 1),
        ("S", "Log-Mel + Mamba, distilled", "instead of raw-waveform SincNet or AST (87 M); teacher: Audio DASS",
         "Log-Mel is 4.8× faster on CPU and matches the teacher. Same teacher: Mamba 0.657 vs transformer 0.636.", 1),
        ("E", "Evaluate by patient, per dataset", "instead of random splits of breathing cycles or images",
         "One patient in train and test turns 0.50 into 0.98; per-dataset tests found the X-ray shortcut.", 0),
        ("X", "Pre-trained teacher, then distil", "instead of a ternary model trained from scratch (12 Dec)",
         "X-ray: teacher pre-trained on ChestX-ray14, ternary student 0.482 against teacher 0.464.", 1)]
dec = "".join(f"""<div class="abs card reveal" style="left:{120 + (i % 2) * 860}px;top:{272 + (i // 2) * 280}px;width:820px;height:256px;padding:30px 40px">
<div style="display:flex;gap:24px;align-items:flex-start"><span class="dot {GKS[p]} lg">{g}</span><div style="flex:1">
<div class="ct">{t}</div><div class="alt">{a}</div></div></div>
<p class="cx" style="margin-top:18px;font-size:24px;color:var(--body)">{w}</p></div>""" for i, (g, t, a, w, p) in enumerate(decs))
TOOLS = [("PyTorch, CPU", "plain Mamba scan, no CUDA kernels"),
         ("Own 2-bit package", "ONNX cannot store 2-bit weights"),
         ("Gradio, 127.0.0.1", "local, not a web service"),
         ("Colab GPU", "training only; laptop runs it"),
         ("pytest + JUnit", "tests mapped to requirement IDs"),
         ("Git + GitHub", "one repository, a folder each")]
tools = "".join(f'<div style="font-size:18px;line-height:1.3;color:var(--cream)"><b style="color:var(--sun)">{a}</b><br>'
                f'<span style="color:var(--soft)">{b}</span></div>' for a, b in TOOLS)
add(f"""
{head("Methodology and design decisions", "Each design choice answers one part of the gap, <em>against an alternative</em>", size=68)}
{dec}
<div class="abs dark reveal" style="left:120px;top:836px;width:1680px;height:104px;padding:14px 34px;display:grid;grid-template-columns:150px repeat(6, 1fr);gap:18px;align-items:center">
  <div class="serif" style="font-size:36px;font-style:italic;color:var(--sun);line-height:1">Tools</div>{tools}</div>
{src("Fifteen decisions and the tools, each with alternatives, reasons and the requirements it serves: SDS Section 8 (Table 19); test tools: Test Plan Table 4. Requirements mapped to components: SDS Section 9.")}
{foot(9, [0, 1, 2])}
""", "Presenter: Ahmed. Four of the fifteen recorded design decisions. Each names the alternative we rejected and keeps "
     "it as a baseline where possible, so the comparison is measured rather than taken on trust.")


# ================================================================ 10 RQ1 result
def bars(groups, series, vmax, h=300, fmt="{:.3f}", colors=("var(--ink)", "var(--pers)"), bw=70):
    out = ""
    for label, vals in groups:
        bs = "".join(f'<div class="bar" style="height:{v / vmax * h:.0f}px;width:{bw}px;background:{colors[k]}">'
                     f'<span>{fmt.format(v)}</span></div>' for k, v in enumerate(vals))
        out += f'<div class="grp"><div class="bars" style="height:{h}px">{bs}</div><div class="gl">{label}</div></div>'
    legend = "".join(f'<span><i style="background:{colors[k]}"></i>{s}</span>' for k, s in enumerate(series))
    return f'<div class="legend">{legend}</div><div class="chart">{out}</div>'


chart10 = bars([("Macro-F1", (0.458, 0.447)), ("Accuracy", (0.511, 0.509)), ("AUROC", (0.771, 0.761)),
                ("Pneumonia recall", (0.523, 0.453))], ["FP32 teacher (Bio_ClinicalBERT)", "Ternary student"], 1.0, h=330)
add(f"""
{head("Result · RQ1 on triage records", "The ternary text student stays within <em>1.1 macro-F1 points</em> of its 110 M teacher", w=1000, size=70)}
<div class="abs card reveal" style="left:120px;top:400px;width:1000px;height:530px;padding:34px 44px">{chart10}</div>
<div class="abs dark" style="left:1200px;top:80px;width:600px;height:850px;padding:60px 56px">
  <div class="reveal"><div class="big mint-l" style="font-size:130px">−1.1</div><div class="lab soft-t">points macro-F1 · target ≤ 5 · met</div></div>
  <div class="reveal" style="margin-top:44px"><div class="big pers-l" style="font-size:130px">−7.0</div>
  <div class="lab soft-t">points pneumonia recall on test · target ≤ 3 · not significant (p = 0.078)</div>
  <p style="font-size:22px;line-height:1.5;margin-top:12px;color:var(--soft)">Defect D-07. Weighting pneumonia in training: 76 of 128
   caught against the teacher's 67, macro-F1 still within 5 points.</p></div>
  <div class="reveal" style="margin-top:44px"><div class="big" style="font-size:130px;color:var(--cream)">35×</div>
  <div class="lab soft-t">fewer parameters · 3.17 M against ~110 M</div></div></div>
{src("NHAMCS emergency-department visits 2016–2022 [17], clean cohort of 14,127 visits (re-derived locally 8 Dec), held-out test split; Colab run of 14 Oct 2026, reproduced 13 Dec. Audio student: next slides. X-ray: first model trained 12 Dec.", w=1000)}
{foot(10, [1])}
""", "Presenter: Ahmed. First evidence for RQ1. On the clean NHAMCS cohort the ternary student is 1.1 macro-F1 points "
     "below its full-precision Bio_ClinicalBERT teacher, inside the 5-point target, with about 35 times fewer parameters. "
     "Pneumonia recall falls 7 points on test (58 against 67 of 128), outside the 3-point target. It is defect D-07: the "
     "paired test gives p = 0.078, identical runs catch 58 to 68, and weighting pneumonia in training catches 76 of 128 "
     "within the macro-F1 limit; that operating point was chosen after seeing test results, so we present it as an "
     "alternative. The absolute "
     "macro-F1 of about 0.45 shows that a triage record alone carries limited information, which is why the other two "
     "inputs matter.")

# ================================================================ 11 edge footprint (members' pipelines, TC-P05)
from spec import EDGE, EDGE_BASELINE_MB, EDGE_SYSTEM_MS  # noqa: E402

_eb = EDGE["branches"]
_peak = max(v["process_peak_mb"] for v in _eb.values())
_packed = EDGE["system"]["packed_mb_three_branches"]
_fp32 = EDGE["system"]["fp32_mb_three_branches"]
_lo, _hi = min(EDGE["system"]["session_values_ms"]), max(EDGE["system"]["session_values_ms"])
st11 = [(f"{EDGE_SYSTEM_MS:.0f} ms", "one patient, all 3 inputs", "mint-t"),
        (f"{_packed:.2f} MB", f"3 branches, {_fp32 / _packed:.0f}× smaller than FP32", "pers-t"),
        (f"{_peak:.0f} MB", f"peak memory ({EDGE_BASELINE_MB:.0f} MB is PyTorch)", "ink-t"),
        ("0", "network calls, no GPU", "ink-t")]
st11h = "".join(f'<div class="abs card reveal" style="left:{i * 430}px;top:0;width:400px;height:150px;padding:22px 32px">'
                f'<div class="big {c}" style="font-size:78px">{n}</div><div class="lab" style="margin-top:4px">{l}</div></div>'
                for i, (n, l, c) in enumerate(st11))
_packed_of = lambda k: _eb[k]["measured_packed_file_mb"] or _eb[k]["packed_2bit_mb"]  # noqa: E731
size_chart = bars([("Lung sound", (_eb["audio"]["fp32_mb"], _packed_of("audio"))),
                   ("Chest X-ray", (_eb["image"]["fp32_mb"], _packed_of("image"))),
                   ("Triage record", (_eb["text"]["fp32_mb"], _packed_of("text")))],
                  ["FP32 (MB)", "1.58-bit (MB)"], 15.5, h=200, fmt="{:.2f}", colors=("#cfc6b8", "var(--pers)"), bw=70)
lat = [("Lung sound", _eb["audio"]["latency_end_to_end_ms"]["median_ms"]),
       ("Chest X-ray", _eb["image"]["latency_end_to_end_ms"]["median_ms"]),
       ("Triage record", _eb["text"]["latency_end_to_end_ms"]["median_ms"]), ("One patient", EDGE_SYSTEM_MS)]
lat_bars = "".join(f'<div class="grp"><div class="bars" style="height:200px"><div class="bar" style="height:{v / 560 * 200:.0f}px;'
                   f'width:110px;background:{"var(--ink)" if l == "One patient" else "var(--mint)"}"><span>{v:,.0f}</span></div></div>'
                   f'<div class="gl">{l}</div></div>' for l, v in lat)
lat_chart = ('<div class="legend"><span><i style="background:var(--mint)"></i>one branch, end to end</span><span><i style="background:'
             'var(--ink)"></i>all three in sequence</span><span><i class="dash"></i>500 ms target</span></div>'
             f'<div class="chart" style="position:relative">{lat_bars}<div class="target" style="top:{200 - 500 / 560 * 200:.0f}px"></div></div>')
add(f"""
{head("Result · edge AI on a team laptop", f"One patient in <em>{EDGE_SYSTEM_MS:.0f} ms</em> on a laptop CPU, from <em>{_packed:.2f} MB</em> of 1.58-bit models", size=68)}
<div class="abs" style="left:120px;top:290px;width:1680px;height:150px">{st11h}</div>
<div class="abs card reveal" style="left:120px;top:470px;width:820px;height:450px;padding:28px 36px"><div class="lab">Model size per branch</div>{size_chart}</div>
<div class="abs card reveal" style="left:980px;top:470px;width:820px;height:450px;padding:28px 36px"><div class="lab">Median latency (ms) on the laptop CPU</div>{lat_chart}</div>
{src(f"Measured {EDGE['date'][:10]} on an Intel Core i7-9850H laptop, 16 GB, no GPU (TC-P05): each member's own pipeline, 3 × 150 runs, one patient {_lo:.0f}–{_hi:.0f} ms; lung sound = 20 s, 4 chunks. X-ray timed with its first, three-class head (four-class packed file: 1.25 MB). Speed-up needs a ternary kernel (Semester 8).")}
{foot(11, [1])}
""", "Presenter: Ahmed. Our laptops are the edge devices: CPU only, offline, ordinary hardware. We measured each member's "
     f"own pipeline on one of them. One patient with all three inputs takes {EDGE_SYSTEM_MS:.0f} milliseconds, under "
     f"the 500 ms target, with every chunk of a 20-second recording. The three 1.58-bit branches take {_packed:.2f} MB "
     f"against {_fp32:.0f} MB in full precision. Peak memory is {_peak:.0f} MB, and {EDGE_BASELINE_MB:.0f} MB of that is "
     "Python and PyTorch before any model is loaded, so the next saving is a lighter runtime. One honest limit: PyTorch "
     "has no ternary kernel, so today the 2-bit weights save storage and memory, not time; the speed-up is Semester 8 "
     "work.")

# ================================================================ 12 evaluation design
add(f"""
{head("Evaluation design", "We evaluate by patient, because splitting by breathing cycle turns <em>0.50 into 0.98</em>")}
<div class="abs card tint-p reveal" style="left:120px;top:300px;width:540px;height:620px;padding:42px 46px">
  <div class="lab pers-t">Same model, two splits [18]</div>
  <div class="big" style="font-size:150px;margin-top:18px;color:#c9b6a8;text-decoration:line-through;text-decoration-thickness:6px">0.98</div>
  <p class="cx" style="font-size:23px;margin-top:4px">macro-F1 when one patient's breathing cycles sit in both train and test</p>
  <div class="big pers-t" style="font-size:150px;margin-top:22px">0.50</div>
  <p class="cx" style="font-size:23px;margin-top:4px;color:var(--ink)">macro-F1 when the split is by patient</p></div>
<div class="abs card reveal" style="left:690px;top:300px;width:540px;height:620px;padding:42px 46px">
  <div class="lab sun-d">Device shortcut [19]</div>
  <div class="big" style="font-size:150px;margin-top:18px">122<span style="color:var(--mute)">/126</span></div>
  <p class="cx" style="font-size:24px;margin-top:4px">ICBHI patients were recorded on one device, so a model can learn the device instead of the disease.</p>
  <div class="lab mint-t" style="margin-top:30px">Our controls</div>
  <p class="cx" style="font-size:24px;margin-top:8px;color:var(--ink)">One 4 kHz rate and one 100–1,950 Hz band for every dataset, and patient-level 5-fold cross-validation; leave-one-dataset-out and a dataset probe are next.</p></div>
<div class="abs dark reveal" style="left:1260px;top:300px;width:540px;height:620px;padding:42px 46px">
  <div class="lab soft-t">Audio student, 1.58-bit ternary</div>
  <div class="big" style="font-size:150px;margin-top:18px;color:var(--cream)">0.678</div>
  <p style="font-size:23px;line-height:1.45;color:var(--soft);margin-top:4px">macro-F1 · 3 classes · 190 patients · patient-grouped 5-fold cross-validation</p>
  <div style="display:flex;gap:44px;margin-top:30px"><div><div class="big mint-l" style="font-size:80px">0.44<span style="font-size:40px"> MB</span></div>
  <div class="lab soft-t">on disk</div></div><div><div class="big sun-l" style="font-size:80px">0.672</div>
  <div class="lab soft-t">FP32 teacher</div></div></div>
  <p style="font-size:21px;line-height:1.45;margin-top:22px;color:var(--soft)">257× smaller than its 112.7 MB teacher, with no loss in macro-F1.</p></div>
{foot(12, [0, 1])}
""", "Presenter: Furqan. Why our audio numbers look lower than many papers. A 2026 benchmark showed the same model "
     "scoring 0.98 macro-F1 when breathing cycles of one patient are in both train and test, and 0.50 when the split is "
     "by patient. ICBHI also has a device shortcut: 122 of 126 patients were recorded on one device. So we evaluate by "
     "patient and test leave-one-dataset-out. On 190 patients the 1.58-bit ternary audio student "
     "reaches 0.678 macro-F1 and 0.863 AUROC at 0.438 MB, against 0.672 for its 112.7 MB FP32 teacher and 0.657 for the "
     "FP32 student; pneumonia sensitivity stays at 52.9 percent, on only 17 pneumonia patients, so we call it exploratory. "
     "Since 16 December the trained file is in the repository and runs inside the integrated engine.")

# ================================================================ 13 testing
chain = [("Requirement", "NFR-07 · 0 network calls during a diagnosis", "P"), ("Test case", "TC-S02 · system level", "S"),
         ("Automated test", "test_inference_makes_no_network_connection", "M"), ("Result", "Pass · JUnit report, 17 Dec 2026", "K")]
ch = "".join(f"""<div class="abs card reveal" style="left:0;top:{i * 146}px;width:740px;height:116px;padding:18px 28px;display:flex;gap:22px;align-items:center">
<span class="dot {k}">{i + 1}</span><div><div class="lab">{a}</div><div style="font-size:26px;margin-top:6px;font-weight:700">{b}</div></div></div>"""
             for i, (a, b, k) in enumerate(chain))
ch += "".join(f'<div class="vline" style="left:52px;top:{116 + i * 146}px"></div>' for i in range(3))
squares = "".join(f'<i class="{c}">{t}</i>' for c, t in [("fx", "✓")] * 12 + [("mi", "~"), ("mi", "~")] + [("op", "!")] * 4)
add(f"""
<div class="abs dark" style="left:120px;top:80px;width:440px;height:860px;padding:56px 50px">
  <div class="kicker reveal" style="color:var(--soft)"><i></i>State on 17 Dec 2026</div>
  <div class="reveal" style="margin-top:36px"><div class="big" style="font-size:110px;color:var(--cream)">34<span style="font-size:56px">/41</span></div><div class="lab soft-t">test cases pass</div>
  <div style="font-size:19px;color:var(--soft);margin-top:4px">4 partly, 3 not yet run</div></div>
  <div class="reveal" style="margin-top:30px"><div class="big sun-l" style="font-size:110px">31<span style="font-size:56px">/37</span></div><div class="lab soft-t">requirements met</div>
  <div style="font-size:19px;color:var(--soft);margin-top:4px">5 partly, 1 not yet tested (fusion)</div></div>
  <div class="reveal" style="margin-top:30px"><div class="big mint-l" style="font-size:110px">18</div><div class="lab soft-t">defects our tests found</div>
  <div style="font-size:19px;color:var(--soft);margin-top:4px">12 fixed, 2 handled, 4 open</div></div>
  <div class="reveal" style="margin-top:26px;font-size:18px;line-height:1.45;color:var(--cream)">Suite: 227 checks on 4 Dec, 272 on 17 Dec; four levels: unit, integration, system, evaluation</div></div>
{head("Test strategy and traceability", "Every requirement traces to a <em>test case, a test and a result</em>", x=640, w=1160, size=72)}
<div class="abs" style="left:640px;top:350px;width:740px;height:560px">{ch}</div>
<div class="abs reveal" style="left:1440px;top:350px;width:360px">
  <div class="lab">18 defects logged</div><div class="sq">{squares}</div>
  <p class="cx" style="font-size:19px;margin-top:14px;line-height:1.35"><b class="mint-t">12 fixed</b>.
  <b style="color:var(--sun-d)">2 handled:</b> D-01 audio latency (mitigated); D-07 pneumonia, not significant (investigated).
  <b class="pers-t">4 open:</b> D-11 X-ray dataset shortcut; D-16 audio train/serve mismatch; D-17 audio cut-offs read on test patients; D-18 audio answers some non-lung sounds.</p>
  <p class="cx" style="font-size:18px;margin-top:10px">Matrix: Test Plan §7. Partly met: NFR-02, 04, 06, 07, 11; not yet tested: NFR-05.</p></div>
{foot(13, [0, 1, 2])}
""", "Presenter: Ahmed. Traceability is automated: each test is mapped to a requirement ID, and the Test Plan tables are "
     "generated from the JUnit report, so they cannot drift from the code. The chain in the middle is one example: the "
     "offline requirement, its test case, the test that blocks every socket during a diagnosis, and the result. Eighteen "
     "defects are logged: twelve are fixed, D-01 (audio latency) is mitigated "
     "by capping the audio at two windows, D-07 (text pneumonia) is investigated and not significant, and D-11, the X-ray "
     "model recognising pneumonia only on children's images, is open, as are D-16 (the audio inference script normalises "
     "differently from training), D-17 (audio cut-offs were read on test patients) and D-18 (found on 16 December by "
     "feeding noise to the trained audio model: it answers some non-lung sounds, so a lung-sound check comes next).")

# ================================================================ 14 MVS
works = ["All 7 input combinations, from WAV, PNG, JPEG and typed vital signs to the report, on a CPU",
         "Riskiest idea proven on two branches: ternary text within 1.1 points of its teacher; ternary audio matches its teacher",
         "The members' own audio and X-ray pipelines run inside the engine, averaged with text; the trained audio and X-ray files included (16 and 17 Dec, 14 tests)",
         "Size, latency, memory and offline targets met"]
wk_html = "".join(f'<div class="reveal" style="display:flex;gap:22px;margin-bottom:30px;align-items:flex-start"><span class="dot M">✓</span>'
                  f'<p style="font-size:27px;line-height:1.4;color:var(--ink)">{w}</p></div>' for w in works)
steps = [("Text (13 Dec), audio (9 Dec) and X-ray (16 Dec) trained", "Done", "M"),
         ("Members' pipelines in the engine, averaged (--members)", "Done", "M"),
         ("Trained audio (16 Dec) and X-ray (17 Dec) files run in the engine", "Done", "M"),
         ("Local interface on 127.0.0.1, tested with the text package", "Done", "M"),
         ("All 7 combinations + empty request: 8/8 (14 Dec); repeat with Wi-Fi off", "Tested", "M")]
stp = "".join(f"""<div class="reveal" style="display:flex;align-items:center;gap:22px;padding:20px 0;border-top:{'0' if i == 0 else '1px solid rgba(255,255,255,.12)'}">
<div class="big sun-l" style="font-size:52px;width:44px;font-style:italic">{i + 1}</div><p style="flex:1;font-size:25px;line-height:1.35">{t}</p>
{pill(s, k, "font-size:16px;padding:6px 14px")}</div>""" for i, (t, s, k) in enumerate(steps))
add(f"""
{head("Minimum viable solution", "The MVS already runs <em>end to end</em> on real file formats", w=820, size=74)}
<div class="abs" style="left:120px;top:370px;width:800px"><div class="lab mint-t" style="margin-bottom:26px">Works today</div>{wk_html}</div>
{sim_btn(120, 834, 640)}
<div class="abs dark" style="left:1000px;top:80px;width:800px;height:860px;padding:56px 60px">
  <div class="kicker reveal" style="color:var(--soft)"><i></i>Path to the live demonstration</div>
  <div class="serif reveal" style="font-size:62px;margin:18px 0 26px;line-height:1.05">Five steps, <em class="sun-l">four done in code</em></div>{stp}</div>
{src("MVS as defined in the proposal: three quantized encoders, each giving its own diagnosis, combined by averaging, offline in a local interface.", w=820)}
{foot(14, [0, 1, 2])}
""", "Presenter: Ahmed. The full inference path already runs end to end from real file formats, for all seven "
     "combinations of inputs. The riskiest idea, a ternary encoder that keeps its teacher's accuracy, is proven on the "
     "text branch. Since 16 December the engine also runs Furqan's audio pipeline and Hassaan's X-ray pipeline "
     "unchanged and averages them with the text branch; fourteen automated tests check that. Furqan's trained audio "
     "file and, since 17 December, Hassaan's trained X-ray student are in the repository and run in the engine, so "
     "all three branches now run with trained models.")

# ================================================================ 15 risks
risks = [("Ternary audio state-space model loses accuracy", "Low", "High", "8-bit step-size and state projections; plain Mamba scan; full precision [21]",
          "Projection and scan option tests"),
         ("Audio learns the dataset, not the disease", "Medium", "High", "Leave-one-dataset-out as headline; adversarial head",
          "Cross-validation and adversarial tests"),
         ("Learned fusion not ready in time", "Medium", "Medium", "Plain averaging of the branches (the MVS rule)", "MVS package test"),
         ("Latency above 500 ms", "Low", "High", "Cap audio at 2 windows, or 1 on slow laptops", "Window-cap test; TC-P02"),
         ("Ternary model below its target", "Low", "High", "INT8 post-training quantization of the teacher", "INT8 tests; baseline run")]
TOP = '<span class="pill P" style="font-size:13px;padding:3px 9px;margin-right:8px">Riskiest component</span>'
LV = {"High": "P", "Medium": "S", "Low": "M"}
rk = "".join(f"<tr class='{'top' if i == 0 else ''}'><td class='w'>{TOP if i == 0 else ''}{a}</td>"
             f"<td>{pill(lk, LV[lk], 'font-size:15px;padding:4px 12px')}</td><td>{pill(im, LV[im], 'font-size:15px;padding:4px 12px')}</td>"
             f"<td>{b}</td><td class='why'>{c}</td></tr>" for i, (a, lk, im, b, c) in enumerate(risks))
GUARDS = [("Privacy", "No network call, nothing written to disk during a diagnosis (TC-S02, TC-S03)"),
          ("Safety", "Decision support only, with a disclaimer; refers when unsure; warns when inputs disagree"),
          ("Ethics", "Diagnosis words removed from complaints; no patient in two splits"),
          ("Legal", "Open, de-identified datasets; each dataset's terms reviewed"),
          ("Society", "SDG 3, 9 and 10: rural Basic Health Units, offline, ordinary laptops")]
guards = "".join(f'<div><div class="lab" style="color:var(--sun)">{a}</div><p style="font-size:19px;line-height:1.35;margin-top:6px;color:var(--cream)">{b}</p></div>'
                 for a, b in GUARDS)
add(f"""
{head("Risk, safety and ethics", "Risks rated by likelihood and impact, <em>each with a tested fallback</em>; safeguards each checked", size=66)}
<div class="abs tcard reveal" style="left:120px;top:262px;width:1680px">
<table class="grid" style="font-size:20px"><thead><tr><th style="width:520px">Risk</th><th style="width:130px">Likelihood</th><th style="width:120px">Impact</th><th>Fallback</th><th style="width:360px">Fallback tested by</th></tr></thead>
<tbody>{rk}</tbody></table></div>
<div class="abs dark reveal" style="left:120px;top:724px;width:1680px;height:216px;padding:22px 36px">
  <div class="kicker" style="color:var(--soft)"><i></i>Professional and societal safeguards, each checked</div>
  <div style="display:grid;grid-template-columns:repeat(5, 1fr);gap:28px;margin-top:14px">{guards}</div></div>
{src("Ratings as of 17 Dec 2026, from the evidence so far. Risks: SDS Section 11; tested fallbacks: MVS Report Section 4.4. Safeguards: SRS Table 11 (each constraint and its test); SDGs: SRS Table 13.")}
{foot(15, [1, 2])}
""", "Presenter: Furqan. The riskiest component is the ternary audio state-space model, because published work shows "
     "that state-space scans are sensitive to low precision. Every risk has a fallback that is already implemented and "
     "covered by a test, so no single risk can stop the demonstration.")

# ================================================================ 16 progress
gx, gw, weeks = 800, 960, 33
MS_OWN = {m: o for m, _, _, _, o in mrows}
wk = gw / weeks
ms = [("M1 Proposal, data, ontology", 0, 4, "done", "S7 wk 1–4"), ("M2 Teachers, ternary encoders", 4, 12, "prog", "S7 wk 5–12"),
      ("M3 MVS, SRS, SDS, test plan", 12, 17, "prog", "S7 wk 13–17"), ("M4 Alignment, reliability, fusion", 17, 25, "plan", "S8 wk 1–8"),
      ("M5 Evaluation, benchmark, app", 25, 28, "plan", "S8 wk 9–11"), ("M6 Industrial evaluation", 28, 29, "plan", "S8 wk 12"),
      ("M7 Final report, guide", 29, 33, "plan", "S8 wk 13–16")]
g = ""
for i, (name, a, b, k, wkl) in enumerate(ms):
    y = 380 + i * 68
    g += (f'<div class="abs gname reveal" style="left:150px;top:{y}px;width:500px">{name} '
          f'<span style="font-size:17px;font-weight:600;color:var(--mute);margin-left:8px">{wkl}</span></div>')
    g += f'<div class="abs reveal" style="left:660px;top:{y - 2}px;width:130px;white-space:nowrap">{owners(*MS_OWN[name[:2]])}</div>'
    g += f'<div class="abs gbar {k} reveal" style="left:{gx + a * wk:.0f}px;top:{y + 4}px;width:{(b - a) * wk:.0f}px"></div>'
WEEK1 = date(2026, 9, 7)  # Monday of semester week 1
week_off = (date.today() - WEEK1).days / 7
today = gx + week_off * wk
add(f"""
{head("Remaining tasks and roadmap", "M1 done, M2 and M3 finishing; <em>M4 to M7 in Semester 8</em>, with M4 and M5 code written", size=70)}
<div class="abs card" style="left:120px;top:300px;width:1680px;height:640px"></div>
<div class="abs lab" style="left:{gx}px;top:334px;width:{17 * wk:.0f}px;text-align:center">Semester 7</div>
<div class="abs lab" style="left:{gx + 17 * wk:.0f}px;top:334px;width:{16 * wk:.0f}px;text-align:center">Semester 8</div>
<div class="abs" style="left:{gx + 17 * wk:.0f}px;top:330px;width:2px;height:510px;background:var(--line)"></div>
{g}
<div class="abs today" style="left:{today:.0f}px;top:366px;height:490px"></div>
<div class="abs lab pers-t" style="left:{today + 14:.0f}px;top:826px;width:300px">Today · week {int(week_off) + 1}</div>
<div class="abs gleg" style="left:150px;top:880px"><span><i class="gbar done"></i>Done</span><span><i class="gbar prog"></i>In progress</span>
<span><i class="gbar plan"></i>Planned (code for M4 and M5 already written and tested)</span></div>
<div class="abs" style="left:1230px;top:884px;font-size:17px;font-weight:600;color:var(--mute);white-space:nowrap">Lead first: {owners("FB")}Furqan {owners("MH")}Hassaan {owners("AI")}Ahmed</div>
{src("Re-planned since the PD: X-ray teacher and student about one week late (16 Dec); averaging is the fallback fusion. Dated milestones and action items, each with an owner, tracked on GitHub (Mid_Defense/4_Supporting/PROJECT_TRACKER.md) and in the monthly progress reports.")}
{foot(16, [0, 1, 2])}
""", "Presenter: Hassaan. Planned against done, from proposal Table 8. M1 is complete. M2 is done for text and for audio, "
     "where the 1.58-bit student finished on 9 December; the X-ray teacher and ternary student followed on 16 December, "
     "about a week late. M3 is this "
     "defense: documents and repository are done and the demo steps are under way. The fusion and benchmark code for "
     "Semester 8 is already written and tested. Re-planning: averaging is the fallback fusion.")

# ================================================================ 17 contributions
team = [("FB", "Furqan Ahmad Basra", "Audio branch", "58 commits · 4 Oct to 16 Dec", "P",
         ["4 kHz preprocessing for ICBHI, KAUH and BRACETS", "DASS teacher, FP32 and INT8 students, 1.58-bit student at 0.44 MB",
          "Patient-grouped cross-validation, ablations, data requests"],
         [("M1", "three lung-sound datasets, patient-level splits"), ("M2", "audio teacher and 1.58-bit student", "lead"),
          ("M3", "audio documents; audit of all documents")]),
        ("MH", "Malik Muhammad Hassaan", "Chest X-ray branch", "12 commits · 29 Nov to 17 Dec", "S",
         ["Six-step pipeline: quality check, CLAHE, ternary ViT", "Manifests with patient-level splits: ChestX-ray14, Kermany, TBX11K",
          "Teacher and distilled ternary student, 1.25 MB (16 Dec)"],
         [("M1", "ChestX-ray14, Kermany, TBX11K manifests"), ("M2", "X-ray teacher and ternary student", "lead"),
          ("M3", "X-ray pipeline report")]),
        ("AI", "Ahmed Ibrahim", "Text branch and integration", "117 commits · 24 Nov to 17 Dec", "M",
         ["NHAMCS cohort, tokenizer, teacher and ternary student",
          "Audio encoder code (SincNet, state-space) with Furqan",
          "Quantization, fusion, export, engine"],
         [("M1", "NHAMCS cohort, one 4-class order"), ("M2", "text teacher and student", "lead"),
          ("M3", "SRS, SDS, test plan, MVS; engine", "lead")])]
tm = "".join(f"""<div class="abs card reveal" style="left:{120 + i * 570}px;top:300px;width:540px;height:610px;padding:40px 42px">
<div style="display:flex;gap:22px;align-items:center"><span class="dot {k} xl">{ini}</span><div>
<div class="ct" style="font-size:38px">{name}</div><div class="lab" style="margin-top:6px">{role}</div></div></div>
{pill(git, "g", "margin-top:26px;font-size:17px;padding:6px 14px")}
<ul class="dash">{''.join(f'<li>{x}</li>' for x in items)}</ul>
<div class="abs" style="left:42px;right:42px;bottom:34px;border-top:1px solid var(--line);padding-top:16px">
<div class="lab" style="margin-bottom:8px">Milestones delivered</div>
{''.join(f'<div style="font-size:18px;line-height:1.35;margin-top:6px;color:var(--body)"><b style="color:var(--ink)">{m[0]}</b> {m[1]}'
         + (' <span class="pill M" style="font-size:12px;padding:2px 8px;margin-left:4px">lead</span>' if len(m) > 2 else '') + '</div>' for m in mls)}</div></div>""" for i, (ini, name, role, git, k, items, mls) in enumerate(team))
add(f"""
{head("Task division", "Each member leads one branch; audio, the hardest, <em>had two of us</em>", size=74)}
{tm}
{src("Coordination: one class order and one branch interface (SDS Section 6.1); cross-member reviews found D-11, D-16 and D-17, and Furqan audited the audio documents (16 Dec); every member's pipeline re-measured on a team laptop (TC-P05). Commits from the shared GitHub repository (main, image-pipeline, Ahmed-ibrahim, integration branch), as of 17 Dec.")}
{foot(17, [0])}
""", "Each member speaks for 20 seconds about their own card. The branches meet at two agreed points: one class order "
     "(0 normal, 1 pneumonia, 2 COPD, 3 other) and the branch interface contract in the SDS. Commit counts differ "
     "because members commit at different granularity; the files and features listed are the substance.")

# ================================================================ 18 semester 8
nxt = [("01", "Train", "X-ray: remove the dataset shortcut, more seeds; agree the pneumonia operating point", [1]),
       ("02", "Fuse", "Learn reliability-weighted fusion on pseudo-sets", [0, 2]),
       ("03", "Test", "All 7 input subsets against concatenation and a product of experts; leave-one-dataset-out", [2]),
       ("04", "Validate", "Clinician review of the report, live offline demo, final report", [0, 1, 2])]
nx = ""
for i, (n, t, b, parts) in enumerate(nxt):
    last = i == 3
    tags = "".join(pill(GAP[p], ("wt" if last else GK[p]), "font-size:15px;padding:5px 12px") for p in parts)
    nx += f"""<div class="abs {'dark' if last else 'card'} reveal" style="left:{120 + i * 428}px;top:300px;width:400px;height:560px;padding:40px 38px">
<div class="big {'sun-l' if last else 'pers-t'}" style="font-size:120px;font-style:italic;opacity:.9">{n}</div>
<div class="serif" style="font-size:66px;margin-top:20px;line-height:1">{t}</div>
<p style="font-size:24px;line-height:1.45;margin-top:16px;color:{'var(--soft)' if last else 'var(--body)'}">{b}</p>
<div style="position:absolute;left:38px;right:38px;bottom:36px;display:flex;gap:8px;flex-wrap:wrap">{tags}</div></div>"""
add(f"""
{head("Semester 8", "Semester 8 closes the gap: train, fuse, then <em>test with every input missing in turn</em>", size=74)}
{nx}
<div class="abs reveal" style="left:120px;top:892px;width:1680px;font-size:25px;color:var(--ink)"><b class="pers-t">Open items owned now:</b>
 D-11 (X-ray shortcut), a team agreement on the branch interface (TBD-5), a clinician review (TBD-4).</div>
{foot(18, [0, 1, 2])}
""", "Presenter: Furqan. Semester 8 has four steps, and each one closes part of the gap. The final test, with every input "
     "missing in turn, is the direct answer to RQ2.")

# ================================================================ 19 conclusions
concl = [("01", "One gap", "No compact model diagnoses from whichever of lung sound, X-ray and triage record a clinic has, offline.", "pers-t"),
         ("02", "RQ1, first answer", "On all three inputs each ternary student is at most 1.1 macro-F1 points below its teacher; X-ray on one seed.", "sun-d"),
         ("03", "A working system", "Offline, 3.44 MB, under half a second; any subset of inputs gives a report. The learned fusion for RQ2 is next.", "mint-t")]
cc = "".join(f"""<div class="reveal" style="display:flex;gap:28px;margin-bottom:34px"><div class="big {c}" style="font-size:78px;width:96px;font-style:italic">{n}</div>
<div><div class="ct" style="font-size:44px">{t}</div><p class="cx" style="font-size:25px;margin-top:6px;color:var(--body)">{b}</p></div></div>"""
             for n, t, b, c in concl)
docs = ["SRS and Literature Review v1.4", "System Design Specification v1.4", "Test Plan v1.4", "Baseline and MVS Report v1.4",
        "Rubric Coverage Matrix v1.0", "GitHub repository, 272 tests"]
add(f"""
{head("Conclusions", "One gap, two questions, and a <em>working system</em> on the way to answering both", w=1020, size=72)}
<div class="abs" style="left:120px;top:400px;width:1000px">{cc}</div>
<div class="abs dark" style="left:1220px;top:80px;width:580px;height:860px;padding:54px 52px">
  <div class="kicker reveal" style="color:var(--soft)"><i></i>Delivered for the Mid Defense</div>
  {''.join(f'<div class="reveal" style="display:flex;gap:16px;align-items:center;margin-top:22px"><span class="dot M sm">✓</span><span style="font-size:25px;font-weight:600">{d}</span></div>' for d in docs)}
  {wave_svg(11, 52, 440, 476, 110, stroke="var(--sun)", sw=3, opacity=.85, amp=.8)}
  <div class="serif reveal" style="position:absolute;left:52px;bottom:120px;font-size:120px;line-height:.9"><em class="sun-l">Questions?</em></div>
  <div class="abs tern reveal" style="left:56px;bottom:40px;font-size:48px"><span>−1</span> <span style="color:var(--cream)">0</span> <span>+1</span></div></div>
{foot(19, [0, 1, 2])}
""", "Presenter: Ahmed. Three conclusions: the gap, the first answer to RQ1, and a working system. This slide stays on "
     "screen during questions.")

# ================================================================ 20 references
for part in (1, 2):
    add(f"""
{head("References", f"Sources cited on these slides <em>({part} of 2)</em>", y=60, size=64)}
<ol class="refs abs" style="left:120px;top:210px;width:1680px">@@REFS{part}@@</ol>
{foot(0, [])}
""", "Reference list for the citations on the slides, numbered in order of first use. The full list of 60 references "
     "is in the SRS and Literature Review.")

# ================================================================ 21 backup
add(f"""
{head("Backup · how 1.58-bit weights work", "Every weight becomes −1, 0 or +1 with one scale per matrix, so <em>multiplication becomes addition</em>", size=72)}
<div class="abs dark reveal" style="left:120px;top:330px;width:880px;height:590px;padding:46px 52px">
  <div class="lab soft-t">Weights (absmean) [7]</div>
  <p class="eq">γ = mean |W| &nbsp;&nbsp; q(W) = RoundClip(W / (γ + ε), −1, +1)</p>
  <div class="lab soft-t" style="margin-top:36px">Activations (absmax, 8 bits per token)</div>
  <p class="eq">q(x) = Clip(round(x · 127 / max |x|), −128, 127)</p>
  <div class="lab soft-t" style="margin-top:36px">Training</div>
  <p class="eq" style="font-family:'Manrope';font-size:26px;font-weight:600;line-height:1.45">Straight-through estimator; the FP32 teacher distils into the ternary student</p>
  <div class="tern" style="position:absolute;right:52px;bottom:30px;font-size:56px"><span>−1</span> <span style="color:var(--cream)">0</span> <span>+1</span></div></div>
<div class="abs" style="left:1060px;top:340px;width:740px">
  {''.join(f'<div class="reveal" style="display:flex;gap:22px;margin-bottom:36px;align-items:flex-start"><span class="dot {k} lg">{g}</span><p style="font-size:27px;line-height:1.42;color:var(--ink)">{t}</p></div>' for g, t, k in [
      ("2", "Two bits per weight on disk (packed), against 32", "P"),
      ("±", "A ternary dot product needs no multiplications: add where +1, subtract where −1, skip where 0", "S"),
      ("%", "87.9 % of all parameters are ternary; fusion and heads stay in higher precision", "M"),
      ("8", "Optional 8-bit step-size and state projections in the audio state-space blocks [21]", "K")])}</div>
{foot(21, [1])}
""", "Backup for questions on quantization. The scale gamma is the mean absolute weight of the matrix; every weight is "
     "divided by it and rounded to -1, 0 or +1. Activations use 8 bits per token. The straight-through estimator lets "
     "gradients pass the rounding during training.")

# ================================================================ 22 problem and gap (main deck: slides 2 and 3 above, merged)
gap_rows = "".join(f"""<div class="abs card reveal" style="left:760px;top:{296 + i * 186}px;width:1040px;height:168px;padding:24px 34px">
<div style="display:flex;gap:18px;align-items:center">{pill(p, GKS[i])}<div class="ct" style="font-size:36px">{t}</div></div>
<p class="cx" style="margin-top:10px;font-size:22px">{b}</p></div>""" for i, (p, t, b) in enumerate(cols))
add(f"""
{head("Pitch: the problem and the gap", "A rural clinic has <em>whichever</em> inputs it has, offline, and no compact model diagnoses from that", size=66)}
<div class="abs" style="left:120px;top:282px;width:580px">{st3}</div>
{gap_rows}
{src("In a study of 185 physicians and students, only pulmonologists recognised recorded lung sounds markedly better [4].", w=580)}
<div class="abs dark reveal" style="left:760px;top:868px;width:1040px;height:86px;display:flex;align-items:center;gap:18px;padding:0 34px">
  <div class="serif" style="font-size:36px;font-style:italic;color:var(--sun);white-space:nowrap">Ternary-Diagnostic</div>
  <span style="font-size:22px;color:var(--soft)">is built for all three at once</span>
  <div class="chips" style="margin-left:auto">{pill("3 inputs", "P", "font-size:16px;padding:6px 14px")}{pill("1.58-bit, offline", "S", "font-size:16px;padding:6px 14px")}{pill("any subset", "M", "font-size:16px;padding:6px 14px")}</div></div>
{foot(2, [0, 1, 2])}
""", "")

# ================================================================ 23 RQ1 evidence on all three branches
def rcard(x, k, g, name, owner, body):
    return (f'<div class="abs card reveal" style="left:{x}px;top:286px;width:540px;height:630px;padding:34px 38px">'
            f'<div style="display:flex;gap:16px;align-items:center"><span class="dot {k}">{g}</span>'
            f'<div class="ct" style="font-size:38px">{name}</div>{pill(owner, "g", "margin-left:auto;font-size:15px;padding:5px 12px")}</div>'
            f'{body}</div>')


ABL = [("OPERA-CE CNN", 0.470), ("Mamba from scratch", 0.569), ("INT8 Mamba", 0.621),
       ("Distilled FP32 Mamba", 0.657), ("Teacher (112.7 MB)", 0.672), ("1.58-bit Mamba", 0.678)]
abl = "".join(f'<div style="display:flex;align-items:center;gap:10px;margin-top:7px;font-size:16px">'
              f'<div style="width:190px;color:{"var(--pers)" if i == 5 else "var(--body)"};font-weight:{700 if i == 5 else 500}">{n}</div>'
              f'<div style="flex:1;height:12px;background:var(--line);border-radius:6px;position:relative">'
              f'<div style="position:absolute;left:0;top:0;bottom:0;width:{v * 100:.0f}%;border-radius:6px;background:{"var(--pers)" if i == 5 else "#cfc6b8"}"></div></div>'
              f'<div style="width:50px;text-align:right;font-weight:700;color:var(--ink)">{v:.3f}</div></div>' for i, (n, v) in enumerate(ABL))
r_audio = rcard(120, "P", "♪", "Lung sound", "Furqan", f"""
<div class="lab" style="margin-top:22px">1.58-bit student · macro-F1 · 0.44 MB</div>
<div class="big pers-t" style="font-size:96px;margin-top:4px">0.678</div>
<div class="lab" style="margin-top:8px">Every baseline, same 190 patients</div>
{abl}
<p class="cx" style="margin-top:14px;font-size:17px">Patient-grouped 5-fold cross-validation. Splitting by breathing cycle would turn 0.50 into 0.98 [18].</p>
<div style="position:absolute;left:38px;bottom:30px">{pill("RQ1 met · no loss", "M", "font-size:16px;padding:6px 14px")}</div>""")
r_xray = rcard(690, "S", "◐", "Chest X-ray", "Hassaan", f"""
<div class="lab" style="margin-top:26px">Ternary student · macro-F1</div>
<div class="big sun-d" style="font-size:120px;margin-top:6px">0.482</div>
<p class="cx" style="margin-top:6px;font-size:21px">FP32 teacher <b style="color:var(--ink)">0.464</b> · one seed</p>
<div class="lab" style="margin-top:22px">Pneumonia caught</div>
<div style="display:flex;gap:30px;margin-top:8px"><div><div class="big" style="font-size:58px">97.7%</div>
<div class="lab">children<br>Kermany</div></div><div><div class="big pers-t" style="font-size:58px">6/285</div>
<div class="lab">adults<br>ChestX-ray14</div></div></div>
<p class="cx" style="margin-top:16px;font-size:19px">The model partly learned which dataset an image came from (defect D-11).</p>
<div style="position:absolute;left:38px;bottom:30px">{pill("RQ1 met on one seed · D-11 open", "s", "font-size:16px;padding:6px 14px")}</div>""")
r_text = rcard(1260, "M", "✎", "Triage record", "Ahmed", f"""
<div class="lab" style="margin-top:26px">Macro-F1 change against 110 M teacher</div>
<div class="big mint-t" style="font-size:120px;margin-top:6px">−1.1</div>
<p class="cx" style="margin-top:6px;font-size:21px">points: student <b style="color:var(--ink)">0.447</b>, Bio_ClinicalBERT 0.458</p>
<div style="display:flex;gap:34px;margin-top:20px"><div><div class="big" style="font-size:58px">0.81<span style="font-size:28px"> MB</span></div>
<div class="lab">on disk</div></div><div><div class="big" style="font-size:58px">35×</div><div class="lab">fewer parameters</div></div></div>
<p class="cx" style="margin-top:18px;font-size:19px">1,416 held-out NHAMCS visits. Pneumonia recall −7.0 points, not significant (p = 0.078, defect D-07).</p>
<div style="position:absolute;left:38px;bottom:30px">{pill("RQ1 met · within 5 points", "M", "font-size:16px;padding:6px 14px")}</div>""")
add(f"""
{head("Result · RQ1 on all three branches", "Ternary students keep their teachers' accuracy on <em>all three inputs</em>; X-ray testing exposed a shortcut", size=62)}
{r_audio}{r_xray}{r_text}
{src("RQ1 pass mark: macro-F1 drop ≤ 5 points (NFR-03). Text detail: Test Plan Section 6.3. X-ray: one seed, 16 Dec (results file on branch image-pipeline).")}
{foot(10, [1])}
""", "")

# ================================================================ 24 backup: what 1.58-bit gives today, and the speed plan
from spec import EDGE as _E  # noqa: E402
_s = _E["system"]
gives = [("↓", f"13× smaller: three branches {_s['packed_mb_three_branches']:.2f} MB against {_s['fp32_mb_three_branches']:.1f} MB in FP32", "P"),
         ("=", "accuracy kept on lung sounds (0.678 vs 0.672) and triage records (−1.1 points)", "M"),
         ("✓", "exact integer maths: tests check the integer path against the training maths, and pack/unpack round trips", "S"),
         ("×", "not yet faster: PyTorch has no ternary kernel, so −1/0/+1 weights are still multiplied as floats", "K")]
plan = [("01", "Integer kernels", "ONNX Runtime integer matrix multiply on the laptop CPU (AVX2)"),
        ("02", "Ternary kernel", f"2-bit lookup-table kernel for the ternary layers, the bitnet.cpp method [§27]"),
        ("03", "Audio scan", "Fuse the sequential Mamba scan, which is plain FP32 work, not ternary"),
        ("04", "Energy", "Report additions instead of multiplications from the operation counts already in evaluation/benchmark.py")]
add(f"""
{head("Backup · 1.58-bit today", "1.58-bit already buys <em>size and accuracy</em>; speed needs a ternary kernel, planned for Semester 8", size=66)}
<div class="abs" style="left:120px;top:300px;width:820px">
{''.join(f'<div class="reveal" style="display:flex;gap:22px;margin-bottom:30px;align-items:flex-start"><span class="dot {k} lg">{g}</span><p style="font-size:26px;line-height:1.42;color:var(--ink)">{t}</p></div>' for g, t, k in gives)}</div>
<div class="abs dark reveal" style="left:1000px;top:290px;width:800px;height:640px;padding:44px 50px">
  <div class="lab soft-t">Semester 8 speed plan</div>
  {''.join(f'<div style="display:flex;gap:22px;align-items:flex-start;padding:18px 0;border-top:{"0" if i == 0 else "1px solid rgba(255,255,255,.12)"}"><div class="big sun-l" style="font-size:50px;width:60px;font-style:italic">{n}</div><div><div class="serif" style="font-size:36px">{t}</div><p style="font-size:21px;line-height:1.4;color:var(--soft);margin-top:4px">{b}</p></div></div>' for i, (n, t, b) in enumerate(plan))}</div>
{src("Measured on the team laptop (TC-P05). BitNet b1.58 shows the same pattern: its CPU speed comes from dedicated kernels, not from the training framework.")}
{foot(0, [1])}
""", "Backup for the question 'what does 1.58-bit give you if it is not faster?'. Today it gives a 13 times smaller model "
     "with the same accuracy on lung sounds and triage records, and the integer maths is exact and tested. Speed needs a "
     "kernel that adds and subtracts instead of multiplying; PyTorch has none. Semester 8: integer kernels in ONNX "
     "Runtime, a ternary lookup-table kernel as in bitnet.cpp, a fused audio scan, and an energy estimate from the "
     "operation counts the benchmark code already records.")

# ================================================================ 25 backup index (after the conclusions slide)
add("@@BACKUP_INDEX@@", "Backup slides for questions. Jump to one by its number in the browser address (#number) or with "
    "the arrow keys.")

# ================================================================ 26 backup: the simulation film (video, also embedded in the PPTX)
FILM = "media/Ternary_Diagnostic_Simulation_Film.mp4"          # relative to the deck file
FILM_POSTER = "media/Ternary_Diagnostic_Simulation_Film_poster.jpg"
film_points = [("1", "Live, in the local app: add a lung sound, a chest X-ray and a triage record from the test split", "P"),
               ("2", "Read the report: each branch's scores, the decision and its reason", "M"),
               ("3", "Remove the X-ray and run again: same patient, two inputs, compare the reports", "S"),
               ("▶", "If live fails: this film, one patient through all 21 components (3 min 27 s; 1.5× version in the media folder). In the browser film the audio and X-ray outputs are simulated and labelled", "K")]
add(f"""
{head("Demo", "Demo: <em>all three inputs</em>, then the same patient <em>without the X-ray</em>", y=60, size=64)}
<div class="abs card" style="left:120px;top:250px;width:1200px;height:675px;padding:0;overflow:hidden" data-video="{FILM}">
  <video src="{FILM}" poster="{FILM_POSTER}" controls preload="metadata" style="width:100%;height:100%;display:block;background:#fff"></video></div>
<div class="abs" style="left:1370px;top:262px;width:430px">
{''.join(f'<div class="reveal" style="display:flex;gap:18px;margin-bottom:26px;align-items:flex-start"><span class="dot {k} sm">{g}</span><p style="font-size:21px;line-height:1.42;color:var(--ink)">{t}</p></div>' for g, t, k in film_points)}</div>
{sim_btn(1370, 841, 430, "Interactive version, online")}
{src("Recorded frame by frame from pipeline_explorer/index.html (case: older man, fever, cough, low SpO2). Interactive version: the button opens it online at furqanahmadbasra.github.io/fyp_edge_ai/pipeline_explorer.")}
{foot(0, [0, 1, 2])}
""", "The film from the pipeline explorer, for anyone who will not run it. Use it in the demonstration slot, or "
     "show the 1.5x version if time is short. Every frame says whether it is real processing, the real trained text "
     "model, or a simulated output.")

# ================================================================ 30 backup: rubric coverage (Mid Defense and Proposal Defense)
MD_RUB = [("1 Requirements specification", "3, 8, B2, B3", "SRS 4-6, App. C"),
          ("2 Architecture and system design", "6, 7, 10, 12", "SDS 3-10"),
          ("3 Test strategy and traceability", "11", "Test Plan 2-8"),
          ("4 MVS and technical feasibility", "9, 12, 13, B4", "MVS Report 2-4"),
          ("5 Progress and contribution", "8, 14, 15", "MVS Report 6"),
          ("6 Documentation quality", "B5", "All five, version history")]
PD_RUB = [("1 Problem domain", "2, 5", "SRS 2"),
          ("2 Literature review", "2, 5, backup", "SRS 7, Lit-to-Design"),
          ("3 Problem, objectives, scope", "2, 3", "SRS 1.4, 6.3"),
          ("4 Validity and novelty", "2, 5, 9", "SRS 7.7"),
          ("5 Professional and societal", "5, B4", "SRS 6.2, 6.4"),
          ("6 Tools and technologies", "7", "SDS 8, Test Plan 2.3"),
          ("7 Presentation", "all", "-"),
          ("8 Planning and organisation", "14, 15", "MVS Report 6, tracker"),
          ("9 Risk analysis", "B4", "SDS 11, MVS Report 4.4"),
          ("10 Document quality", "B5", "All five documents")]
def rub_table(rows, size):
    body = "".join(f"<tr><td class='w'>{a}</td><td>{b}</td><td class='why'>{c}</td></tr>" for a, b, c in rows)
    return (f'<table class="grid" style="font-size:{size}px"><thead><tr><th>Criterion</th><th style="width:150px">Slides</th>'
            f'<th style="width:270px">Document</th></tr></thead><tbody>{body}</tbody></table>')
add(f"""
{head("Backup · rubric coverage", "Where each rubric criterion is shown: <em>Mid Defense</em> and Proposal Defense", y=60, size=62)}
<div class="abs tcard reveal" style="left:120px;top:230px;width:820px"><div class="lab" style="margin:8px 0 4px">Mid Defense rubric (6 criteria)</div>{rub_table(MD_RUB, 19)}</div>
<div class="abs tcard reveal" style="left:980px;top:230px;width:820px"><div class="lab" style="margin:8px 0 4px">Proposal Defense rubric (10 criteria, same committee)</div>{rub_table(PD_RUB, 17)}</div>
{src("Numbers are the 15 main slides; B2 to B5 are backup slides (requirements, change log, risks, conclusions). The full matrix, with what level 5 asks for and our evidence for every criterion: Mid_Defense/1_Documents/Ternary_Diagnostic_Rubric_Coverage_v1.0.pdf.")}
{foot(0, [0, 1, 2])}
""", "Backup for the evaluators: for each criterion of the Mid Defense rubric and of the Proposal Defense rubric, the "
     "main slides and the document sections that show it.")

# ================================================================ 31 Proposal Defense questions (evaluator's structure)
PDQ = [("Q1", "Unpaired datasets", "Each dataset has different patients. How is that one model?", "P"),
       ("Q2", "Fusing different people", "Old patients in audio, young in text, others in X-ray: how are they fused?", "S"),
       ("Q3", "Proof that fusion works", "What architecture, and how do we know it works?", "M"),
       ("Q4", "Confidence", "Does the system say how sure it is about the input and the answer?", "K")]
pdq = "".join(f"""<div class="abs card reveal" style="left:{120 + i * 428}px;top:300px;width:400px;height:470px;padding:38px 38px">
<span class="dot {k} lg">{q}</span>
<div class="serif" style="font-size:52px;line-height:1.05;margin-top:30px">{t}</div>
<p class="cx" style="margin-top:20px;font-size:24px;line-height:1.45;color:var(--body)">{b}</p></div>""" for i, (q, t, b, k) in enumerate(PDQ))
add(f"""
{head("Proposal Defense questions", "What the panel asked at the Proposal Defense, <em>in four phrases</em>", size=74)}
{pdq}
<div class="abs dark reveal" style="left:120px;top:812px;width:1680px;height:104px;display:flex;align-items:center;gap:26px;padding:0 44px">
  <div class="serif" style="font-size:40px;font-style:italic;color:var(--sun);white-space:nowrap">Next slide</div>
  <span style="font-size:24px;color:var(--cream)">each answer with its code, its data, its cross-check and its reference</span></div>
{foot(4, [0, 2])}
""", "Presenter: Ahmed. These are the questions from the Proposal Defense, as four phrases. The most asked was the fusion "
     "question: our datasets come from different people, so how can one model fuse them, and how do we know it works. "
     "The next slide answers each one with evidence.")

# ================================================================ 32 rebuttal: how each question was addressed
REB = [("Q1", "P", "Unpaired datasets",
        "Pair by <b>disease</b>, not by person: samples of the same class from different datasets form a training set",
        "<span class='mono'>data/pseudo_sets.py</span>, <span class='mono'>losses/alignment.py</span> (one shared prototype per class)",
        "7 public datasets mapped to one 4-class order (FR-18)",
        "Product-of-experts baseline tests the independence assumption · unpaired learning [10], [11]"),
       ("Q2", "S", "Fusing different people",
        "At the clinic every input is from <b>one patient</b>; different people appear only in training. Each branch gives "
        "the same 4 classes; reliability weights; a missing input is skipped",
        "<span class='mono'>models/fusion/set_fusion.py</span>, <span class='mono'>data/modality_dropout.py</span> (40 % of inputs dropped in training)",
        "Ages: NHAMCS adults ≥ 18, KAUH 21–90; children-only Kermany found by our own test (D-11)",
        "15 % of training sets deliberately conflict · SDS 5.5, Eq. 4–5"),
       ("Q3", "M", "Proof that fusion works",
        "No promise, a <b>pass mark</b>: learned fusion must beat zero-filled concatenation (NFR-05) and product of "
        "experts, or we ship the product of experts",
        "<span class='mono'>baselines/fusion.py</span>: mean, product of experts, concatenation, all tested",
        "Today: averaging runs on all 7 input sets (8 of 8, TC-S01)",
        "Semester 8: every input missing in turn, on held-out patients"),
       ("Q4", "K", "Confidence",
        "Each input gets a <b>quality status</b>; each result is answered or referred, with the reason",
        "FR-07, FR-21; <span class='mono'>test_a_bad_recording_is_poor</span>, <span class='mono'>test_thresholds_come_from_validation_only</span>",
        "Text threshold 0.4155 set on validation (80 % answered); audio calibration error 0.047",
        "Thresholds from validation only, never test")]
rb = "".join(f"<tr><td class='w'><span class='dot {k} sm' style='margin-right:12px'>{q}</span>{t}</td><td>{a}</td>"
             f"<td>{cd}</td><td>{d}</td><td class='why'>{x}</td></tr>" for q, k, t, a, cd, d, x in REB)
add(f"""
{head("Rebuttal", "Each answer backed by <em>code, data and a cross-check</em>", size=72)}
<div class="abs tcard reveal" style="left:120px;top:262px;width:1680px">
<table class="grid" style="font-size:18px"><thead><tr><th style="width:260px">Question</th><th style="width:430px">Our answer</th>
<th style="width:340px">Code</th><th style="width:300px">Data</th><th>Cross-check and reference</th></tr></thead>
<tbody>{rb}</tbody></table></div>
{src(f"Also asked: how wide the literature study was: 60 sources, 22 from 2024–26, 17 published audio results audited (SRS Section 7, Literature-to-Design study). All {N_CHANGES} changes since the Proposal Defense, each with its reason: SRS Appendix C. Code paths under Ahmed_Ibrahim/implementation/ternary_diagnostic.")}
{foot(5, [0, 2])}
""", "Presenter: Ahmed. Q1, unpaired data: we never pretend two datasets are the same person. We pair by disease: a "
     "pneumonia lung sound, a pneumonia X-ray and a pneumonia triage record from three different people form one "
     "training set, and the encoders are aligned to one shared point per class. Q2, different people and ages: at the "
     "clinic all inputs come from one patient; different people only meet in training. Each branch outputs the same four "
     "classes, so the fusion only has to learn how much to trust each branch, and a missing input is skipped. In training "
     "40 percent of inputs are dropped and 15 percent of sets deliberately disagree, so the model learns to cope. On age: "
     "the triage data are adults, KAUH is 21 to 90, and our own per-dataset test found that the children-only Kermany set "
     "was a shortcut, defect D-11. Q3, the guarantee: we do not promise, we set a pass mark. The learned fusion must beat "
     "zero-filled concatenation and a product of experts; if it does not, we ship the product of experts, which is "
     "already coded and tested. Q4, confidence: each input gets a quality status and each result is answered or referred "
     "with its reason; thresholds are set on validation data only.")

# ================================================================ 33 features and % completion
FEATS = [("Lung-sound branch", "FB", "P",
          ["3 datasets, patient splits", "teacher", "1.58-bit student", "patient-level evaluation", "runs in engine"],
          ["fix train/serve mismatch, cut-offs (D-16, D-17)", "reject non-lung sounds (D-18)"]),
         ("Chest X-ray branch", "MH", "S",
          ["3 datasets, patient splits", "teacher", "ternary student, 1.25 MB", "runs in engine"],
          ["remove dataset shortcut (D-11)", "more seeds"]),
         ("Triage-record branch", "AI", "M",
          ["NHAMCS cohort", "teacher", "ternary student", "evaluation", "runs in engine"],
          ["pneumonia operating point (D-07)"]),
         ("Fusion of any input set", "AI", "K",
          ["averaging (MVS rule)", "learned fusion code, tested"],
          ["train on pseudo-sets", "test against baselines (RQ2)"]),
         ("Offline app and safety", "AI", "M",
          ["local interface", "command line", "quality check and referral", "0 network calls (test)", "3.44 MB package"],
          ["clinician review (TBD-4)", "demo with Wi-Fi off"]),
         ("Edge performance", "AI", "P",
          ["size < 4 MB", "latency < 500 ms", "memory < 2 GB"],
          ["ternary kernel for speed"])]
FEAT_OWN = {"Edge performance": ("FB", "MH", "AI"), "Fusion of any input set": ("AI", "FB", "MH")}
_done = sum(len(d) for *_, d, _r in FEATS)
_all = sum(len(d) + len(r) for *_, d, r in FEATS)
fr = ""
for i, (name, who, k, done, rem) in enumerate(FEATS):
    pct = round(100 * len(done) / (len(done) + len(rem)))
    y = 262 + i * 104
    fr += (f'<div class="abs reveal" style="left:120px;top:{y}px;width:1680px;height:92px;display:flex;align-items:center;gap:26px;'
           f'border-top:{"0" if i == 0 else "2px solid var(--line)"}">'
           f'<div style="width:340px;display:flex;gap:14px;align-items:center"><span class="dot {k} sm"></span>'
           f'<div class="ct" style="font-size:28px">{name}</div></div>'
           f'<div style="width:130px;white-space:nowrap">{owners(*FEAT_OWN.get(name, (who,)))}</div>'
           f'<div style="width:260px;height:22px;border-radius:11px;background:var(--line);position:relative;overflow:hidden">'
           f'<div style="position:absolute;left:0;top:0;bottom:0;width:{pct}%;background:var(--mint);border-radius:11px"></div></div>'
           f'<div class="big" style="font-size:46px;width:100px">{pct}%</div>'
           f'<div style="flex:1;font-size:18px;line-height:1.4"><span style="color:var(--ink)"><b class="mint-t">Done:</b> {", ".join(done)}</span><br>'
           f'<span style="color:var(--body)"><b class="pers-t">Left:</b> {", ".join(rem)}</span></div></div>')
add(f"""
{head("Features and completion", f"Six features, <em>{_done} of {_all} planned steps done</em>; what is left is named", size=74)}
{fr}
{src("% = steps done out of the steps planned for that feature, all listed. Done means code, tests and a result in the repository (272 tests, 0 failures, 17 Dec). Owners: " + owners("FB") + "Furqan " + owners("MH") + "Hassaan " + owners("AI") + "Ahmed.")}
{foot(8, [0, 1, 2])}
""", "Presenter: Ahmed. Each feature with how much of it is done, counted as steps done out of steps planned, and "
     "every step is listed so the percentage can be checked. The three branches are trained and run in one engine. "
     "Fusion is half done: averaging works on any input set today and the learned fusion is written and tested, but not "
     "yet trained. What is left in each row is the Semester 8 work on the roadmap.")

# ================================================================ 34 major functional and non-functional requirements
_FRD = {r[0]: r for r in _FR}
_nt = lambda *ids: sum(len(_FRD[i][7]) for i in ids)  # noqa: E731
FR_MAJOR = [("FR-01", "Accept any mix of lung sound, X-ray and triage record; reject an empty request", ("FR-01",), ""),
            ("FR-02, 04, 05", "Read WAV recordings, PNG or JPEG radiographs and triage fields (vital signs, complaints)", ("FR-02", "FR-04", "FR-05"), ""),
            ("FR-07", "Give each input a quality status: too short, silent, clipped, blank, outside the population", ("FR-07",), ""),
            ("FR-08", "Each branch: ternary weights, 8-bit activations, probabilities for the 4 classes", ("FR-08",), ""),
            ("FR-09", "Combine only the inputs present (averaging today); never fill a missing input with zeros", ("FR-09",), ""),
            ("FR-11", "Warn when two confident branches (≥ 0.7) disagree", ("FR-11",), ""),
            ("FR-12", "Report the class, its confidence, each branch's view and the inputs used", ("FR-12",), ""),
            ("FR-21", "Refer uncertain cases, with the reason; thresholds set on validation data only", ("FR-21",), "")]
frr = "".join(f"<tr><td class='w' style='white-space:nowrap'>{i}</td><td>{t}</td><td>{_FRD[ids[0]][3]}</td>"
              f"<td class='why'>{(str(_nt(*ids)) + ' tests') if _nt(*ids) else 'demonstration'}{extra}</td></tr>"
              for i, t, ids, extra in FR_MAJOR)
NFR_MAJOR = [("NFR-01", "Size", "< 4 MB → 3.44 MB, 11.6× smaller"), ("NFR-02", "Latency", "< 500 ms → 462 ms median"),
             ("NFR-03", "Accuracy kept", "drop ≤ 5 points → 1.1 at most"), ("NFR-10", "Memory", "< 2 GB → 425 MB"),
             ("NFR-07", "Offline", "0 network calls → 0 (test)"), ("NFR-08", "Privacy", "no input written to disk → met"),
             ("NFR-09", "Safety", "disclaimer, referral, conflict warning → met")]
nfr = "".join(f'<div style="display:flex;gap:16px;align-items:baseline;padding:12px 0;border-top:{"0" if i == 0 else "1px solid rgba(255,255,255,.12)"}">'
              f'<div style="width:96px;font-weight:700;color:var(--sun);font-size:18px">{a}</div>'
              f'<div style="flex:1"><div style="font-size:22px;font-weight:700;color:var(--cream)">{b}</div>'
              f'<div style="font-size:18px;color:var(--soft);margin-top:2px">{c}</div></div></div>' for i, (a, b, c) in enumerate(NFR_MAJOR))
add(f"""
{head("Major requirements", "What the system <em>must do</em>, and how well it must do it", size=74)}
<div class="abs tcard reveal" style="left:120px;top:262px;width:1080px">
<div class="lab" style="margin:8px 0 4px">Major functional requirements ({len(FR_MAJOR)} of {len(_FR)})</div>
<table class="grid" style="font-size:18px"><thead><tr><th style="width:150px">ID</th><th>The system shall</th><th style="width:90px">Priority</th><th style="width:230px">Verified by</th></tr></thead>
<tbody>{frr}</tbody></table></div>
<div class="abs dark reveal" style="left:1240px;top:262px;width:560px;height:676px;padding:30px 36px">
  <div class="kicker" style="color:var(--soft)"><i></i>Major non-functional: target → measured</div>
  <div style="margin-top:12px">{nfr}</div></div>
{src(f"All {len(_FR)} functional and {len(NFR)} non-functional requirements, each with priority, stakeholder source and verification method: SRS Sections 4 and 5 (Tables 5 to 9). Measured 4–17 Dec: Test Plan Section 6. Every change since the Proposal Defense: SRS Appendix C ({N_CHANGES} dated entries).", w=1080)}
{foot(8, [0, 1, 2])}
""", "Major requirements.")

# ================================================================ 35 challenges and difficulties
CHAL = [("P", "1", "No paired patients", "No dataset has one patient with a lung sound, an X-ray and a triage record.",
         "Each branch learns from its own datasets with the same 4 classes; at the clinic all inputs are one patient."),
        ("S", "2", "Data access", "MIMIC-IV-ED needs credentialed access, which the team did not get (6 Oct).",
         "Switched to the open CDC NHAMCS emergency-department files, which have the same fields."),
        ("M", "3", "Hidden shortcuts", "Splitting by breathing cycle turns 0.50 into 0.98; 16 kHz audio revealed the hospital; X-ray learned the dataset (D-11).",
         "Patient-level splits, all audio at 4 kHz, a test per dataset; D-11 open and named."),
        ("K", "4", "1.58-bit audio is fragile", "Published work shows low-precision state-space scans lose accuracy.",
         "Distilled from a teacher, 8-bit step-size option: 0.678, matching the 0.672 teacher."),
        ("S", "5", "Three branches, one system", "Each member built a branch in their own way; audio had pneumonia and COPD swapped (D-02).",
         "One class order and one interface contract for all; 14 tests run the members' own pipelines.")]
chal = "".join(f"""<div class="abs card reveal" style="left:{(120 + i * 570) if i < 3 else (405 + (i - 3) * 570)}px;top:{262 + (i // 3) * 330}px;width:540px;height:306px;padding:28px 32px">
<div style="display:flex;gap:16px;align-items:center"><span class="dot {k}">{n}</span><div class="ct" style="font-size:31px">{t}</div></div>
<p class="cx" style="margin-top:14px;font-size:19px;line-height:1.4"><b class="pers-t">Difficulty:</b> {d}</p>
<p style="margin-top:10px;font-size:19px;line-height:1.4;color:var(--ink)"><b class="mint-t">What we did:</b> {w}</p></div>""" for i, (k, n, t, d, w) in enumerate(CHAL))
add(f"""
{head("Challenges and difficulties", "Five difficulties we hit, and <em>what we did about each one</em>", size=74)}
{chal}
{src(f"Recorded in the change log (SRS Appendix C, {N_CHANGES} entries), the defect log (Test Plan Section 8), the risk register (SDS Section 11) and the re-planning table (MVS Report Table 8).")}
{foot(15, [0, 1, 2])}
""", "Challenges and difficulties.")

# ================================================================ 36-38 one slide per pipeline (inference steps, training, key points)
import pipelines as _PL  # noqa: E402

GROUPS = ("Input", "Preprocessing", "Model", "Decision")


def pipe_flow(d, k):
    cols = ""
    for gi, gname in enumerate(GROUPS):
        steps = [st for st in d["inference"] if st["group"] == gname]
        rows = "".join(f'<div style="margin-top:12px"><div style="font-size:18px;font-weight:700;color:var(--ink);line-height:1.25">'
                       f'{st["n"]}. {esc(st["name"])}</div><div class="mono" style="font-size:14px;color:var(--mute)">{esc(str(st.get("out", ""))[:44]).replace("[", "&#91;")}</div></div>'
                       for st in steps)
        arrow = '' if gi == 3 else '<div style="position:absolute;right:-22px;top:46%;font-size:26px;color:var(--mute)">→</div>'
        cols += (f'<div class="card" style="position:relative;flex:1;padding:16px 18px;min-height:420px">'
                 f'<div class="lab" style="color:var(--ink)"><span class="dot {k} sm" style="width:14px;height:14px;display:inline-block;margin-right:8px;vertical-align:middle"></span>{gname}</div>{rows}{arrow}</div>')
    return f'<div style="display:flex;gap:24px">{cols}</div>'


def train_strip(stages):
    return "".join(f'<div style="flex:1;padding:0 14px;border-left:{"0" if i == 0 else "1px solid rgba(255,255,255,.15)"}">'
                   f'<div class="big sun-l" style="font-size:30px;font-style:italic">{i + 1}</div>'
                   f'<div style="font-size:17px;font-weight:700;color:var(--cream);line-height:1.25;margin-top:2px">{a}</div>'
                   f'<div style="font-size:15px;color:var(--soft);line-height:1.3;margin-top:4px">{b}</div></div>' for i, (a, b) in enumerate(stages))


def pipe_slide(d, k, who, title, stages, side_title, side, side_cls="hot"):
    sd = "".join(f'<div style="display:flex;gap:12px;margin-top:14px;align-items:flex-start"><span style="font-size:20px;line-height:1.3">✓</span>'
                 f'<p style="font-size:19px;line-height:1.38">{t}</p></div>' for t in side)
    return f"""
{head(f"{d['title']} · {who}", title, size=58)}
<div class="abs reveal" style="left:120px;top:236px;width:1240px">{pipe_flow(d, k)}</div>
<div class="abs dark reveal" style="left:120px;top:690px;width:1240px;height:232px;padding:20px 14px">
  <div class="kicker" style="color:var(--soft);margin-left:14px"><i></i>How it was trained</div>
  <div style="display:flex;margin-top:14px">{train_strip(stages)}</div></div>
<div class="abs {side_cls} reveal" style="left:1400px;top:236px;width:400px;height:686px;padding:32px 30px">
  <div class="serif" style="font-size:40px;line-height:1.05">{side_title}</div>{sd}</div>
{foot(0, [0, 1, 2])}
"""


_A, _I, _T = _PL.AUDIO, _PL.IMAGE, _PL.TEXT
add(pipe_slide(_A, "P", "Furqan", "Lung sound: 4 kHz chunks, log-Mel, a <em>1.58-bit Mamba</em>, one answer per patient",
               [("Clean 4 kHz data", "ICBHI, KAUH, BRACETS; 190 patients"),
                ("Patient 5-fold split", "0 patients shared between folds"),
                ("FP32 teacher", "Audio DASS, 112.7 MB: 0.672"),
                ("FP32 student, distilled", "Mamba, 4.66 MB: 0.657"),
                ("1.58-bit student", "QAT + distillation: 0.678, 0.438 MB"),
                ("Calibrate, package", "ECE 0.047; referral gate; plug-and-play")],
               "Our novel contribution",
               ["A <b>1.58-bit (ternary) Mamba</b> state-space model for lung sounds: 93.7 % of its 1.21 M weights are −1, 0 or +1",
                "<b>Matches its teacher</b>: 0.678 against 0.672 macro-F1 at 0.438 MB, <b>257× smaller</b>",
                "<b>Beats the published OPERA-CE</b> lung model (15.32 MB) on the same 190 patients: 0.678 against 0.470",
                "<b>Leakage-free</b>: split by patient, all three datasets at 4 kHz so the hospital cannot be recognised"]),
    "Presenter: Furqan.")
add(pipe_slide(_I, "S", "Hassaan", "Chest X-ray: quality check, CLAHE, 224 × 224, a <em>ternary vision transformer</em>",
               [("Manifest", "ChestX-ray14, Kermany, TBX11K"),
                ("Patient split", "test 26,650 · validation 24,169 images"),
                ("Pre-train encoder", "14 ChestX-ray14 findings"),
                ("FP32 teacher", "4 classes: 0.464"),
                ("Ternary student", "distilled: 0.482 (one seed)"),
                ("Pack 2-bit", "1.25 MB; agrees with the model")],
               "Key points",
               ["<b>3.70 M parameters, 95.7 % ternary</b>, packed in 1.25 MB",
                "Teacher <b>pre-trained on ChestX-ray14</b>, then a ternary student distilled from it",
                "Student 0.482 against teacher 0.464 macro-F1: <b>no loss</b> (one seed)",
                "Our test per dataset found a <b>shortcut</b>: pneumonia caught in 97.7 % of children, 6 of 285 adults (D-11); next run trains on adults"],
               side_cls="card"),
    "Presenter: Hassaan.")
add(pipe_slide(_T, "M", "Ahmed", "Triage record: vital signs and complaints become <em>16 tokens</em> for a ternary transformer",
               [("NHAMCS ED 2016–22", "123,040 records"),
                ("Adult respiratory cohort", "14,127 visits"),
                ("Split by ED and year", "11,188 / 1,523 / 1,416"),
                ("Teacher", "Bio_ClinicalBERT, 110 M: 0.458"),
                ("Ternary student", "3.17 M: 0.447, ECE 0.051"),
                ("Referral threshold", "0.4155, set on validation")],
               "Key points",
               ["<b>Own tokenizer</b>: a fixed 50-token vocabulary, at most 16 tokens per visit",
                "Diagnosis words removed from complaints, so the label cannot leak (D-06)",
                "<b>35× fewer parameters</b> than its teacher, only 1.1 macro-F1 points lower; 99.4 % ternary, 0.81 MB",
                "Refers uncertain visits, with the reason: 80 % answered at the validation threshold"],
               side_cls="card"),
    "Presenter: Ahmed.")

# ================================================================ 39 our work, September to now
WORK = [("September", "S7 weeks 1–4", "M1", "done", [
            ("Sep", "Proposal written and defended", ("FB", "MH", "AI")),
            ("Sep", "Datasets chosen: three lung-sound sets, ChestX-ray14, Kermany, TBX11K", ("FB", "MH")),
            ("Sep", "Label ontology: one 4-class order", ("AI",))]),
        ("October", "S7 weeks 5–8", "M2", "prog", [
            ("4 Oct", "Repository started; lung-sound preprocessing", ("FB",)),
            ("6 Oct", "Text data moved from MIMIC to open NHAMCS", ("AI",)),
            ("14 Oct", "50-token triage vocabulary; cohort rules", ("AI",))]),
        ("November", "S7 weeks 9–12", "M2", "prog", [
            ("13–30 Nov", "Audio model runs and data processing", ("FB",)),
            ("26 Nov", "X-ray teacher pre-trained on ChestX-ray14", ("MH",)),
            ("29 Nov", "X-ray six-step pipeline in the repository", ("MH",))]),
        ("December", "S7 weeks 13–15", "M3", "prog", [
            ("9 Dec", "Audio 1.58-bit student: 0.678 at 0.44 MB", ("FB",)),
            ("13 Dec", "Text ternary student reproduced: 0.447", ("AI",)),
            ("15 Dec", "Quality check, referral, edge benchmark", ("AI", "FB")),
            ("16 Dec", "X-ray teacher and ternary student, 1.25 MB", ("MH",)),
            ("17 Dec", "All three trained models in one engine; 272 tests; SRS, SDS, Test Plan", ("AI", "FB", "MH"))])]
_st = {"done": ("Done", "g"), "prog": ("In progress", "M")}
wcols = ""
for i, (mon, wks, m, k, evs) in enumerate(WORK):
    x = 120 + i * 318
    rows = "".join(f'<div style="margin-top:14px;font-size:18px;line-height:1.35;color:var(--body)">'
                   f'<b style="color:var(--ink);white-space:nowrap">{d}</b> · {t}<div style="margin-top:4px">{owners(*w)}</div></div>'
                   for d, t, w in evs)
    wcols += f"""<div class="abs card reveal" style="left:{x}px;top:236px;width:298px;height:684px;padding:24px 24px">
<div class="ct" style="font-size:30px">{mon}</div><div class="lab" style="margin-top:4px">{wks}</div>
<div style="margin-top:10px">{pill(f"{m} · {_st[k][0]}", _st[k][1], "font-size:15px;padding:4px 12px")}</div>
{rows}</div>"""
ACTIVE = [("M2", "Teachers, ternary encoders", "S7 weeks 5–12, finishing late",
           [("MH", "Hassaan: X-ray dataset shortcut (D-11), 3 or 4 classes"), ("FB", "Furqan: audio preprocessing and referral cut-off (D-16, D-17)")]),
          ("M3", "MVS, SRS, SDS, test plan", "S7 weeks 13–17, active now",
           [("AI", "Ahmed (lead): engine, documents, text operating point (D-07)"), ("FB", "Furqan with Ahmed: lung-sound check (D-18)"),
            (("AI", "FB", "MH"), "All three: Mid Defense demo with test-split files")])]
act = "".join(f"""<div style="margin-top:{0 if j == 0 else 26}px"><div style="display:flex;align-items:center;gap:12px">
{pill(m + " · In progress", "M", "font-size:15px;padding:4px 12px")}</div>
<div class="ct" style="font-size:26px;margin-top:10px;color:#fff">{t}</div><div class="lab" style="margin-top:4px;color:var(--soft)">{w}</div>
{''.join(f'<div style="display:flex;gap:10px;align-items:flex-start;margin-top:12px;font-size:18px;line-height:1.35;color:#fff"><span style="white-space:nowrap">{owners(*(o if isinstance(o, tuple) else (o,)))}</span><span>{x}</span></div>' for o, x in who)}</div>"""
              for j, (m, t, w, who) in enumerate(ACTIVE))
add(f"""
{head("Our work so far", "September to today: <em>M1 done, M2 and M3 active now</em>", size=70)}
{wcols}
<div class="abs dark reveal" style="left:1410px;top:236px;width:390px;height:684px;padding:28px 30px">
<div class="kicker" style="color:var(--soft)"><i></i>Active now · week {int(week_off) + 1}</div>
<div style="margin-top:18px">{act}</div></div>
{src("Dates from the git history (first commit 4 Oct 2026), the change log (SRS Appendix C) and the project tracker (Mid_Defense/4_Supporting/PROJECT_TRACKER.md, open items 4 to 15). Initials: FB Furqan, MH Hassaan, AI Ahmed.")}
{foot(16, [0, 1, 2])}
""", "Our work so far.")

# ================================================================ 40 lung-sound architectures compared
ARCH = [("OPERA-CE", "published lung-sound CNN, pre-trained", "15.32", "0.470", "0.689", "35× larger and 0.21 lower on our patients"),
        ("Audio DASS-Small", "AudioSet transformer, 29.5 M params", "112.71", "0.672", "0.868", "Accurate but too big for a clinic laptop: our teacher"),
        ("Transformer student", "distilled from the same teacher", "4.61", "0.636", "0.837", "Same size as the Mamba, 2.1 points lower"),
        ("Mamba from scratch", "same model, no teacher", "–", "0.569", "0.845", "190 patients are too few: needs a teacher"),
        ("Mamba student, FP32", "distilled from the teacher", "4.66", "0.657", "0.849", "Our model before quantization"),
        ("Mamba student, INT8", "quantized after training", "1.75", "0.621", "0.841", "4× bigger than ours and 5.7 points lower"),
        ("Ours: 1.58-bit Mamba", "ternary training + distillation", "0.438", "0.678", "0.863", "Smallest, and the best macro-F1")]
arows = "".join(
    f'<tr{" class=ours" if i == len(ARCH) - 1 else ""}><td><b>{a}</b><div style="font-size:15px;color:var(--mute);margin-top:2px">{t}</div></td>'
    f'<td style="text-align:right">{s}</td><td style="text-align:right"><b>{f}</b></td><td style="text-align:right">{u}</td><td>{w}</td></tr>'
    for i, (a, t, s, f, u, w) in enumerate(ARCH))
add(f"""
<style>tr.ours td{{background:rgba(17,128,107,.12)}}</style>
{head("Lung-sound branch · architectures compared", "Seven models on <em>the same 190 patients</em>: why we built a 1.58-bit Mamba", size=66)}
<div class="abs tcard reveal" style="left:120px;top:262px;width:1180px">
<table class="grid" style="font-size:19px"><thead><tr><th style="width:400px">Architecture</th><th style="width:110px;text-align:right">Size MB</th>
<th style="width:120px;text-align:right">Macro-F1</th><th style="width:100px;text-align:right">AUROC</th><th>Why kept or not</th></tr></thead>
<tbody>{arows}</tbody></table></div>
<div class="abs dark reveal" style="left:1330px;top:262px;width:470px;height:676px;padding:30px 32px">
  <div class="kicker" style="color:var(--soft)"><i></i>Proposal vs built</div>
  <div style="margin-top:16px;font-size:19px;line-height:1.4;color:var(--soft)">Proposal Defense</div>
  <div style="font-size:23px;line-height:1.35;color:#fff;font-weight:600;margin-top:4px">Raw waveform → SincNet → <span style="white-space:nowrap">Mamba-3</span></div>
  <div style="margin-top:18px;font-size:19px;line-height:1.4;color:var(--soft)">Built (7 Dec)</div>
  <div style="font-size:23px;line-height:1.35;color:#fff;font-weight:600;margin-top:4px">4 kHz log-Mel → Conv1d stem → 4 bidirectional Mamba blocks, 1.58-bit, distilled</div>
  <div class="lab" style="margin-top:26px;color:var(--soft)">Why we changed</div>
  <div style="margin-top:4px"><div style="display:flex;gap:12px;margin-top:12px;font-size:19px;line-height:1.4;color:#fff"><span style="color:var(--sun-l)">✓</span><span>SincNet was not better in the fold-1 ablations, and log-Mel ran 4.8× faster on the CPU (23 vs 110 ms)</span></div><div style="display:flex;gap:12px;margin-top:12px;font-size:19px;line-height:1.4;color:#fff"><span style="color:var(--sun-l)">✓</span><span>The teacher reads log-Mel, so the student can copy it (distillation)</span></div><div style="display:flex;gap:12px;margin-top:12px;font-size:19px;line-height:1.4;color:#fff"><span style="color:var(--sun-l)">✓</span><span>4 kHz for all datasets: at 16 kHz the empty band revealed the hospital</span></div></div></div>
{src("Patient-grouped 5-fold cross-validation, 190 patients (ICBHI, KAUH, BRACETS), 3 classes. Furqan's audio pipeline outputs (stage 4 to 5B); change log 7 Dec (SRS Appendix C).")}
{foot(5, [0, 1])}
""", "Audio architectures compared.")

# ---------------------------------------------------------------- deck order
# Creation order above: 0 cover, 1 gap, 2 why, 3 gap evidence, 4 review breadth, 5 review evolution, 6 milestones,
# 7 RQs, 8 requirements, 9 change log, 10 architecture, 11 decisions, 12 text RQ1, 13 edge, 14 evaluation design,
# 15 testing, 16 MVS, 17 risks, 18 progress, 19 contribution, 20 Semester 8, 21 conclusions, 22-23 references,
# 24 how 1.58-bit works, 25 problem and gap, 26 RQ1 on three branches, 27 1.58-bit today, 28 backup index,
# 29 simulation film.
# Main deck: 15 slides for a 15-minute talk, one per rubric point; the rest are backup for questions.
# Order set by the evaluators (Dec 2026): pitch, objectives, Proposal Defense questions and rebuttal in the first five
# minutes; then architecture, features with % done, results, demo, roadmap, and task division last.
# No backup slides (team decision, 17 Dec): 19 talk slides (requirements and risks kept in the talk for Mid Defense
# criteria 1 and 4), then one reference slide for the numbered citations.
MAIN = [0, 25, 7, 10, 36, 40, 37, 38, 11, 26, 13, 34, 15, 16, 29, 35, 17, 39, 18, 19, 22]
BACKUP: list[int] = []
assert len(slides) == 41 and not set(MAIN) & set(BACKUP)

# Speaker notes for the main deck: about 14.5 minutes in total, seconds per slide in brackets.
MAIN_NOTES = {
    0: "[15 s] Introduce the team and the one-line idea: a small offline model for respiratory triage that uses whichever "
       "inputs a rural clinic has. Every weight in our encoders is -1, 0 or +1, which is why it is called 1.58-bit.",
    25: "[50 s] The problem. Pneumonia and COPD are the two big respiratory killers, and 61 percent of Pakistan lives in "
        "rural areas where the first contact is a Basic Health Unit: no radiologist, no pulmonologist, weak internet. "
        "Which inputs exist changes per visit: a stethoscope recording, sometimes an X-ray, nearly always a triage "
        "record. The gap has three parts, each with a colour used on every slide: all three inputs together, small "
        "enough to run offline at 1.58 bits, and working with any subset. Each part exists in the literature; no system "
        "has all three. The full comparison table is SRS Table 14.",
    7: "[40 s] One goal: a small model that diagnoses from whichever inputs a rural clinic has, offline on a laptop. "
       "Our research question, approved at the Proposal Defense: can ternary-weight encoders keep their accuracy on lung "
       "sounds, chest X-rays and triage records? So far yes: each ternary student is at most 1.1 macro-F1 points below its "
       "teacher. The four objectives on the right are each done for the Mid Defense.",
    10: "[50 s] Architecture. Each input has its own ternary encoder: lung sound through log-Mel and a bidirectional "
        "Mamba, chest X-ray through a ternary vision transformer, the triage record through a six-layer ternary "
        "transformer. A projector maps each into one shared space, and a reliability head scores each branch for this "
        "patient. Today, in the MVS, the branches that are present are averaged and a missing one is skipped, never "
        "filled with zeros; in Semester 8 the reliability scores set the weights. The detailed design, class and sequence diagrams, and the requirement-to-component map are in the SDS.",
    36: "[60 s] Furqan: the lung-sound pipeline. A recording is resampled to 4 kHz, band-passed, cut into 5-second chunks "
        "and normalised; a log-Mel front end and a convolutional stem feed four ternary Mamba blocks; chunk answers are "
        "combined into one answer per patient, calibrated, and referred when unsure. Training: a 112.7 MB Audio DASS "
        "teacher, then a distilled Mamba student, then the 1.58-bit student. Our contribution: a ternary Mamba for lung "
        "sounds that matches its teacher at 0.438 MB, 257 times smaller, and beats the published OPERA-CE model on the "
        "same 190 patients, evaluated by patient so nothing leaks.",
    40: "[50 s] Furqan: the architectures we compared, all on the same 190 patients and the same patient-level folds. The "
        "published OPERA-CE lung model reaches 0.470 at 15 MB. The Audio DASS transformer reaches 0.672 but is 112.7 MB, so it "
        "became our teacher. With the same teacher, a transformer student reaches 0.636 and a Mamba student 0.657; trained "
        "from scratch the Mamba reaches only 0.569, so the teacher matters. INT8 after training gives 0.621 at 1.75 MB. Our "
        "1.58-bit Mamba gives 0.678 at 0.438 MB. On the right: at the Proposal Defense we planned SincNet on the raw waveform "
        "with Mamba-3; SincNet was not better in our ablations and log-Mel was 4.8 times faster on the CPU and matches the "
        "teacher's input, and all audio is at 4 kHz so the model cannot recognise the hospital.",
    37: "[55 s] Hassaan: the chest X-ray pipeline. The image is checked for quality, contrast-enhanced with CLAHE, resized to "
        "224 by 224 and read by a ternary vision transformer with eight blocks, which gives four probabilities and the most "
        "probable class. Training: the encoder is pre-trained on the 14 ChestX-ray14 findings, fine-tuned as a teacher, then "
        "distilled into the ternary student, packed in 1.25 MB. Our per-dataset test found that it partly recognises the "
        "children's dataset, so the next run trains on adult images.",
    38: "[55 s] Ahmed: the triage-record pipeline. Age, sex, five vital signs and complaints are cleaned and turned into at most "
        "16 tokens from our own 50-token vocabulary; diagnosis words are removed so the label cannot leak. Six ternary "
        "transformer blocks give four probabilities, and an uncertain visit is referred with its reason. The student is "
        "distilled from Bio_ClinicalBERT on 14,127 NHAMCS visits split by emergency department and year: 35 times fewer "
        "parameters, 1.1 points lower.",
    11: "[30 s] Four design decisions, each against a named alternative: ternary training with distillation instead of "
        "INT8, log-Mel plus Mamba instead of SincNet or a large transformer, evaluation by patient and per dataset instead "
        "of random splits, and a pre-trained teacher before the ternary X-ray student instead of training from scratch. "
        "The dark bar shows the tools, each chosen for the laptop.",
    26: "[55 s] First evidence for RQ1 on all three branches. Lung sound (Furqan): the 1.58-bit audio student reaches 0.678 "
        "macro-F1 against 0.672 for its 112.7 MB teacher, at 0.44 MB; the bars show every baseline on the same 190 "
        "patients, from the published OPERA-CE CNN at 0.470 to INT8 at 0.621. It is evaluated by patient, which matters because "
        "splitting by breathing cycle inflates the same model from 0.50 to 0.98. Chest X-ray: the ternary student is "
        "1.8 points above its teacher on one seed, but it catches pneumonia in 97.7 percent of children and 6 of 285 "
        "adults; it partly learned the dataset, not the disease. Our per-dataset test found this; the next run trains on "
        "adult images only. Triage record: the ternary student is "
        "1.1 points below its 110 M parameter teacher with 35 times fewer parameters.",
    13: "[30 s] Our laptops are the edge devices: CPU only, offline. We measured each member's own pipeline on one of "
        f"them. One patient with all three inputs takes {EDGE_SYSTEM_MS:.0f} ms, under the 500 ms target. The three "
        f"1.58-bit branches take {_packed:.2f} MB against {_fp32:.0f} MB in full precision. Peak memory is {_peak:.0f} MB, "
        f"{EDGE_BASELINE_MB:.0f} MB of which is Python and PyTorch. Honest limit: without a ternary kernel, 1.58-bit "
        "saves size, not time; the speed-up is Semester 8 work.",
    34: "[45 s] The major requirements. Functional, on the left: accept any mix of the three inputs, check the quality "
        "of each, run each branch with ternary weights, fuse only what is present and never zero-fill, warn on conflict, "
        "report each branch's view, and refer uncertain cases. Each one has a priority and the number of automated tests "
        "that check it. Non-functional, on the right: under 4 MB, under 500 ms, at most 5 points of accuracy lost, better "
        "than zero-filling when inputs are missing, offline, nothing stored, and decision support only.",
    15: "[40 s] Test strategy: four levels, unit, integration, system and evaluation. Not everything passes, and we show "
        "that. Of 41 test cases, 34 pass, 4 are partly done and 3 are not yet run, mostly evaluation cases such as the "
        "learned fusion. Of 37 requirements, 31 are met, 5 partly and 1, fusion, is not yet tested. Our tests found 18 "
        "defects: 12 fixed, 2 handled and 4 open, named on the slide. The automated suite grew from 227 checks on 4 December "
        "to 272 on 17 December. Every test is mapped to a requirement ID; the chain shows one example, the offline "
        "requirement. The coverage matrix is Test Plan Section 7.",
    16: "[35 s] The minimum viable solution, as defined in the proposal: three quantized encoders, each giving its own "
        "diagnosis, combined by averaging, offline in a local interface. It runs end to end on real file formats for all "
        "seven input combinations, and all three trained models run in the engine.",
    29: "[60 s] Demo, live in the local Python app with the three trained models. Step 1: add a lung sound, a chest X-ray "
        "and a triage record from the test split. Step 2: read the report: each branch's scores, the decision and its "
        "reason. Step 3: remove the X-ray and run the same patient again; the report still comes, from two inputs. If the "
        "live app fails, play this film (1.5x version in the media folder, also on Google Drive) and say that in the browser "
        "film the audio and X-ray outputs are simulated; the Python engine runs all three trained models.",
    35: "[55 s] The difficulties we hit, each with what we did. One: no dataset has the same patient with all three "
        "inputs, so each branch learns from its own datasets with the same four classes. Two: MIMIC needed credentialed access we did not get, so we moved "
        "to the open NHAMCS data. Three: shortcuts: splitting by breathing cycle inflates 0.50 to 0.98, 16 kHz audio "
        "gave away the hospital, and the X-ray model learned the dataset; our own tests caught all three. Four: ternary "
        "state-space audio is fragile in the literature; with distillation it now matches its teacher. Five: three members' branches had to become one "
        "system; one class order and one interface contract fixed that.",
    17: "[30 s] The remaining technical risks, each rated by likelihood and impact, and each with a fallback that is "
        "already implemented and tested, so no single risk can stop the project. The riskiest component, the ternary "
        "audio state-space model, now matches its teacher, so its likelihood is low. The dark band shows the safeguards "
        "for privacy, safety, ethics, law and society, each checked by a test or a review.",
    39: "[40 s] Our work from September to today. September was M1: the proposal, the datasets and one 4-class order, "
        "now done. October and November were M2: Furqan's lung-sound preprocessing and audio models, the move to NHAMCS "
        "and the triage vocabulary, and Hassaan's X-ray teacher and pipeline. December is M3: the 1.58-bit audio student "
        "on 9 December, the text student on 13 December, the X-ray student on 16 December, and on 17 December all three "
        "trained models in one engine with 272 tests. Active now, on the right: M2 is finishing, with Hassaan on the X-ray "
        "shortcut and Furqan on the audio defects; M3 is this defense, led by Ahmed, with all three of us on the demo.",
    18: "[40 s] Remaining tasks and roadmap. M1 is complete; M2 is done for text and audio, and the X-ray teacher and "
        "student came about a week late, on 16 December; M3 is this defense. Semester 8: M4 alignment and learned fusion, "
        "M5 evaluation and app, M6 clinician review, M7 final report, with the weeks shown. The code for M4 and M5 is "
        "already written and tested. Re-planning: averaging is the fallback fusion.",
    19: "[60 s] Each member speaks for 20 seconds about their own card. The branches meet at one class order and one "
        "interface contract. Coordination is visible in the defect log: reviews across members found the X-ray "
        "shortcut, the audio train/serve mismatch and the audio cut-off issue. Then: thank you, questions.",
}
for k, v in MAIN_NOTES.items():
    assert k in MAIN, k


def strip_presenter(note: str) -> str:
    return re.sub(r"^Presenters?: [^.]*\.\s*", "", note)


picked = [(k, True) for k in MAIN] + [(k, False) for k in BACKUP]

# ---- renumber citations in order of first appearance and fill the reference slides
order: list[int] = []
for k, _ in picked:
    for n in re.findall(r"\[§(\d+)\]", slides[k][0]):
        if int(n) not in order:
            order.append(int(n))
num = {n: i for i, n in enumerate(order, 1)}
half = len(order) if 23 not in MAIN else (len(order) + 1) // 2
lists = ["".join(f'<li><b>[{num[n]}]</b> {esc(REFS[n - 1])}</li>' for n in chunk) for chunk in (order[:half], order[half:])]

titles = {k: re.sub(r"<[^>]+>", "", (re.search(r'<h2 class="title[^>]*>(.*?)</h2>', slides[k][0], re.S) or [None, ""])[1])
          for k in BACKUP}
index_rows = "".join(
    f'<div class="reveal" style="display:flex;gap:26px;align-items:baseline;padding:7px 0;border-top:{"0" if i == 0 else "2px solid var(--line)"}">'
    f'<div class="big pers-t" style="font-size:38px;width:80px;font-style:italic">B{i}</div>'
    f'<div style="font-size:22px;font-weight:600;color:var(--ink);flex:1">{esc(titles[k])}</div>'
    f'<div class="lab" style="white-space:nowrap">slide {len(MAIN) + i + 1}</div></div>'
    for i, k in enumerate(BACKUP[1:], 1))
slides[28] = (f"""
{head("Backup", "Backup slides for <em>questions</em>", y=60, size=64)}
<div class="abs" style="left:120px;top:210px;width:1680px">{index_rows}</div>
{foot(0, [])}""", slides[28][1])

out = []
for pos, (k, main) in enumerate(picked, 1):
    inner, nt = slides[k]
    if main:
        inner = inner.replace("@@N@@", f"{pos:02d}").replace("@@T@@", str(len(MAIN)))
        nt = MAIN_NOTES.get(k, strip_presenter(nt))
    else:
        b = pos - len(MAIN) - 1
        inner = inner.replace("@@N@@<span> / @@T@@</span>", f"{'B' + str(b) if b else 'B'}<span> · backup</span>")
        nt = "Backup. " + strip_presenter(nt)
    inner = (re.sub(r"\[§(\d+)\]", lambda m: f"[{num[int(m.group(1))]}]", inner)
             .replace("@@REFS1@@", lists[0]).replace("<em>(1 of 2)</em>", "" if 23 not in MAIN else "<em>(1 of 2)</em>").replace("@@REFS2@@", lists[1]))
    out.append((inner, nt))
slides = out
print(len(order), "references cited on slides;", len(MAIN), "main +", len(BACKUP), "backup slides")

# ================================================================ CSS
F = {n: base64.b64encode((HERE / "fonts" / f"{n}.woff2").read_bytes()).decode()
     for n in ("InstrumentSerif", "InstrumentSerif-Italic", "Manrope")}
BASE = (HERE / "viewport-base.css").read_text(encoding="utf-8")
CSS = """
/* === EMBEDDED FONTS (SIL Open Font License) === */
@font-face{font-family:'Instrument Serif';font-style:normal;font-weight:400;src:url(data:font/woff2;base64,__IS__) format('woff2')}
@font-face{font-family:'Instrument Serif';font-style:italic;font-weight:400;src:url(data:font/woff2;base64,__ISI__) format('woff2')}
@font-face{font-family:'Manrope';font-style:normal;font-weight:400 800;src:url(data:font/woff2;base64,__MAN__) format('woff2')}

/* === THEME: Daylight clinic ===
   persimmon = 3 inputs, sun = 1.58-bit and offline, mint = any subset (also "met" / "pass") */
:root{--stage-bg:#efe9df;--slide-bg:#FBF8F3;--ink:#1d1b2c;--body:#3a3748;--mute:#6c6878;--line:#e8e0d4;
--pers:#F2643D;--mint:#1FA38A;--sun:#F4B43C;--sun-d:#b07800;--cream:#FBF8F3;--soft:#c9c3d1;--ease:cubic-bezier(.2,.7,.2,1)}
*{margin:0;padding:0;box-sizing:border-box}
__BASE__
.slide{font-family:'Manrope',sans-serif;color:var(--ink)}
.slide.bg0{background:radial-gradient(1200px 700px at 85% 10%,#fde7d8 0%,transparent 60%),radial-gradient(900px 600px at 5% 100%,#e2f3ee 0%,transparent 60%),#FBF8F3}
.slide.bg1{background:radial-gradient(1100px 650px at 8% 0%,#fde7d8 0%,transparent 58%),radial-gradient(1000px 650px at 100% 100%,#e2f3ee 0%,transparent 60%),#FBF8F3}
.slide.bg2{background:radial-gradient(1000px 620px at 100% 0%,#fdf0d2 0%,transparent 60%),radial-gradient(1000px 640px at 0% 100%,#fde7d8 0%,transparent 60%),#FBF8F3}
.abs{position:absolute}

/* === TYPE === */
.serif{font-family:'Instrument Serif',serif;font-weight:400}
.serif em,.title em{font-style:italic;color:var(--pers)}
.kicker{display:flex;gap:14px;align-items:center;font-weight:800;font-size:19px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute)}
.kicker i{width:12px;height:12px;border-radius:50%;background:var(--pers);display:inline-block;flex:0 0 12px}
.kicker.kbig{font-size:24px;gap:18px} .kicker.kbig i{width:14px;height:14px;flex-basis:14px}
h1.cover{margin:0;font-family:'Instrument Serif',serif;font-weight:400;font-size:200px;line-height:.92;letter-spacing:-.02em}
h1.cover em{color:var(--pers)}
.title{font-family:'Instrument Serif',serif;font-weight:400;line-height:1.02;letter-spacing:-.01em;color:var(--ink);margin-top:16px}
.big{font-family:'Instrument Serif',serif;font-weight:400;line-height:.9;letter-spacing:-.02em;color:var(--ink)}
.lab{font-weight:800;font-size:16px;letter-spacing:.14em;text-transform:uppercase;color:var(--mute);line-height:1.4}
.ct{font-family:'Instrument Serif',serif;font-size:42px;line-height:1.05;color:var(--ink)}
.cx{font-size:23px;line-height:1.5;color:#55515f}
.alt{font-size:21px;color:var(--mute);margin-top:6px;line-height:1.4;font-style:italic}
.src{position:absolute;bottom:96px;font-size:18px;color:var(--mute);line-height:1.4}
.tern{font-family:'Instrument Serif',serif;font-size:64px;letter-spacing:.2em;color:var(--ink)}
.tern span:nth-child(1){color:var(--pers)} .tern span:nth-child(3){color:var(--mint)}
.pers-t{color:var(--pers)} .mint-t{color:var(--mint)} .sun-t{color:var(--sun)} .sun-d{color:var(--sun-d)} .ink-t{color:var(--ink)}
.pers-l{color:#ff8a66} .mint-l{color:#4fd1b5} .sun-l{color:var(--sun)} .soft-t{color:var(--soft)}

/* === SURFACES === */
.card{background:#fff;border-radius:28px;box-shadow:0 26px 52px -30px rgba(29,27,44,.32),0 1px 2px rgba(29,27,44,.05)}
.card.tint-p{background:#fff3ec}
.simlink{display:flex;flex-direction:column;justify-content:center;padding:0 30px;border-radius:22px;background:var(--ink);color:#fff;text-decoration:none;box-shadow:0 18px 36px -22px rgba(29,27,44,.6);z-index:5}
.simlink b{font-size:25px;font-weight:700}
.simlink span{font-size:16px;opacity:.75;margin-top:2px}
.simlink:hover{filter:brightness(1.25)}
.dark{background:var(--ink);color:var(--cream);border-radius:28px;box-shadow:0 30px 60px -30px rgba(29,27,44,.55)}
.dark .ct,.dark .serif{color:var(--cream)}
.hot{background:linear-gradient(160deg,#F2643D 0%,#f4895c 100%);color:#fff;border-radius:28px;box-shadow:0 30px 60px -28px rgba(242,100,61,.6);overflow:hidden}
.tcard{background:#fff;border-radius:28px;padding:14px 26px 18px;box-shadow:0 26px 52px -30px rgba(29,27,44,.32)}

/* === PILLS AND DOTS === */
.pill{display:inline-block;font-weight:700;font-size:20px;padding:9px 20px;border-radius:999px;white-space:nowrap;line-height:1.2}
.chips{display:flex;gap:12px;flex-wrap:wrap}
.p{background:#fff1ea;color:var(--pers)} .s{background:#fff6e1;color:var(--sun-d)} .m{background:#e5f6f1;color:var(--mint)}
.P{background:var(--pers);color:#fff} .S{background:var(--sun);color:var(--ink)} .M{background:var(--mint);color:#fff}
.K{background:var(--ink);color:var(--cream)}
.g{background:transparent;color:var(--mute);box-shadow:inset 0 0 0 2px var(--line)}
.wt{background:rgba(255,255,255,.12);color:var(--cream)}
.dot{width:54px;height:54px;flex:0 0 54px;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;
 font-weight:800;font-size:24px}
.dot.sm{width:36px;height:36px;flex-basis:36px;font-size:17px}
.dot.lg{width:64px;height:64px;flex-basis:64px;font-family:'Instrument Serif';font-weight:400;font-size:36px}
.dot.xl{width:92px;height:92px;flex-basis:92px;font-size:30px}
.no{color:#c4bdb2;font-size:24px;padding-left:44px}
.chips .pill{font-size:20px;padding:10px 20px}

/* === TABLES === */
table.grid{width:100%;border-collapse:separate;border-spacing:0;font-size:21px}
table.grid th{font-weight:800;font-size:14px;letter-spacing:.14em;text-transform:uppercase;text-align:left;color:var(--mute);
 padding:16px 14px;border-bottom:2px solid var(--line)}
table.grid td{padding:10px 14px;border-bottom:1px solid #f1ebe2;vertical-align:middle;line-height:1.3;color:var(--body)}
table.grid td.w{font-weight:700;color:var(--ink)}
table.grid td.why{color:var(--mute)} .mono{font-family:Consolas,"Courier New",monospace;font-size:.9em;color:var(--ink);overflow-wrap:anywhere}
table.grid tr:last-child td{border-bottom:none}
table.grid tr.ours td{background:var(--ink);color:var(--cream);padding-top:14px;padding-bottom:14px}
table.grid tr.ours td.w{color:var(--cream)} table.grid tr.ours td.why{color:#ff9b7c}
table.grid tr.ours td:first-child{border-radius:16px 0 0 16px} table.grid tr.ours td:last-child{border-radius:0 16px 16px 0}
table.grid tr.top td{background:#fff3ec}
table.grid tr.top td:first-child{border-radius:14px 0 0 14px} table.grid tr.top td:last-child{border-radius:0 14px 14px 0}

/* === VENN === */
.vt{font-family:'Manrope';font-weight:700;font-size:19px;fill:#55515f;text-anchor:middle}
.vo{font-family:'Instrument Serif';font-style:italic;font-size:32px;fill:#FBF8F3;text-anchor:middle}

/* === TIMELINE === */
.tline{position:absolute;height:3px;background:var(--line);border-radius:3px}
.tdot{position:absolute;width:30px;height:30px;border-radius:50%;border:6px solid var(--cream);box-shadow:0 0 0 2px var(--line);z-index:2}
.date{font-family:'Instrument Serif';font-style:italic;font-size:46px;text-align:center;color:var(--pers)}

/* === CHARTS === */
.legend{display:flex;gap:30px;font-size:19px;font-weight:700;color:var(--body);margin:14px 0 50px;flex-wrap:wrap}
.legend i{display:inline-block;width:18px;height:18px;border-radius:6px;margin-right:10px;vertical-align:-3px}
.legend i.dash{width:30px;height:0;border-radius:0;border-top:4px dashed var(--pers);vertical-align:4px}
.chart{display:flex;justify-content:space-around;align-items:flex-end;border-bottom:3px solid var(--ink);margin-bottom:40px}
.grp{display:flex;flex-direction:column;align-items:center}
.bars{display:flex;gap:10px;align-items:flex-end}
.bar{position:relative;border-radius:12px 12px 0 0}
.bar span{position:absolute;bottom:100%;left:50%;transform:translateX(-50%);font-weight:800;font-size:22px;color:var(--ink);
 margin-bottom:6px;padding:0 6px;white-space:nowrap;background:#fff;border-radius:6px;z-index:2}
.grp .gl{font-weight:800;font-size:15px;letter-spacing:.12em;text-transform:uppercase;color:var(--mute);margin-top:12px;
 transform:translateY(100%);height:0;white-space:nowrap}
.target{position:absolute;left:0;right:0;border-top:4px dashed var(--pers)}

/* === TEST CHAIN, DEFECTS === */
.vline{position:absolute;width:3px;height:30px;background:var(--line)}
.sq{display:grid;grid-template-columns:repeat(5,62px);gap:9px;margin-top:18px}
.sq i{display:flex;align-items:center;justify-content:center;width:62px;height:62px;border-radius:16px;font-style:normal;
 font-weight:800;font-size:26px;color:#fff}
.sq i.fx{background:var(--mint)} .sq i.mi{background:var(--sun-d)} .sq i.op{background:var(--pers)}

/* === GANTT === */
.gname{font-size:23px;font-weight:700;line-height:1.5}
.gbar{height:30px;border-radius:15px}
.gbar.done{background:var(--ink)}
.gbar.prog{background:var(--pers)}
.gbar.plan{background:#efe6d8}
.today{width:0;border-left:3px dashed var(--pers)}
.gleg{display:flex;gap:40px;font-size:20px;font-weight:700;color:var(--body)}
.gleg i{display:inline-block;width:40px;height:18px;margin-right:12px;vertical-align:-3px}

/* === LISTS, REFERENCES, EQUATIONS === */
ul.dash{list-style:none;margin-top:24px}
ul.dash li{font-size:23px;line-height:1.45;color:var(--body);padding-left:30px;position:relative;margin-bottom:16px}
ul.dash li::before{content:"";position:absolute;left:0;top:13px;width:12px;height:12px;border-radius:50%;background:var(--pers)}
ol.refs{list-style:none;columns:2;column-gap:70px;font-size:18px;line-height:1.38;color:var(--body)}
ol.refs li{break-inside:avoid;margin-bottom:11px}
ol.refs b{color:var(--pers)}
.eq{font-family:'Instrument Serif';font-size:42px;line-height:1.25;color:var(--cream);margin-top:10px}

/* === ARCHITECTURE ARROWS === */
svg.arrows{position:absolute;left:0;top:0;width:1920px;height:1080px;max-width:none;max-height:none;pointer-events:none}
svg.arrows line{stroke:#a59fae;stroke-width:3;marker-end:url(#tip)}

/* === WAVEFORM === */
svg.wave{max-width:none;max-height:none;overflow:visible}
svg.wave polyline{fill:none;stroke-linejoin:round;stroke-linecap:round}
.slide.visible svg.wave polyline{stroke-dashoffset:0!important;transition:stroke-dashoffset 3.2s ease .4s}

/* === FOOTER: gap tracker + counter === */
.foot{position:absolute;left:120px;right:120px;bottom:34px;height:40px;display:flex;justify-content:space-between;align-items:center;z-index:5}
.tracker{display:flex;gap:10px;align-items:center}
.tracker b{display:flex;gap:10px;align-items:center;font-weight:800;font-size:14px;letter-spacing:.16em;text-transform:uppercase;
 color:var(--mute);margin-right:6px}
.tracker b i{width:9px;height:9px;border-radius:50%;background:var(--pers)}
.gt{font-weight:700;font-size:15px;padding:6px 14px;border-radius:999px;white-space:nowrap}
.gt.off{color:#b3adb8;box-shadow:inset 0 0 0 1.5px var(--line)}
.count{font-family:'Instrument Serif';font-size:32px;color:var(--ink)} .count span{color:var(--mute)}

/* === ANIMATION: staggered reveal on the visible slide (delays set by the controller) === */
.reveal{opacity:0;transform:translateY(26px);transition:opacity .8s var(--ease),transform .8s var(--ease)}
.slide.visible .reveal{opacity:1;transform:none}
body.print .reveal,body.print svg.wave polyline{transition:none!important}

/* === CHROME OUTSIDE THE STAGE === */
.progress{position:fixed;left:0;bottom:0;height:4px;background:var(--pers);z-index:20;transition:width .4s var(--ease)}
.notes{position:fixed;left:0;right:0;bottom:0;max-height:34vh;overflow:auto;background:rgba(29,27,44,.95);color:#eee;
 font:16px/1.5 'Manrope',sans-serif;padding:18px 26px;z-index:30;display:none}
.notes.show{display:block}
body.print .progress,body.print .notes{display:none}
"""
CSS = (CSS.replace("__ISI__", F["InstrumentSerif-Italic"]).replace("__IS__", F["InstrumentSerif"])
       .replace("__MAN__", F["Manrope"]).replace("__BASE__", BASE))

JS = """
/* === SLIDE CONTROLLER: keys, wheel, touch, hash, notes, print mode === */
(function(){
  const stage=document.getElementById('deckStage');
  const slides=[...document.querySelectorAll('.slide')];
  const notes=document.getElementById('notes'), bar=document.getElementById('progress');
  if(new URLSearchParams(location.search).has('print')) document.body.classList.add('print');
  const print=document.body.classList.contains('print');
  slides.forEach(s=>[...s.querySelectorAll('.reveal')].forEach((el,k)=>el.style.transitionDelay=(print?0:Math.min(k*0.07,0.9))+'s'));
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
  addEventListener('click',e=>{if(e.target.closest('.notes,a,video'))return;show(cur+(e.clientX>innerWidth/3?1:-1));});
  show((parseInt(location.hash.slice(1))||1)-1);
})();
"""

body = ""
for i, (inner, note) in enumerate(slides, 1):
    body += (f'\n<!-- ======================= SLIDE {i} ======================= -->\n'
             f'<section class="slide bg{(i - 1) % 3}" data-notes="{html.escape(note)}" aria-label="Slide {i}">{inner}</section>')

doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Ternary-Diagnostic · Mid Defense</title>
<style>{CSS}</style></head>
<body>
<svg width="0" height="0" style="position:absolute"><defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5"
markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#a59fae"/></marker></defs></svg>
<div class="deck-viewport"><main class="deck-stage" id="deckStage">{body}
</main></div>
<div class="progress" id="progress"></div><div class="notes" id="notes"></div>
<script>{JS}</script>
</body></html>"""
OUT.write_text(doc, encoding="utf-8")
copy_simulation()
print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB", len(slides), "slides")
