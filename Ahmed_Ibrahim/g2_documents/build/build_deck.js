// Mid Defense slide deck. Run with NODE_PATH pointing at a node_modules that has pptxgenjs, react-icons, react,
// react-dom and sharp:   NODE_PATH=<...>/node_modules node build_deck.js <path to apply_theme.js>
// Numbers come from spec.py, the JUnit report and the run reports (4 December 2026).

const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const md = require("react-icons/md");
const { applyTheme } = require(process.argv[2]);

const OUT = path.resolve(__dirname, "..", "archive", "Ternary_Diagnostic_Mid_Defense_Slides.pptx");  // superseded by build_deck_daylight.py

const THEME = {
  name: "Ternary Clinic",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "15232D", lt1: "FFFFFF", dk2: "0D3B44", lt2: "EDF3F2",
    accent1: "0F7C7A", accent2: "E2583A", accent3: "E9A23B", accent4: "6E9F8D",
    accent5: "7D8F99", accent6: "2D5A66", hlink: "0F7C7A", folHlink: "6E9F8D",
  },
};
const H = THEME.colors;
const TINT = { teal: "D6ECE9", coral: "FBE1D9", amber: "FBEBCF", grey: "EEF0F1", mist: "EDF3F2" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Ternary-Diagnostic: Mid Defense";
pres.author = "Team Ternary-Diagnostic";
pres.subject = "FYP Mid Defense, NUST SEECS";
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
const FOOT = { y: 6.98, h: 0.3 };
pres.defineSlideMaster({
  title: "DARK",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.42, w: 9, h: 0.32, fontSize: 12, bold: true,
      color: C.accent3, charSpacing: 3, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.78, w: 12.1, h: 1.05, fontFace: "Cambria",
      fontSize: 28, bold: true, color: C.background1, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.25, y: FOOT.y, w: 0.5, h: FOOT.h, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.42, w: 9, h: 0.32, fontSize: 12, bold: true,
      color: C.accent1, charSpacing: 3, margin: 0, valign: "top" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.78, w: 12.1, h: 1.0, fontFace: "Cambria",
      fontSize: 28, bold: true, color: C.text2, margin: 0, valign: "top", align: "left" }, text: "" } },
    { text: { text: "Ternary-Diagnostic  |  Mid Defense", options: { x: 8.6, y: FOOT.y, w: 3.6, h: FOOT.h, fontSize: 10,
      color: C.accent5, align: "right", margin: 0, valign: "middle" } } },
  ],
  slideNumber: { x: 12.25, y: FOOT.y, w: 0.5, h: FOOT.h, fontSize: 10, color: C.accent5, align: "right" },
});

// ------------------------------------------------------------------ helpers
async function iconPng(Icon, hex, size = 256) {
  if (!Icon) throw new Error("icon not found");
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Icon, { size, color: "#" + hex }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

function T(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 16, color: C.text1, valign: "top" }, o));
}

function box(slide, x, y, w, h, fill, o = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ x, y, w, h, fill: { color: fill }, line: { type: "none" },
    rectRadius: 0.08 }, o));
}

function circle(slide, x, y, d, fill, o = {}) {
  slide.addShape(pres.shapes.OVAL, Object.assign({ x, y, w: d, h: d, fill: { color: fill }, line: { type: "none" } }, o));
}

async function iconDot(slide, Icon, x, y, d, bg, fg = H.lt1) {
  circle(slide, x, y, d, bg, { objectName: "icon circle" });
  const pad = d * 0.24;
  slide.addImage({ data: await iconPng(Icon, fg), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad,
    altText: "icon" });
}

function arrow(slide, x1, y1, x2, y2, color = C.accent5) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
    h: Math.abs(y2 - y1) || 0.001, flipV: y2 < y1, line: { color, width: 1.75, endArrowType: "triangle" } });
}

// The research gap has three parts; each slide shows which parts it serves.
const GAP = ["3 inputs", "1.58-bit, offline", "any subset of inputs"];
const TAG = ["3 inputs", "1.58-bit", "any subset"];
function tracker(slide, active, dark = false) {
  T(slide, "GAP", { x: 0.6, y: FOOT.y, w: 0.5, h: FOOT.h, fontSize: 10, bold: true, charSpacing: 2,
    color: dark ? C.accent3 : C.accent2, valign: "middle" });
  let x = 1.1;
  GAP.forEach((label, i) => {
    const on = active.includes(i);
    const w = [1.05, 1.5, 1.85][i];
    slide.addText(label, { isTextBox: true, x, y: FOOT.y + 0.01, w, h: 0.28, fontSize: 10, align: "center",
      valign: "middle", margin: 0, bold: on, color: on ? C.background1 : (dark ? C.accent5 : C.accent5),
      fill: { color: on ? H.accent2 : (dark ? "16505B" : TINT.grey) }, shape: pres.shapes.ROUNDED_RECTANGLE,
      rectRadius: 0.14, objectName: `gap part ${i + 1}` });
    x += w + 0.12;
  });
}

function source(slide, text, dark = false) {
  T(slide, text, { x: 0.6, y: 6.55, w: 12.1, h: 0.3, fontSize: 10, italic: true, color: dark ? C.accent5 : C.accent5 });
}

function pill(slide, text, x, y, w, kind) {
  const fill = { met: H.accent1, open: H.accent2, partial: H.accent3, plan: H.accent5 }[kind];
  slide.addText(text, { isTextBox: true, x, y, w, h: 0.3, fontSize: 11, bold: true, align: "center", valign: "middle",
    margin: 0, color: C.background1, fill: { color: fill }, shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.15 });
}

function newSlide(master, section, kicker, title) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  if (kicker) s.addText(kicker, { placeholder: "kicker" });
  if (title) s.addText(title, { placeholder: "title" });
  return s;
}

const tableHead = (labels) => labels.map((t) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.dk2 } } }));
const status = {
  Yes: { fill: { color: TINT.teal }, color: H.accent1, bold: true },
  Partly: { fill: { color: TINT.amber }, color: "9A5B00", bold: true },
  No: { fill: { color: TINT.grey }, color: H.accent5 },
};

// Venn of the three gap parts; centre marked. Used on the gap slide and the closing slide.
function venn(slide, x0, y0, d, labels, centreText) {
  const pos = [[0, 0], [d * 0.62, 0], [d * 0.31, d * 0.54]];
  const fills = [H.accent1, H.accent3, H.accent4];
  pos.forEach(([dx, dy], i) => circle(slide, x0 + dx, y0 + dy, d, fills[i], { fill: { color: fills[i], transparency: 45 },
    line: { color: H.lt1, width: 1, transparency: 40 }, objectName: `gap circle ${i + 1}` }));
  if (labels) {
    T(slide, labels[0], { x: x0 + 0.12, y: y0 + d * 0.2, w: d * 0.5, h: 0.8, fontSize: 13, bold: true, color: C.background1,
      align: "center" });
    T(slide, labels[1], { x: x0 + d * 1.0, y: y0 + d * 0.2, w: d * 0.5, h: 0.8, fontSize: 13, bold: true, color: C.background1,
      align: "center" });
    T(slide, labels[2], { x: x0 + d * 0.31 + d * 0.15, y: y0 + d * 1.18, w: d * 0.7, h: 0.6, fontSize: 13, bold: true,
      color: C.background1, align: "center" });
  }
  const cx = x0 + d * 0.81, cy = y0 + d * 0.73, r = d * 0.13;
  circle(slide, cx - r, cy - r, 2 * r, H.accent2, { line: { color: H.lt1, width: 2 }, objectName: "gap centre",
    shadow: { type: "outer", color: "000000", opacity: 0.35, blur: 6, offset: 2, angle: 90 } });
  if (centreText) T(slide, centreText, { x: cx - 0.9, y: cy + r + 0.05, w: 1.8, h: 0.3, fontSize: 11, bold: true,
    color: C.background1, align: "center" });
}

// ================================================================== slides
async function build() {
  // ---------------------------------------------------------------- 1 Title
  pres.addSection({ title: "Opening" });
  let s = newSlide("DARK", "Opening", "MID DEFENSE  ·  FINAL YEAR DESIGN PROJECT  ·  DECEMBER 2026");
  T(s, "Ternary-Diagnostic", { x: 0.6, y: 1.55, w: 7.6, h: 1.0, fontFace: "Cambria", fontSize: 50, bold: true,
    color: C.background1 });
  T(s, "Offline respiratory triage from lung sounds, chest X-rays and triage records, in a 3.4 MB model whose weights are "
    + "only −1, 0 or +1", { x: 0.6, y: 2.65, w: 7.2, h: 1.1, fontSize: 19, color: C.background2 });
  T(s, [
    { text: "Malik Muhammad Hassaan  ", options: { bold: true } }, { text: "460233", options: { breakLine: true, color: C.accent5 } },
    { text: "Ahmed Ibrahim  ", options: { bold: true } }, { text: "464503", options: { breakLine: true, color: C.accent5 } },
    { text: "Furqan Ahmad Basra  ", options: { bold: true } }, { text: "462974", options: { color: C.accent5 } },
  ], { x: 0.6, y: 4.2, w: 6, h: 1.05, fontSize: 16, color: C.background1, paraSpaceAfter: 4 });
  T(s, [
    { text: "Advisor: Muhammad Khuram Shahzad", options: { breakLine: true } },
    { text: "Co-Advisor: Syed Imran Ali", options: { breakLine: true } },
    { text: "Department of Computing, SEECS, NUST Islamabad" },
  ], { x: 0.6, y: 5.45, w: 6.5, h: 1.0, fontSize: 14, color: C.background2, paraSpaceAfter: 3 });
  // Ternary weight matrix: the visual motif
  const vals = [
    [1, 0, -1, 1, 0, 1], [0, 1, 1, 0, -1, 0], [-1, 0, 1, 1, 0, -1], [1, -1, 0, 0, 1, 1],
    [0, 1, -1, 1, 0, 0], [1, 0, 0, -1, 1, -1], [0, -1, 1, 0, 1, 0]];
  const d = 0.46, g = 0.2, gx = 8.75, gy = 1.45;
  vals.forEach((row, r) => row.forEach((v, c) => {
    const x = gx + c * (d + g), y = gy + r * (d + g);
    if (v === 1) circle(s, x, y, d, H.accent1, { objectName: "weight +1" });
    else if (v === -1) circle(s, x, y, d, H.accent2, { objectName: "weight -1" });
    else circle(s, x, y, d, H.dk2, { line: { color: H.accent5, width: 1.25 }, objectName: "weight 0" });
  }));
  T(s, [
    { text: "● +1   ", options: { color: C.accent1, bold: true } },
    { text: "○ 0   ", options: { color: C.accent5, bold: true } },
    { text: "● −1", options: { color: C.accent2, bold: true } },
  ], { x: gx, y: gy + 7 * (d + g) + 0.05, w: 3.8, h: 0.3, fontSize: 13 });
  T(s, "log₂3 ≈ 1.58 bits per weight", { x: gx, y: gy + 7 * (d + g) + 0.38, w: 3.8, h: 0.3, fontSize: 12, italic: true,
    color: C.accent5 });
  s.addNotes("Presenter: Ahmed. Introduce the team and the one-line idea: a small offline model for respiratory triage "
    + "that uses whichever inputs a rural clinic has. The dots on the right are the motif of the talk: every weight in our "
    + "encoders is one of three values, -1, 0 or +1, which is why the model is 1.58 bits per weight.");

  // ---------------------------------------------------------------- 2 The gap
  s = newSlide("DARK", "Opening", "THE ONE RESEARCH GAP",
    "No compact model diagnoses from whichever of lung sound, X-ray and triage record a clinic has, offline");
  venn(s, 0.75, 2.05, 2.75, ["3 inputs", "1.58-bit, offline", "any subset"], "this project");
  const rows = [
    [H.accent1, "Uses all three respiratory inputs", "Closest: RespLLM (audio + text), MultiSense-Pneumo (cough, "
      + "speech, symptoms, X-ray). None joins auscultation, X-ray and triage data."],
    [H.accent3, "Small enough for an offline laptop CPU", "Closest: BitNet b1.58, ViT-1.58b, BitMedViT. Ternary, "
      + "but one modality each."],
    [H.accent4, "Works with any subset, trained on separate datasets", "Closest: unpaired learning (Gupta et al.; "
      + "Kim and Kim). Missing inputs at test time are left open."],
  ];
  rows.forEach(([col, head, body], i) => {
    const y = 2.0 + i * 1.32;
    circle(s, 6.75, y + 0.06, 0.32, col);
    T(s, head, { x: 7.25, y, w: 5.45, h: 0.4, fontSize: 18, bold: true, color: C.background1 });
    T(s, body, { x: 7.25, y: y + 0.42, w: 5.45, h: 0.8, fontSize: 14, color: C.background2 });
  });
  T(s, [
    { text: "The centre of the map is empty. ", options: { bold: true, color: C.accent2 } },
    { text: "Ternary-Diagnostic is built to fill it.", options: { color: C.background1 } },
  ], { x: 6.75, y: 6.0, w: 6.0, h: 0.4, fontSize: 18 });
  tracker(s, [0, 1, 2], true);
  s.addNotes("Presenter: Ahmed. This is the one gap the whole project answers. Three properties exist separately in the "
    + "literature: multimodal respiratory models, ternary or 1-bit models, and methods for missing or unpaired inputs. No "
    + "published system has all three at once: lung auscultation plus chest X-ray plus a structured triage record, small "
    + "enough to run offline on a laptop CPU, and able to answer with any subset of the inputs while being trained only on "
    + "separate public datasets. The small labels at the bottom of every slide show which part of this gap that slide "
    + "addresses.");

  // ---------------------------------------------------------------- 3 Why it matters
  pres.addSection({ title: "Problem and gap" });
  s = newSlide("CONTENT", "Problem and gap", "WHY THE GAP MATTERS",
    "Rural clinics triage respiratory disease with no specialist, no radiologist and weak internet");
  const stats = [
    ["740,000", "children under five died of pneumonia in 2019", C.accent2],
    ["3 million+", "deaths from COPD every year", C.accent1],
    ["61 %", "of Pakistan's population lives in rural areas", C.accent6],
  ];
  stats.forEach(([n, label, col], i) => {
    const x = 0.6 + i * 4.1;
    box(s, x, 1.95, 3.85, 1.85, TINT.mist);
    T(s, n, { x: x + 0.3, y: 2.12, w: 3.3, h: 0.85, fontFace: "Cambria", fontSize: 44, bold: true, color: col });
    T(s, label, { x: x + 0.3, y: 3.0, w: 3.3, h: 0.65, fontSize: 15, color: C.text1 });
  });
  T(s, "At a Basic Health Unit, which inputs exist changes from visit to visit", { x: 0.6, y: 4.1, w: 12, h: 0.4,
    fontSize: 18, bold: true, color: C.text2 });
  const inputs = [
    [fa.FaStethoscope, "Lung sound", "A digital stethoscope recording, if a device is there"],
    [fa.FaXRay, "Chest X-ray", "Only where a machine or a referral exists"],
    [fa.FaClipboardList, "Triage record", "Age, vital signs and danger signs: nearly always"],
    [md.MdWifiOff, "No connection", "Cloud AI is not an option; the laptop must work alone"],
  ];
  for (let i = 0; i < inputs.length; i++) {
    const [ic, head, body] = inputs[i];
    const x = 0.6 + i * 3.08;
    await iconDot(s, ic, x, 4.7, 0.62, i === 3 ? H.accent2 : H.accent1);
    T(s, head, { x: x + 0.78, y: 4.68, w: 2.15, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
    T(s, body, { x: x + 0.78, y: 5.05, w: 2.15, h: 1.0, fontSize: 14, color: C.text1 });
  }
  source(s, "Sources: WHO pneumonia fact sheet (2022); WHO COPD fact sheet (2024); Pakistan Bureau of Statistics, Census 2023. "
    + "In a study of 185 physicians and students, only pulmonologists recognised recorded lung sounds markedly better (Hafke-Dys et al., 2019).");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. The setting explains each part of the gap. Pneumonia and COPD are the two big respiratory "
    + "killers. In rural Pakistan the first contact is a Basic Health Unit: no radiologist, no pulmonologist, unreliable "
    + "internet. What is available changes per visit: a triage record nearly always, a lung sound recording sometimes, an "
    + "X-ray only sometimes. So the tool must run offline and must not fail when an input is missing.");

  // ---------------------------------------------------------------- 4 Gap map
  s = newSlide("CONTENT", "Problem and gap", "EVIDENCE FOR THE GAP",
    "Existing work covers each part of the gap, but never all three at once");
  const Y = (t) => ({ text: t, options: status[t] });
  const gapRows = [
    ["AST, Patch-Mix (audio)", "No", "No", "No", "87 M parameters, FP32"],
    ["CheXNet (X-ray)", "No", "No", "No", "Server-class DenseNet-121"],
    ["ViT-1.58b, BitMedViT", "No", "Yes", "No", "Ternary, images only"],
    ["Bio_ClinicalBERT, Meerkat", "No", "No", "No", "110 M to 8 B parameters"],
    ["RespLLM", "Partly", "No", "Partly", "Audio + text inside an LLM"],
    ["MultiSense-Pneumo", "Partly", "Partly", "Partly", "Cough not auscultation; hand-set weights"],
    ["Unpaired learning", "No", "No", "Partly", "Missing inputs at test time open"],
  ].map((r) => [{ text: r[0], options: { bold: true } }, Y(r[1]), Y(r[2]), Y(r[3]), { text: r[4], options: { color: H.accent5 } }]);
  gapRows.push([
    { text: "Ternary-Diagnostic", options: { bold: true, color: H.accent2, fill: { color: TINT.coral } } },
    ...["Yes", "Yes", "Yes"].map((t) => ({ text: t, options: { bold: true, color: H.lt1, fill: { color: H.accent2 } } })),
    { text: "Fusion learned on pseudo-sets (stated)", options: { color: H.accent2, fill: { color: TINT.coral } } },
  ]);
  s.addTable([tableHead(["Work", "3 inputs", "1.58-bit, offline", "Any subset", "Why it falls short here"]), ...gapRows], {
    x: 0.6, y: 1.95, w: 12.1, colW: [3.1, 1.75, 2.05, 1.75, 3.45], fontSize: 14, fontFace: "Calibri", color: H.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DEDF" }, valign: "middle", rowH: 0.5, margin: [0, 0.08, 0, 0.08],
    align: "left",
  });
  source(s, "Full comparison with 60 IEEE references: SRS and Literature Review, Section 7.7.");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. Each row is a family of published work, scored on the three parts of the gap. Ternary "
    + "vision transformers solve size but use images only. RespLLM and MultiSense-Pneumo are multimodal but large or use "
    + "hand-set fusion weights. Unpaired learning addresses separate datasets but leaves missing inputs at test time open. "
    + "Our row is the only one with all three. The limitation we state openly: our fusion is trained on pseudo-sets, "
    + "because no dataset has all three inputs for the same patient.");

  // ---------------------------------------------------------------- 5 Research questions
  s = newSlide("CONTENT", "Problem and gap", "FROM GAP TO QUESTIONS",
    "The gap splits into two research questions, each with a measurable pass mark");
  const rq = [
    ["RQ1", "Do ternary encoders keep the accuracy of their full-precision teachers on lung sounds, X-rays and triage "
      + "records?", "Same split, same metric code: FP32 teacher against ternary student", "Macro-F1 drop ≤ 5 points;  "
      + "pneumonia sensitivity drop ≤ 3 points", "NFR-03, NFR-04", [1]],
    ["RQ2", "How should encoders trained on separate datasets be fused when inputs are missing at test time?",
      "All 7 input combinations against zero-imputation concatenation and product of experts",
      "Above concatenation; never below the best single branch", "NFR-05", [0, 2]],
  ];
  rq.forEach(([id, q, how, target, ref], i) => {
    const x = 0.6 + i * 6.15;
    box(s, x, 1.95, 5.95, 3.55, TINT.mist);
    T(s, id, { x: x + 0.35, y: 2.15, w: 1.5, h: 0.6, fontFace: "Cambria", fontSize: 32, bold: true, color: C.accent2 });
    T(s, ref, { x: x + 3.6, y: 2.3, w: 2.0, h: 0.3, fontSize: 12, color: C.accent5, align: "right" });
    T(s, q, { x: x + 0.35, y: 2.8, w: 5.25, h: 1.05, fontSize: 17, bold: true, color: C.text2 });
    T(s, [{ text: "Tested by  ", options: { bold: true, color: C.accent1 } }, { text: how }],
      { x: x + 0.35, y: 3.95, w: 5.25, h: 0.65, fontSize: 14 });
    T(s, [{ text: "Pass mark  ", options: { bold: true, color: C.accent1 } }, { text: target }],
      { x: x + 0.35, y: 4.65, w: 5.25, h: 0.65, fontSize: 14 });
  });
  box(s, 0.6, 5.75, 12.1, 0.68, H.dk2);
  T(s, [
    { text: "Set by the clinic, not by us:   ", options: { bold: true, color: C.accent3 } },
    { text: "model < 4 MB   ·   answer < 500 ms on a laptop CPU   ·   0 network calls   ·   < 2 GB memory",
      options: { color: C.background1 } },
  ], { x: 0.9, y: 5.75, w: 11.6, h: 0.68, fontSize: 16, valign: "middle" });
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. RQ1 is about the 1.58-bit part of the gap: can a ternary student keep the accuracy of a "
    + "full-precision teacher on each kind of clinical input. RQ2 is about the missing-input part: how to fuse branches "
    + "that never saw the same patient. Each has a numeric pass mark in the SRS. The dark strip holds the deployment "
    + "constraints that follow from the clinic setting.");

  // ---------------------------------------------------------------- 6 Requirements
  pres.addSection({ title: "Requirements" });
  s = newSlide("CONTENT", "Requirements", "REQUIREMENTS",
    "The gap became 24 functional and 13 measurable non-functional requirements");
  const reqStats = [["24", "functional requirements", "23 implemented, 1 partial (referral)"],
    ["13", "non-functional requirements", "each with a numeric target"],
    ["10", "dated changes since the Proposal Defense", "each with its reason (SRS App. C)"]];
  reqStats.forEach(([n, a, b], i) => {
    const y = 1.95 + i * 1.5;
    T(s, n, { x: 0.6, y, w: 1.3, h: 0.85, fontFace: "Cambria", fontSize: 44, bold: true, color: C.accent1 });
    T(s, a, { x: 1.95, y: y + 0.08, w: 2.6, h: 0.65, fontSize: 15, bold: true, color: C.text2 });
    T(s, b, { x: 1.95, y: y + 0.72, w: 2.6, h: 0.6, fontSize: 13, color: C.accent5 });
  });
  const st = (t, kind) => ({ text: t, options: { bold: true, color: H.lt1,
    fill: { color: { met: H.accent1, open: H.accent2, partial: H.accent3, plan: H.accent5 }[kind] }, align: "center" } });
  s.addTable([tableHead(["Requirement", "Target", "Measured (4 Dec)", "Status"]),
    ["NFR-01 Size", "< 4 MB, ≥ 10× smaller", "3.44 MB, 11.6×", st("Met", "met")],
    ["NFR-02 Latency", "Median < 500 ms", "462 ms (2 windows)", st("Met", "met")],
    ["NFR-03 Accuracy kept", "Drop ≤ 5 points", "1.1 (text)", st("Met, text", "met")],
    ["NFR-04 Pneumonia", "Drop ≤ 3 points", "7.0 (text), D-07", st("Not met", "open")],
    ["NFR-05 Missing inputs", "Beat concatenation", "Code tested", st("Pending", "plan")],
    ["NFR-07 Offline", "0 network calls", "0 in automated test", st("Met", "met")],
    ["NFR-10 Memory", "< 2 GB", "425 MB", st("Met", "met")],
  ], { x: 4.9, y: 1.95, w: 7.8, colW: [2.35, 2.05, 2.1, 1.3], fontSize: 14, fontFace: "Calibri", color: H.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DEDF" }, valign: "middle", rowH: 0.52, margin: [0, 0.08, 0, 0.08] });
  source(s, "All requirements with priority, source and verification method: SRS Sections 4 and 5.");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. Every requirement has an ID, a priority, a source and a verification method. The table "
    + "shows the measurable ones that map directly onto the gap. We report the failing one openly: the ternary text "
    + "student loses 7 points of pneumonia sensitivity, against a target of 3. It is logged as defect D-07 with two fixes "
    + "planned.");

  // ---------------------------------------------------------------- 7 Change log
  s = newSlide("CONTENT", "Requirements", "CHANGES SINCE THE PROPOSAL DEFENSE",
    "Ten dated changes since the Proposal Defense, each forced by evidence");
  const events = [
    ["6 Oct", "Text data: MIMIC-IV-ED → NHAMCS", "MIMIC needs credentialed access; NHAMCS is open (CDC)"],
    ["14 Oct", "Cleaner triage cohort", "Missing complaint revealed the label (defect D-06)"],
    ["26 Nov", "X-ray teacher pre-trained on ChestX-ray14", "112,120 images instead of a few thousand"],
    ["1 Dec", "One class order everywhere", "Audio chunks had pneumonia and COPD swapped (D-02)"],
    ["1 Dec", "Patient-level CV, leave-one-dataset-out", "Leakage and device bias in ICBHI"],
    ["4 Dec", "Latency stated for ≤ 2 audio windows", "4 windows took 1,176 ms (D-01)"],
  ];
  s.addShape(pres.shapes.LINE, { x: 0.9, y: 4.05, w: 11.5, h: 0, line: { color: H.accent5, width: 2 } });
  events.forEach(([date, head, why], i) => {
    const cx = 2.1 + i * 1.826, up = i % 2 === 0;
    circle(s, cx - 0.14, 3.91, 0.28, i === 0 ? H.accent2 : H.accent1, { line: { color: H.lt1, width: 2 } });
    T(s, date, { x: cx - 0.6, y: up ? 3.5 : 4.3, w: 1.2, h: 0.3, fontSize: 13, bold: true, color: C.accent1,
      align: "center" });
    const y = up ? 1.95 : 4.75;
    box(s, cx - 1.5, y, 3.0, 1.45, TINT.mist);
    T(s, head, { x: cx - 1.35, y: y + 0.15, w: 2.7, h: 0.65, fontSize: 15, bold: true, color: C.text2 });
    T(s, why, { x: cx - 1.35, y: y + 0.82, w: 2.7, h: 0.7, fontSize: 13, color: C.text1 });
  });
  source(s, "Six of the ten changes shown; all ten with dates and reasons: SRS Appendix C.");
  tracker(s, [0, 2]);
  s.addNotes("Presenter: Ahmed. The rubric asks for changes since the Proposal Defense. These six are the main ones; all "
    + "ten, with reasons, are in SRS Appendix C. Each was forced by evidence: data access, a label leak, a defect found by "
    + "a test, or a latency measurement.");

  // ---------------------------------------------------------------- 8 Architecture
  pres.addSection({ title: "Design" });
  s = newSlide("CONTENT", "Design", "ARCHITECTURE",
    "Three ternary encoders feed one availability-aware fusion, all on the laptop");
  const lanes = [
    [fa.FaStethoscope, "Lung sound", "WAV, 5 s windows", "SincNet → ternary CNN → bidirectional state-space blocks",
      "2.27 M parameters · 0.74 MB"],
    [fa.FaXRay, "Chest X-ray", "PNG or JPEG", "Ternary vision transformer (DeiT-Tiny shape, 8 blocks)",
      "3.70 M parameters · 1.06 MB"],
    [fa.FaClipboardList, "Triage record", "≤ 16 tokens", "6-layer ternary transformer, distilled from Bio_ClinicalBERT",
      "3.17 M parameters · 0.81 MB"],
  ];
  for (let i = 0; i < lanes.length; i++) {
    const [ic, name, fmt, enc, size] = lanes[i];
    const y = 1.95 + i * 1.42;
    box(s, 0.6, y, 2.45, 1.15, TINT.mist);
    await iconDot(s, ic, 0.75, y + 0.27, 0.6, H.accent1);
    T(s, name, { x: 1.45, y: y + 0.25, w: 1.55, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
    T(s, fmt, { x: 1.45, y: y + 0.6, w: 1.55, h: 0.35, fontSize: 12, color: C.accent5 });
    arrow(s, 3.1, y + 0.575, 3.45, y + 0.575);
    box(s, 3.5, y, 4.3, 1.15, H.dk2);
    T(s, enc, { x: 3.7, y: y + 0.12, w: 3.9, h: 0.62, fontSize: 14, bold: true, color: C.background1 });
    T(s, size, { x: 3.7, y: y + 0.77, w: 3.9, h: 0.3, fontSize: 12, color: C.accent3 });
    arrow(s, 7.85, y + 0.575, 8.2, y + 0.575);
    box(s, 8.25, y + 0.1, 1.75, 0.95, TINT.teal);
    T(s, "Projector + reliability score", { x: 8.35, y: y + 0.18, w: 1.55, h: 0.8, fontSize: 13, bold: true,
      color: C.accent1, align: "center", valign: "middle" });
    arrow(s, 10.05, y + 0.575, 10.4, Math.min(Math.max(y + 0.575, 2.6), 3.6));
  }
  box(s, 10.45, 1.95, 2.25, 1.95, H.accent2);
  T(s, [{ text: "Set fusion", options: { bold: true, fontSize: 17, breakLine: true } },
    { text: "weights from reliability; a missing branch is skipped, never zero-filled", options: { fontSize: 13 } }],
  { x: 10.6, y: 2.05, w: 1.95, h: 1.75, color: C.background1, valign: "middle" });
  arrow(s, 11.575, 3.95, 11.575, 4.3);
  box(s, 10.45, 4.35, 2.25, 1.85, TINT.coral);
  T(s, [{ text: "Report", options: { bold: true, fontSize: 17, breakLine: true, color: C.accent2 } },
    { text: "4-class probabilities, confidence, each branch's view, conflict warning", options: { fontSize: 13 } }],
  { x: 10.6, y: 4.45, w: 1.95, h: 1.65, color: C.text1, valign: "middle" });
  T(s, [{ text: "Total 3.44 MB  ·  ", options: { bold: true, color: C.accent2 } },
    { text: "encoders: ternary weights with 8-bit activations  ·  fusion and heads: 0.82 MB  ·  CPU only, no network" }],
  { x: 0.6, y: 6.3, w: 12.1, h: 0.35, fontSize: 14, color: C.text1 });
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Hassaan (radiograph lane), Furqan (audio lane), Ahmed (text lane and fusion). Each input has its "
    + "own ternary encoder. A projector maps each encoder to a shared 256-dimensional space and a small head scores how "
    + "reliable that branch is for this patient. Set fusion weights the branches that are present; a missing branch is "
    + "skipped rather than filled with zeros. The report shows the four-class probabilities, confidence, what each branch "
    + "said and a conflict warning when two confident branches disagree.");

  // ---------------------------------------------------------------- 9 Decisions
  s = newSlide("CONTENT", "Design", "DESIGN DECISIONS",
    "Each design choice answers one part of the gap, against a named alternative");
  const dec = [
    ["Ternary training with distillation", "instead of INT8 post-training quantization",
      "11.6× smaller than FP32 overall; INT8 stays as a baseline, so the ternary claim is tested", [1]],
    ["SincNet + state-space scan", "on the raw waveform, instead of a log-Mel transformer (AST, 87 M)",
      "Linear time in recording length; band-pass filters learned with few parameters", [1]],
    ["Availability-aware set fusion", "instead of zero-imputation concatenation",
      "Any subset of inputs works; zero inputs are never presented as evidence", [2]],
    ["Pseudo-sets from separate datasets", "instead of paired data, which does not exist",
      "Same-class samples from different patients; product of experts checks the assumption", [0, 2]],
  ];
  dec.forEach(([head, alt, why, parts], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.95 + Math.floor(i / 2) * 2.3;
    box(s, x, y, 5.95, 2.1, TINT.mist);
    T(s, head, { x: x + 0.3, y: y + 0.2, w: 4.0, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
    const labels = parts.map((p) => TAG[p]).join(" + ");
    T(s, labels, { x: x + 3.9, y: y + 0.22, w: 1.8, h: 0.3, fontSize: 11, bold: true, color: C.accent2, align: "right" });
    T(s, alt, { x: x + 0.3, y: y + 0.68, w: 5.35, h: 0.35, fontSize: 14, italic: true, color: C.accent5 });
    T(s, why, { x: x + 0.3, y: y + 1.12, w: 5.35, h: 0.8, fontSize: 15, color: C.text1 });
  });
  source(s, "Thirteen decisions with alternatives and reasons: SDS Section 8.");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. Four of the thirteen recorded design decisions. Each one names the alternative we rejected "
    + "and keeps it as a baseline where possible, so the examiner can see the comparison rather than take it on trust.");

  // ---------------------------------------------------------------- 10 RQ1 evidence
  pres.addSection({ title: "Evidence" });
  s = newSlide("CONTENT", "Evidence", "RESULT  ·  RQ1 ON TRIAGE RECORDS",
    "The ternary text student stays within 1.1 macro-F1 points of its 110 M-parameter teacher");
  s.addChart(pres.charts.BAR, [
    { name: "FP32 teacher (Bio_ClinicalBERT)", labels: ["Macro-F1", "Accuracy", "AUROC", "Pneumonia recall"],
      values: [0.458, 0.511, 0.771, 0.523] },
    { name: "Ternary student", labels: ["Macro-F1", "Accuracy", "AUROC", "Pneumonia recall"],
      values: [0.447, 0.509, 0.761, 0.453] },
  ], { x: 0.6, y: 1.9, w: 7.6, h: 4.55, barDir: "col", barGapWidthPct: 60, chartColors: [H.accent5, H.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 11,
    dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", valGridLine: { color: "E3E8E9", size: 0.75 },
    catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontFace: "+mn-lt", legendFontSize: 12,
    legendColor: H.dk1, showTitle: true, title: "NHAMCS clean cohort, held-out test split", titleFontFace: "+mn-lt",
    titleFontSize: 13, titleColor: H.dk1 });
  const calls = [
    ["−1.1", "points macro-F1", "Target ≤ 5. Met.", C.accent1],
    ["−7.0", "points pneumonia recall", "Target ≤ 3. Not met: D-07, fix by class weighting and a validation threshold",
      C.accent2],
    ["35×", "fewer parameters", "3.17 M against about 110 M", C.accent6],
  ];
  calls.forEach(([n, a, b, col], i) => {
    const y = 1.95 + i * 1.5;
    T(s, n, { x: 8.6, y, w: 1.65, h: 0.7, fontFace: "Cambria", fontSize: 34, bold: true, color: col });
    T(s, a, { x: 10.3, y: y + 0.12, w: 2.4, h: 0.5, fontSize: 15, bold: true, color: C.text2 });
    T(s, b, { x: 8.6, y: y + 0.72, w: 4.1, h: 0.7, fontSize: 13, color: C.text1 });
  });
  source(s, "14,127 visits after the cleaning policy (NHAMCS ED 2016–2022). Audio and X-ray students: Colab runs in progress.");
  tracker(s, [1]);
  s.addNotes("Presenter: Ahmed. First evidence for RQ1. On the clean NHAMCS cohort the ternary student is 1.1 macro-F1 "
    + "points below its full-precision Bio_ClinicalBERT teacher, inside the 5-point target, with about 35 times fewer "
    + "parameters. Pneumonia recall falls 7 points, outside the 3-point target. We do not hide it: it is defect D-07, and "
    + "the two planned fixes are class weighting and a pneumonia threshold chosen on validation data. Note the absolute "
    + "macro-F1 of about 0.45: triage records alone carry limited information, which is why the other two inputs matter.");

  // ---------------------------------------------------------------- 11 Size and latency
  s = newSlide("CONTENT", "Evidence", "RESULT  ·  DEPLOYMENT CONSTRAINTS",
    "The full three-branch system is 3.44 MB and answers in 462 ms on a laptop CPU");
  const big = [["3.44 MB", "deployed model"], ["11.6×", "smaller than FP32"], ["462 ms", "median, 2 audio windows"],
    ["425 MB", "peak memory"]];
  big.forEach(([n, l], i) => {
    const x = 0.6 + i * 3.08;
    T(s, n, { x, y: 1.85, w: 2.9, h: 0.65, fontFace: "Cambria", fontSize: 32, bold: true, color: i === 1 ? C.accent2 : C.accent1 });
    T(s, l, { x, y: 2.5, w: 2.9, h: 0.35, fontSize: 14, color: C.accent5 });
  });
  s.addChart(pres.charts.BAR, [
    { name: "FP32 (MB)", labels: ["Audio", "X-ray", "Text", "Fusion, heads"], values: [9.11, 14.78, 12.66, 3.26] },
    { name: "Deployed (MB)", labels: ["Audio", "X-ray", "Text", "Fusion, heads"], values: [0.74, 1.06, 0.81, 0.82] },
  ], { x: 0.6, y: 3.05, w: 6.0, h: 3.45, barDir: "col", barGapWidthPct: 55, chartColors: [H.accent5, H.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", dataLabelFontSize: 11, dataLabelColor: H.dk1,
    dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: H.dk1,
    valAxisLabelColor: H.accent5, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: "E3E8E9", size: 0.75 },
    catGridLine: { style: "none" }, showLegend: true, legendPos: "t", legendFontFace: "+mn-lt", legendFontSize: 12,
    legendColor: H.dk1, showTitle: true, title: "Model size per component", titleFontFace: "+mn-lt", titleFontSize: 13,
    titleColor: H.dk1 });
  s.addChart(pres.charts.BAR, [{ name: "Median latency (ms)", labels: ["1 window", "2 windows", "4 windows", "7 windows"],
    values: [275, 462, 1176, 1862] }], { x: 6.9, y: 3.05, w: 5.8, h: 3.45, barDir: "col", barGapWidthPct: 55,
    chartColors: [H.accent1, H.accent1, H.accent2, H.accent2], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "#,##0", dataLabelFontSize: 11, dataLabelColor: H.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: H.dk1, valAxisLabelColor: H.accent5,
    catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: "E3E8E9", size: 0.75 },
    catGridLine: { style: "none" }, showLegend: false, showTitle: true,
    title: "Median latency (ms), full diagnosis; target < 500 ms", titleFontFace: "+mn-lt", titleFontSize: 13,
    titleColor: H.dk1 });
  source(s, "Measured 4 Dec 2026 on the team laptop, package with untrained weights (timing does not depend on weight values). "
    + "Deployment caps audio at 2 windows (defect D-01).");
  tracker(s, [1]);
  s.addNotes("Presenter: Ahmed. The deployment constraints are met with the deployment setting. The whole system is 3.44 "
    + "MB, 11.6 times smaller than the same model in FP32. A full diagnosis with two audio windows takes 462 ms median. "
    + "With four windows it took 1,176 ms, so we logged defect D-01 and capped the audio at two windows. Peak memory is "
    + "425 MB against a 2 GB budget.");

  // ---------------------------------------------------------------- 12 Honest evaluation
  s = newSlide("CONTENT", "Evidence", "EVALUATION DESIGN",
    "We evaluate by patient, because splitting by breathing cycle turns 0.50 into 0.98");
  box(s, 0.6, 1.95, 3.85, 4.3, TINT.mist);
  T(s, "Same model, two splits", { x: 0.9, y: 2.1, w: 3.3, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, "0.98", { x: 0.9, y: 2.6, w: 3.3, h: 0.8, fontFace: "Cambria", fontSize: 44, bold: true, color: C.accent5 });
  T(s, "macro-F1, split by breathing cycle: one patient in train and test", { x: 0.9, y: 3.4, w: 3.3, h: 0.65, fontSize: 13 });
  T(s, "0.50", { x: 0.9, y: 4.25, w: 3.3, h: 0.8, fontFace: "Cambria", fontSize: 44, bold: true, color: C.accent2 });
  T(s, "macro-F1, split by patient", { x: 0.9, y: 5.05, w: 3.3, h: 0.4, fontSize: 13 });
  T(s, "Düzyel, Diagnostics, 2026", { x: 0.9, y: 5.65, w: 3.3, h: 0.3, fontSize: 11, italic: true, color: C.accent5 });
  box(s, 4.75, 1.95, 3.85, 4.3, TINT.mist);
  T(s, "Device shortcut", { x: 5.05, y: 2.1, w: 3.3, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  T(s, "122 / 126", { x: 5.05, y: 2.6, w: 3.3, h: 0.8, fontFace: "Cambria", fontSize: 44, bold: true, color: C.accent6 });
  T(s, "ICBHI patients recorded on a single device, so a model can learn the device instead of the disease",
    { x: 5.05, y: 3.4, w: 3.3, h: 1.0, fontSize: 13 });
  T(s, [{ text: "Our controls: ", options: { bold: true, color: C.accent1 } },
    { text: "one 100–2000 Hz band for all datasets, leave-one-dataset-out, a dataset probe, an adversarial head" }],
  { x: 5.05, y: 4.5, w: 3.3, h: 1.4, fontSize: 13 });
  box(s, 8.9, 1.95, 3.8, 4.3, H.dk2);
  T(s, "Audio baseline (FP32)", { x: 9.2, y: 2.1, w: 3.3, h: 0.4, fontSize: 16, bold: true, color: C.background1 });
  T(s, "0.570", { x: 9.2, y: 2.6, w: 3.3, h: 0.8, fontFace: "Cambria", fontSize: 44, bold: true, color: C.accent3 });
  T(s, "macro-F1, 3 classes, 193 patients, patient-grouped 5-fold cross-validation", { x: 9.2, y: 3.4, w: 3.3, h: 1.0,
    fontSize: 13, color: C.background1 });
  T(s, [{ text: "74.6 %", options: { bold: true, color: C.accent3 } }, { text: " accuracy   ", options: { color: C.background1 } },
    { text: "0.834", options: { bold: true, color: C.accent3 } }, { text: " AUROC", options: { color: C.background1 } }],
  { x: 9.2, y: 4.5, w: 3.3, h: 0.4, fontSize: 14 });
  T(s, "The reference the ternary audio student must stay close to (RQ1).", { x: 9.2, y: 5.0, w: 3.3, h: 0.9,
    fontSize: 13, color: C.background2 });
  tracker(s, [0, 1]);
  s.addNotes("Presenter: Furqan. Why our audio numbers look lower than many papers. A 2026 benchmark showed the same model "
    + "scoring 0.98 macro-F1 when breathing cycles of one patient are in both train and test, and 0.50 when the split is "
    + "by patient. ICBHI also has a device shortcut: 122 of 126 patients were recorded on one device. So we evaluate by "
    + "patient, test leave-one-dataset-out and train a dataset probe. Our FP32 audio baseline, by patient-grouped 5-fold "
    + "cross-validation over 193 patients, reaches 0.570 macro-F1 and 0.834 AUROC; this is the bar for the ternary "
    + "audio student.");

  // ---------------------------------------------------------------- 13 Testing
  pres.addSection({ title: "Testing and MVS" });
  s = newSlide("CONTENT", "Testing and MVS", "TEST STRATEGY AND TRACEABILITY",
    "227 automated tests trace every requirement to evidence, and all pass");
  [["227", "automated tests"], ["0", "failures"], ["62 s", "full run on a laptop"]].forEach(([n, l], i) => {
    const y = 1.95 + i * 1.45;
    T(s, n, { x: 0.6, y, w: 3.2, h: 0.8, fontFace: "Cambria", fontSize: 44, bold: true, color: i === 1 ? C.accent2 : C.accent1 });
    T(s, l, { x: 0.6, y: y + 0.8, w: 3.2, h: 0.4, fontSize: 15, color: C.text1 });
  });
  T(s, "One requirement, traced end to end", { x: 4.2, y: 1.95, w: 4.6, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
  const chain = [["Requirement", "NFR-07: 0 network calls during a diagnosis"], ["Test case", "TC-S02, system level"],
    ["Automated test", "test_inference_makes_no_network_connection"], ["Result", "Pass, JUnit report of 4 Dec 2026"]];
  chain.forEach(([k, v], i) => {
    const y = 2.45 + i * 0.98;
    box(s, 4.2, y, 4.6, 0.75, i === 3 ? TINT.teal : TINT.mist);
    T(s, k, { x: 4.4, y: y + 0.08, w: 4.2, h: 0.28, fontSize: 12, bold: true, color: C.accent1 });
    T(s, v, { x: 4.4, y: y + 0.36, w: 4.2, h: 0.35, fontSize: 14, color: C.text1 });
    if (i < 3) arrow(s, 6.5, y + 0.77, 6.5, y + 0.96);
  });
  s.addChart(pres.charts.DOUGHNUT, [{ name: "Defects", labels: ["Fixed", "Open"], values: [8, 1] }], {
    x: 9.2, y: 1.9, w: 3.5, h: 3.1, holeSize: 62, chartColors: [H.accent1, H.accent2], showPercent: false, showValue: true,
    dataLabelColor: H.lt1, dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt", showLegend: true, legendPos: "b",
    legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: H.dk1, showTitle: true, title: "9 defects logged",
    titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: H.dk1 });
  T(s, "Open: D-07 pneumonia recall. Every defect has a date, severity and cause; every fixed one is guarded by a test.",
    { x: 9.2, y: 5.1, w: 3.5, h: 1.1, fontSize: 13, color: C.text1 });
  source(s, "All 37 requirements map to test cases; levels: unit, integration, system, evaluation. Test Plan Sections 3–8 "
    + "and Appendix A.");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. Traceability is automated: each test is mapped to a requirement ID, and the Test Plan "
    + "tables are generated from the JUnit report, so they cannot drift from the code. The chain in the middle is one "
    + "example: the offline requirement, its test case, the test that blocks every socket during a diagnosis, and the "
    + "result. Nine defects are logged; eight are fixed and each fix is guarded by a test.");

  // ---------------------------------------------------------------- 14 MVS
  s = newSlide("CONTENT", "Testing and MVS", "MINIMUM VIABLE SOLUTION",
    "The minimum viable solution already runs end to end on real file formats");
  T(s, "Works today", { x: 0.6, y: 1.95, w: 5.6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const works = [
    "All 7 input combinations, from WAV, PNG, JPEG and typed vital signs to the report, on a CPU",
    "Riskiest idea proven on one branch: ternary text student within 1.1 points of its teacher",
    "Three separately trained branches join into one package by a tested tool",
    "Size, latency, memory and offline targets met",
  ];
  for (let i = 0; i < works.length; i++) {
    const y = 2.5 + i * 0.98;
    await iconDot(s, fa.FaCheck, 0.6, y, 0.42, H.accent1);
    T(s, works[i], { x: 1.2, y: y - 0.04, w: 5.0, h: 0.85, fontSize: 15 });
  }
  T(s, "Path to the live demonstration", { x: 6.75, y: 1.95, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  const steps = [
    ["Run the text, X-ray and audio Colab notebooks", "Running", "partial"],
    ["Download the three student checkpoints", "Next", "plan"],
    ["build_mvs_package.py: join, average, reload", "Ready", "met"],
    ["Launch the local interface on 127.0.0.1", "Ready", "met"],
    ["Demo all 7 combinations with Wi-Fi off", "Planned", "plan"],
  ];
  steps.forEach(([t, st, kind], i) => {
    const y = 2.5 + i * 0.78;
    circle(s, 6.75, y, 0.46, H.dk2);
    T(s, String(i + 1), { x: 6.75, y, w: 0.46, h: 0.46, fontSize: 15, bold: true, color: C.background1, align: "center",
      valign: "middle" });
    T(s, t, { x: 7.4, y: y + 0.05, w: 4.0, h: 0.4, fontSize: 15 });
    pill(s, st, 11.55, y + 0.08, 1.15, kind);
  });
  source(s, "MVS as defined in the proposal: three quantized encoders, each giving its own diagnosis, combined by averaging, "
    + "offline in a local interface.");
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Ahmed. The full inference path already runs end to end from real file formats, for all seven "
    + "combinations of inputs. The riskiest idea, a ternary encoder that keeps its teacher's accuracy, is proven on the "
    + "text branch. The remaining steps are training runs on Colab, then one command joins the three students into the "
    + "demo package; that tool is already covered by an automated test.");

  // ---------------------------------------------------------------- 15 Risks
  s = newSlide("CONTENT", "Testing and MVS", "TECHNICAL RISK",
    "The riskiest part is the ternary audio state-space model, and every risk has a tested fallback");
  const riskRows = [
    ["Ternary audio state-space model loses accuracy", "8-bit step-size and state projections; plain Mamba scan; "
      + "full precision", "Projection and scan option tests"],
    ["Learned fusion not ready in time", "Plain averaging of the branches (the MVS rule)", "MVS package test"],
    ["Latency above 500 ms", "Cap audio at 2 windows, or 1 on slow laptops", "Window-cap test; TC-P02"],
    ["Ternary model below its target", "INT8 post-training quantization of the teacher", "INT8 tests; baseline run"],
    ["Audio learns the dataset, not the disease", "Leave-one-dataset-out as headline; adversarial head",
      "Cross-validation and adversarial tests"],
  ].map((r, i) => r.map((t) => ({ text: t, options: i === 0 ? { bold: true, fill: { color: TINT.coral } } : {} })));
  s.addTable([tableHead(["Risk", "Fallback", "Fallback tested by"]), ...riskRows], {
    x: 0.6, y: 1.95, w: 12.1, colW: [4.2, 4.8, 3.1], fontSize: 14, fontFace: "Calibri", color: H.dk1,
    border: { type: "solid", pt: 0.75, color: "D5DEDF" }, valign: "middle", rowH: 0.7, margin: [0, 0.1, 0, 0.1] });
  source(s, "Full risk register with owners: SDS Section 10 and the Baseline Verification and MVS Report, Section 4.4.");
  tracker(s, [1, 2]);
  s.addNotes("Presenter: Furqan. The riskiest component is the ternary audio state-space model, because published work "
    + "shows that state-space scans are sensitive to low precision. Every risk in the table has a fallback that is "
    + "already implemented and covered by a test, so no risk can stop the demonstration.");

  // ---------------------------------------------------------------- 16 Progress
  pres.addSection({ title: "Progress" });
  s = newSlide("CONTENT", "Progress", "PLANNED AGAINST DONE",
    "M1 is done, M2 and M3 are in progress, and the Semester 8 code is already written");
  const gx0 = 3.75, gw = 8.95, weeks = 33, wk = gw / weeks;
  T(s, "Semester 7", { x: gx0, y: 1.9, w: 17 * wk, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center" });
  T(s, "Semester 8", { x: gx0 + 17 * wk, y: 1.9, w: 16 * wk, h: 0.3, fontSize: 13, bold: true, color: C.text2, align: "center" });
  s.addShape(pres.shapes.LINE, { x: gx0 + 17 * wk, y: 1.9, w: 0, h: 4.45, line: { color: "D5DEDF", width: 1 } });
  const ms = [
    ["M1 Proposal, data access, ontology", 0, 4, "met"],
    ["M2 Teachers, baselines, ternary encoders", 4, 12, "partial"],
    ["M3 MVS, SRS, SDS, test plan, repository", 12, 17, "partial"],
    ["M4 Alignment, reliability, fusion", 17, 25, "plan"],
    ["M5 Evaluation, CPU benchmark, app", 25, 28, "plan"],
    ["M6 Industrial evaluation", 28, 29, "plan"],
    ["M7 Final report, reproducibility guide", 29, 33, "plan"],
  ];
  const fills = { met: H.accent1, partial: H.accent3, plan: "C9D3D6" };
  ms.forEach(([name, a, b, k], i) => {
    const y = 2.35 + i * 0.57;
    T(s, name, { x: 0.6, y, w: 3.05, h: 0.42, fontSize: 13, color: C.text1, valign: "middle" });
    box(s, gx0 + a * wk, y + 0.06, (b - a) * wk, 0.3, fills[k], { rectRadius: 0.05 });
  });
  const today = gx0 + 13 * wk;
  s.addShape(pres.shapes.LINE, { x: today, y: 2.2, w: 0, h: 4.1, line: { color: H.accent2, width: 2, dashType: "dash" } });
  T(s, "Today (Week 13)", { x: today - 0.9, y: 6.33, w: 1.8, h: 0.25, fontSize: 11, bold: true, color: C.accent2,
    align: "center" });
  T(s, [{ text: "■ ", options: { color: C.accent1 } }, { text: "Done   " },
    { text: "■ ", options: { color: C.accent3 } }, { text: "In progress   " },
    { text: "■ ", options: { color: "C9D3D6" } }, { text: "Planned (code for M4 and M5 already written and tested)" }],
  { x: 0.6, y: 6.62, w: 12.1, h: 0.3, fontSize: 12, color: C.text1 });
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Hassaan. Planned against done, from proposal Table 8. M1 is complete. M2 is done for text and the "
    + "FP32 audio baseline; the X-ray and ternary audio runs are on Colab now. M3 is this defense: documents and "
    + "repository are done and the demo steps are under way. The fusion and benchmark code for Semester 8 is already "
    + "written and tested, which lowers the risk of the second half. Re-planning: training moved to Colab after the "
    + "laptop could no longer run PyTorch, and results are saved to Drive after every phase.");

  // ---------------------------------------------------------------- 17 Contributions
  s = newSlide("CONTENT", "Progress", "INDIVIDUAL CONTRIBUTION",
    "Each member owns one branch, and all three meet in one integration package");
  const team = [
    ["FB", "Furqan Ahmad Basra", "Audio branch", "34 commits · 4 Oct to 3 Dec",
      ["Preprocessing for ICBHI, KAUH, BRACETS and TR", "FP32 SincNet-CNN-Mamba model, nine documented runs",
        "Patient-grouped cross-validation, ablations, data requests"]],
    ["MH", "Malik Muhammad Hassaan", "Chest X-ray branch", "2 commits · 36 files, 1,224 lines",
      ["Six-step pipeline: quality check, CLAHE, ternary ViT", "Manifests with patient-level splits (ChestX-ray14, "
        + "Kermany, TBX11K)", "Training loop and tests"]],
    ["AI", "Ahmed Ibrahim", "Text branch and integration", "13 commits · 24 Nov to 2 Dec",
      ["NHAMCS cohort, tokenizer, teacher and ternary student", "Quantization, fusion, export, engine, evaluation",
        "Colab notebooks and Mid Defense documents"]],
  ];
  team.forEach(([ini, name, role, git, items], i) => {
    const x = 0.6 + i * 4.1;
    box(s, x, 1.95, 3.85, 4.4, TINT.mist);
    circle(s, x + 0.3, 2.2, 0.8, [H.accent6, H.accent1, H.accent2][i]);
    T(s, ini, { x: x + 0.3, y: 2.2, w: 0.8, h: 0.8, fontSize: 20, bold: true, color: C.background1, align: "center",
      valign: "middle" });
    T(s, name, { x: x + 1.25, y: 2.15, w: 2.5, h: 0.62, fontSize: 16, bold: true, color: C.text2, valign: "bottom" });
    T(s, role, { x: x + 1.25, y: 2.82, w: 2.5, h: 0.32, fontSize: 14, color: C.accent1, bold: true });
    T(s, git, { x: x + 0.3, y: 3.3, w: 3.3, h: 0.35, fontSize: 13, italic: true, color: C.accent5 });
    T(s, items.map((t, j) => ({ text: t, options: { bullet: true, breakLine: j < items.length - 1 } })),
      { x: x + 0.3, y: 3.75, w: 3.35, h: 2.45, fontSize: 14, paraSpaceAfter: 6 });
  });
  source(s, "Git history of the shared repository (branches main, image-pipeline, Ahmed-ibrahim). Shared class order and "
    + "branch interface: SDS Section 6.1.");
  tracker(s, [0]);
  s.addNotes("Each member speaks for 20 seconds about their own card. The branches meet at two agreed points: one class "
    + "order (0 normal, 1 pneumonia, 2 COPD, 3 other) and the branch interface contract in the SDS. Commit counts differ "
    + "because members commit at different granularity; the files and features listed are the substance.");

  // ---------------------------------------------------------------- 18 Next
  pres.addSection({ title: "Close" });
  s = newSlide("CONTENT", "Close", "SEMESTER 8",
    "Semester 8 closes the gap: train, fuse, then test with every input missing in turn");
  const next = [
    [fa.FaMicrochip, "Train", "Audio and X-ray ternary students on Colab; fix D-07 on text", [1]],
    [fa.FaLayerGroup, "Fuse", "Learn reliability-weighted fusion on pseudo-sets", [0, 2]],
    [fa.FaFlask, "Test", "All 7 input subsets against concatenation and product of experts; leave-one-dataset-out", [2]],
    [fa.FaUserMd, "Validate", "Clinician review of the report; live offline demo; final report", [0, 1, 2]],
  ];
  for (let i = 0; i < next.length; i++) {
    const [ic, head, body, parts] = next[i];
    const x = 0.6 + i * 3.08;
    box(s, x, 1.95, 2.85, 3.9, i === 3 ? H.dk2 : TINT.mist);
    await iconDot(s, ic, x + 0.3, 2.2, 0.75, i === 3 ? H.accent2 : H.accent1);
    T(s, `${i + 1}. ${head}`, { x: x + 0.3, y: 3.15, w: 2.3, h: 0.45, fontSize: 20, bold: true,
      color: i === 3 ? C.background1 : C.text2 });
    T(s, body, { x: x + 0.3, y: 3.7, w: 2.3, h: 1.5, fontSize: 14, color: i === 3 ? C.background2 : C.text1 });
    T(s, parts.map((p) => TAG[p]).join(" · "), { x: x + 0.3, y: 5.3, w: 2.4, h: 0.4, fontSize: 11, bold: true,
      color: C.accent2 });
    if (i < 3) arrow(s, x + 2.88, 3.9, x + 3.05, 3.9);
  }
  T(s, [{ text: "Open items owned now:  ", options: { bold: true, color: C.accent2 } },
    { text: "defect D-07, a team agreement on the branch interface (TBD-5), a clinician review (TBD-4)." }],
  { x: 0.6, y: 6.1, w: 12.1, h: 0.4, fontSize: 15 });
  tracker(s, [0, 1, 2]);
  s.addNotes("Presenter: Furqan. Semester 8 has four steps, and each one closes part of the gap. The final test, with "
    + "every input missing in turn, is the direct answer to RQ2.");

  // ---------------------------------------------------------------- 19 Close
  s = newSlide("DARK", "Close", "SUMMARY", "One gap, two questions, a working system on the way to answering both");
  venn(s, 0.75, 2.05, 2.75, ["3 inputs", "1.58-bit, offline", "any subset"], "Ternary-Diagnostic");
  T(s, "Delivered for the Mid Defense", { x: 6.75, y: 2.0, w: 6, h: 0.4, fontSize: 18, bold: true, color: C.accent3 });
  const docs = [
    [fa.FaFileAlt, "SRS and Literature Review", "37 requirements, 60 references"],
    [fa.FaProjectDiagram, "System Design Specification", "11 components, 13 decisions"],
    [fa.FaClipboardCheck, "Test Plan", "227 tests traced to requirements"],
    [fa.FaChartBar, "Baseline and MVS Report", "baselines, modules, progress"],
    [fa.FaCodeBranch, "Version-controlled repository", "one branch per member"],
  ];
  for (let i = 0; i < docs.length; i++) {
    const [ic, a, b] = docs[i];
    const y = 2.55 + i * 0.68;
    await iconDot(s, ic, 6.75, y, 0.46, "16505B", H.accent3);
    T(s, [{ text: a, options: { bold: true, color: C.background1 } }, { text: "   " + b, options: { color: C.accent5 } }],
      { x: 7.35, y: y + 0.07, w: 5.4, h: 0.35, fontSize: 15 });
  }
  T(s, "Thank you. Questions?", { x: 6.75, y: 6.05, w: 6, h: 0.5, fontFace: "Cambria", fontSize: 24, bold: true,
    color: C.background1 });
  tracker(s, [0, 1, 2], true);
  s.addNotes("Presenter: Ahmed. Back to the map: the centre is our target. RQ1 already has a first answer on triage "
    + "records, RQ2 has the code and tests ready for Semester 8. All four documents and the repository are submitted.");

  // ---------------------------------------------------------------- 20 Backup
  pres.addSection({ title: "Backup" });
  s = newSlide("CONTENT", "Backup", "BACKUP  ·  HOW 1.58-BIT WEIGHTS WORK",
    "Every weight becomes −1, 0 or +1 with one scale per matrix, so multiplication becomes addition");
  box(s, 0.6, 1.95, 6.6, 4.3, TINT.mist);
  T(s, [
    { text: "Weights (absmean)", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "γ = mean |W|", options: { breakLine: true } },
    { text: "W̃ = RoundClip( W / (γ + ε), −1, +1 )", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Activations (absmax, 8 bits per token)", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "x̃ = Clip( round( x · 127 / max |x| ), −128, 127 )", options: { breakLine: true } },
    { text: " ", options: { breakLine: true } },
    { text: "Training", options: { bold: true, color: C.accent1, breakLine: true } },
    { text: "Straight-through estimator; FP32 teacher distils into the ternary student" },
  ], { x: 0.9, y: 2.15, w: 6.1, h: 3.9, fontSize: 17, fontFace: "Cambria", paraSpaceAfter: 4 });
  T(s, "Why it saves", { x: 7.6, y: 1.95, w: 5, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
  T(s, [
    { text: "Two bits per weight on disk (packed), against 32", options: { bullet: true, breakLine: true } },
    { text: "A ternary dot product needs no multiplications: add where +1, subtract where −1, skip where 0",
      options: { bullet: true, breakLine: true } },
    { text: "87.9 % of all parameters are ternary; fusion and heads stay in higher precision", options: { bullet: true,
      breakLine: true } },
    { text: "Optional 8-bit step-size and state projections in the audio state-space blocks", options: { bullet: true } },
  ], { x: 7.6, y: 2.5, w: 5.1, h: 3.7, fontSize: 16, paraSpaceAfter: 10 });
  source(s, "BitNet b1.58 (Ma et al., 2024) and BitNet b1.58 2B4T (2025); precision map: SDS Section 4.");
  tracker(s, [1]);
  s.addNotes("Backup for questions on quantization. The scale gamma is the mean absolute weight of the matrix; every weight "
    + "is divided by it and rounded to -1, 0 or +1. Activations use 8 bits per token. The straight-through estimator lets "
    + "gradients pass the rounding during training.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
}

build().catch((e) => { console.error(e); process.exit(1); });
