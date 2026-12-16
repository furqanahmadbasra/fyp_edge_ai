const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const RDS = require("react-dom/server");
const sharp = require("sharp");
const lu = require("react-icons/lu");

const OUT = path.resolve(__dirname, "../../fyp1/05_proposal_drafts/Ternary_Diagnostic_FYP1_Defense_Deck.pptx");
const NOTES_OUT = path.resolve(__dirname, "slides_notes.json");

const C = {
  ink: "0B2E33", teal: "028090", sea: "00A896", tint: "EEF6F5", line: "D3E3E0",
  amber: "E8963F", text: "1B2A2F", muted: "5E6B70", white: "FFFFFF", mint: "BFE3DE",
  audio: "028090", image: "3D5A80", textb: "B5602F", grey: "9AA5A8", faint: "C9D3D4",
};
const FONT = "Calibri";
const W = 13.333;
const X0 = 0.6, XW = 12.133;

const AHMED = "Ahmed Ibrahim", HASSAAN = "Malik Muhammad Hassaan", FURQAN = "Furqan Ahmad Basra";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.author = "Ahmed Ibrahim";
pres.company = "NUST SEECS";
pres.title = "Ternary-Diagnostic: FYP-1 Proposal Defense";

const ICON_CACHE = {};
async function icon(name, color) {
  const key = name + color;
  if (ICON_CACHE[key]) return ICON_CACHE[key];
  const Comp = lu[name];
  if (!Comp) throw new Error("missing icon " + name);
  let svg = RDS.renderToStaticMarkup(React.createElement(Comp, { size: 256, color: "#" + color }));
  svg = svg.replace(/currentColor/g, "#" + color);
  const buf = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  ICON_CACHE[key] = "image/png;base64," + buf.toString("base64");
  return ICON_CACHE[key];
}

function T(slide, str, o) {
  slide.addText(str, Object.assign({ isTextBox: true, fontFace: FONT, color: C.text, margin: 0, valign: "top" }, o));
}

function box(slide, x, y, w, h, fill, lineColor, radius) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color: fill }, line: { color: lineColor || fill, width: 0.75 },
    rectRadius: radius === undefined ? 0.08 : radius,
  });
}

function shadowBox(slide, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, fill: { color: fill }, line: { color: C.line, width: 0.75 }, rectRadius: 0.08,
    shadow: { type: "outer", color: "000000", opacity: 0.1, blur: 6, offset: 2, angle: 90 },
  });
}

async function iconCircle(slide, name, x, y, d, bg, fg) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: bg }, line: { color: bg, width: 0.5 } });
  const pad = d * 0.25;
  slide.addImage({ data: await icon(name, fg || C.white), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad });
}

function arrow(slide, x, y, w, h, color) {
  slide.addShape(pres.shapes.LINE, {
    x, y, w, h, line: { color: color || C.grey, width: 1.75, endArrowType: "triangle" },
  });
}

const NOTES = [];
let slideNo = 0;

function contentSlide(kicker, title, presenter, minutes, notes) {
  slideNo += 1;
  const s = pres.addSlide();
  s.background = { color: C.white };
  T(s, kicker.toUpperCase(), { x: X0, y: 0.42, w: 9, h: 0.3, fontSize: 12, bold: true, color: C.teal, charSpacing: 2 });
  T(s, title, { x: X0, y: 0.72, w: XW, h: 0.75, fontSize: 30, bold: true, color: C.ink, valign: "middle" });
  T(s, "Ternary-Diagnostic  ·  FYP-1 Proposal Defense (G1)", { x: X0, y: 7.03, w: 7, h: 0.27, fontSize: 10, color: C.muted });
  T(s, `Presenter: ${presenter}     ${slideNo}`, { x: 7.2, y: 7.03, w: 5.533, h: 0.27, fontSize: 10, color: C.muted, align: "right" });
  s.addNotes(notes);
  NOTES.push({ n: slideNo, title, presenter, minutes, notes });
  return s;
}

function ternaryGrid(slide, x, y, cols, rows, cell, gap) {
  const pattern = [1, 0, -1, 1, 0, 0, -1, 1, 1, 0, -1, 0, 0, 1, -1, 1, 0, 1, -1, 0, 1, 0, 0, -1, 1, -1, 0, 1, 0, 1, -1, 0, 1, 1, 0, -1];
  let k = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = pattern[k++ % pattern.length];
      const fill = v === 1 ? C.sea : v === -1 ? C.amber : C.ink;
      const lineC = v === 0 ? "3E6B70" : fill;
      slide.addShape(pres.shapes.OVAL, {
        x: x + c * (cell + gap), y: y + r * (cell + gap), w: cell, h: cell,
        fill: { color: fill }, line: { color: lineC, width: 1.25 },
      });
    }
  }
}

// ------------------------------------------------------------------ slides
async function s01() {
  slideNo += 1;
  const s = pres.addSlide();
  s.background = { color: C.ink };
  ternaryGrid(s, 9.35, 0.95, 6, 6, 0.42, 0.2);
  T(s, "−1", { x: 9.35, y: 4.8, w: 0.6, h: 0.3, fontSize: 12, color: C.amber, bold: true });
  T(s, "0", { x: 10.0, y: 4.8, w: 0.6, h: 0.3, fontSize: 12, color: C.mint, bold: true });
  T(s, "+1", { x: 10.55, y: 4.8, w: 0.6, h: 0.3, fontSize: 12, color: C.sea, bold: true });
  T(s, "weights take only three values", { x: 11.1, y: 4.8, w: 2.0, h: 0.3, fontSize: 11, color: C.mint });
  T(s, "FYP-1 PROPOSAL DEFENSE (G1)  ·  NUST SEECS", { x: X0, y: 0.95, w: 8.4, h: 0.35, fontSize: 14, bold: true, color: C.sea, charSpacing: 3 });
  T(s, "Ternary-Diagnostic", { x: X0, y: 1.55, w: 8.6, h: 1.1, fontSize: 54, bold: true, color: C.white, valign: "middle" });
  T(s, "1.58-bit multimodal edge intelligence for rural respiratory triage", {
    x: X0, y: 2.7, w: 8.3, h: 0.9, fontSize: 24, color: C.mint, valign: "top",
  });
  T(s, [
    { text: "Malik Muhammad Hassaan", options: { bold: true, breakLine: false } }, { text: "   460233", options: { color: C.mint, breakLine: true } },
    { text: "Furqan Ahmad Basra", options: { bold: true } }, { text: "   462974", options: { color: C.mint, breakLine: true } },
    { text: "Ahmed Ibrahim", options: { bold: true } }, { text: "   464503", options: { color: C.mint } },
  ], { x: X0, y: 4.3, w: 6.5, h: 1.2, fontSize: 16, color: C.white, paraSpaceAfter: 4 });
  T(s, [
    { text: "Advisor: ", options: { bold: true, color: C.sea } }, { text: "Muhammad Khuram Shahzad", options: { breakLine: true } },
    { text: "Co-Advisor: ", options: { bold: true, color: C.sea } }, { text: "Syed Imran Ali" },
  ], { x: X0, y: 5.75, w: 6.5, h: 0.75, fontSize: 15, color: C.white, paraSpaceAfter: 4 });
  T(s, "School of Electrical Engineering and Computer Science, NUST Islamabad  ·  2026", {
    x: X0, y: 6.85, w: 9, h: 0.3, fontSize: 11, color: C.mint,
  });
  const notes = "Assalam-o-Alaikum. Respected members of the evaluation committee, our advisor Muhammad Khuram Shahzad and co-advisor Syed Imran Ali. We are Malik Muhammad Hassaan, Furqan Ahmad Basra and Ahmed Ibrahim, and we are presenting our FYP-1 proposal, Ternary-Diagnostic: 1.58-bit multimodal edge intelligence for rural healthcare. In short, we propose an offline system that helps frontline health workers triage respiratory patients using a stethoscope recording, a chest X-ray and a short clinical checklist, even when some of these inputs are missing, on an ordinary laptop.";
  s.addNotes(notes);
  NOTES.push({ n: slideNo, title: "Title and introduction", presenter: AHMED, minutes: 0.5, notes });
}

async function s02() {
  const s = contentSlide("01  The problem", "Rural respiratory care rests on a short examination", AHMED, 1.0,
    "Pneumonia killed 740,180 children under five in 2019, which is 14 percent of all deaths in that age group, according to the World Health Organization. In Pakistan about 61 percent of people, close to 148 million, live in rural areas, and their first point of care is usually one of more than 5,400 Basic Health Units or a Rural Health Centre. These facilities rarely have radiography, specialists or reliable internet, so the decision to treat or refer depends on a short examination. Even auscultation is hard: in a study of 185 physicians and medical students, only pulmonologists recognised recorded lung sounds markedly better than the other groups.");
  const cards = [
    ["LuBaby", "740,180", "children under five died of pneumonia in 2019, 14% of all deaths at that age", "WHO fact sheet, 2022"],
    ["LuMapPin", "61%", "of Pakistan’s population lives in rural areas, about 148 million people", "Pakistan Census 2023"],
    ["LuHospital", "5,400+", "Basic Health Units, the first point of care, rarely with imaging or specialists", "Pakistan Economic Survey 2024–25"],
  ];
  const cw = 3.8, gap = 0.366;
  for (let i = 0; i < 3; i++) {
    const x = X0 + i * (cw + gap), y = 1.8;
    shadowBox(s, x, y, cw, 2.75, C.tint);
    await iconCircle(s, cards[i][0], x + 0.3, y + 0.3, 0.62, C.teal);
    T(s, cards[i][1], { x: x + 0.3, y: y + 1.0, w: cw - 0.6, h: 0.7, fontSize: 40, bold: true, color: C.teal, valign: "middle" });
    T(s, cards[i][2], { x: x + 0.3, y: y + 1.72, w: cw - 0.6, h: 0.62, fontSize: 13.5, color: C.text });
    T(s, cards[i][3], { x: x + 0.3, y: y + 2.38, w: cw - 0.6, h: 0.25, fontSize: 10, color: C.muted, italic: true });
  }
  shadowBox(s, X0, 4.85, XW, 1.85, C.white);
  await iconCircle(s, "LuStethoscope", X0 + 0.3, 5.18, 0.62, C.amber);
  T(s, "Auscultation is hard to do reliably", { x: X0 + 1.15, y: 5.1, w: 6.4, h: 0.4, fontSize: 18, bold: true, color: C.ink });
  T(s, "In a study of 185 physicians and medical students, only pulmonologists recognised recorded respiratory sounds markedly better than the other groups.",
    { x: X0 + 1.15, y: 5.52, w: 6.4, h: 0.8, fontSize: 14, color: C.text });
  T(s, "Hafke-Dys et al., PLoS ONE, 2019", { x: X0 + 1.15, y: 6.33, w: 6.4, h: 0.25, fontSize: 10, color: C.muted, italic: true });
  box(s, 8.35, 5.1, 4.13, 1.35, C.ink, C.ink, 0.08);
  T(s, "Triage and referral decisions depend on a brief clinical examination, often without any imaging.",
    { x: 8.6, y: 5.2, w: 3.65, h: 1.15, fontSize: 14, color: C.white, valign: "middle" });
}

async function s03() {
  const s = contentSlide("02  The gap", "Today’s medical AI is built for hospitals, not BHUs", AHMED, 1.0,
    "Accurate AI models already exist for lung sounds, X-rays and clinical text, but they were built for hospitals. Bio_ClinicalBERT alone has about 110 million parameters, roughly 440 MB, and the Audio Spectrogram Transformer and ViT-Base each exceed 80 million. They often run in the cloud and expect every input to be present. A rural clinic has the opposite conditions: an ordinary laptop, unreliable internet, patient data that should stay on the device, and very often no X-ray at all. This gap is what our project addresses.");
  const cols = [
    { head: "Built for hospitals", color: C.grey, rows: [
      ["LuServer", "80 to 110 million+ parameters per model; Bio_ClinicalBERT alone is about 440 MB"],
      ["LuCloud", "Often deployed as cloud services"],
      ["LuLayers", "Expects every input to be present"],
      ["LuScan", "Usually one modality at a time"],
    ] },
    { head: "What a rural clinic has", color: C.teal, rows: [
      ["LuLaptop", "An ordinary laptop, often without a dedicated GPU"],
      ["LuWifiOff", "Unreliable internet, or none at all"],
      ["LuShieldCheck", "Patient data that should stay on the device"],
      ["LuScanLine", "Very often no chest X-ray"],
    ] },
  ];
  const cw = 5.8;
  for (let i = 0; i < 2; i++) {
    const x = X0 + i * (cw + 0.533), col = cols[i];
    shadowBox(s, x, 1.8, cw, 4.95, i === 0 ? "F4F6F6" : C.tint);
    T(s, col.head, { x: x + 0.35, y: 2.0, w: cw - 0.7, h: 0.5, fontSize: 20, bold: true, color: i === 0 ? C.muted : C.teal });
    for (let r = 0; r < 4; r++) {
      const y = 2.75 + r * 0.98;
      await iconCircle(s, col.rows[r][0], x + 0.35, y, 0.6, col.color);
      T(s, col.rows[r][1], { x: x + 1.15, y: y - 0.02, w: cw - 1.5, h: 0.66, fontSize: 15, color: C.text, valign: "middle" });
    }
  }
  arrow(s, X0 + cw + 0.08, 4.25, 0.36, 0, C.teal);
}

async function s04() {
  const s = contentSlide("03  Problem and scope", "Problem statement and research questions", HASSAAN, 1.0,
    "Our problem statement is: there is no offline, low-cost diagnostic aid that tolerates missing inputs and helps frontline workers distinguish pneumonia, COPD and other respiratory abnormalities from normal findings. From this we ask two research questions. First, can ternary-weight encoders preserve diagnostic accuracy on clinical audio, radiographs and structured clinical data? Second, how should such encoders be fused when they are trained on separate datasets and inputs are missing at test time? Our scope is four classes, three inputs, offline laptops and structured outputs only. We do not target microcontrollers, we do not generate free text, we do not collect new patient data, and the system does not replace the clinician.");
  box(s, X0, 1.75, XW, 1.2, C.ink, C.ink, 0.08);
  T(s, [
    { text: "Problem statement   ", options: { bold: true, color: C.sea } },
    { text: "There is no offline, low-cost diagnostic aid that tolerates missing inputs and helps frontline workers tell pneumonia, COPD and other respiratory abnormalities apart from normal findings." },
  ], { x: X0 + 0.35, y: 1.85, w: XW - 0.7, h: 1.0, fontSize: 17, color: C.white, valign: "middle" });
  const rq = [
    ["RQ1", "Can ternary-weight encoders preserve diagnostic accuracy on clinical audio, chest radiographs and structured clinical data?"],
    ["RQ2", "How should such encoders be fused when they are trained on separate datasets and inputs are missing at test time?"],
  ];
  const cw = 5.9;
  for (let i = 0; i < 2; i++) {
    const x = X0 + i * (cw + 0.333);
    shadowBox(s, x, 3.2, cw, 1.4, C.tint);
    T(s, rq[i][0], { x: x + 0.3, y: 3.35, w: 1.0, h: 1.1, fontSize: 30, bold: true, color: C.teal, valign: "middle" });
    T(s, rq[i][1], { x: x + 1.35, y: 3.35, w: cw - 1.65, h: 1.1, fontSize: 15, color: C.text, valign: "middle" });
  }
  const scope = [
    { head: "In scope", icon: "LuCheck", color: C.teal, items: ["4 classes: normal, pneumonia, COPD, other", "3 inputs: audio, chest X-ray, checklist", "Offline inference on a CPU-only laptop", "Structured outputs only"] },
    { head: "Out of scope", icon: "LuBan", color: C.grey, items: ["Microcontrollers under 2 MB RAM", "Free-text diagnosis or advice", "New patient data or clinical trials", "Replacing the clinician"] },
  ];
  for (let i = 0; i < 2; i++) {
    const x = X0 + i * (cw + 0.333), sc = scope[i];
    await iconCircle(s, sc.icon, x, 4.9, 0.42, sc.color);
    T(s, sc.head, { x: x + 0.55, y: 4.9, w: 3, h: 0.42, fontSize: 16, bold: true, color: sc.color === C.grey ? C.muted : C.teal, valign: "middle" });
    T(s, sc.items.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < sc.items.length - 1 } })),
      { x: x + 0.1, y: 5.45, w: cw - 0.2, h: 1.35, fontSize: 14, color: C.text, paraSpaceAfter: 3 });
  }
}

async function s05() {
  const s = contentSlide("04  Literature review", "What exists, and what is still missing", HASSAAN, 1.0,
    "This table summarises the related work. Lung sound models such as Patch-Mix with the Audio Spectrogram Transformer, radiograph models such as CheXNet, and clinical language models such as Bio_ClinicalBERT and Meerkat work on clinical data, but they are full precision and single-modality. ViT-1.58b and BitNet b1.58 show that ternary weights work, but on general benchmarks. BitMedViT brings ternary weights to medical images on an edge device, but only for images. Missing-modality methods handle absent inputs but assume full-precision models. To our knowledge, no prior work combines all five properties, which is the gap Ternary-Diagnostic fills.");
  const Y = "●", N = "○";
  const rows = [
    ["Patch-Mix + AST (lung sounds)", Y, N, N, N, N],
    ["CheXNet (chest X-ray)", Y, N, N, N, N],
    ["Bio_ClinicalBERT, Meerkat (clinical text)", Y, N, N, N, N],
    ["ViT-1.58b (natural images)", N, Y, N, N, N],
    ["BitNet b1.58 + bitnet.cpp (language)", N, Y, N, N, Y],
    ["BitMedViT (medical images)", Y, Y, N, N, Y],
    ["Missing-modality methods", Y, N, Y, Y, N],
    ["Ternary-Diagnostic (ours)", Y, Y, Y, Y, Y],
  ];
  const head = ["Work", "Clinical data", "Ternary weights", "Multimodal", "Missing inputs", "Runs on edge hardware"];
  const hdr = head.map((h, i) => ({ text: h, options: { bold: true, color: C.white, fill: { color: C.ink }, align: i ? "center" : "left", fontSize: 14 } }));
  const body = rows.map((r, ri) => r.map((v, i) => {
    const ours = ri === rows.length - 1;
    return { text: v, options: {
      align: i ? "center" : "left", bold: ours || (i && v === Y), fontSize: i ? 18 : 14,
      color: i ? (v === Y ? C.teal : C.faint) : (ours ? C.teal : C.text),
      fill: { color: ours ? "DDF0EC" : (ri % 2 ? C.white : "F6FAF9") },
    } };
  }));
  s.addTable([hdr].concat(body), {
    x: X0, y: 1.75, w: XW, colW: [4.35, 1.5, 1.6, 1.45, 1.55, 1.683], rowH: 0.52,
    fontFace: FONT, valign: "middle", border: { type: "solid", pt: 0.5, color: C.line }, margin: [0, 0.12, 0, 0.12],
  });
  T(s, "●  addressed      ○  not addressed", { x: X0, y: 6.55, w: 5, h: 0.3, fontSize: 12, color: C.muted });
  T(s, "Bae et al. 2023; Rajpurkar et al. 2017; Alsentzer et al. 2019; Kim et al. 2025; Yuan et al. 2024; Ma et al. 2024; Wang et al. 2024; Walczak et al. 2025; Wu et al. 2024",
    { x: 5.2, y: 6.55, w: 7.533, h: 0.45, fontSize: 9.5, color: C.muted, italic: true, align: "right" });
}

async function s06() {
  const s = contentSlide("05  Proposed solution", "One offline system that uses whatever is available", FURQAN, 1.0,
    "Our solution is one offline application. The health worker gives it whatever is available: a stethoscope recording, a chest X-ray if one exists, and a short checklist of vital signs and symptoms. The model, estimated at about 3.5 MB, runs on a CPU-only laptop and returns probabilities for normal, pneumonia, COPD and other respiratory abnormality, a confidence score, the prediction of each input on its own, and a warning if the inputs disagree. Its value comes from four properties: it is offline and private, more than ten times smaller than its full-precision version, it works with missing inputs, and it shows the evidence behind each result.");
  const inputs = [["LuAudioWaveform", "Stethoscope recording", C.audio], ["LuScanLine", "Chest X-ray, if available", C.image], ["LuClipboardList", "Clinical checklist", C.textb]];
  for (let i = 0; i < 3; i++) {
    const y = 1.85 + i * 0.86;
    box(s, X0, y, 3.45, 0.7, C.tint, C.line, 0.08);
    await iconCircle(s, inputs[i][0], X0 + 0.12, y + 0.1, 0.5, inputs[i][2]);
    T(s, inputs[i][1], { x: X0 + 0.75, y: y + 0.05, w: 2.6, h: 0.6, fontSize: 14.5, color: C.text, valign: "middle", bold: true });
  }
  arrow(s, 4.2, 2.95, 0.55, 0, C.teal);
  box(s, 4.9, 1.85, 3.55, 2.42, C.ink, C.ink, 0.1);
  await iconCircle(s, "LuLaptop", 6.27, 2.02, 0.8, C.teal);
  T(s, "Ternary-Diagnostic", { x: 5.0, y: 2.92, w: 3.35, h: 0.45, fontSize: 20, bold: true, color: C.white, align: "center" });
  T(s, "about 3.5 MB  ·  CPU-only  ·  offline", { x: 5.0, y: 3.38, w: 3.35, h: 0.35, fontSize: 13, color: C.mint, align: "center" });
  T(s, "runs on an ordinary laptop", { x: 5.0, y: 3.72, w: 3.35, h: 0.35, fontSize: 12, color: C.mint, align: "center", italic: true });
  arrow(s, 8.6, 2.95, 0.55, 0, C.teal);
  shadowBox(s, 9.3, 1.85, 3.433, 2.42, C.white);
  T(s, "Output", { x: 9.55, y: 1.95, w: 3, h: 0.4, fontSize: 16, bold: true, color: C.teal });
  const outs = ["Probabilities: normal, pneumonia, COPD, other", "Confidence score", "Prediction of each input", "Conflict warning"];
  T(s, outs.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < outs.length - 1 } })),
    { x: 9.5, y: 2.4, w: 3.1, h: 1.75, fontSize: 13.5, color: C.text, paraSpaceAfter: 4 });
  const vals = [["LuShieldCheck", "Offline and private", "no patient data leaves the clinic"], ["LuShrink", "Over 10× smaller", "than the same model in 32-bit floating point"],
    ["LuPuzzle", "Handles missing inputs", "any of the seven input combinations"], ["LuEye", "Shows its evidence", "per-input predictions, not a single label"]];
  const vw = 2.83, vg = 0.268;
  for (let i = 0; i < 4; i++) {
    const x = X0 + i * (vw + vg);
    shadowBox(s, x, 4.65, vw, 2.1, C.tint);
    await iconCircle(s, vals[i][0], x + 0.25, 4.85, 0.55, C.sea);
    T(s, vals[i][1], { x: x + 0.25, y: 5.5, w: vw - 0.5, h: 0.4, fontSize: 15.5, bold: true, color: C.ink });
    T(s, vals[i][2], { x: x + 0.25, y: 5.92, w: vw - 0.5, h: 0.65, fontSize: 12.5, color: C.muted });
  }
}

async function s07() {
  const s = contentSlide("06  System architecture", "Three ternary encoders, one availability-aware fusion", FURQAN, 1.5,
    "Here is the architecture. Each input has its own encoder, and every encoder uses ternary weights with 8-bit activations. The audio encoder works on the raw waveform with SincNet, a ternary 1D CNN and bidirectional Mamba-3 blocks. The image encoder is a ternary vision transformer. The text encoder is a six-layer ternary transformer. Each one produces a 256-dimensional embedding. The integration layer projects these embeddings into one shared space, checks which inputs are present, scores how reliable each one is, and fuses them with reliability weights. The prediction head then gives the four-class result, confidence, per-input evidence and a conflict warning.");
  const colX = [0.95, 4.9, 8.85], colW = 3.55;
  const br = [
    { in: "Stethoscope audio", icon: "LuAudioWaveform", color: C.audio, name: "Audio encoder", d: "SincNet  →  ternary 1D CNN\n→  Mamba-3 (bidirectional)\n→  attentive pooling" },
    { in: "Chest X-ray", icon: "LuScanLine", color: C.image, name: "Image encoder", d: "16 × 16 patches  →  ternary ViT\n(8 blocks, 192-D, 3 heads)\n→  CLS token" },
    { in: "Clinical checklist", icon: "LuClipboardList", color: C.textb, name: "Text encoder", d: "32-token tokenizer  →  6-layer\nternary transformer (256-D)\n→  mean pooling" },
  ];
  for (let i = 0; i < 3; i++) {
    const x = colX[i], b = br[i];
    box(s, x, 1.72, colW, 0.55, b.color, b.color, 0.08);
    s.addImage({ data: await icon(b.icon, C.white), x: x + 0.18, y: 1.8, w: 0.38, h: 0.38 });
    T(s, b.in, { x: x + 0.65, y: 1.72, w: colW - 0.8, h: 0.55, fontSize: 15, bold: true, color: C.white, valign: "middle" });
    arrow(s, x + colW / 2, 2.29, 0, 0.3, b.color);
    shadowBox(s, x, 2.62, colW, 1.5, C.tint);
    T(s, b.name, { x: x + 0.2, y: 2.7, w: colW - 1.3, h: 0.38, fontSize: 15, bold: true, color: b.color });
    box(s, x + colW - 1.08, 2.74, 0.9, 0.3, C.white, b.color, 0.06);
    T(s, "W1.58A8", { x: x + colW - 1.08, y: 2.74, w: 0.9, h: 0.3, fontSize: 10.5, bold: true, color: b.color, align: "center", valign: "middle" });
    T(s, b.d, { x: x + 0.2, y: 3.1, w: colW - 0.4, h: 0.95, fontSize: 12.5, color: C.text });
    arrow(s, x + colW / 2, 4.14, 0, 0.36, b.color);
    T(s, "256-D", { x: x + colW / 2 + 0.1, y: 4.16, w: 0.8, h: 0.3, fontSize: 11, bold: true, color: b.color });
  }
  box(s, 0.95, 4.55, 11.45, 1.3, C.ink, C.ink, 0.1);
  T(s, "MULTIMODAL INTEGRATION LAYER", { x: 1.2, y: 4.62, w: 5, h: 0.28, fontSize: 11, bold: true, color: C.sea, charSpacing: 2 });
  const steps = ["Projectors and shared 256-D semantic space", "Availability mask and reliability estimation", "Reliability-weighted set fusion"];
  const sw = 3.35;
  for (let i = 0; i < 3; i++) {
    const x = 1.2 + i * (sw + 0.45);
    box(s, x, 4.98, sw, 0.72, "164248", "2C5A60", 0.08);
    T(s, steps[i], { x: x + 0.12, y: 4.98, w: sw - 0.24, h: 0.72, fontSize: 13.5, color: C.white, align: "center", valign: "middle", bold: true });
    if (i < 2) arrow(s, x + sw + 0.05, 5.34, 0.35, 0, C.sea);
  }
  arrow(s, 6.675, 5.87, 0, 0.3, C.teal);
  box(s, 0.95, 6.2, 11.45, 0.62, C.teal, C.teal, 0.08);
  T(s, [
    { text: "Prediction head:  ", options: { bold: true } },
    { text: "4-class probabilities  ·  confidence  ·  per-input evidence  ·  conflict warning" },
  ], { x: 1.2, y: 6.2, w: 11, h: 0.62, fontSize: 15, color: C.white, valign: "middle", align: "center" });
}

async function s08() {
  const s = contentSlide("07  Core technique", "How ternary weights remove multiplications", FURQAN, 1.0,
    "The key idea is the 1.58-bit scheme from BitNet b1.58. Each weight matrix is divided by its mean absolute value and rounded to minus one, zero or plus one, as shown on the left with a small example. Activations are stored as 8-bit integers. Multiplying by plus one or minus one is just adding or subtracting, and zero means skipping, so matrix products need no floating-point multiplications. We train with the straight-through estimator and keep a full-precision copy of the weights during training only. After training each weight takes 2 bits. The BitNet authors estimate a 71.4-fold reduction in matrix-multiplication energy, and bitnet.cpp reports 1.37 to 6.17 times faster CPU inference.");
  const Wm = [[0.42, -0.07, -0.61, 0.15], [-0.33, 0.58, 0.04, -0.22], [0.09, -0.49, 0.27, 0.71], [-0.12, 0.36, -0.55, 0.02]];
  const gamma = Wm.flat().reduce((a, v) => a + Math.abs(v), 0) / 16;
  const Tm = Wm.map(r => r.map(v => Math.max(-1, Math.min(1, Math.round(v / gamma)))));
  const cell = 0.56, gap = 0.06, mx = X0 + 0.25, my = 2.3;
  shadowBox(s, X0, 1.75, 6.75, 5.0, C.tint);
  T(s, "32-bit weights", { x: mx, y: 1.88, w: 2.6, h: 0.35, fontSize: 14, bold: true, color: C.muted });
  T(s, "ternary weights", { x: mx + 3.95, y: 1.88, w: 2.4, h: 0.35, fontSize: 14, bold: true, color: C.teal });
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    const x1 = mx + c * (cell + gap), y1 = my + r * (cell + gap);
    box(s, x1, y1, cell, cell, C.white, C.line, 0.05);
    T(s, Wm[r][c].toFixed(2).replace("-", "−"), { x: x1, y: y1, w: cell, h: cell, fontSize: 11.5, color: C.text, align: "center", valign: "middle" });
    const v = Tm[r][c], x2 = mx + 3.95 + c * (cell + gap);
    const fill = v === 1 ? C.sea : v === -1 ? C.amber : "E3ECEB";
    box(s, x2, y1, cell, cell, fill, fill, 0.05);
    T(s, v === 1 ? "+1" : v === -1 ? "−1" : "0", { x: x2, y: y1, w: cell, h: cell, fontSize: 14, bold: true, color: v === 0 ? C.muted : C.white, align: "center", valign: "middle" });
  }
  arrow(s, mx + 2.62, my + 1.2, 1.05, 0, C.teal);
  T(s, `÷ γ = ${gamma.toFixed(2)}\nround, clip`, { x: mx + 2.55, y: my + 1.32, w: 1.25, h: 0.6, fontSize: 11, color: C.teal, align: "center" });
  T(s, [
    { text: "γ = mean |W|,   W̃ = RoundClip(W / γ, −1, 1)", options: { bold: true, breakLine: true } },
    { text: "activations: 8-bit integers,   training: straight-through estimator" },
  ], { x: mx, y: 4.85, w: 6.3, h: 0.75, fontSize: 14, color: C.ink, paraSpaceAfter: 4 });
  const ops = [["+1", "add", C.sea], ["−1", "subtract", C.amber], ["0", "skip", C.grey]];
  for (let i = 0; i < 3; i++) {
    const x = mx + i * 2.1;
    box(s, x, 5.85, 1.9, 0.62, C.white, C.line, 0.08);
    T(s, [{ text: ops[i][0] + "  ", options: { bold: true, color: ops[i][2] } }, { text: "→  " + ops[i][1] }],
      { x, y: 5.85, w: 1.9, h: 0.62, fontSize: 15, color: C.text, align: "center", valign: "middle" });
  }
  const stats = [["2 bits", "per weight after training, the packed format used by bitnet.cpp", "LuHardDrive"],
    ["71.4×", "lower matrix-multiplication energy, estimated by the BitNet b1.58 authors (7 nm)", "LuZap"],
    ["1.37–6.17×", "faster CPU inference reported for bitnet.cpp on ARM and x86", "LuGauge"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.75 + i * 1.72;
    shadowBox(s, 7.65, y, 5.083, 1.55, C.white);
    await iconCircle(s, stats[i][2], 7.9, y + 0.45, 0.62, C.teal);
    T(s, stats[i][0], { x: 8.75, y: y + 0.15, w: 3.8, h: 0.62, fontSize: 30, bold: true, color: C.teal, valign: "middle" });
    T(s, stats[i][1], { x: 8.75, y: y + 0.8, w: 3.8, h: 0.65, fontSize: 12.5, color: C.text });
  }
}

async function pipelineSlide(s, steps, color, y) {
  const n = steps.length, gap = 0.36, bw = (XW - gap * (n - 1)) / n, h = 1.55;
  for (let i = 0; i < n; i++) {
    const x = X0 + i * (bw + gap), last = i === n - 1;
    if (last) box(s, x, y, bw, h, color, color, 0.1); else shadowBox(s, x, y, bw, h, C.tint);
    T(s, String(i + 1), { x: x + 0.18, y: y + 0.14, w: 0.4, h: 0.3, fontSize: 12, bold: true, color: last ? C.white : color });
    T(s, steps[i][0], { x: x + 0.18, y: y + 0.42, w: bw - 0.36, h: 0.45, fontSize: 16, bold: true, color: last ? C.white : color });
    T(s, steps[i][1], { x: x + 0.18, y: y + 0.88, w: bw - 0.36, h: 0.6, fontSize: 12.5, color: last ? C.white : C.text });
    if (!last) arrow(s, x + bw + 0.04, y + h / 2, gap - 0.08, 0, C.grey);
  }
}

async function infoCard(s, x, y, w, h, iconName, color, head, lines, fs) {
  shadowBox(s, x, y, w, h, C.white);
  await iconCircle(s, iconName, x + 0.28, y + 0.28, 0.55, color);
  T(s, head, { x: x + 1.0, y: y + 0.28, w: w - 1.25, h: 0.55, fontSize: 17, bold: true, color: C.ink, valign: "middle" });
  T(s, lines.map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < lines.length - 1 } })),
    { x: x + 0.3, y: y + 1.0, w: w - 0.55, h: h - 1.15, fontSize: fs || 13.5, color: C.text, paraSpaceAfter: 5 });
}

async function s09() {
  const s = contentSlide("08  Audio branch", "Audio encoder: straight from the raw waveform", FURQAN, 1.0,
    "The audio branch is my module. We do not convert audio to a spectrogram, because fixed spectrogram windows can blur very short events such as crackles. Recordings are resampled to 16 kHz and cut into 5-second windows. A SincNet layer learns 80 band-pass filters directly from the waveform, three ternary residual convolution blocks detect short events, four bidirectional Mamba-3 blocks model the breathing cycle, and attentive statistical pooling gives the 256-dimensional audio embedding. We train on ICBHI 2017, with 920 recordings from 126 subjects, and the KAUH dataset from 112 adults.");
  await pipelineSlide(s, [["Raw audio", "16 kHz, 5-second windows"], ["SincNet", "80 learnable band-pass filters"],
    ["Ternary 1D CNN", "3 residual blocks for short events such as crackles"], ["Mamba-3", "4 bidirectional state-space blocks"],
    ["Audio embedding", "attentive statistical pooling to 256-D"]], C.audio, 1.8);
  await infoCard(s, X0, 3.75, 5.95, 3.0, "LuWaves", C.audio, "Why not a spectrogram?", [
    "Fixed spectrogram windows can blur very short events such as crackles",
    "SincNet learns its filter cut-offs from the waveform, two parameters per filter",
    "SincNet cut-offs and state-space recurrence stay at higher precision"]);
  await infoCard(s, X0 + 6.183, 3.75, 5.95, 3.0, "LuDatabase", C.audio, "Data and baselines", [
    "ICBHI 2017: 920 recordings, 126 subjects",
    "KAUH: recordings from 112 adults",
    "Baselines: log-Mel with ResNet-18; published AST and Patch-Mix (ICBHI score 62.37%)"]);
}

async function s10() {
  const s = contentSlide("09  Chest X-ray branch", "Image encoder: a compact ternary vision transformer", HASSAAN, 1.0,
    "The chest X-ray branch is my module. Radiographs are standardised with CLAHE and resized to 224 by 224 pixels, then split into 196 patches of 16 by 16 pixels. A vision transformer with 8 blocks, 192 dimensions and 3 attention heads processes them, with ternary weights in the attention and MLP layers as in ViT-1.58b. The class token is projected to the 256-dimensional image embedding. The student is trained by distillation from a full-precision teacher pre-trained on ChestX-ray14, following BitMedViT. We use NIH ChestX-ray14 with 112,120 images and the paediatric dataset of Kermany et al. with 5,856 images, and we compare against ResNet-18 and DenseNet-121.");
  await pipelineSlide(s, [["Radiograph", "CLAHE, 224 × 224 grayscale"], ["Patches", "16 × 16 pixels, 196 tokens"],
    ["Ternary ViT", "8 blocks, 192-D, 3 heads"], ["Image embedding", "CLS token projected to 256-D"]], C.image, 1.8);
  await infoCard(s, X0, 3.75, 5.95, 3.0, "LuGraduationCap", C.image, "Training", [
    "Distillation from a full-precision teacher pre-trained on ChestX-ray14, as in BitMedViT",
    "Ternary attention and MLP weights as in ViT-1.58b",
    "Normalisation, softmax and residuals stay at higher precision"]);
  await infoCard(s, X0 + 6.183, 3.75, 5.95, 3.0, "LuDatabase", C.image, "Data and baselines", [
    "NIH ChestX-ray14: 112,120 images, 30,805 patients",
    "Paediatric CXR (Kermany et al.): 5,856 images",
    "Baselines: full-precision ResNet-18 and DenseNet-121"]);
}

async function s11() {
  const s = contentSlide("10  Clinical text branch", "Text encoder: a checklist, not a long note", AHMED, 1.0,
    "The clinical text branch is my module. A health worker at a BHU records vital signs and a few symptoms, not a long note, so our input is a structured checklist. The tokenizer turns each record into at most 16 tokens from a 32-token vocabulary covering age group, sex, banded vital signs and key complaints. The variables follow WHO IMCI and TIMCI, with adult thresholds because our training data, MIMIC-IV-ED, contains adult emergency visits. A six-layer ternary transformer with 256 dimensions and mean pooling produces the text embedding. It is distilled from Bio_ClinicalBERT, which has about 110 million parameters, into a student with 3.16 million parameters, about 789 KB.");
  await pipelineSlide(s, [["Checklist", "age, sex, vital signs, complaints"], ["Tokenizer", "32-token vocabulary, up to 16 tokens"],
    ["INT8 embedding", "256-D vectors, 8 KB table"], ["Transformer", "6 ternary layers, 256-D, 4 heads"],
    ["Text embedding", "mean pooling to 256-D"]], C.textb, 1.8);
  shadowBox(s, X0, 3.75, 7.1, 3.0, C.white);
  T(s, "Knowledge distillation", { x: X0 + 0.3, y: 3.9, w: 5, h: 0.45, fontSize: 17, bold: true, color: C.ink });
  box(s, X0 + 0.3, 4.5, 2.6, 1.5, C.tint, C.line, 0.08);
  T(s, [{ text: "Teacher", options: { bold: true, color: C.muted, breakLine: true } }, { text: "Bio_ClinicalBERT", options: { bold: true, breakLine: true } },
    { text: "110M parameters, ~440 MB", options: { fontSize: 12.5 } }], { x: X0 + 0.45, y: 4.55, w: 2.35, h: 1.4, fontSize: 14.5, color: C.text, valign: "middle" });
  arrow(s, X0 + 3.0, 5.25, 1.05, 0, C.textb);
  T(s, "soft labels +\nlayer matching", { x: X0 + 2.9, y: 5.35, w: 1.3, h: 0.55, fontSize: 10.5, color: C.textb, align: "center" });
  box(s, X0 + 4.2, 4.5, 2.6, 1.5, C.textb, C.textb, 0.08);
  T(s, [{ text: "Student", options: { bold: true, color: "FBE3D3", breakLine: true } }, { text: "Ternary transformer", options: { bold: true, breakLine: true } },
    { text: "3.16M parameters, ~789 KB", options: { fontSize: 12.5 } }], { x: X0 + 4.35, y: 4.55, w: 2.35, h: 1.4, fontSize: 14.5, color: C.white, valign: "middle" });
  T(s, "The teacher is used only during training.", { x: X0 + 0.3, y: 6.2, w: 6.5, h: 0.35, fontSize: 12, color: C.muted, italic: true });
  await infoCard(s, X0 + 7.35, 3.75, 4.783, 3.0, "LuDatabase", C.textb, "Data", [
    "MIMIC-IV-ED: over 400,000 emergency visits",
    "PhysioNet credentialing; open demo subset first",
    "Variables follow WHO IMCI and TIMCI, with adult thresholds"], 13);
}

async function s12() {
  const s = contentSlide("11  Missing inputs", "Works with any of the seven input combinations", FURQAN, 1.0,
    "In a rural clinic, inputs are often missing, so the system must work with any of the seven combinations shown here. An availability mask records which inputs are present, and missing inputs are simply left out, never replaced by zeros. A small reliability head scores each input from its embedding, its uncertainty and simple quality checks, and the fused embedding is the reliability-weighted average. As a safety net, the calibrated prediction of each branch is also used, and a warning is raised when branches disagree. Because our datasets come from different patients, fusion is trained on class-consistent pseudo-sets, and we will state this limitation with every fused result.");
  const M = [["A", C.audio, "Audio"], ["X", C.image, "X-ray"], ["T", C.textb, "Text"]];
  const combos = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]];
  const tw = 1.85, th = 1.45, gx = 0.2, gy = 0.22;
  for (let k = 0; k < combos.length; k++) {
    const row = k < 3 ? 0 : k < 6 ? 1 : 2, col = k < 3 ? k : k < 6 ? k - 3 : 0;
    const w = row === 2 ? tw * 3 + gx * 2 : tw;
    const x = X0 + col * (tw + gx), y = 1.8 + row * (th + gy);
    shadowBox(s, x, y, w, th, row === 2 ? "DDF0EC" : C.tint);
    const present = combos[k], dots = 0.34, span = present.length * dots + (present.length - 1) * 0.1;
    let dx = x + (w - span) / 2;
    for (const m of present) {
      s.addShape(pres.shapes.OVAL, { x: dx, y: y + 0.3, w: dots, h: dots, fill: { color: M[m][1] }, line: { color: M[m][1], width: 0.5 } });
      T(s, M[m][0], { x: dx, y: y + 0.3, w: dots, h: dots, fontSize: 11, bold: true, color: C.white, align: "center", valign: "middle" });
      dx += dots + 0.1;
    }
    T(s, present.map(m => M[m][2]).join(" + "), { x: x + 0.1, y: y + 0.82, w: w - 0.2, h: 0.4, fontSize: 14, bold: true, color: C.ink, align: "center" });
  }
  const steps = [["LuListChecks", "Availability mask", "Missing inputs are left out, never replaced by zeros"],
    ["LuScale", "Reliability weighting", "Each input is scored from its embedding, uncertainty and quality; the fused embedding is the weighted average"],
    ["LuShieldAlert", "Safety net", "Calibrated branch predictions are combined, and a warning is raised when branches disagree"]];
  for (let i = 0; i < 3; i++) {
    const y = 1.8 + i * 1.32;
    await iconCircle(s, steps[i][0], 7.0, y + 0.08, 0.62, C.teal);
    T(s, steps[i][1], { x: 7.85, y, w: 4.88, h: 0.4, fontSize: 17, bold: true, color: C.ink });
    T(s, steps[i][2], { x: 7.85, y: y + 0.42, w: 4.88, h: 0.8, fontSize: 13.5, color: C.text });
  }
  box(s, 7.0, 5.85, 5.733, 0.85, "FFF4E8", "F3D2AE", 0.08);
  T(s, [{ text: "Limitation: ", options: { bold: true, color: "9A5A1E" } },
    { text: "our datasets do not share patients, so fusion is trained on class-consistent pseudo-sets. This is stated with every fused result." }],
    { x: 7.2, y: 5.88, w: 5.35, h: 0.8, fontSize: 12.5, color: C.text, valign: "middle" });
}

async function s13() {
  const s = contentSlide("12  Data", "Public datasets and one shared label set", HASSAAN, 0.75,
    "All our data comes from public, de-identified datasets, so no new patient data is collected. For audio we use ICBHI 2017 and KAUH, for radiographs ChestX-ray14 and the paediatric dataset, and for clinical data MIMIC-IV-ED, which requires PhysioNet credentialing; we will use its open demo subset until access is granted. Since each dataset labels patients differently, we map every label to four shared classes: normal, pneumonia, COPD and other respiratory abnormality. All splits are made at patient level.");
  const ds = [
    ["Audio", C.audio, "LuAudioWaveform", "ICBHI 2017", "920 recordings\n126 subjects", "Open download"],
    ["Audio", C.audio, "LuAudioWaveform", "KAUH", "Recordings from\n112 adults", "Open (Mendeley)"],
    ["X-ray", C.image, "LuScanLine", "ChestX-ray14", "112,120 images\n30,805 patients", "Open download"],
    ["X-ray", C.image, "LuScanLine", "Paediatric CXR", "5,856 images\nKermany et al.", "Open download"],
    ["Clinical", C.textb, "LuClipboardList", "MIMIC-IV-ED", "400,000+ visits\ntriage vitals, ICD codes", "Credentialed"],
  ];
  const cw = 2.25, g = (XW - 5 * cw) / 4;
  for (let i = 0; i < 5; i++) {
    const x = X0 + i * (cw + g), d = ds[i];
    shadowBox(s, x, 1.8, cw, 2.85, C.white);
    await iconCircle(s, d[2], x + 0.25, 2.02, 0.55, d[1]);
    T(s, d[0].toUpperCase(), { x: x + 0.9, y: 2.02, w: cw - 1.0, h: 0.55, fontSize: 11, bold: true, color: d[1], valign: "middle", charSpacing: 1 });
    T(s, d[3], { x: x + 0.25, y: 2.75, w: cw - 0.4, h: 0.45, fontSize: 17, bold: true, color: C.ink });
    T(s, d[4], { x: x + 0.25, y: 3.2, w: cw - 0.4, h: 0.8, fontSize: 13, color: C.text });
    T(s, d[5], { x: x + 0.25, y: 4.1, w: cw - 0.4, h: 0.35, fontSize: 11.5, color: C.muted, italic: true });
  }
  T(s, "Every label is mapped to four shared classes", { x: X0, y: 4.95, w: 8, h: 0.42, fontSize: 17, bold: true, color: C.ink });
  const cls = ["Normal", "Pneumonia", "COPD", "Other respiratory"];
  const kw = 2.9, kg = (XW - 4 * kw) / 3;
  for (let i = 0; i < 4; i++) {
    const x = X0 + i * (kw + kg);
    box(s, x, 5.5, kw, 0.72, i === 0 ? C.tint : C.ink, i === 0 ? C.line : C.ink, 0.36);
    T(s, `${i}  ·  ${cls[i]}`, { x, y: 5.5, w: kw, h: 0.72, fontSize: 16, bold: true, color: i === 0 ? C.teal : C.white, align: "center", valign: "middle" });
  }
  T(s, "All datasets are public and de-identified; splits are made at patient level; results are reported per dataset.",
    { x: X0, y: 6.4, w: XW, h: 0.35, fontSize: 12.5, color: C.muted, italic: true });
}

async function s14() {
  const s = contentSlide("13  Baselines", "What we compare against", HASSAAN, 0.75,
    "We compare against strong baselines on the same patient-level splits. For precision, the same architecture in full precision and with standard 8-bit post-training quantization. For audio, a log-Mel spectrogram with ResNet-18 and the published AST and Patch-Mix results. For radiographs, ResNet-18 and DenseNet-121. For clinical data, fine-tuned Bio_ClinicalBERT and XGBoost. For fusion, concatenation with zero imputation and simple averaging of the available predictions.");
  const rows = [
    ["LuBinary", C.ink, "Precision", "The same architecture in 32-bit floating point, and 8-bit post-training quantization", "cost of ternary quantization"],
    ["LuAudioWaveform", C.audio, "Audio", "Log-Mel spectrogram with ResNet-18; published AST and Patch-Mix results", "raw waveform vs spectrograms"],
    ["LuScanLine", C.image, "Chest X-ray", "Full-precision ResNet-18 and DenseNet-121", "ternary ViT vs standard CNNs"],
    ["LuClipboardList", C.textb, "Clinical data", "Fine-tuned Bio_ClinicalBERT; XGBoost on the same triage fields", "vs a large model and a tabular method"],
    ["LuPuzzle", C.teal, "Fusion", "Concatenation with zero imputation; averaging of available predictions", "vs common missing-data strategies"],
  ];
  T(s, "All baselines use the same patient-level splits as our model.", { x: X0, y: 1.5, w: 8, h: 0.3, fontSize: 13, color: C.muted, italic: true });
  for (let i = 0; i < rows.length; i++) {
    const y = 1.9 + i * 0.98, r = rows[i];
    shadowBox(s, X0, y, XW, 0.84, i % 2 ? C.white : C.tint);
    await iconCircle(s, r[0], X0 + 0.2, y + 0.14, 0.56, r[1]);
    T(s, r[2], { x: X0 + 0.95, y, w: 1.9, h: 0.84, fontSize: 16, bold: true, color: C.ink, valign: "middle" });
    T(s, r[3], { x: X0 + 2.9, y, w: 5.9, h: 0.84, fontSize: 14, color: C.text, valign: "middle" });
    T(s, r[4], { x: X0 + 8.95, y, w: 3.0, h: 0.84, fontSize: 12.5, color: C.teal, valign: "middle", italic: true, bold: true });
  }
}

async function s15() {
  const s = contentSlide("14  Measurable targets", "Success is defined by thresholds, set in advance", AHMED, 1.0,
    "These are our measurable targets. The deployable model must be under 4 MB and at least ten times smaller than its full-precision version; from the layer sizes we estimate 3.51 MB against 40.06 MB. Macro-F1 of each branch may drop by at most 5 percentage points compared with its full-precision version, and pneumonia sensitivity by at most 3 points. The audio branch must stay within 5 points of its full-precision version on the ICBHI score. With missing inputs, the fused model must beat concatenation in all six incomplete combinations and never do worse than the best available branch. Finally, inference must take under 500 milliseconds per patient on a CPU-only laptop.");
  const tg = [["LuHardDrive", "Model size", "under 4 MB and at least 10× smaller than FP32"],
    ["LuActivity", "Accuracy", "macro-F1 drop of at most 5 points per branch"],
    ["LuHeartPulse", "Clinical safety", "pneumonia sensitivity drop of at most 3 points"],
    ["LuAudioWaveform", "Audio benchmark", "ICBHI score within 5 points of FP32"],
    ["LuPuzzle", "Missing inputs", "beat concatenation in all six incomplete combinations"],
    ["LuTimer", "Latency", "under 500 ms per patient on a CPU-only laptop"]];
  for (let i = 0; i < tg.length; i++) {
    const y = 1.78 + i * 0.83;
    await iconCircle(s, tg[i][0], X0, y + 0.08, 0.55, C.teal);
    T(s, tg[i][1], { x: X0 + 0.75, y: y + 0.02, w: 5.5, h: 0.35, fontSize: 15.5, bold: true, color: C.ink });
    T(s, tg[i][2], { x: X0 + 0.75, y: y + 0.36, w: 5.6, h: 0.35, fontSize: 13.5, color: C.text });
  }
  shadowBox(s, 7.05, 1.75, 5.683, 5.0, C.white);
  s.addChart(pres.charts.BAR, [
    { name: "32-bit floating point", labels: ["Audio", "Chest X-ray", "Clinical text", "Integration"], values: [9.56, 14.73, 12.64, 3.13] },
    { name: "Ternary (deployed)", labels: ["Audio", "Chest X-ray", "Clinical text", "Integration"], values: [0.88, 1.04, 0.81, 0.78] },
  ], {
    x: 7.2, y: 1.85, w: 5.4, h: 4.1, barDir: "col", barGrouping: "clustered", chartColors: [C.faint, C.teal],
    showTitle: true, title: "Estimated model size (MB)", titleFontSize: 14, titleColor: C.ink, titleFontFace: FONT,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: C.text, dataLabelFormatCode: "0.00",
    showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: FONT,
    catAxisLabelColor: C.text, catAxisLabelFontSize: 12, catAxisLabelFontFace: FONT,
    valAxisLabelColor: C.muted, valAxisLabelFontSize: 10, valGridLine: { color: "E6ECEC", size: 0.5 }, catGridLine: { style: "none" },
    valAxisMinVal: 0, valAxisMaxVal: 16, valAxisMajorUnit: 4, barGapWidthPct: 60,
  });
  T(s, [{ text: "Total:  ", options: { bold: true } }, { text: "40.06 MB  →  3.51 MB", options: { bold: true, color: C.teal } },
    { text: "  (about 11.4× smaller)" }], { x: 7.3, y: 6.05, w: 5.2, h: 0.5, fontSize: 15, color: C.text, align: "center", valign: "middle" });
}

async function s16() {
  const s = contentSlide("15  Feasibility", "Feasible with our resources, with risks planned for", FURQAN, 1.0,
    "The project is feasible with what we have: team laptops with GPUs for training, open-source tools such as PyTorch and Hugging Face Transformers, and free public datasets, with an estimated development cost of about PKR 20,000. Our main risks are small audio datasets, unstable ternary training, difficulty quantizing Mamba-3 and the lack of paired patient data; for each we have a mitigation, such as distillation from full-precision teachers and falling back to the original Mamba block. On ethics and AI compliance, we use only de-identified public data under its data use agreements, all processing stays on the device, the system is decision support only, and we report results per class and per dataset.");
  const cols = [
    ["LuCpu", C.teal, "Feasibility", ["Team laptops with GPUs for training; CPU-only laptop for deployment", "PyTorch, Hugging Face Transformers, Gradio or Streamlit, GitHub", "Free public datasets", "Development cost about PKR 20,000"]],
    ["LuTriangleAlert", C.amber, "Risks and mitigation", ["Small audio datasets: augmentation, KAUH, patient-level splits", "Unstable ternary training: distillation, gradual switch", "Mamba-3 hard to quantize: fall back to Mamba", "No paired patients: class-level alignment, unimodal fallback"]],
    ["LuShieldCheck", C.ink, "Ethics and AI compliance", ["De-identified public data under data use agreements", "All processing stays on the device", "Decision support only, reviewed by a health worker (WHO guidance)", "Per-class and per-dataset reporting"]],
  ];
  const cw = 3.85, g = (XW - 3 * cw) / 2;
  for (let i = 0; i < 3; i++) {
    await infoCard(s, X0 + i * (cw + g), 1.8, cw, 4.0, cols[i][0], cols[i][1], cols[i][2], cols[i][3], 15);
  }
  box(s, X0, 6.05, XW, 0.7, C.ink, C.ink, 0.08);
  T(s, [{ text: "Costing:  ", options: { bold: true, color: C.sea } },
    { text: "development about PKR 20,000   ·   one clinic unit PKR 173,000 – 286,000, or 63,000 – 126,000 with an existing computer (indicative)" }],
    { x: X0 + 0.3, y: 6.05, w: XW - 0.6, h: 0.7, fontSize: 14, color: C.white, valign: "middle" });
}

async function s17() {
  const s = contentSlide("16  Timeline", "A plan aligned with the FYDP stage gates", HASSAAN, 0.75,
    "Our schedule follows the four stage gates of the FYDP SOP. In Semester 7 we complete the proposal and data access, train the full-precision teachers and baselines, build the ternary encoders, and deliver the minimum viable solution with the SRS, SDS and test plan for G2. In Semester 8 we build the shared space and fusion module, run the evaluation and CPU benchmarks, demonstrate the system at the industrial evaluation in Week 12, and complete the final defense in Week 16. Progress is reported on TMS every 30 days.");
  const LX = X0, LW = 3.55, BX = 4.3, BW = 12.733 - 4.3, WEEKS = 33, pw = BW / WEEKS;
  const wx = wk => BX + wk * pw;
  box(s, wx(0), 1.75, 17 * pw - 0.04, 0.42, C.ink, C.ink, 0.06);
  T(s, "Semester 7  ·  FYDP-I", { x: wx(0), y: 1.75, w: 17 * pw, h: 0.42, fontSize: 13, bold: true, color: C.white, align: "center", valign: "middle" });
  box(s, wx(17) + 0.04, 1.75, 16 * pw - 0.04, 0.42, C.teal, C.teal, 0.06);
  T(s, "Semester 8  ·  FYDP-II", { x: wx(17), y: 1.75, w: 16 * pw, h: 0.42, fontSize: 13, bold: true, color: C.white, align: "center", valign: "middle" });
  const gates = [["G1", 3.5, "Proposal"], ["G2", 17, "MVS"], ["G3", 28.5, "Industry"], ["G4", 32.5, "Final"]];
  for (const [g, wk, lab] of gates) {
    s.addShape(pres.shapes.DIAMOND, { x: wx(wk) - 0.2, y: 2.3, w: 0.4, h: 0.4, fill: { color: C.amber }, line: { color: C.amber, width: 0.5 } });
    T(s, g, { x: wx(wk) - 0.4, y: 2.72, w: 0.8, h: 0.25, fontSize: 11, bold: true, color: C.ink, align: "center" });
    T(s, lab, { x: wx(wk) - 0.55, y: 2.94, w: 1.1, h: 0.22, fontSize: 9.5, color: C.muted, align: "center" });
  }
  const ms = [["M1", "Proposal, data access, label ontology", 0, 4], ["M2", "FP32 teachers, baselines, ternary encoders", 4, 12],
    ["M3", "MVS, SRS, SDS and test plan", 12, 17], ["M4", "Shared space, reliability heads, fusion", 17, 25],
    ["M5", "Evaluation, CPU benchmarks, offline app", 25, 28], ["M6", "Industry demonstration", 28, 29], ["M7", "Final report and reproducibility guide", 29, 33]];
  for (let i = 0; i < ms.length; i++) {
    const y = 3.3 + i * 0.5, m = ms[i];
    T(s, [{ text: m[0] + "  ", options: { bold: true, color: C.teal } }, { text: m[1] }], { x: LX, y, w: LW, h: 0.42, fontSize: 12.5, color: C.text, valign: "middle" });
    s.addShape(pres.shapes.LINE, { x: BX, y: y + 0.21, w: BW, h: 0, line: { color: "E6ECEC", width: 0.75 } });
    box(s, wx(m[2]) + 0.02, y + 0.06, (m[3] - m[2]) * pw - 0.04, 0.3, m[2] >= 17 ? C.teal : C.ink, m[2] >= 17 ? C.teal : C.ink, 0.06);
  }
  T(s, "Progress reports on TMS every 30 days", { x: 8.4, y: 1.0, w: 4.333, h: 0.3, fontSize: 12.5, color: C.muted, italic: true, align: "right" });
}

async function s18() {
  const s = contentSlide("17  Team and impact", "One branch each, shared integration", AHMED, 0.75,
    "Each of us owns one branch end to end: Hassaan the chest X-ray branch, Furqan the audio branch and I the clinical text branch. The label ontology, the shared space and fusion module, the offline application and the documentation are shared, and each of us reviews the other branches so the whole team understands the full code base. The project supports SDG 3 on good health, especially ending preventable child deaths, SDG 9 on innovation, and SDG 10 on reducing inequality in access to care.");
  const team = [
    [HASSAAN, "460233", "Chest X-ray branch", C.image, "LuScanLine", ["Radiograph preprocessing and CLAHE", "Full-precision teacher and ternary ViT", "ResNet-18 and DenseNet-121 baselines", "Image quality features for fusion"]],
    [FURQAN, "462974", "Audio branch", C.audio, "LuAudioWaveform", ["Waveform preprocessing and augmentation", "SincNet, ternary CNN and Mamba-3", "Spectrogram baselines, ICBHI score", "Audio quality features for fusion"]],
    [AHMED, "464503", "Clinical text branch", C.textb, "LuClipboardList", ["MIMIC-IV-ED cohort and tokenizer", "Bio_ClinicalBERT teacher, ternary student", "XGBoost and Bio_ClinicalBERT baselines", "Checklist completeness for fusion"]],
  ];
  const cw = 3.85, g = (XW - 3 * cw) / 2;
  for (let i = 0; i < 3; i++) {
    const x = X0 + i * (cw + g), t = team[i];
    shadowBox(s, x, 1.75, cw, 3.1, C.white);
    await iconCircle(s, t[4], x + 0.28, 1.97, 0.62, t[3]);
    T(s, t[0], { x: x + 1.05, y: 1.95, w: cw - 1.25, h: 0.4, fontSize: 15.5, bold: true, color: C.ink });
    T(s, `${t[1]}  ·  ${t[2]}`, { x: x + 1.05, y: 2.33, w: cw - 1.25, h: 0.32, fontSize: 12, color: t[3], bold: true });
    T(s, t[5].map((v, k) => ({ text: v, options: { bullet: true, breakLine: k < t[5].length - 1 } })),
      { x: x + 0.3, y: 2.9, w: cw - 0.55, h: 1.8, fontSize: 13.5, color: C.text, paraSpaceAfter: 5 });
  }
  box(s, X0, 5.0, XW, 0.55, C.tint, C.line, 0.08);
  T(s, [{ text: "Shared by all:  ", options: { bold: true, color: C.teal } },
    { text: "label ontology  ·  shared space and fusion  ·  offline application  ·  SRS, SDS and reports" }],
    { x: X0 + 0.3, y: 5.0, w: XW - 0.6, h: 0.55, fontSize: 13.5, color: C.text, valign: "middle" });
  const sdg = [["SDG 3", "Good health: earlier referral of child pneumonia"], ["SDG 9", "Innovation: low-bit AI without cloud servers"], ["SDG 10", "Reduced inequalities: diagnosis support in rural clinics"]];
  for (let i = 0; i < 3; i++) {
    const x = X0 + i * (cw + g);
    box(s, x, 5.8, cw, 0.95, C.ink, C.ink, 0.08);
    T(s, [{ text: sdg[i][0] + "   ", options: { bold: true, color: C.amber } }, { text: sdg[i][1] }],
      { x: x + 0.25, y: 5.8, w: cw - 0.5, h: 0.95, fontSize: 13, color: C.white, valign: "middle" });
  }
}

async function s19() {
  slideNo += 1;
  const s = pres.addSlide();
  s.background = { color: C.ink };
  ternaryGrid(s, 9.35, 0.95, 6, 6, 0.42, 0.2);
  T(s, "Thank you", { x: X0, y: 1.6, w: 8.4, h: 1.2, fontSize: 60, bold: true, color: C.white, valign: "middle" });
  T(s, "Ternary-weight multimodal triage on a laptop that a rural clinic can afford.", { x: X0, y: 2.9, w: 8.2, h: 0.9, fontSize: 22, color: C.mint });
  const pills = ["Offline and private", "About 3.5 MB", "Any available input"];
  for (let i = 0; i < 3; i++) {
    const x = X0 + i * 2.75;
    box(s, x, 4.2, 2.5, 0.6, "164248", C.sea, 0.3);
    T(s, pills[i], { x, y: 4.2, w: 2.5, h: 0.6, fontSize: 15, bold: true, color: C.white, align: "center", valign: "middle" });
  }
  T(s, "We welcome your questions.", { x: X0, y: 5.25, w: 8, h: 0.5, fontSize: 20, bold: true, color: C.sea });
  T(s, "Advisor: Muhammad Khuram Shahzad   ·   Co-Advisor: Syed Imran Ali", { x: X0, y: 6.35, w: 9, h: 0.35, fontSize: 13, color: C.mint });
  T(s, "Malik Muhammad Hassaan  ·  Furqan Ahmad Basra  ·  Ahmed Ibrahim   |   NUST SEECS  ·  2026", { x: X0, y: 6.72, w: 12, h: 0.35, fontSize: 12, color: C.mint });
  const notes = "To conclude, Ternary-Diagnostic brings ternary-weight multimodal triage to the kind of laptop a rural clinic can afford, works with whatever inputs are available, and keeps patient data on the device. Thank you for your time. We welcome your questions.";
  s.addNotes(notes);
  NOTES.push({ n: slideNo, title: "Conclusion and questions", presenter: AHMED, minutes: 0.5, notes });
}

(async () => {
  for (const f of [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14, s15, s16, s17, s18, s19]) await f();
  await pres.writeFile({ fileName: OUT });
  fs.writeFileSync(NOTES_OUT, JSON.stringify(NOTES, null, 2));
  const total = NOTES.reduce((a, n) => a + n.minutes, 0);
  console.log("saved", OUT, "| slides:", NOTES.length, "| planned minutes:", total);
})();
