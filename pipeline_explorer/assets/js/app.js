/* Pipeline Explorer: diagram, patient simulator, 1.58-bit internals, results and evidence. */
(function () {
  "use strict";
  const R = window.RESULTS, P = window.PIPE, C = window.Charts, M = window.Media, TD = window.TD;
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const h = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
  const CLASSES = ["Normal", "Pneumonia", "COPD", "Other respiratory"];
  const LANE = Object.fromEntries(P.LANES.map((l) => [l.id, l]));
  const pct = (v, d = 1) => `${(v * 100).toFixed(d)} %`;
  const state = { avail: { audio: true, image: true, text: true }, view: "plain" };
  const MODEL = TD.loadModel(window.TEXT_STUDENT);
  const VOCAB = window.TEXT_STUDENT.vocab;

  // ====================================================================== tabs
  const built = {};
  function go(page) {
    $$("#tabs button").forEach((b) => b.classList.toggle("on", b.dataset.page === page));
    $$(".page").forEach((p) => p.classList.toggle("on", p.id === "page-" + page));
    if (page !== "tour" && window.Tour) window.Tour.pause();
    if (!built[page]) { built[page] = true; ({ bits: buildBits, res: buildResults, evi: buildEvidence, tour: () => window.Tour.build() }[page] || (() => {}))(); }
    closeDrawer(); window.scrollTo({ top: 0, behavior: "smooth" });
    history.replaceState(null, "", "#" + page);
  }
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
  document.addEventListener("click", (e) => { const a = e.target.closest("[data-go]"); if (a) { e.preventDefault(); go(a.dataset.go); } });

  // ====================================================================== I. pipeline diagram
  const COLX = [40, 215, 390, 565, 740, 915], NW = 150, NH = 80, LANEY = { audio: 150, image: 348, text: 546 };
  const SHARED = { fuse: { x: 1098, y: 250, w: 146, h: 96 }, conflict: { x: 1098, y: 392, w: 146, h: 78 }, report: { x: 1268, y: 300, w: 120, h: 112 } };
  const LANE_NODES = { audio: ["a_in", "a_pre", "a_enc", "a_proj", "a_head", "a_rel"], image: ["i_in", "i_pre", "i_enc", "i_proj", "i_head", "i_rel"],
                       text: ["t_in", "t_pre", "t_enc", "t_proj", "t_head", "t_rel"] };
  const svg = $("#pipe");
  function wrap(text, max) {
    const words = text.split(" "); const lines = [""];
    words.forEach((w) => { const cur = lines[lines.length - 1]; if ((cur + " " + w).trim().length > max && cur) lines.push(w); else lines[lines.length - 1] = (cur + " " + w).trim(); });
    return lines.slice(0, 2);
  }
  function box(id) {
    const n = P.N[id];
    if (n.lane === "shared") return SHARED[id];
    return { x: COLX[n.col], y: LANEY[n.lane] - NH / 2, w: NW, h: NH };
  }
  function nodeEl(id) {
    const n = P.N[id], b = box(id), lane = LANE[n.lane]; const st = P.STATUS[n.status];
    const g = C.s("g", { class: "node", "data-id": id, transform: `translate(${b.x},${b.y})`, tabindex: 0, role: "button" });
    g.append(C.s("rect", { class: "box", width: b.w, height: b.h, rx: 4 }));
    g.append(C.s("rect", { width: b.w, height: 4, fill: lane ? lane.hex : "#1D1B2C", rx: 1 }));
    g.append(C.s("text", { class: "nt", x: 11, y: 24 }, n.title));
    const sub = C.s("text", { class: "ns sub", x: 11, y: 42 });
    g.append(sub);
    const stY = b.h - 11;
    g.append(C.s("circle", { cx: 15, cy: stY - 4, r: 4, class: st.cls, fill: "currentColor" }));
    g.append(C.s("text", { class: "ns", x: 24, y: stY, style: "font-size:10px;font-weight:700" }, st.label.replace("Implemented · ", "")));
    g.addEventListener("click", () => openDrawer(id));
    g.addEventListener("keydown", (e) => { if (e.key === "Enter") openDrawer(id); });
    return g;
  }
  function setSubtitles() {
    $$(".node", svg).forEach((g) => {
      const n = P.N[g.dataset.id]; const sub = $(".sub", g); const b = box(g.dataset.id);
      const text = state.view === "eng" ? n.eng : n.plain; sub.textContent = "";
      sub.setAttribute("class", state.view === "eng" ? "nm sub" : "ns sub");
      wrap(text, state.view === "eng" ? Math.floor(b.w / 6.4) : Math.floor(b.w / 5.9)).forEach((line, i) => sub.append(C.s("tspan", { x: 11, dy: i ? 13 : 0 }, line)));
    });
  }
  const edges = [];
  function drawPipe() {
    svg.innerHTML = "";
    P.COLS.forEach((c, i) => svg.append(C.s("text", { class: "col-lab", x: COLX[i] + NW / 2, y: 30, "text-anchor": "middle" }, c)));
    svg.append(C.s("text", { class: "col-lab", x: SHARED.fuse.x + SHARED.fuse.w / 2, y: 30, "text-anchor": "middle" }, "Fusion"));
    svg.append(C.s("text", { class: "col-lab", x: SHARED.report.x + SHARED.report.w / 2, y: 30, "text-anchor": "middle" }, "Output"));
    svg.append(C.s("line", { x1: 20, x2: 1390, y1: 42, y2: 42, stroke: "#DDD5C7" }));
    const fb = SHARED.fuse;
    P.LANES.forEach((lane) => {
      const y = LANEY[lane.id];
      const g = C.s("g", { class: "lane", "data-lane": lane.id });
      g.append(C.s("rect", { x: 22, y: y - NH / 2 - 34, width: 1060, height: NH + 50, rx: 6, fill: lane.bg, opacity: 0.38 }));
      g.append(C.s("text", { class: "lane-lab", x: 36, y: y - NH / 2 - 12, fill: lane.hex }, lane.name));
      g.append(C.s("text", { x: 36 + lane.name.length * 9.6 + 8, y: y - NH / 2 - 12, style: "font:600 11px Manrope;fill:#77737F" }, "· " + lane.owner));
      const ids = LANE_NODES[lane.id];
      for (let i = 0; i < ids.length - 1; i++) {
        const a = box(ids[i]), b = box(ids[i + 1]);
        const p = C.s("path", { class: "edge", d: `M${a.x + a.w},${y} L${b.x},${y}`, "marker-end": "url(#arr)" }); g.append(p); edges.push({ lane: lane.id, el: p });
      }
      const last = box(ids[ids.length - 1]); const ty = fb.y + 22 + P.LANES.indexOf(lane) * 26;
      const fe = C.s("path", { class: "edge fedge", "data-lane": lane.id, d: `M${last.x + last.w},${y} C${last.x + last.w + 22},${y} ${fb.x - 24},${ty} ${fb.x},${ty}`, stroke: lane.hex, "marker-end": "url(#arr)" });
      g.append(fe);
      const lbl = C.s("text", { class: "alpha", "data-lane": lane.id, x: last.x + last.w, y: y - NH / 2 - 10, "text-anchor": "end", style: `font:800 11px Manrope;fill:${lane.hex}` }, "");
      g.append(lbl);
      const enc = P.N[ids[2]];
      if (enc.teacher) {
        const eb = box(ids[2]);
        const tl = "Teacher (training only): " + enc.short; const tw = tl.length * 5.6 + 16;
        g.append(C.s("rect", { x: eb.x + eb.w / 2 - tw / 2, y: eb.y - 34, width: tw, height: 22, rx: 3, fill: "#fff", stroke: lane.hex, "stroke-dasharray": "4 3" }));
        g.append(C.s("text", { x: eb.x + eb.w / 2, y: eb.y - 19, "text-anchor": "middle", style: "font:700 9.5px Manrope;fill:#3B394A" }, tl));
        g.append(C.s("line", { x1: eb.x + eb.w / 2, x2: eb.x + eb.w / 2, y1: eb.y - 12, y2: eb.y, stroke: lane.hex, "stroke-dasharray": "3 3" }));
      }
      ids.forEach((id) => g.append(nodeEl(id)));
      svg.append(g);
    });
    const defs = C.s("defs");
    const mk = C.s("marker", { id: "arr", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
    mk.append(C.s("path", { d: "M0,0 L10,5 L0,10 z", fill: "#9E9585" })); defs.append(mk); svg.prepend(defs);
    const sh = C.s("g", { class: "shared" });
    sh.append(C.s("path", { class: "edge", d: `M${fb.x + fb.w / 2},${fb.y + fb.h} L${fb.x + fb.w / 2},${SHARED.conflict.y}`, "marker-end": "url(#arr)" }));
    sh.append(C.s("path", { class: "edge", d: `M${fb.x + fb.w},${fb.y + fb.h / 2} C${fb.x + fb.w + 14},${fb.y + fb.h / 2} ${SHARED.report.x - 14},${SHARED.report.y + 40} ${SHARED.report.x},${SHARED.report.y + 40}`, "marker-end": "url(#arr)" }));
    const cb = SHARED.conflict;
    sh.append(C.s("path", { class: "edge", d: `M${cb.x + cb.w},${cb.y + cb.h / 2} C${cb.x + cb.w + 14},${cb.y + cb.h / 2} ${SHARED.report.x - 14},${SHARED.report.y + 80} ${SHARED.report.x},${SHARED.report.y + 80}`, "marker-end": "url(#arr)" }));
    ["fuse", "conflict", "report"].forEach((id) => sh.append(nodeEl(id)));
    sh.append(C.s("text", { x: 700, y: 628, "text-anchor": "middle", style: "font:600 11px Manrope;fill:#77737F" },
      "Dashed boxes: full-precision teachers, used only during training (knowledge distillation). Everything else ships in the 3.44 MB package."));
    svg.append(sh);
    setSubtitles(); applyAvail();
  }
  function applyAvail() {
    const on = Object.entries(state.avail).filter(([, v]) => v).map(([k]) => k);
    $$(".lane", svg).forEach((g) => g.classList.toggle("off", !state.avail[g.dataset.lane]));
    $$(".fedge", svg).forEach((e) => { const a = state.avail[e.dataset.lane]; e.style.strokeWidth = a ? 1.5 + 5 / Math.max(1, on.length) : 1; });
    $$(".alpha", svg).forEach((t) => { t.textContent = state.avail[t.dataset.lane] ? (state.view === "eng" ? `α = ${(1 / on.length).toFixed(2)}` : `weight ${Math.round(100 / on.length)} %`) : "missing → weight 0"; });
    const fuseSub = $('.node[data-id="fuse"] .sub', svg);
    if (fuseSub && !on.length) { fuseSub.textContent = ""; fuseSub.append(C.s("tspan", { x: 11 }, "No input: nothing to fuse")); }
  }
  $$("[data-avail]").forEach((cb) => cb.addEventListener("change", () => { state.avail[cb.dataset.avail] = cb.checked; setSubtitles(); applyAvail(); }));
  $$("#viewSeg button").forEach((b) => b.addEventListener("click", () => {
    state.view = b.dataset.view; $$("#viewSeg button").forEach((x) => x.classList.toggle("on", x === b)); setSubtitles(); applyAvail();
  }));
  // animated flow: one dot per available lane, then one from fusion to the report
  let flowing = false;
  $("#flowBtn").addEventListener("click", () => {
    if (flowing) return; flowing = true;
    const lanes = P.LANES.filter((l) => state.avail[l.id]);
    const paths = lanes.map((l) => {
      const ids = LANE_NODES[l.id]; const y = LANEY[l.id]; const fb = SHARED.fuse; const ty = fb.y + 22 + P.LANES.indexOf(l) * 26; const last = box(ids[5]);
      const d = `M${box(ids[0]).x + 10},${y} L${last.x + last.w},${y} C${last.x + last.w + 22},${y} ${fb.x - 24},${ty} ${fb.x + fb.w / 2},${fb.y + fb.h / 2}`;
      const p = C.s("path", { d, fill: "none", stroke: "none" }); svg.append(p);
      const dot = C.s("circle", { r: 6, fill: l.hex, stroke: "#fff", "stroke-width": 2 }); svg.append(dot);
      return { p, dot, len: p.getTotalLength(), ids };
    });
    const out = C.s("path", { d: `M${SHARED.fuse.x + SHARED.fuse.w / 2},${SHARED.fuse.y + SHARED.fuse.h / 2} L${SHARED.report.x + SHARED.report.w / 2},${SHARED.report.y + SHARED.report.h / 2}`, fill: "none", stroke: "none" });
    svg.append(out); const od = C.s("circle", { r: 7, fill: "#1D1B2C", stroke: "#fff", "stroke-width": 2, opacity: 0 }); svg.append(od);
    const t0 = performance.now(), D1 = 2600, D2 = 700;
    const lit = new Set();
    function frame(t) {
      const k = Math.min(1, (t - t0) / D1);
      paths.forEach((o) => {
        const pt = o.p.getPointAtLength(o.len * k); o.dot.setAttribute("cx", pt.x); o.dot.setAttribute("cy", pt.y);
        o.ids.forEach((id) => { const b = box(id); if (pt.x >= b.x + b.w / 2 && !lit.has(id)) { lit.add(id); const r = $(`.node[data-id="${id}"] rect.box`, svg); r.style.stroke = LANE[P.N[id].lane].hex; r.style.strokeWidth = 2.2; } });
      });
      if (k >= 1) {
        const k2 = Math.min(1, (t - t0 - D1) / D2); od.setAttribute("opacity", lanes.length ? 1 : 0);
        const pt = out.getPointAtLength(out.getTotalLength() * Math.max(0, k2)); od.setAttribute("cx", pt.x); od.setAttribute("cy", pt.y);
        ["fuse", "conflict"].forEach((id) => { const r = $(`.node[data-id="${id}"] rect.box`, svg); r.style.stroke = "#1D1B2C"; r.style.strokeWidth = 2.2; });
        if (k2 >= 1) {
          const r = $(`.node[data-id="report"] rect.box`, svg); r.style.stroke = "#1D1B2C"; r.style.strokeWidth = 2.6;
          setTimeout(() => { paths.forEach((o) => { o.dot.remove(); o.p.remove(); }); out.remove(); od.remove(); $$("rect.box", svg).forEach((r2) => { r2.style.stroke = ""; r2.style.strokeWidth = ""; }); flowing = false; }, 900);
          return;
        }
      }
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  });
  // drawer
  let current = null;
  function openDrawer(id) {
    current = id; const n = P.N[id]; const lane = LANE[n.lane];
    $("#dKicker").textContent = lane ? `${lane.name} branch · ${P.COLS[n.col]}` : "Shared stage";
    $("#dKicker").style.color = lane ? lane.hex : "";
    $("#dTitle").textContent = n.title;
    const st = P.STATUS[n.status];
    $("#dTags").innerHTML = `<span class="tag ${st.cls}"><i></i>${st.label}</span>` + (n.teacher ? ` <span class="tag" style="color:var(--mute)">Teacher: ${n.teacher}</span>` : "");
    $$(".node", svg).forEach((g) => g.classList.toggle("sel", g.dataset.id === id));
    showTab("what"); $("#drawer").classList.add("on"); $("#scrim").classList.add("on");
  }
  function showTab(t) {
    $$("#dTabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === t));
    const n = P.N[current]; let html = n[t] || "";
    if (t === "what" && n.demo) html += `<p style="margin-top:18px"><a href="#" data-go="${n.demo}" class="btn sm">See it working on the Run a patient page</a></p>`;
    $("#dBody").innerHTML = html;
  }
  function closeDrawer() { $("#drawer").classList.remove("on"); $("#scrim").classList.remove("on"); $$(".node", svg).forEach((g) => g.classList.remove("sel")); }
  $$("#dTabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.t)));
  $("#drawerX").addEventListener("click", closeDrawer); $("#scrim").addEventListener("click", closeDrawer);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

  function buildPipeExtras() {
    $("#statusLegend").innerHTML = Object.values(P.STATUS).map((s) => `<span class="${s.cls}"><i style="background:currentColor;border-radius:50%"></i>${s.label}</span>`).join("");
    const pr = R.project;
    const total = pr.size[pr.size.length - 1];
    $("#statstrip").innerHTML = [
      [(parseInt(total[1].replace(/,/g, ""), 10) / 1e6).toFixed(2) + " M", "parameters in the whole system"], [total[2], "of them ternary"],
      [total[4] + " MB", `deployed, from ${total[3]} MB in FP32`],
      [Math.round(pr.edge.system.sequential_end_to_end_median_ms) + " ms", "one patient, members' pipelines, laptop CPU"],
      [Math.round(Math.max(...Object.values(pr.edge.branches).map((b) => b.process_peak_mb))) + " MB", "peak memory (limit 2 GB)"], [String(pr.tests.total), "automated tests, 0 failures"],
    ].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join("");
    const a = R.audio.pooled, t = R.text.student;
    const cards = [
      ["audio", "Lung-sound branch", "Furqan Ahmad Basra", `1.58-bit Mamba trained in Furqan's pipeline (9 Dec): <b>${(a.accuracy * 100).toFixed(2)} % accuracy, macro-F1 ${a.macro_f1.toFixed(3)}</b>, AUROC ${a.auroc.toFixed(3)} over ${R.audio.patients} patients (5-fold, by patient) at 0.438 MB, level with its 112.7 MB teacher. Runs in Furqan's plug-and-play module; not yet loaded into this engine.`, "a_enc"],
      ["image", "Chest X-ray branch", "Malik Muhammad Hassaan", "Ternary ViT student distilled from an FP32 teacher pre-trained on ChestX-ray14 (16 Dec, one seed): macro-F1 0.482 against the teacher's 0.464 on 26,650 test images. It still finds pneumonia on children's X-rays far more than on adults' (6 of 285; D-11). His pipeline runs in the Python engine (TC-S06) with a placeholder checkpoint until the trained file is handed over; it is not in this browser site.", "i_enc"],
      ["text", "Triage-record branch", "Ahmed Ibrahim", `Trained. Clean cohort: student <b>0.447</b> against teacher 0.458 macro-F1 (−1.1 points). The trained student (${t.run}) runs live in this site.`, "t_enc"],
    ];
    $("#laneCards").innerHTML = cards.map(([id, name, who, txt, node]) => `<div class="card in-card" style="--c:${LANE[id].hex}">
      <div class="kicker" style="color:${LANE[id].hex}">${who}</div><h4 style="margin-top:4px">${name}</h4><p class="small">${txt}</p>
      <button class="btn ghost sm" data-open="${node}">Open the encoder</button></div>`).join("");
    $$("[data-open]").forEach((b) => b.addEventListener("click", () => openDrawer(b.dataset.open)));
  }

  // ====================================================================== II. run a patient
  const SIM = {
    audio: { normal: [0.78, 0.06, 0.06, 0.10], crackles: [0.10, 0.62, 0.12, 0.16], wheeze: [0.08, 0.10, 0.70, 0.12], upload: [0.25, 0.25, 0.25, 0.25] },
    image: { clear: [0.80, 0.07, 0.05, 0.08], consolidation: [0.07, 0.78, 0.05, 0.10], hyperinflation: [0.10, 0.07, 0.66, 0.17], upload: [0.25, 0.25, 0.25, 0.25] },
  };
  const run = {
    audio: { on: true, kind: "crackles", x: null, sim: SIM.audio.crackles.slice() },
    image: { on: true, kind: "consolidation", raw: null, sim: SIM.image.consolidation.slice() },
    text: { on: true, rec: {} },
  };
  const PRESETS = [
    { name: "Older man · fever, cough, low SpO2", audio: "crackles", image: "consolidation",
      rec: { age: 67, sex: "male", resp_rate: 26, spo2: 91, temperature_c: 38.4, heart_rate: 108, sbp: 132, chief_complaint: "cough and fever for 3 days" } },
    { name: "COPD flare", audio: "wheeze", image: "hyperinflation",
      rec: { age: 58, sex: "female", resp_rate: 24, spo2: 89, temperature_c: 36.8, heart_rate: 96, sbp: 150, chief_complaint: "SOB, wheezing, COPD exacerbation" } },
    { name: "Young adult · sore throat", audio: "normal", image: "clear",
      rec: { age: 25, sex: "female", resp_rate: 16, spo2: 99, temperature_c: 36.9, heart_rate: 78, sbp: 118, chief_complaint: "sore throat" } },
    { name: "Conflicting evidence", audio: "wheeze", image: "consolidation", simA: [0.05, 0.07, 0.82, 0.06], simI: [0.06, 0.83, 0.04, 0.07],
      rec: { age: 49, sex: "male", resp_rate: 20, spo2: 95, temperature_c: 37.2, heart_rate: 92, sbp: 128, chief_complaint: "cough" } },
    { name: "Only a triage record", audio: null, image: null,
      rec: { age: 81, sex: "female", resp_rate: 32, spo2: 86, temperature_c: 39.1, heart_rate: 121, sbp: 88, chief_complaint: "confusion, productive cough with sputum" } },
    { name: "Only a recording", audio: "crackles", image: null, rec: null },
  ];
  const FIELDS = [["age", "Age (years)"], ["sex", "Sex"], ["resp_rate", "Resp. rate (/min)"], ["spo2", "SpO2 (%)"], ["temperature_c", "Temperature (°C or °F)"],
                  ["heart_rate", "Heart rate (/min)"], ["sbp", "Systolic BP (mmHg)"]];
  function probBars(p, color, top = true) {
    const k = p.indexOf(Math.max(...p));
    return `<div class="probs">${p.map((v, i) => `<div class="prob ${top && i === k ? "top" : ""}" style="--c:${color}"><span>${CLASSES[i]}</span><div class="bar"><i style="width:${(v * 100).toFixed(1)}%"></i></div><b>${(v * 100).toFixed(1)}%</b></div>`).join("")}</div>`;
  }
  function simEditor(mod) {
    const lane = LANE[mod]; const p = run[mod].sim;
    return `<details class="branch-out" ${mod === "audio" || mod === "image" ? "open" : ""}><summary class="small" style="cursor:pointer;font-weight:800">Branch output <span class="tag st-sim" style="margin-left:6px"><i></i>simulated · editable</span></summary>
      <div class="note">${mod === "audio" ? "The 1.58-bit lung-sound student is trained (macro-F1 0.678) and runs in the Python engine (TC-S06), but not in this browser site" : "The X-ray ternary student is trained in Hassaan's pipeline (16 Dec, macro-F1 0.482; adult pneumonia still poorly detected) but its file is not yet handed over and it is not in this browser site"}, so this output is simulated. Drag the sliders to test how fusion reacts. Values are normalised to sum to 1.</div>
      <div class="sim-edit" style="--c:${lane.hex}">${p.map((v, i) => `<div class="row"><span>${CLASSES[i]}</span><input type="range" min="0" max="100" value="${Math.round(v * 100)}" data-sim="${mod}" data-k="${i}"><b data-simv="${mod}${i}">${Math.round(v * 100)}</b></div>`).join("")}</div></details>`;
  }
  function seg(name, opts, cur) { return `<span class="seg" data-seg="${name}">${opts.map(([v, l]) => `<button data-v="${v}" class="${v === cur ? "on" : ""}">${l}</button>`).join("")}</span>`; }

  function buildRun() {
    $("#presets").insertAdjacentHTML("beforeend", PRESETS.map((p, i) => `<button class="chip" data-preset="${i}">${p.name}</button>`).join(""));
    $("#inputs").innerHTML = `
    <div class="card in-card" id="inAudio" style="--c:var(--audio)">
      <div class="card-h"><h4>Lung sound</h4><label class="switch" style="--c:var(--audio)"><input type="checkbox" data-run="audio" checked><span class="tr"></span></label></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">${seg("audio", [["normal", "Normal"], ["crackles", "Crackles"], ["wheeze", "Wheeze"]], "crackles")}
        <label class="btn ghost sm" style="cursor:pointer">Load WAV<input type="file" accept="audio/*" id="wavIn" hidden></label><button class="btn ghost sm" id="playBtn">▶ Play</button></div>
      <p class="tiny mute" id="audioSrc" style="margin:8px 0 6px"></p>
      <div class="cv-wrap"><canvas id="waveCv" width="760" height="120"></canvas></div>
      <div class="cv-wrap" style="margin-top:6px"><canvas id="specCv" width="760" height="110"></canvas></div>
      <p class="tiny mute" style="margin:4px 0 0">Top: waveform at 4 kHz cut into non-overlapping 5-second chunks (20,000 samples); every chunk is read and the chunk scores are averaged. Bottom: the log-mel picture the model reads (64 mel bands, 50–2,000 Hz, standardised).</p>
      <div id="audioQ" class="small" style="margin-top:10px"></div>
      <div id="audioOut">${simEditor("audio")}</div>
    </div>
    <div class="card in-card" id="inImage" style="--c:var(--xray)">
      <div class="card-h"><h4>Chest X-ray</h4><label class="switch" style="--c:var(--xray)"><input type="checkbox" data-run="image" checked><span class="tr"></span></label></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">${seg("image", [["clear", "Clear"], ["consolidation", "Consolidation"], ["hyperinflation", "Hyperinflated"]], "consolidation")}
        <label class="btn ghost sm" style="cursor:pointer">Load image<input type="file" accept="image/*" id="imgIn" hidden></label></div>
      <p class="tiny mute" id="imageSrc" style="margin:8px 0 6px"></p>
      <div class="xr-row"><figure><div class="cv-wrap" style="background:#000"><canvas id="rawCv" width="512" height="512" style="width:100%"></canvas></div><figcaption>Input (raw grey)</figcaption></figure>
        <figure><div class="cv-wrap" style="background:#000;position:relative"><canvas id="procCv" width="224" height="224" style="width:100%;image-rendering:pixelated"></canvas><canvas id="gridCv" width="448" height="448" style="width:100%;position:absolute;inset:0"></canvas></div>
        <figcaption id="patchCap">CLAHE → 224 × 224 → 196 patches of 16 × 16 (hover)</figcaption></figure></div>
      <div id="imageQ" class="small" style="margin-top:10px"></div>
      <div id="imageOut">${simEditor("image")}</div>
    </div>
    <div class="card in-card" id="inText" style="--c:var(--text)">
      <div class="card-h"><h4>Triage record</h4><label class="switch" style="--c:var(--text)"><input type="checkbox" data-run="text" checked><span class="tr"></span></label></div>
      <div class="field-grid">${FIELDS.map(([k, l]) => k === "sex"
        ? `<div class="fld"><label>${l}</label><select data-f="sex"><option value="">not recorded</option><option value="female">female</option><option value="male">male</option></select></div>`
        : `<div class="fld"><label>${l}</label><input type="number" step="any" data-f="${k}" placeholder="not recorded"></div>`).join("")}
        <div class="fld full"><label>Chief complaint (free text)</label><input type="text" data-f="chief_complaint" placeholder="e.g. cough and fever for 3 days"></div>
        <div class="fld full"><label>Checklist</label><div class="checks">${TD.COMPLAINT_TOKENS.map((c) => `<label><input type="checkbox" data-c="${c}">${c.replace(/_/g, " ")}</label>`).join("")}</div></div></div>
      <div style="margin-top:12px"><div class="kicker">Tokens the student reads (vocabulary of 50)</div><div class="tokens" id="toks" style="margin-top:6px"></div></div>
      <div id="dxNote"></div>
      <div class="small" style="margin-top:8px"><span class="kicker">Teacher input (Bio_ClinicalBERT, training only)</span><div class="mono" id="teacherTxt" style="margin-top:4px;color:var(--body)"></div></div>
      <div class="branch-out"><div class="card-h" style="margin-bottom:6px"><span class="small" style="font-weight:800">Branch output</span><span class="tag st-trained"><i></i>real ternary model</span></div>
        <div id="textOut"></div><p class="tiny mute" id="textMeta" style="margin:6px 0 0"></p>
        <details style="margin-top:10px"><summary class="small" style="cursor:pointer;font-weight:800">Look inside: attention between tokens</summary>
          <div class="attn-ctl small" style="margin-top:8px">Layer <select id="attL">${[1, 2, 3, 4, 5, 6].map((i) => `<option value="${i - 1}">${i}</option>`).join("")}</select> Head <select id="attH">${[1, 2, 3, 4].map((i) => `<option value="${i - 1}">${i}</option>`).join("")}</select><span class="mute">row = token that looks, column = token it looks at</span></div>
          <div id="attn" style="overflow:auto"></div></details>
      </div>
    </div>`;
    $$("[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(+b.dataset.preset)));
    $$("[data-run]").forEach((cb) => cb.addEventListener("change", () => { run[cb.dataset.run].on = cb.checked; $("#in" + { audio: "Audio", image: "Image", text: "Text" }[cb.dataset.run]).classList.toggle("off", !cb.checked); if (cb.dataset.run === "text") readRecord(); }));
    $$('[data-seg="audio"] button').forEach((b) => b.addEventListener("click", () => setAudio(b.dataset.v)));
    $$('[data-seg="image"] button').forEach((b) => b.addEventListener("click", () => setImage(b.dataset.v)));
    $("#wavIn").addEventListener("change", async (e) => { const f = e.target.files[0]; if (!f) return; try { const x = await M.decodeFile(f); setAudio("upload", x, f.name); } catch (err) { $("#audioSrc").textContent = "Could not read this file: " + err.message; } });
    $("#imgIn").addEventListener("change", (e) => { const f = e.target.files[0]; if (!f) return; const img = new Image(); img.onload = () => setImage("upload", M.grayFromImage(img), f.name); img.src = URL.createObjectURL(f); });
    let stop = null;
    $("#playBtn").addEventListener("click", () => { if (stop) { stop(); stop = null; $("#playBtn").textContent = "▶ Play"; return; } stop = M.play(run.audio.x, () => { stop = null; $("#playBtn").textContent = "▶ Play"; }); $("#playBtn").textContent = "■ Stop"; });
    $("#inputs").addEventListener("input", (e) => {
      const t = e.target;
      if (t.dataset.sim) { run[t.dataset.sim].sim[+t.dataset.k] = +t.value / 100; $(`[data-simv="${t.dataset.sim}${t.dataset.k}"]`).textContent = t.value; }
      if (t.dataset.f !== undefined || t.dataset.c !== undefined) readRecord();
    });
    $("#inputs").addEventListener("change", (e) => { if (e.target.dataset.c !== undefined || e.target.dataset.f === "sex") readRecord(); });
    $("#attL").addEventListener("change", drawAttention); $("#attH").addEventListener("change", drawAttention);
    const grid = $("#gridCv");
    grid.addEventListener("mousemove", (e) => { const r = grid.getBoundingClientRect(); const px = Math.floor((e.clientX - r.left) / r.width * 14), py = Math.floor((e.clientY - r.top) / r.height * 14); drawGrid(px, py); });
    grid.addEventListener("mouseleave", () => drawGrid());
    $("#runBtn").addEventListener("click", runDiagnosis);
    applyPreset(0);
  }
  function applyPreset(i) {
    const p = PRESETS[i];
    $$("[data-preset]").forEach((b) => b.classList.toggle("on", +b.dataset.preset === i));
    const set = (mod, on) => { run[mod].on = on; $(`[data-run="${mod}"]`).checked = on; $("#in" + { audio: "Audio", image: "Image", text: "Text" }[mod]).classList.toggle("off", !on); };
    set("audio", !!p.audio); set("image", !!p.image); set("text", !!p.rec);
    if (p.audio) setAudio(p.audio); if (p.image) setImage(p.image);
    if (p.simA) setSim("audio", p.simA); if (p.simI) setSim("image", p.simI);
    const rec = p.rec || {};
    $$("[data-f]").forEach((el) => { el.value = rec[el.dataset.f] ?? ""; });
    $$("[data-c]").forEach((el) => { el.checked = false; });
    readRecord();
    $("#fusionSec").style.display = "none"; $("#reportSec").style.display = "none"; setStep(0);
  }
  function setSim(mod, p) {
    run[mod].sim = p.slice();
    $$(`[data-sim="${mod}"]`).forEach((el) => { el.value = Math.round(p[+el.dataset.k] * 100); $(`[data-simv="${mod}${el.dataset.k}"]`).textContent = el.value; });
  }
  function setAudio(kind, x, name) {
    run.audio.kind = kind; $$('[data-seg="audio"] button').forEach((b) => b.classList.toggle("on", b.dataset.v === kind));
    run.audio.x = x || M.synthLung(kind, 20, { normal: 11, crackles: 7, wheeze: 5 }[kind]);
    setSim("audio", SIM.audio[kind]);
    $("#audioSrc").textContent = kind === "upload" ? `Your file: ${name} · resampled to 4 kHz, channels averaged` : "Synthetic lung sound generated in the browser for illustration (not a patient recording), 20 s at 4 kHz.";
    const x0 = run.audio.x; const starts = M.windowStarts(x0.length); const chosen = M.selectWindows(starts.length);
    M.drawWave($("#waveCv"), x0, { windows: starts, chosen }); M.drawSpectrogram($("#specCv"), x0);
    const q = M.audioQuality(x0, x0.length / M.SR); run.audio.q = q; run.audio.windows = [starts.length, chosen];
    const names = ["signal-to-noise", "clipping", "duration", "level", "silence", "flatness"];
    $("#audioQ").innerHTML = `<b>${(x0.length / M.SR).toFixed(1)} s</b> · ${starts.length} chunks of 5 s · the model reads all of them and averages their scores<br><span class="mute">Quality measures: ${q.map((v, i) => `${names[i]} ${v.toFixed(2)}`).join(" · ")}</span>`;
  }
  function setImage(kind, raw, name) {
    run.image.kind = kind; $$('[data-seg="image"] button').forEach((b) => b.classList.toggle("on", b.dataset.v === kind));
    run.image.raw = raw || M.phantom(kind, 512, 3);
    setSim("image", SIM.image[kind]);
    $("#imageSrc").textContent = kind === "upload" ? `Your file: ${name}` : "Synthetic phantom drawn in the browser for illustration (not a patient image).";
    const rawImg = run.image.raw; const cv = $("#rawCv"); M.toCanvas(rawImg, cv); cv.style.width = "100%";
    const proc = M.squareResize(M.clahe(rawImg, 2.0, 8), 224); run.image.proc = proc; M.toCanvas(proc, $("#procCv")); $("#procCv").style.width = "100%";
    drawGrid();
    const q = M.imageQuality(rawImg); run.image.q = q;
    const names = ["brightness", "contrast", "dark share", "bright share", "sharpness", "entropy"];
    const fl = M.xrayFlags(rawImg);
    $("#imageQ").innerHTML = `<b>Quality check:</b> ${rawImg.w} × ${rawImg.h} px, pixel SD ${fl.sd.toFixed(1)} · ${fl.usable ? "usable" : (fl.tooSmall ? "too small (min side &lt; 256)" : "") + (fl.blank ? " blank (SD &lt; 5)" : "") + " → Others (poor quality)"}<br><span class="mute">Engine quality measures (raw image): ${q.map((v, i) => `${names[i]} ${v.toFixed(2)}`).join(" · ")}</span>`;
  }
  function drawGrid(px, py) {
    const cv = $("#gridCv"), ctx = cv.getContext("2d"); ctx.clearRect(0, 0, cv.width, cv.height); const s = cv.width / 14;
    ctx.strokeStyle = "rgba(255,255,255,.28)"; ctx.lineWidth = 1;
    for (let i = 0; i <= 14; i++) { ctx.beginPath(); ctx.moveTo(i * s, 0); ctx.lineTo(i * s, cv.height); ctx.moveTo(0, i * s); ctx.lineTo(cv.width, i * s); ctx.stroke(); }
    if (px !== undefined && px >= 0 && py >= 0 && px < 14 && py < 14) {
      ctx.strokeStyle = "#F4B43C"; ctx.lineWidth = 3; ctx.strokeRect(px * s, py * s, s, s);
      const p = run.image.proc; let m = 0; for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) m += p.data[(py * 16 + y) * 224 + px * 16 + x];
      $("#patchCap").textContent = `Patch ${py * 14 + px + 1} of 196 (row ${py + 1}, column ${px + 1}) · mean intensity ${(m / 256).toFixed(0)} · becomes one token of dimension 192`;
    } else $("#patchCap").textContent = "CLAHE → 224 × 224 → 196 patches of 16 × 16 (hover)";
  }
  let lastText = null;
  function readRecord() {
    const rec = {}; $$("[data-f]").forEach((el) => { rec[el.dataset.f] = el.value === "" ? null : (el.dataset.f === "sex" || el.dataset.f === "chief_complaint" ? el.value : Number(el.value)); });
    rec.complaints = $$("[data-c]").filter((el) => el.checked).map((el) => el.dataset.c);
    run.text.rec = rec;
    const toks = TD.tokenize(rec);
    $("#toks").innerHTML = toks.length ? toks.map((t) => `<span class="tok f-${t.field}" title="${t.field === "complaint" ? "complaint keyword" : TD.LABELS[t.field] || t.field}">${t.token}</span>`).join("") : `<span class="mute small">No tokens: the model attends to an empty record.</span>`;
    const removed = TD.removedDiagnosisWords(rec.chief_complaint);
    $("#dxNote").innerHTML = removed.length ? `<div class="note warn">Removed before tokenising: <b>${removed.join(", ")}</b>. Diagnosis words would let the model read the answer.</div>` : "";
    $("#teacherTxt").textContent = TD.serialize(rec);
    const t0 = performance.now(); const out = TD.forward(MODEL, toks.map((t) => VOCAB.indexOf(t.token))); const ms = performance.now() - t0;
    lastText = { out, toks, ms, q: TD.qualityFeatures(rec) };
    $("#textOut").innerHTML = run.text.on ? probBars(out.probs, "#2E7D5B")
      : `<p class="small mute">Not used: the triage record is switched off, so the text model does not run.</p>`;
    $("#textMeta").innerHTML = !run.text.on ? "" : `Computed now in this browser in ${ms.toFixed(1)} ms · ${out.adds.toLocaleString("en-US")} additions and subtractions, 0 weight multiplications in the ternary layers · weights from <code>${window.TEXT_STUDENT.source}</code>, trained on the clean NHAMCS cohort of 14,127 visits (test macro-F1 0.447).`;
    drawAttention();
  }
  function drawAttention() {
    if (!lastText) return; const L = +$("#attL").value, H = +$("#attH").value; const map = lastText.out.attention[L][H];
    const labels = lastText.toks.length ? lastText.toks.map((t) => t.token) : ["[PAD]"];
    let html = `<table class="cm" style="font-size:11px"><tr><th></th>${labels.map((l) => `<th style="writing-mode:vertical-rl;transform:rotate(180deg);height:96px;font-family:var(--mono);font-weight:500">${l}</th>`).join("")}</tr>`;
    map.forEach((row, i) => { html += `<tr><th class="rl" style="font-family:var(--mono);font-weight:500">${labels[i]}</th>${row.map((v) => `<td style="width:26px;height:22px;padding:0;background:rgba(46,125,91,${(0.04 + v * 0.95).toFixed(3)})" title="${v.toFixed(3)}"></td>`).join("")}</tr>`; });
    $("#attn").innerHTML = html + "</table>";
  }
  function setStep(k) { $$("#steps div").forEach((d, i) => d.classList.toggle("on", i === k)); }

  // fusion maths (shown on the page)
  const entropy = (p) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0) / Math.log(p.length);
  const norm = (p) => { const s = p.reduce((a, b) => a + b, 0) || 1; return p.map((v) => (s ? v / s : 0.25)); };
  const softmax = (z) => { const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  function qualityScore(mod) {
    if (mod === "text") { const q = lastText.q; return (q[0] + q[2] + q[3] + q[4] + q[5]) / 5; }
    if (mod === "audio") { const q = run.audio.q; return (q[0] + (1 - q[1]) + q[2] + q[3] + (1 - q[4])) / 5; }
    const q = run.image.q; return (q[1] + (1 - q[2]) + (1 - q[3]) + q[4] + q[5]) / 5;
  }
  function fuse() {
    const mods = ["audio", "image", "text"].filter((m) => run[m].on);
    const rows = mods.map((m) => {
      const p = m === "text" ? lastText.out.probs : norm(run[m].sim.map((v) => Math.max(v, 1e-4)));
      const H = entropy(p), pmax = Math.max(...p), q = qualityScore(m);
      return { m, p, H, pmax, q, r: 3 * q + 2 * pmax - 2 * H, real: m === "text" };
    });
    const alpha = softmax(rows.map((r) => r.r)); rows.forEach((r, i) => { r.alpha = alpha[i]; });
    const C4 = [0, 1, 2, 3];
    const weighted = rows.length ? softmax(C4.map((c) => rows.reduce((s, r) => s + r.alpha * Math.log(Math.max(r.p[c], 1e-6)), 0))) : null;
    const average = rows.length ? C4.map((c) => rows.reduce((s, r) => s + r.p[c], 0) / rows.length) : null;
    const poe = rows.length ? softmax(C4.map((c) => rows.reduce((s, r) => s + Math.log(Math.max(r.p[c], 1e-6)), 0))) : null;
    const confident = rows.filter((r) => r.pmax >= 0.7).map((r) => r.p.indexOf(r.pmax));
    const conflict = new Set(confident).size >= 2;
    return { rows, weighted, average, poe, conflict };
  }
  function runDiagnosis() {
    const mods = ["audio", "image", "text"].filter((m) => run[m].on);
    if (!mods.length) { $("#runMsg").textContent = "Switch on at least one input."; return; }
    const btn = $("#runBtn"); btn.disabled = true;
    const steps = [];
    if (run.text.on) steps.push(["Triage record → tokenizer → ternary transformer (real model)", 13]);
    if (run.image.on) steps.push(["X-ray → quality flags → CLAHE → 224 × 224 → ternary ViT (output simulated here)", 70]);
    if (run.audio.on) steps.push(["Lung sound → 4 kHz, band-pass → 5 s chunks → log-mel → ternary Mamba (output simulated here)", 380]);
    steps.push(["Projectors, calibration and reliability scores", 8], ["Availability-aware fusion and conflict check", 3], ["Writing the report", 2]);
    let i = 0; setStep(1); $("#runProg").style.width = "0";
    const tick = () => {
      if (i < steps.length) { $("#runMsg").textContent = steps[i][0]; $("#runProg").style.width = `${((i + 1) / steps.length) * 100}%`; if (i === steps.length - 3) setStep(2); i++; setTimeout(tick, 420); return; }
      btn.disabled = false; setStep(3);
      const F = fuse(); showFusion(F); showReport(F, mods);
      $("#runMsg").textContent = `Done. On the team laptop the members' three pipelines take ${Math.round(R.project.edge.system.sequential_end_to_end_median_ms)} ms for one patient (median of 3 sessions, every chunk of a 20 s recording; TC-P05).`;
      $("#reportSec").scrollIntoView({ behavior: "smooth", block: "start" });
    };
    tick();
  }
  function showFusion(F) {
    $("#fusionSec").style.display = "block";
    const qn = { audio: "SNR, clipping, length, level, silence", image: "contrast, exposure, sharpness, entropy", text: "fields present, complaint, SpO2, RR, temperature" };
    $("#fusionBody").innerHTML = `<table class="t"><tr><th>Input</th><th>Own answer</th><th class="n">Top p</th><th class="n">Entropy</th><th class="n">Quality</th><th class="n">r</th><th>Weight α</th></tr>
      ${F.rows.map((r) => `<tr><td><b style="color:${LANE[r.m].hex}">${LANE[r.m].name}</b><div class="tiny mute">${r.real ? "real model" : "simulated output"}</div></td>
        <td>${CLASSES[r.p.indexOf(r.pmax)]}</td><td class="n">${r.pmax.toFixed(2)}</td><td class="n">${r.H.toFixed(2)}</td>
        <td class="n" title="${qn[r.m]}">${r.q.toFixed(2)}</td><td class="n">${r.r.toFixed(2)}</td>
        <td style="min-width:150px"><div class="prob" style="grid-template-columns:1fr 44px;--c:${LANE[r.m].hex}"><div class="bar"><i style="width:${(r.alpha * 100).toFixed(1)}%"></i></div><b>${(r.alpha * 100).toFixed(0)}%</b></div></td></tr>`).join("")}
      ${["audio", "image", "text"].filter((m) => !run[m].on).map((m) => `<tr><td><b style="color:${LANE[m].hex};opacity:.5">${LANE[m].name}</b></td><td colspan="5" class="mute">missing: not imputed</td><td class="mute">0 %</td></tr>`).join("")}</table>
      <div class="eq" style="margin-top:14px">r_m = 3·quality + 2·top p − 2·entropy
    simulated reliability; the trained MLP head comes in Semester 8
α_m = softmax of r_m over the available inputs
    models/fusion/set_fusion.py, availability_weights
fused = softmax( Σ α_m · log p_m )
    the (1 − β) term; the shared-space classifier C(e) is trained in Semester 8</div>
      ${F.conflict ? `<div class="warnbox">Conflict: at least two inputs are confident (p ≥ 0.7) and disagree. The report will say so.</div>` : `<div class="okbox">No conflict: no two confident inputs disagree.</div>`}`;
    const rule = (name, p, note) => `<div style="margin-bottom:16px"><div class="card-h" style="margin-bottom:6px"><b>${name}</b><span class="tiny mute">${note}</span></div>${probBars(p, "#1D1B2C")}</div>`;
    $("#rulesBody").innerHTML = rule("Reliability-weighted (ours)", F.weighted, "trusts better inputs more") + rule("Averaging (the MVS rule)", F.average, "every input counts the same")
      + rule("Product of experts (baseline)", F.poe, "optimal if inputs were independent") + `<p class="tiny mute">Our learned fusion must beat zero-filled concatenation and the product of experts, and never fall below the best single input (NFR-05).</p>`;
  }
  function showReport(F, mods) {
    const p = F.weighted; const k = p.indexOf(Math.max(...p)); const rec = run.text.rec;
    const who = run.text.on ? [rec.age ? `${rec.age} years` : null, rec.sex || null].filter(Boolean).join(", ") || "not recorded" : "no triage record";
    const vit = run.text.on ? [["SpO2", rec.spo2, "%"], ["RR", rec.resp_rate, "/min"], ["Temp", rec.temperature_c, ""], ["HR", rec.heart_rate, "/min"], ["SBP", rec.sbp, " mmHg"]].filter((v) => v[1] !== null && v[1] !== undefined).map((v) => `${v[0]} ${v[1]}${v[2]}`).join(" · ") : "";
    const now = new Date();
    $("#reportSec").style.display = "block";
    $("#reportSec").innerHTML = `<div class="report">
      <div class="rh"><div><div class="kicker">Ternary-Diagnostic · decision-support report</div><h4>Respiratory assessment</h4></div>
        <div class="small" style="text-align:right">${now.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })} · ${now.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}<br>Patient: ${who}${vit ? "<br>" + vit : ""}</div></div>
      <div class="grid g2"><div>
        <div class="kicker">Most likely</div>
        <div class="verdict"><b>${CLASSES[k]}</b><span>${pct(p[k])} · from ${mods.length} of 3 inputs</span></div>
        ${probBars(p, "#1D1B2C")}
        ${F.conflict ? `<div class="warnbox">The inputs disagree: ${F.rows.filter((r) => r.pmax >= 0.7).map((r) => `${LANE[r.m].name.toLowerCase()} suggests ${CLASSES[r.p.indexOf(r.pmax)].toLowerCase()}`).join("; ")}. Review clinically before acting.</div>` : ""}
        ${run.text.on && rec.spo2 !== null && rec.spo2 !== undefined && rec.spo2 < 90 ? `<div class="warnbox">SpO2 below 90 %: a danger sign regardless of the model's answer.</div>` : ""}
      </div><div>
        <div class="kicker" style="margin-bottom:8px">What each input said</div>
        <table class="t"><tr><th>Input</th><th>Own answer</th><th class="n">Weight</th></tr>
        ${F.rows.map((r) => `<tr><td style="color:${LANE[r.m].hex};font-weight:800">${LANE[r.m].name}</td><td>${CLASSES[r.p.indexOf(r.pmax)]} (${pct(r.pmax, 0)})</td><td class="n">${pct(r.alpha, 0)}</td></tr>`).join("")}
        ${["audio", "image", "text"].filter((m) => !run[m].on).map((m) => `<tr><td class="mute">${LANE[m].name}</td><td class="mute">not provided</td><td class="n mute">0 %</td></tr>`).join("")}</table>
        <p class="small" style="margin-top:14px">This is decision support, not a diagnosis. The health worker decides, and refers the patient when danger signs are present or the inputs disagree.</p>
      </div></div>
      <div class="foot"><span>Package 3.44 MB · ternary weights · computed offline · 0 network calls</span>
        <span>Branch outputs: ${F.rows.map((r) => `${LANE[r.m].name.toLowerCase()} = ${r.real ? "trained ternary student" : "simulated"}`).join(", ")}</span>
        <button class="btn ghost sm" onclick="window.print()">Print report</button></div></div>`;
  }

  // ====================================================================== III. inside 1.58-bit
  function buildBits() {
    const SM = R.student_model, QD = SM.quant_demo; const gamma = QD.layer_mean_abs;
    const ls = SM.layer_stats; const avgZero = ls.reduce((s, l) => s + l.zero, 0) / ls.length;
    $("#bitsBody").innerHTML = `
    <div class="grid g-side">
      <div class="card"><div class="card-h"><h4>1 · From a real weight matrix to −1, 0, +1</h4><span class="tag st-trained"><i></i>trained weights</span></div>
        <p class="small">${QD.layer}. Left: the full-precision weights the optimiser keeps during training. Right: the ternary weights the package ships.</p>
        <div class="grid g2" style="gap:14px"><div><div class="kicker" style="margin-bottom:6px">Latent weights (FP32)</div><div class="qgrid" id="qLatent" style="grid-template-columns:repeat(24,1fr)"></div></div>
          <div><div class="kicker" style="margin-bottom:6px">Ternary weights</div><div class="qgrid" id="qTern" style="grid-template-columns:repeat(24,1fr)"></div></div></div>
        <div class="legend" style="margin-top:10px"><span><i style="background:#B4492D"></i>−1</span><span><i style="background:#ECE6DB"></i>0</span><span><i style="background:#2F5D8A"></i>+1</span></div>
        <div style="margin-top:16px"><label class="small" style="font-weight:800">Threshold factor <span id="fVal">1.00</span> × γ  <span class="mute" style="font-weight:500">(1.00 is BitNet b1.58's absmean, which we use)</span></label>
          <input type="range" class="wide" id="fSl" min="25" max="200" value="100"></div>
        <div class="kpi" style="margin-top:12px"><div><b id="kNeg"></b><span>−1 in this crop</span></div><div><b id="kZero"></b><span>0 (skipped work)</span></div><div><b id="kPos"></b><span>+1</span></div><div><b id="kErr"></b><span>relative error</span></div></div>
      </div>
      <div class="card"><h4>The rule</h4>
        <div class="eq">γ  = mean(|W|)   (here ${gamma.toFixed(5)})
W̃ = clamp( round(W / γ), −1, +1 )
y  = (x_int8 · W̃) × step × γ</div>
        <p class="small">A weight smaller than half of γ becomes 0; larger ones keep only their sign. During training, the forward pass uses W̃ and the backward pass updates W as if no rounding happened (straight-through estimator).</p>
        <div class="kicker" style="margin:14px 0 6px">Distribution of W / γ in the whole layer</div><div id="qHist"></div>
      </div>
    </div>
    <hr class="rule">
    <div class="grid g2">
      <div class="card"><div class="card-h"><h4>2 · All 36 ternary layers of the student</h4><span class="small mute">average share of zeros ${pct(avgZero)}</span></div>
        <div style="max-height:420px;overflow:auto"><table class="t"><tr><th>Layer</th><th>Shape</th><th class="n">γ</th><th>−1 / 0 / +1</th><th class="n">zeros</th></tr>
        ${ls.map((l) => `<tr><td class="small">${l.layer}</td><td class="mono">${l.shape.join("×")}</td><td class="n mono">${l.scale.toFixed(4)}</td><td data-share="${l.neg},${l.zero},${l.pos}"></td><td class="n">${pct(l.zero, 0)}</td></tr>`).join("")}</table></div></div>
      <div class="card"><h4>3 · 8-bit activations, per token</h4>
        <p class="small">Each token's vector is scaled by its own largest value and rounded to integers between −128 and 127. Pick a token; the vector is its real embedding in the trained model.</p>
        <div class="attn-ctl small">Token <select id="actTok">${window.TEXT_STUDENT.vocab.slice(1).map((v, i) => `<option value="${i + 1}" ${v === "spo2_88_90" ? "selected" : ""}>${v}</option>`).join("")}</select></div>
        <div id="actChart"></div><div class="small" id="actInfo"></div></div>
    </div>
    <hr class="rule">
    <div class="grid g2">
      <div class="card"><h4>4 · How four weights fit in one byte</h4>
        <p class="small">Click a weight to change it. Each value is stored as a 2-bit code (−1 → 00, 0 → 01, +1 → 10), four per byte, as in <code>quantization/packing.py</code>.</p>
        <div class="bitrow" id="packW" style="margin:14px 0"></div><div class="bits" id="packB"></div><p class="small mute" id="packInfo"></p>
        <p class="small">Information per weight is log₂3 = 1.58 bits; we store 2 bits because it is simple and fast. A base-3 code of 5 weights per byte (3⁵ = 243 ≤ 256) would reach 1.6 bits.</p></div>
      <div class="card"><h4>5 · Size of each branch</h4><p class="small">Parameters stored in FP32 against the deployed package (ternary weights at 2 bits, other parts INT8 or FP32).</p><div id="sizeChart"></div>
        <p class="prov">Source: <b>python -m ternary_diagnostic size</b>, deployment configuration (Mid Defense documents).</p></div>
    </div>
    <hr class="rule">
    <div class="card"><h4>6 · Work done by the last text diagnosis</h4><div id="workBody"></div></div>`;
    // 1. heatmaps
    const lat = QD.latent; const flat = lat.flat(); const mx = Math.max(...flat.map(Math.abs));
    $("#qLatent").innerHTML = flat.map((v) => { const t = Math.min(1, Math.abs(v) / mx); const c = v < 0 ? `rgba(180,73,45,${t})` : `rgba(47,93,138,${t})`; return `<div style="background:${c}" title="${v.toFixed(4)}"></div>`; }).join("");
    const upd = () => {
      const f = +$("#fSl").value / 100; $("#fVal").textContent = f.toFixed(2); const g2 = gamma * f;
      let n = 0, z = 0, p = 0, e = 0, ss = 0;
      $("#qTern").innerHTML = flat.map((v) => { const q = Math.max(-1, Math.min(1, Math.round(v / g2))); if (q < 0) n++; else if (q > 0) p++; else z++; e += (v - q * gamma) ** 2; ss += v * v; return `<div style="background:${q < 0 ? "#B4492D" : q > 0 ? "#2F5D8A" : "#ECE6DB"}" title="${v.toFixed(4)} → ${q}"></div>`; }).join("");
      const N0 = flat.length; $("#kNeg").textContent = pct(n / N0, 0); $("#kZero").textContent = pct(z / N0, 0); $("#kPos").textContent = pct(p / N0, 0); $("#kErr").textContent = Math.sqrt(e / ss).toFixed(2);
      // histogram with cut lines
      const hs = QD.hist; const W = 520, H0 = 150, cnt = hs.counts, m2 = Math.max(...cnt); const root = C.svg(W, H0 + 24); const bw = W / cnt.length;
      cnt.forEach((c, i) => { const x0 = hs.lo + (i + 0.5) * (hs.hi - hs.lo) / cnt.length; const q = Math.abs(x0) < 0.5 * f ? 0 : Math.sign(x0);
        root.append(C.s("rect", { x: i * bw + 0.5, y: H0 - (c / m2) * H0, width: bw - 1, height: (c / m2) * H0, fill: q < 0 ? "#B4492D" : q > 0 ? "#2F5D8A" : "#CFC6B6" })); });
      [-0.5 * f, 0.5 * f].forEach((v) => { const x = (v - hs.lo) / (hs.hi - hs.lo) * W; root.append(C.s("line", { x1: x, x2: x, y1: 0, y2: H0, stroke: "#1D1B2C", "stroke-dasharray": "4 3" })); });
      [-2, -1, 0, 1, 2].forEach((v) => root.append(C.s("text", { x: (v - hs.lo) / (hs.hi - hs.lo) * W, y: H0 + 16, "text-anchor": "middle" }, String(v))));
      $("#qHist").innerHTML = ""; $("#qHist").append(root);
    };
    $("#fSl").addEventListener("input", upd); upd();
    $$("[data-share]").forEach((td) => { const [a, b, c] = td.dataset.share.split(",").map(Number); td.append(C.shareBar(a, b, c, 180, 12)); });
    // 3. activations
    const act = () => {
      const id = +$("#actTok").value; const E = MODEL.T["encoder.embedding.weight"].data; const v = Array.from(E.slice(id * 256, id * 256 + 256));
      const amax = Math.max(...v.map(Math.abs)); const step = amax / 127; const q = v.map((x) => Math.max(-128, Math.min(127, Math.round(x / step))));
      const show = 48; const W = 560, H0 = 170, root = C.svg(W, H0); const bw = W / show;
      root.append(C.s("line", { x1: 0, x2: W, y1: H0 / 2, y2: H0 / 2, class: "ax" }));
      for (let i = 0; i < show; i++) {
        const y1 = H0 / 2 - (v[i] / amax) * (H0 / 2 - 6), y2 = H0 / 2 - (q[i] * step / amax) * (H0 / 2 - 6);
        root.append(C.s("rect", { x: i * bw + 1, y: Math.min(y1, H0 / 2), width: bw - 2, height: Math.abs(y1 - H0 / 2), fill: "#DDD5C7" }));
        root.append(C.s("line", { x1: i * bw + 1, x2: i * bw + bw - 1, y1: y2, y2, stroke: "#1D1B2C", "stroke-width": 2 }));
      }
      $("#actChart").innerHTML = ""; $("#actChart").append(root);
      let err = 0, ss = 0; v.forEach((x, i) => { err += (x - q[i] * step) ** 2; ss += x * x; });
      $("#actInfo").innerHTML = `First ${show} of 256 values. Grey: FP32 value; black line: INT8 value × step. max |x| = ${amax.toFixed(4)}, step = ${step.toExponential(3)}, integers used: ${Math.min(...q)} to ${Math.max(...q)}, relative error ${Math.sqrt(err / ss).toFixed(4)}.`;
    };
    $("#actTok").addEventListener("change", act); act();
    // 4. packing
    const w4 = [1, 0, -1, 1];
    const pack = () => {
      $("#packW").innerHTML = w4.map((v, i) => `<div class="wcell" data-i="${i}" style="color:${v < 0 ? "#B4492D" : v > 0 ? "#2F5D8A" : "#77737F"}">${v > 0 ? "+1" : v < 0 ? "−1" : "0"}</div>`).join("") + `<span class="small mute" style="margin-left:8px">weights w₀ … w₃</span>`;
      const codes = w4.map((v) => v + 1); const byte = codes[0] | (codes[1] << 2) | (codes[2] << 4) | (codes[3] << 6);
      const bits = byte.toString(2).padStart(8, "0"); const cols = ["#E1E9F2", "#F7ECD5", "#DFEFE7", "#F6E4DD"];
      $("#packB").innerHTML = [3, 2, 1, 0].map((k) => `<span style="background:${cols[k]}" title="w${k}">${bits.slice((3 - k) * 2, (3 - k) * 2 + 2)}</span>`).join(" ") + ` <span class="small" style="font-family:var(--sans);letter-spacing:0">= byte ${byte}</span>`;
      $("#packInfo").textContent = `Bits from high to low: w₃ w₂ w₁ w₀ (codes ${codes.slice().reverse().join(", ")}). In FP32 these four weights take 16 bytes; here they take 1.`;
      $$("#packW .wcell").forEach((c) => c.addEventListener("click", () => { const i = +c.dataset.i; w4[i] = w4[i] === 1 ? -1 : w4[i] + 1; pack(); }));
    };
    pack();
    // 5. size
    const rows = R.project.size.slice(0, 4);
    const items = []; rows.forEach((r) => { items.push({ label: `${r[0]} · FP32`, value: +r[3], color: "#CFC6B6" }); items.push({ label: "deployed", value: +r[4], color: "#1D1B2C" }); });
    $("#sizeChart").append(C.hbars(items, { unit: " MB", digits: 2, w: 600, row: 28, labelW: 230 }));
    // 6. work
    const o = lastText ? lastText.out : TD.forward(MODEL, []);
    $("#workBody").innerHTML = `<div class="kpi"><div><b>${o.adds.toLocaleString("en-US")}</b><span>additions or subtractions (weights ±1)</span></div>
      <div><b>${(o.dense - o.adds).toLocaleString("en-US")}</b><span>products skipped (weight 0)</span></div><div><b>0</b><span>multiplications by a weight in ternary layers</span></div>
      <div><b>${o.dense.toLocaleString("en-US")}</b><span>multiply-adds the same layers need in FP32</span></div></div>
      <p class="small" style="margin-top:12px">Counted during the real forward pass of the record currently entered on the <a href="#" data-go="run">Run a patient</a> page. Each layer still multiplies once by its scale γ and the activation step. On our laptop the plain PyTorch path does not yet use special kernels for this; bitnet.cpp-style kernels are future work.</p>`;
  }

  // ====================================================================== IV. results
  function buildResults() {
    const T = R.text, A = R.audio, PR = R.project; const s = T.student;
    const ac = ["#2E7D5B", "#B4492D", "#2F5D8A"];
    $("#resBody").innerHTML = `
    <h3 style="color:var(--text)">A · Triage records — research question 1</h3>
    <div class="kpi"><div><b>0.458</b><span>teacher macro-F1 (Bio_ClinicalBERT, 110 M)</span></div><div><b>0.447</b><span>ternary student macro-F1 (3.17 M)</span></div>
      <div><b>−1.1</b><span>points drop · target ≤ 5 · met</span></div><div><b style="color:var(--red)">−7.0</b><span>points pneumonia recall on test · target ≤ 3 · not significant (p = 0.078); weighted student 76/128 · D-07</span></div></div>
    <p class="prov">Clean cohort (14,127 visits): <b>Colab run of 14 October 2026, reproduced exactly on 13 December</b> (report files in <code>Ahmed_Ibrahim/runs_clean_2026_12_13/</code>). The text model running in this browser is the selected clean-cohort student (<code>s_v2_nolayer</code>). Everything below on this page is read from files in the repository.</p>
    <div class="grid g2" style="margin-top:18px">
      <div class="card"><h4>Teacher and student, both cohorts</h4><table class="t"><tr><th>Cohort</th><th>Model</th><th class="n">Macro-F1</th><th class="n">Acc.</th><th class="n">AUROC</th><th class="n">Pneum. recall</th></tr>
        ${PR.text_results.map((r, i) => `<tr class="${i >= 2 ? "hl" : ""}"><td class="small">${r[0]}</td><td class="small">${r[1]}</td><td class="n">${r[2]}</td><td class="n">${r[3]}</td><td class="n">${r[4]}</td><td class="n">${r[5]}</td></tr>`).join("")}</table>
        <p class="small" style="margin-top:10px">The earlier cohort let a missing respiratory complaint reveal the label (defect D-06). We fixed the cohort and report the lower, honest clean result as the headline.</p></div>
      <div class="card"><div class="card-h"><h4>Confusion matrix · ternary student</h4><span class="tiny mute">clean cohort · ${s.n_test.toLocaleString("en-US")} test visits</span></div>
        <div id="txtCM"></div><p class="small mute" style="margin-top:8px">Rows: true class; columns: predicted. Diagonal outlined. Accuracy ${pct(s.accuracy)}, macro-F1 ${s.macro_f1.toFixed(3)}, AUROC ${s.auroc.toFixed(3)}, ECE ${s.ece.toFixed(3)}.</p></div>
    </div>
    <div class="grid g2" style="margin-top:22px">
      <div class="card"><div class="card-h"><h4>Training of the student</h4><span class="tiny mute">run ${s.run}, ${s.history.length} epochs</span></div><div id="txtCurve"></div>
        <div class="legend"><span><i style="background:#2E7D5B"></i>validation macro-F1</span><span><i style="background:#2F5D8A"></i>validation AUROC</span></div></div>
      <div class="card"><div class="card-h"><h4>Loss terms per epoch (log scale)</h4></div><div id="txtLoss"></div>
        <div class="legend"><span><i style="background:#1D1B2C"></i>label CE</span><span><i style="background:#A87410"></i>distillation KL</span><span><i style="background:#B4492D"></i>layer matching</span></div>
        <p class="small" style="margin-top:8px">In earlier runs the summed layer-matching loss started about 300 times larger than the label loss and dominated training; the selected clean run (<code>s_v2_nolayer</code>) trains without it, so that line is absent.</p></div>
    </div>
    <div class="card" style="margin-top:22px"><h4>Student sweep (selected by validation macro-F1 only)</h4><table class="t"><tr><th>Run</th><th class="n">Epochs</th><th class="n">Val F1</th><th class="n">Test F1</th><th class="n">Acc.</th><th class="n">AUROC</th><th class="n">Pneum. recall</th></tr>
      ${T.sweep.map((r, i) => `<tr class="${i === 0 ? "hl" : ""}"><td class="mono">${r.name}</td><td class="n">${r.epochs}</td><td class="n">${r.val_f1.toFixed(4)}</td><td class="n">${r.test_f1.toFixed(4)}</td><td class="n">${r.acc.toFixed(4)}</td><td class="n">${r.auroc.toFixed(3)}</td><td class="n">${r.pneumonia.toFixed(3)}</td></tr>`).join("")}</table>
      <p class="prov">Source: <b>Ahmed_Ibrahim/runs_clean_2026_12_13/results/summary.json</b> and each run's reports. The highlighted run is the one running live in this site.</p></div>

    <hr class="rule">
    <h3 style="color:var(--audio)">B · Lung sounds — the 1.58-bit ternary student (Furqan's audio pipeline)</h3>
    <div class="kpi"><div><b>${A.pooled.macro_f1.toFixed(3)}</b><span>macro-F1, pooled out-of-fold</span></div><div><b>${pct(A.pooled.accuracy)}</b><span>accuracy (${A.confusion.reduce((s0, r, i) => s0 + r[i], 0)} of ${A.patients})</span></div>
      <div><b>${A.pooled.auroc.toFixed(3)}</b><span>macro AUROC</span></div><div><b>${A.patients}</b><span>patients, 5 folds, split by patient</span></div></div>
    <p class="prov">Source: <b>fold_1…5_ternary_oof.json</b> of the run of 9 December 2026: the 1.58-bit student, ${A.arch.params ? A.arch.params.toLocaleString("en-US") + " parameters, " : ""}${A.arch.packed_mb ? A.arch.packed_mb + " MB packed, " : ""}distilled from Audio DASS (classes ${A.classes.join(", ")}). The confusion matrix and ROC curves are recomputed here from the saved predictions.</p>
    <div class="grid g3" style="margin-top:18px">
      <div class="card"><h4>Confusion matrix</h4><div id="audCM"></div><p class="small mute" style="margin-top:8px">${A.class_counts.map((c, i) => `${A.classes[i]} ${c}`).join(" · ")} patients. Pneumonia is rare: we report it as exploratory.</p></div>
      <div class="card"><h4>ROC curves</h4><div id="audROC"></div><div class="legend">${A.classes.map((c, i) => `<span><i style="background:${ac[i]}"></i>${c} · AUC ${A.roc[c].auc.toFixed(3)}</span>`).join("")}</div></div>
      <div class="card"><h4>By source dataset</h4><div id="audHosp"></div><p class="small mute">Accuracy on unseen patients from each source; shows the dataset effect (KAUH COPD is the weak spot); leave-one-dataset-out is the next test.</p></div>
    </div>
    <div class="grid g2" style="margin-top:22px">
      <div class="card"><div class="card-h"><h4>Validation macro-F1 per fold</h4><span class="seg" id="foldSeg">${A.folds.map((f) => `<button data-f="${f.fold - 1}" class="${f.fold === 1 ? "on" : ""}">${f.fold}</button>`).join("")}</span></div><div id="audCurve"></div>
        <div class="legend"><span><i style="background:#B4492D"></i>val macro-F1 (selected fold)</span><span><i style="background:#1D1B2C"></i>train loss</span><span><i style="background:#77737F"></i>val loss</span></div><p class="small" id="foldInfo"></p></div>
      <div class="card"><h4>Per fold and later runs</h4><table class="t"><tr><th>Fold</th><th class="n">Patients</th><th class="n">Macro-F1</th><th class="n">AUROC</th><th class="n">Best epoch</th></tr>
        ${A.folds.map((f) => `<tr><td>${f.fold}</td><td class="n">${f.patients}</td><td class="n">${f.macro_f1.toFixed(3)}</td><td class="n">${f.auroc.toFixed(3)}</td><td class="n">${f.best_epoch}</td></tr>`).join("")}</table>
        <table class="t" style="margin-top:16px"><tr><th>Run</th><th class="n">Patients</th><th class="n">Macro-F1</th><th class="n">AUROC</th></tr>
        ${A.runs.map((r, i) => `<tr><td class="small">${r.label}</td><td class="n">${r.patients}</td><td class="n">${r.macro_f1.toFixed(3)}</td><td class="n">${r.auroc.toFixed(3)}</td></tr>`).join("")}</table>
        <p class="small mute" style="margin-top:8px">Development runs that chose the architecture; the 3-fold runs cover fewer patients and are not directly comparable.</p></div>
    </div>
    ${R.project.audio_compression ? `<div class="card" style="margin-top:22px"><h4>Teacher, FP32, INT8 and 1.58-bit ternary students · 5 folds · 190 patients · 7 and 9 Dec 2026</h4>
      <table class="t"><tr><th>Model</th><th class="n">Disk MB</th><th class="n">CPU ms / 5 s</th><th class="n">Accuracy</th><th class="n">Macro-F1</th><th class="n">AUROC</th><th class="n">Pneumonia sens.</th></tr>
      ${R.project.audio_compression.map((r, i) => `<tr class="${i === 3 ? "hl" : ""}">${r.map((c, j) => `<td class="${j ? "n" : "small"}">${c}</td>`).join("")}</tr>`).join("")}</table>
      <p class="small mute" style="margin-top:8px">Source: stage5b_part2_final_4way_thesis_report.txt and stage5b_part1_int8_vs_fp32_report.txt in the audio pipeline. The ternary student is packed at 2 bits per weight and keeps its teacher's macro-F1 (NFR-03, NFR-04 met for audio; pneumonia exploratory with 17 patients). It reads a 64-bin log-Mel spectrogram and is not yet loaded into the integrated engine.</p></div>` : ""}

    <hr class="rule">
    <h3>C · Deployment constraints — measured on the team laptop</h3>
    <div class="card"><h4>Edge footprint of the members' own pipelines · ${R.project.edge.date.slice(0, 10)} · TC-P05</h4>
      <table class="t"><tr>${R.project.edge_headers.map((h, j) => `<th class="${j ? "n" : ""}">${h}</th>`).join("")}</tr>
      ${R.project.edge_rows.map((r, i) => `<tr class="${i === R.project.edge_rows.length - 1 ? "hl" : ""}">${r.map((c, j) => `<td class="${j ? "n" : "small"}">${c}</td>`).join("")}</tr>`).join("")}</table>
      <div id="edgeChart" style="margin-top:14px"></div>
      <p class="prov">${R.project.edge_device}. Each member's own preprocessing and model in deployment form; 3 sessions × 150 runs (tools/edge_benchmark.py). Lung sound = a 20 s recording, all 4 chunks. Python + PyTorch take ${Math.round(R.project.edge.runtime_baseline_mb)} MB before any model loads. The 2-bit weights save size and memory today; a speed-up needs a ternary kernel (Semester 8).</p></div>
    <p class="small mute" style="margin:14px 0 8px">Below: the integration package of 4 December, with the engine's untrained reference encoders.</p>
    <div class="grid g2"><div class="card"><h4>Latency (median, ms)</h4><div id="latChart"></div><p class="prov">4 December 2026, 6 CPU threads, plain PyTorch, package with untrained weights (time does not depend on weight values).</p></div>
      <div class="card"><h4>Deployed size (MB)</h4><div id="szChart"></div><p class="prov">Peak memory during a full diagnosis: 425 MB (limit 2 GB).</p></div></div>`;
    $("#txtCM").append(C.confusion(s.confusion, CLASSES, "46,125,91"));
    const hs = s.history;
    $("#txtCurve").append(C.lines([{ name: "F1", color: "#2E7D5B", values: hs.map((x) => x.val_f1), mark: hs.indexOf(hs.reduce((a, b) => (b.val_f1 > a.val_f1 ? b : a))) },
      { name: "AUROC", color: "#2F5D8A", values: hs.map((x) => x.val_auroc) }], { yMin: 0.35, yMax: 0.85, digits: 2 }));
    $("#txtLoss").append(C.lines([{ color: "#1D1B2C", values: hs.map((x) => x.ce) }, { color: "#A87410", values: hs.map((x) => x.kd) }, ...(hs.every((x) => x.layers != null) ? [{ color: "#B4492D", values: hs.map((x) => x.layers) }] : [])], { log: true }));
    $("#audCM").append(C.confusion(A.confusion, A.classes, "180,73,45"));
    $("#audROC").append(C.roc(A.classes.map((c, i) => ({ color: ac[i], points: A.roc[c].points }))));
    const hosp = []; A.hospitals.forEach((hh) => hosp.push({ label: `${hh.dataset} (${hh.correct}/${hh.total})`, value: hh.correct / hh.total * 100, color: "#B4492D" }));
    $("#audHosp").append(C.hbars(hosp, { max: 100, unit: " %", digits: 1, w: 420, labelW: 150 }));
    const fold = (k) => {
      const f = A.folds[k]; $$("#foldSeg button").forEach((b) => b.classList.toggle("on", +b.dataset.f === k));
      const mxl = Math.max(...f.train_loss, ...f.val_loss);
      const cv = $("#audCurve"); cv.innerHTML = "";
      cv.append(C.lines([{ color: "#B4492D", values: f.val_f1, mark: f.best_epoch - 1, width: 2.4 }, { color: "#1D1B2C", values: f.train_loss.map((v) => v / mxl), width: 1.4 }, { color: "#77737F", values: f.val_loss.map((v) => v / mxl), dash: "4 3", width: 1.4 }], { yMin: 0, yMax: 1, digits: 1 }));
      $("#foldInfo").textContent = `Fold ${f.fold}: best epoch ${f.best_epoch} (circle), test macro-F1 ${f.macro_f1.toFixed(3)} on ${f.patients} unseen patients, ${f.runtime_min} min on a T4 GPU. Losses scaled to the maximum of the fold.`;
    };
    $$("#foldSeg button").forEach((b) => b.addEventListener("click", () => fold(+b.dataset.f))); fold(0);
    const lat = PR.latency.map((r) => ({ label: r[0].length > 46 ? r[0].slice(0, 44) + "…" : r[0], value: parseFloat(String(r[1]).replace(",", "")), color: parseFloat(String(r[1]).replace(",", "")) > 500 ? "#CFC6B6" : "#1D1B2C" }))
      .filter((x) => !isNaN(x.value));
    const EB = PR.edge.branches, ec = { audio: "#B4492D", image: "#2F5D8A", text: "#2E7D5B" }, en = { audio: "Lung sound (20 s)", image: "Chest X-ray (1024 px)", text: "Triage record" };
    $("#edgeChart").append(C.hbars([...Object.keys(EB).map((k) => ({ label: en[k], value: Math.round(EB[k].latency_end_to_end_ms.median_ms), color: ec[k] })),
      { label: "One patient, all three", value: Math.round(PR.edge.system.sequential_end_to_end_median_ms), color: "#1D1B2C" }], { target: 500, targetLabel: "limit 500 ms", digits: 0, unit: " ms", w: 900, labelW: 230 }));
    $("#latChart").append(C.hbars(lat, { target: 500, targetLabel: "limit 500 ms", digits: 0, unit: " ms", w: 640, labelW: 300 }));
    $("#szChart").append(C.hbars(PR.size.map((r) => ({ label: r[0], value: +r[4], color: r[0] === "Total" ? "#1D1B2C" : "#77737F" })), { target: 4, targetLabel: "limit 4 MB", unit: " MB", w: 640, labelW: 230 }));
  }

  // ====================================================================== V. evidence
  function buildEvidence() {
    const PR = R.project; const tb = PR.tests.by_file;
    const defects = PR.defects.slice().sort((a, b) => a[1].localeCompare(b[1]));
    const changes = PR.changes;
    $("#eviBody").innerHTML = `
    <div class="kpi"><div><b>${PR.tests.total}</b><span>automated tests · 0 failures · ${Math.round(PR.tests.seconds)} s</span></div><div><b>${PR.n_fr + PR.n_nfr}</b><span>requirements (${PR.n_fr} functional, ${PR.n_nfr} non-functional), each traced to tests</span></div>
      <div><b>${PR.defects.length}</b><span>defects logged: ${PR.defects.filter((d) => d[5] === "Fixed").length} fixed, ${PR.defects.filter((d) => d[5] === "Mitigated").length} mitigated, ${PR.defects.filter((d) => d[5] === "Open").length} open</span></div><div><b>${PR.n_refs}</b><span>IEEE references, all cited</span></div></div>
    <div class="grid g2" style="margin-top:22px">
      <div class="card"><h4>Tests by module</h4><div id="testChart"></div><p class="prov">Source: <b>g2_documents/build/junit_2026-12-13.xml</b> (pytest JUnit report): 233 tests, all pass (227 on 4 December).</p></div>
      <div class="card"><h4>Defects found and how they were closed</h4><div class="timeline">${defects.map((d) => `<div class="ev ${d[5] === "Fixed" ? "fixed" : d[5] === "Open" ? "open" : "mit"}"><div class="d">${d[1]} · ${d[0]} · ${d[3].toUpperCase()} · ${d[5].toUpperCase()}</div><div class="small"><b>${d[2]}</b><br><span class="mute">${d[4]}</span></div></div>`).join("")}</div></div>
    </div>
    <div class="card" style="margin-top:22px"><h4>What we changed after the Proposal Defense, and why</h4><table class="t"><tr><th>Date</th><th>Change</th><th>Reason</th><th>Affects</th></tr>
      ${changes.map((c) => `<tr><td class="mono" style="white-space:nowrap">${c[0]}</td><td class="small">${c[1]}</td><td class="small">${c[2]}</td><td class="small mono">${c[3]}</td></tr>`).join("")}</table>
      <p class="prov">Source: SRS and Literature Review, Appendix C (built from <b>g2_documents/build/spec.py</b>).</p></div>
    <div class="card" style="margin-top:22px"><h4>How this explorer stays honest</h4>
      <ul class="small" style="margin:0;padding-left:18px;line-height:1.8">
        <li>All charts read <code>assets/data/results.js</code>, generated by <code>tools/build_data.py</code> from the run reports, the audio out-of-fold predictions, the JUnit report and the Mid Defense data file.</li>
        <li>The text student running in the browser is exported from <code>Ahmed_Ibrahim/runs_clean_2026_12_13/results/best_student_text.pt</code> (clean cohort). The browser port matched PyTorch on the earlier weights (largest difference 0.0004, <code>tools/reference_cases_torch_earlier_weights.json</code>); <code>tools/verify_model.js</code> checks tokens, teacher text, quality features and probabilities.</li>
        <li>Outputs that are not from a trained model (audio and X-ray branches, reliability scores) are labelled <span class="tag st-sim" style="font-size:10px"><i></i>simulated</span> wherever they appear.</li>
        <li>The lung sounds and radiographs on the Run page are generated in the browser; no patient data is stored in this folder.</li></ul></div>`;
    $("#testChart").append(C.hbars(Object.entries(tb).map(([k, v]) => ({ label: k.replace("test_", "").replace(/_/g, " "), value: v, color: "#1D1B2C" })), { digits: 0, w: 600, row: 26, labelW: 200 }));
  }

  // ====================================================================== start
  drawPipe(); buildPipeExtras(); buildRun();
  window.APP = { PRESETS, SIM, MODEL, VOCAB, openNode: (id) => { go("pipe"); setTimeout(() => openDrawer(id), 30); } };
  const qs = new URLSearchParams(location.search);
  if (qs.get("node") && P.N[qs.get("node")]) setTimeout(() => openDrawer(qs.get("node")), 50);
  if (qs.get("case")) applyPreset(+qs.get("case"));
  if (qs.get("autorun")) setTimeout(() => runDiagnosis(), 50);
  const start = (location.hash || (qs.get("node") || qs.get("autorun") ? "#pipe" : "#tour")).slice(1);
  if (["tour", "pipe", "run", "bits", "res", "evi"].includes(start)) go(start);
})();
