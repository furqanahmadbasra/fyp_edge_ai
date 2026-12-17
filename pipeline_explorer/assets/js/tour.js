/* "Watch it work": a self-playing, scrubbable film of one patient travelling through every component.
   Every scene is a pure function of its progress p (0..1), so play, pause, seek and step all show the same frames.
   Real: preprocessing of the sound and the image, the tokenizer and the trained ternary text student.
   Simulated (and labelled): audio and X-ray branch outputs, reliability scores. */
(function () {
  "use strict";
  const R = window.RESULTS, P = window.PIPE, M = window.Media, TD = window.TD;
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const CL = ["Normal", "Pneumonia", "COPD", "Other respiratory"];
  const HEX = { audio: "#B4492D", image: "#2F5D8A", text: "#2E7D5B", fuse: "#1D1B2C" };
  const NAME = { audio: "Lung sound", image: "Chest X-ray", text: "Triage record" };
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const seg = (p, a, b) => clamp((p - a) / (b - a));
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  const E = (p, a, b) => ease(seg(p, a, b));
  const lerp = (a, b, t) => a + (b - a) * t;
  const fmt = (n) => Math.round(n).toLocaleString("en-US");
  const W = 1040, H = 560; // design size of the stage; scaled to fit

  function el(parent, html, style) {
    const t = document.createElement("template"); t.innerHTML = html.trim(); const e = t.content.firstElementChild;
    if (style) Object.assign(e.style, style); parent.append(e); return e;
  }
  const at = (x, y, w, hh) => ({ position: "absolute", left: x + "px", top: y + "px", width: w != null ? w + "px" : undefined, height: hh != null ? hh + "px" : undefined });
  function canvas(parent, w, hh, x, y, cw, ch) { const c = el(parent, `<canvas width="${cw || w}" height="${ch || hh}"></canvas>`, at(x, y, w, hh)); return c; }
  function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

  // ------------------------------------------------------------------ the patient
  const entropy = (p) => -p.reduce((s, v) => s + (v > 0 ? v * Math.log(v) : 0), 0) / Math.log(p.length);
  const norm = (p) => { const s = p.reduce((a, b) => a + b, 0) || 1; return p.map((v) => v / s); };
  const softmax = (z) => { const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
  function prepare(ci) {
    const A = window.APP, pr = A.PRESETS[ci], D = { ci, name: pr.name, has: { audio: !!pr.audio, image: !!pr.image, text: !!pr.rec } };
    if (pr.audio) {
      const x = M.synthLung(pr.audio, 20, { normal: 11, crackles: 7, wheeze: 5 }[pr.audio]);
      const starts = M.windowStarts(x.length), chosen = M.selectWindows(starts.length), q = M.audioQuality(x, x.length / M.SR);
      D.audio = { kind: pr.audio, x, starts, chosen, q, p: norm(pr.simA || A.SIM.audio[pr.audio]),
        qs: (q[0] + (1 - q[1]) + q[2] + q[3] + (1 - q[4])) / 5 };
    }
    if (pr.image) {
      const raw = M.phantom(pr.image, 512, 3), cl = M.clahe(raw, 2.0, 8), proc = M.squareResize(cl, 224), q = M.imageQuality(raw);
      D.image = { kind: pr.image, raw, cl, proc, q, p: norm(pr.simI || A.SIM.image[pr.image]), qs: (q[1] + (1 - q[2]) + (1 - q[3]) + q[4] + q[5]) / 5 };
    }
    if (pr.rec) {
      const rec = Object.assign({ complaints: [] }, pr.rec), toks = TD.tokenize(rec), ids = toks.map((t) => A.VOCAB.indexOf(t.token));
      const t0 = performance.now(), out = TD.forward(A.MODEL, ids), ms = performance.now() - t0, q = TD.qualityFeatures(rec);
      D.text = { rec, toks, out, ms, q, p: out.probs, qs: (q[0] + q[2] + q[3] + q[4] + q[5]) / 5, removed: TD.removedDiagnosisWords(rec.chief_complaint) };
    }
    const mods = ["audio", "image", "text"].filter((m) => D.has[m]);
    const rows = mods.map((m) => { const p = D[m].p, pmax = Math.max(...p), Hh = entropy(p), q = D[m].qs; return { m, p, pmax, H: Hh, q, r: 3 * q + 2 * pmax - 2 * Hh, top: p.indexOf(pmax) }; });
    const al = softmax(rows.map((r) => r.r)); rows.forEach((r, i) => { r.alpha = al[i]; });
    const fused = softmax([0, 1, 2, 3].map((c) => rows.reduce((s, r) => s + r.alpha * Math.log(Math.max(r.p[c], 1e-6)), 0)));
    const confident = rows.filter((r) => r.pmax >= 0.7);
    D.fusion = { rows, fused, top: fused.indexOf(Math.max(...fused)), confident, conflict: new Set(confident.map((r) => r.top)).size >= 2 };
    return D;
  }

  // ------------------------------------------------------------------ shared pieces
  function meters(parent, x, y, w, names, vals, color, title) {
    const box = el(parent, `<div class="tv-meters"><div class="kicker">${title}</div>${names.map((n, i) => `<div class="m"><span>${n}</span><div class="b"><i style="background:${color}"></i></div><b>${vals[i].toFixed(2)}</b></div>`).join("")}</div>`, at(x, y, w));
    const bars = $$(".b i", box), nums = $$(".m b", box), rows = $$(".m", box);
    return (t) => rows.forEach((r, i) => { const k = E(t, i * 0.1, i * 0.1 + 0.45); r.style.opacity = 0.15 + 0.85 * seg(t, i * 0.1, i * 0.1 + 0.15); bars[i].style.width = (clamp(vals[i]) * 100 * k).toFixed(1) + "%"; nums[i].textContent = (vals[i] * k).toFixed(2); });
  }
  function probChart(parent, x, y, w, p, color, label) {
    const box = el(parent, `<div class="tv-probs">${label ? `<div class="kicker">${label}</div>` : ""}${p.map((v, i) => `<div class="r"><span>${CL[i]}</span><div class="b"><i style="background:${color}"></i></div><b></b></div>`).join("")}</div>`, at(x, y, w));
    const bars = $$(".b i", box), nums = $$(".r b", box), rows = $$(".r", box); const k0 = p.indexOf(Math.max(...p));
    const f = (t) => { p.forEach((v, i) => { const k = E(t, i * 0.06, 0.6 + i * 0.06); bars[i].style.width = (v * 100 * k).toFixed(1) + "%"; nums[i].textContent = (v * 100 * k).toFixed(1) + "%"; }); rows[k0].classList.toggle("top", t > 0.75); };
    f.el = box; return f;
  }
  function chip(parent, text, color, x, y, extra = "") { return el(parent, `<span class="tv-chip ${extra}" style="--c:${color}">${text}</span>`, { position: "absolute", left: x + "px", top: y + "px" }); }
  function note(parent, html, x, y, w, color) { return el(parent, `<div class="tv-note" style="--c:${color || "#1D1B2C"}">${html}</div>`, at(x, y, w)); }
  const show = (e, o, dy = 10) => { e.style.opacity = o; e.style.transform = `translateY(${(1 - o) * dy}px)`; };
  function waveImage(x, w, hh, color) { const c = document.createElement("canvas"); c.width = w; c.height = hh; M.drawWave(c, x, { color }); return c; }
  function specImage(x, w, hh) { const c = document.createElement("canvas"); c.width = w; c.height = hh; M.drawSpectrogram(c, x); return c; }
  function imgCanvas(img) { const c = document.createElement("canvas"); M.toCanvas(img, c); return c; }

  // ------------------------------------------------------------------ scene: camera over the real pipeline diagram
  function nodeBox(svg, id) {
    const g = $(`.node[data-id="${id}"]`, svg); const m = /translate\(([-\d.]+),([-\d.]+)\)/.exec(g.getAttribute("transform")); const r = $("rect.box", g);
    return { x: +m[1], y: +m[2], w: +r.getAttribute("width"), h: +r.getAttribute("height") };
  }
  function mapScene(D, cfg) {
    return (b) => {
      const svg = $("#pipe").cloneNode(true); svg.removeAttribute("id"); svg.setAttribute("class", "pipe tv-map");
      svg.setAttribute("preserveAspectRatio", "xMidYMid meet"); Object.assign(svg.style, at(0, 0, W, 430));
      $$("circle[r='6'],circle[r='7']", svg).forEach((c) => { if (!c.closest(".node")) c.remove(); });
      b.append(svg);
      const full = [0, 0, 1400, 640]; const fb = nodeBox(svg, cfg.to);
      const vw = cfg.zoomW || 560, vh = vw * 430 / W; const target = [fb.x + fb.w / 2 - vw / 2, fb.y + fb.h / 2 - vh / 2, vw, vh];
      const nodes = $$(".node", svg).map((g) => ({ g, id: g.dataset.id, lane: P.N[g.dataset.id].lane }));
      let card = null;
      if (cfg.intro) {
        card = el(b, `<div class="tv-patient"><div class="kicker">The patient</div><b>${D.name}</b>
          ${["audio", "image", "text"].map((m) => `<div class="in ${D.has[m] ? "" : "no"}" style="--c:${HEX[m]}"><i></i>${NAME[m]}<span>${D.has[m] ? "provided" : "not provided"}</span></div>`).join("")}</div>`, at(24, 18, 270));
      }
      return (p) => {
        const z = E(p, cfg.zoomFrom || 0.72, 1); const vb = full.map((v, i) => lerp(v, target[i], z));
        svg.setAttribute("viewBox", vb.map((v) => v.toFixed(1)).join(" "));
        const focus = cfg.sequence ? cfg.sequence.find(([a, c]) => p >= a && p < c) : null;
        nodes.forEach((n) => {
          let o = 1, hl = false;
          if (focus) { const want = focus[2]; o = want.includes(n.lane) ? 1 : 0.22; hl = want.includes(n.lane); }
          if (z > 0) { const near = n.lane === P.N[cfg.to].lane || n.id === cfg.to; o = lerp(o, near ? 1 : 0.18, z); hl = n.id === cfg.to; }
          if (cfg.missing && cfg.missing.includes(n.lane)) o = Math.min(o, 0.15);
          n.g.style.opacity = o.toFixed(2);
          const r = $("rect.box", n.g); r.style.stroke = hl ? (HEX[n.lane] || "#1D1B2C") : ""; r.style.strokeWidth = hl ? 2.6 : "";
        });
        if (card) show(card, E(p, 0.02, 0.12) * (1 - E(p, 0.7, 0.8)));
      };
    };
  }

  // ------------------------------------------------------------------ scenes: lung sound
  function sAudioIn(D) {
    return (b) => {
      const A = D.audio, img = waveImage(A.x, 960, 170, HEX.audio);
      const cv = canvas(b, 960, 170, 40, 40), ctx = cv.getContext("2d");
      const rec = el(b, `<div class="tv-rec"><i></i>REC</div>`, at(40, 8));
      const clock = el(b, `<div class="tv-clock"></div>`, at(700, 4, 300));
      const listen = el(b, `<button class="btn ghost sm tv-listen">▶ Listen to it</button>`, at(860, 222));
      listen.addEventListener("click", (e) => { e.stopPropagation(); M.play(A.x); });
      const facts = [["4,000", "numbers per second (4 kHz)"], ["20.0 s", "of breathing recorded"], ["80,000", "numbers in all"], ["20,000", "numbers in each 5-second chunk"]]
        .map((f, i) => el(b, `<div class="tv-fact"><b>${f[0]}</b><span>${f[1]}</span></div>`, at(40 + i * 205, 270, 190)));
      return (p) => {
        const k = E(p, 0.05, 0.62), x = k * 960;
        ctx.clearRect(0, 0, 960, 170); ctx.strokeStyle = "#DDD5C7"; ctx.beginPath(); ctx.moveTo(0, 85); ctx.lineTo(960, 85); ctx.stroke();
        ctx.drawImage(img, 0, 0, x, 170, 0, 0, x, 170);
        if (k > 0 && k < 1) { ctx.fillStyle = HEX.audio; ctx.fillRect(x - 1, 0, 2, 170); }
        rec.style.opacity = k > 0 && k < 1 ? (Math.floor(p * 40) % 2 ? 1 : 0.35) : 0.25;
        clock.textContent = `t = ${(k * 20).toFixed(1)} s · ${fmt(k * 20 * M.SR)} samples`;
        facts.forEach((f, i) => show(f, E(p, 0.3 + i * 0.12, 0.42 + i * 0.12)));
        listen.style.opacity = E(p, 0.62, 0.7);
      };
    };
  }
  function sAudioPre(D) {
    return (b) => {
      const A = D.audio, img = waveImage(A.x, 960, 116, HEX.audio), n = A.starts.length, len = A.x.length, win = 5 * M.SR;
      const cv = canvas(b, 960, 116, 40, 18); cv.getContext("2d").drawImage(img, 0, 0);
      const ov = el(b, `<div></div>`, at(40, 14, 960, 124));
      const wins = A.starts.map((st, i) => el(ov, `<div class="tv-win"><span>c${i + 1}</span></div>`, at(st / len * 960, (i % 2) * 6, Math.min(win, len - st) / len * 960, 112)));
      // band bar
      const band = el(b, `<div class="tv-band"><div class="ax"><i></i></div><div class="lab"><span>0 Hz</span><span>500</span><span>1,000</span><span>1,500</span><span>2,000 Hz</span></div>
        <div class="cap"><b>4 kHz, 100–1,950 Hz kept</b> · where breath sounds, crackles and wheezes are · heartbeat and hum removed</div></div>`, at(40, 150, 960));
      const fill = $(".ax i", band);
      // the first two chunks → their log-mel pictures (every chunk is read; two are drawn)
      const cards = A.chosen.slice(0, 2).map((ci, j) => {
        const st = A.starts[ci], piece = A.x.subarray(st, st + win);
        const card = el(b, `<div class="tv-spec"><div class="kicker">Chunk c${ci + 1} · log-mel 64 × 157 · ${(st / M.SR).toFixed(1)}–${((st + win) / M.SR).toFixed(1)} s</div></div>`, at(40 + j * 345, 222, 330));
        const c = canvas(card, 330, 140, 0, 22), sp = specImage(piece, 330, 140);
        return { card, c, sp, ci };
      });
      const q = meters(b, 745, 222, 255, ["signal-to-noise", "clipping", "duration", "level", "silence", "flatness"], A.q, HEX.audio, "Engine quality measures");
      return (p) => {
        show(band, E(p, 0.02, 0.1) * (1 - 0.55 * E(p, 0.3, 0.4)));
        fill.style.left = (100 / 2000 * 100) + "%"; fill.style.width = ((1850 / 2000) * 100 * E(p, 0.06, 0.2)) + "%";
        wins.forEach((w, i) => {
          const on = A.chosen.includes(i), a = E(p, 0.24 + i * 0.035, 0.3 + i * 0.035), pick = E(p, 0.52, 0.58);
          w.style.opacity = (a * (on ? 1 : lerp(1, 0.22, pick))).toFixed(2);
          w.classList.toggle("on", on && pick > 0.5); $("span", w).textContent = `c${i + 1}${on && pick > 0.5 ? " ✓" : ""}`;
        });
        cards.forEach((o, j) => {
          const a = E(p, 0.6 + j * 0.04, 0.68 + j * 0.04); show(o.card, a, 30);
          const r = E(p, 0.66 + j * 0.03, 0.84 + j * 0.03), ctx = o.c.getContext("2d"); ctx.clearRect(0, 0, 330, 140);
          ctx.fillStyle = "#F7F3EC"; ctx.fillRect(0, 0, 330, 140); if (r > 0) ctx.drawImage(o.sp, 0, 0, 330 * r, 140, 0, 0, 330 * r, 140);
        });
        q(seg(p, 0.68, 0.9));
      };
    };
  }
  function stageRow(b, stages, color, y) {
    return stages.map((s, i) => el(b, `<div class="tv-st" style="--c:${color}"><div class="kicker">${s[0]}</div><b>${s[1]}</b><div class="vis"></div><span>${s[2]}</span></div>`, at(40 + i * 245, y, 225, 250)));
  }
  function packet(b, color) { return el(b, `<div class="tv-packet" style="background:${color}"></div>`, at(0, 0)); }
  function sAudioEnc(D) {
    return (b) => {
      const st = stageRow(b, [["1 · Front end", "Log-mel", "64 mel bands × 157 frames"], ["2 · Stem", "Convolutions", "64 → 192 channels, 79 frames"],
        ["3 · Sequence", "4 ternary Mamba blocks", "alternate directions, state 16"], ["4 · Summary", "Pooling", "mean + top-8 → 256 numbers"]], HEX.audio, 30);
      const v = st.map((s) => $(".vis", s));
      v[0].innerHTML = `<svg viewBox="0 0 200 90">${[...Array(8)].map((_, i) => `<path d="M${i * 24},85 Q${i * 24 + 12},${10 + (i % 3) * 14} ${i * 24 + 24},85" fill="none" stroke="${HEX.audio}" stroke-width="2"/>`).join("")}</svg>`;
      v[1].innerHTML = `<div class="cols">${[34, 46, 64].map((hh, i) => `<i style="height:${hh}px;width:${18 + i * 6}px"></i>`).join("")}</div>`;
      v[2].innerHTML = `<div class="ssm">${[...Array(12)].map(() => "<i></i>").join("")}</div>`;
      v[3].innerHTML = `<div class="vec">${[...Array(32)].map(() => "<i></i>").join("")}</div>`;
      const pk = packet(b, HEX.audio); const cells = $$(".ssm i", v[2]), vec = $$(".vec i", v[3]), cols = $$(".cols i", v[1]), paths = $$("path", v[0]);
      const r0 = rng(5); const vv = vec.map(() => r0());
      const status = note(b, `<b>Where this stands:</b> Furqan's 1.58-bit Mamba is trained (5-fold, 190 patients): <b>77.37 % accuracy, macro-F1 0.678</b> at 0.438 MB, level with its 112.7 MB teacher. It runs in his plug-and-play module and is not yet loaded into this site, so the output on the next screen is <b>simulated</b>.`, 40, 312, 960, HEX.audio);
      return (p) => {
        const k = seg(p, 0.06, 0.82) * 4; const i = Math.min(3, Math.floor(k)), f = k - Math.floor(k);
        st.forEach((s, j) => s.classList.toggle("on", j === i && p < 0.84));
        st.forEach((s, j) => { s.style.opacity = j <= i || p > 0.84 ? 1 : 0.35; });
        const x = 40 + i * 245 + 225 * clamp(f), y = 20; pk.style.transform = `translate(${x - 9}px,${y}px)`; pk.style.opacity = p > 0.05 && p < 0.84 ? 1 : 0;
        paths.forEach((pa, j) => { pa.style.opacity = i >= 0 ? (0.25 + 0.75 * clamp((k * 8) - j)) : 0.25; });
        cols.forEach((c, j) => { c.style.transform = `scaleY(${clamp(k - 1 - j * 0.25) * 1})`; });
        cells.forEach((c, j) => { const fw = (k - 2) * 24; const pos = fw < 12 ? fw : 24 - fw; c.style.background = k >= 2 && k < 3 && Math.abs(pos - j) < 1.5 ? HEX.audio : ""; });
        vec.forEach((c, j) => { c.style.opacity = k >= 3 ? clamp((k - 3) * 40 - j) * (0.25 + 0.75 * vv[j]) : 0.08; });
        show(status, E(p, 0.84, 0.92));
      };
    };
  }

  // ------------------------------------------------------------------ common tail: projector → head → reliability
  function sTail(D, m) {
    return (b) => {
      const color = HEX[m], row = D.fusion.rows.find((r) => r.m === m), real = m === "text";
      const r0 = rng({ audio: 21, image: 22, text: 23 }[m]);
      const emb = real ? D.text.out.embedding.slice(0, 64) : [...Array(64)].map(() => r0() * 2 - 1);
      const mx = Math.max(...emb.map(Math.abs));
      const grid = (title, sub) => el(b, `<div class="tv-grid8"><div class="kicker">${title}</div><div class="g">${emb.map(() => "<i></i>").join("")}</div><span>${sub}</span></div>`, {});
      const g1 = grid("Encoder output", real ? "real: first 64 of 256 numbers" : "illustration: 256 numbers"); Object.assign(g1.style, at(30, 30, 170));
      const g2 = grid("Shared space", "same space for all three inputs"); Object.assign(g2.style, at(335, 30, 170));
      const arrow1 = el(b, `<div class="tv-arrow"><b>Projector</b><span>256 → 384 → 256</span></div>`, at(206, 96, 124));
      const cells1 = $$(".g i", g1), cells2 = $$(".g i", g2);
      const arrow2 = el(b, `<div class="tv-arrow"><b>Head</b><span>${m === "audio" ? "softmax, T = 1" : "÷ temperature"}</span></div>`, at(510, 96, 84));
      const pc = probChart(b, 610, 34, 400, row.p, color, real ? "Its own answer · real trained model" : "Its own answer · simulated");
      const rel = el(b, `<div class="tv-rel" style="--c:${color}"><div class="kicker">Reliability score: how far fusion should trust this input</div>
        <div class="terms"><div><span>quality of the data</span><b>${row.q.toFixed(2)}</b><em>× 3</em></div><div><span>top probability</span><b>${row.pmax.toFixed(2)}</b><em>× 2</em></div>
        <div><span>uncertainty (entropy)</span><b>${row.H.toFixed(2)}</b><em>× −2</em></div><div class="eq"><span>r =</span><b class="rv">0.00</b></div></div>
        <span class="tiny">Simulated rule. The trained reliability network (an MLP over the embedding, quality, entropy and top probability) comes in Semester 8.</span></div>`, at(30, 268, 970));
      const terms = $$(".terms > div", rel), rv = $(".rv", rel);
      return (p) => {
        const a = E(p, 0.02, 0.12), pr = E(p, 0.12, 0.32);
        show(g1, a); show(arrow1, E(p, 0.1, 0.16)); show(g2, E(p, 0.12, 0.2)); show(arrow2, E(p, 0.3, 0.36));
        cells1.forEach((c, i) => { const v = emb[i] / mx; c.style.background = v >= 0 ? `rgba(29,27,44,${(Math.abs(v) * 0.85 + 0.05).toFixed(2)})` : `rgba(180,73,45,${(Math.abs(v) * 0.85 + 0.05).toFixed(2)})`; });
        cells2.forEach((c, i) => { const v = Math.sin(emb[i] * 3 + i) ; const k = clamp(pr * 64 - i * 0.6); c.style.background = `rgba(${v >= 0 ? "29,27,44" : "180,73,45"},${(k * (Math.abs(v) * 0.8 + 0.08)).toFixed(2)})`; c.style.borderColor = k > 0.5 ? color : ""; });
        pc(seg(p, 0.34, 0.58));
        show(rel, E(p, 0.6, 0.66));
        terms.forEach((t, i) => { t.style.opacity = 0.2 + 0.8 * E(p, 0.64 + i * 0.06, 0.7 + i * 0.06); });
        rv.textContent = (row.r * E(p, 0.82, 0.92)).toFixed(2);
      };
    };
  }

  // ------------------------------------------------------------------ scenes: chest X-ray
  function sImageIn(D) {
    return (b) => {
      const I = D.image, src = imgCanvas(I.raw); const cv = canvas(b, 340, 340, 60, 30, 512, 512), ctx = cv.getContext("2d"); cv.classList.add("tv-xr");
      const facts = [["512 × 512", "pixels in this example"], ["262,144", "grey values from 0 to 255"], ["any size", "PNG or JPEG is accepted"]]
        .map((f, i) => el(b, `<div class="tv-fact"><b>${f[0]}</b><span>${f[1]}</span></div>`, at(470, 60 + i * 92, 300)));
      const nt = note(b, `Synthetic radiograph drawn in this browser for illustration. It is not a patient image.`, 470, 345, 420, HEX.image);
      return (p) => {
        const k = E(p, 0.04, 0.5); ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 512, 512);
        ctx.globalAlpha = k; ctx.filter = `blur(${((1 - k) * 8).toFixed(1)}px)`; ctx.drawImage(src, 0, 0, 512, 512); ctx.globalAlpha = 1; ctx.filter = "none";
        facts.forEach((f, i) => show(f, E(p, 0.3 + i * 0.12, 0.42 + i * 0.12))); show(nt, E(p, 0.7, 0.8));
      };
    };
  }
  function sImagePre(D) {
    return (b) => {
      const I = D.image, raw = imgCanvas(I.raw), cl = imgCanvas(I.cl), pr = imgCanvas(I.proc);
      const cv = canvas(b, 330, 330, 40, 40, 512, 512), ctx = cv.getContext("2d"); cv.classList.add("tv-xr");
      const lab = el(b, `<div class="tv-lab"></div>`, at(40, 8, 330));
      const out = canvas(b, 224, 224, 520, 92, 224, 224); out.classList.add("tv-xr"); out.getContext("2d").drawImage(pr, 0, 0);
      const outLab = el(b, `<div class="tv-lab"><b>224 × 224</b> · square resize (Hassaan's step 3), then scaled to [−1, 1]</div>`, at(500, 330, 260));
      const arrow = el(b, `<div class="tv-arrow wide"><b>Resize</b><span>square</span></div>`, at(390, 180, 110));
      const q = meters(b, 790, 40, 220, ["brightness", "contrast", "dark share", "bright share", "sharpness", "entropy"], I.q, HEX.image, "Engine quality measures");
      return (p) => {
        const wipe = E(p, 0.3, 0.62);
        ctx.drawImage(raw, 0, 0, 512, 512);
        if (wipe > 0) { const w = 512 * wipe; ctx.drawImage(cl, 0, 0, w, 512, 0, 0, w, 512); ctx.fillStyle = "#F4B43C"; ctx.fillRect(w - 2, 0, 4, 512); }
        const tiles = E(p, 0.24, 0.32) * (1 - E(p, 0.64, 0.7));
        if (tiles > 0) { ctx.strokeStyle = `rgba(244,180,60,${0.7 * tiles})`; ctx.lineWidth = 2; for (let i = 1; i < 8; i++) { ctx.beginPath(); ctx.moveTo(i * 64, 0); ctx.lineTo(i * 64, 512); ctx.moveTo(0, i * 64); ctx.lineTo(512, i * 64); ctx.stroke(); } }
        lab.innerHTML = p < 0.28 ? "<b>Raw image</b> · first, the quality check: shorter side ≥ 256 px and not blank" : p < 0.66 ? "<b>CLAHE</b> · contrast evened out in 8 × 8 tiles, clip limit 2.0" : "<b>After CLAHE</b> · ribs and lung markings clearer";
        q(seg(p, 0.02, 0.28));
        show(arrow, E(p, 0.68, 0.74)); show(out, E(p, 0.72, 0.82), 0); out.style.transform += ` scale(${lerp(1.35, 1, E(p, 0.72, 0.86))})`; show(outLab, E(p, 0.8, 0.88));
      };
    };
  }
  function sImageEnc(D) {
    return (b) => {
      const I = D.image, pr = imgCanvas(I.proc), S = 280;
      const cv = canvas(b, S, S, 40, 40, 448, 448), ctx = cv.getContext("2d"); cv.classList.add("tv-xr");
      const pick = [[3, 4], [4, 9], [6, 3], [6, 10], [7, 5], [8, 8], [9, 4], [10, 9], [5, 6], [11, 7]];
      const tiles = pick.map(([r, c], i) => { const t = canvas(b, 34, 34, 0, 0, 16, 16); t.classList.add("tv-tile"); t.getContext("2d").drawImage(pr, c * 16, r * 16, 16, 16, 0, 0, 16, 16); return { t, r, c, i }; });
      const cls = el(b, `<div class="tv-cls">CLS</div>`, at(380, 352));
      const more = el(b, `<div class="tv-lab">… + 186 more patches = <b>196 tokens</b> + 1 class token, each a vector of 192 numbers</div>`, at(380, 395, 600));
      const blocks = [...Array(8)].map((_, i) => el(b, `<div class="tv-block" style="--c:${HEX.image}"><span>Block ${i + 1}</span><em>attention · MLP · ternary</em></div>`, at(380 + (i % 4) * 155, 40 + Math.floor(i / 4) * 70, 145)));
      const pk = packet(b, HEX.image);
      const info = el(b, `<div class="tv-lab">Ternary ViT: 8 blocks, 3 heads, dim 192 · qkv, attention output and MLP weights ternary · 3,696,835 parameters, 95.7 % ternary</div>`, at(380, 190, 610));
      const status = note(b, `<b>Where this stands:</b> Hassaan's ternary ViT student is distilled from an FP32 teacher (16 Dec, macro-F1 0.482 against 0.464); it recognises pneumonia on children's X-rays far more than on adults'. It is not loaded here, so the next output is <b>simulated</b>.`, 380, 236, 610, HEX.image);
      return (p) => {
        ctx.drawImage(pr, 0, 0, 448, 448);
        const g = E(p, 0.02, 0.14); ctx.strokeStyle = `rgba(255,255,255,${0.45 * g})`; ctx.lineWidth = 1.2;
        for (let i = 1; i < 14; i++) { const v = i * 32 * g + (1 - g) * 0; ctx.beginPath(); ctx.moveTo(i * 32, 0); ctx.lineTo(i * 32, 448 * g); ctx.moveTo(0, i * 32); ctx.lineTo(448 * g, i * 32); ctx.stroke(); void v; }
        tiles.forEach((o) => {
          const k = E(p, 0.14 + o.i * 0.025, 0.3 + o.i * 0.025); const sx = 40 + o.c * S / 14, sy = 40 + o.r * S / 14, tx = 430 + o.i * 40, ty = 352;
          o.t.style.left = lerp(sx, tx, k) + "px"; o.t.style.top = lerp(sy, ty, k) + "px"; o.t.style.opacity = k > 0 ? 1 : 0;
          o.t.style.width = o.t.style.height = lerp(S / 14, 34, k) + "px";
          if (k > 0 && k < 1) { ctx.strokeStyle = "#F4B43C"; ctx.lineWidth = 3; ctx.strokeRect(o.c * 32, o.r * 32, 32, 32); }
        });
        show(cls, E(p, 0.38, 0.44)); show(more, E(p, 0.4, 0.46));
        const k = seg(p, 0.46, 0.8) * 8; const i = Math.min(7, Math.floor(k));
        blocks.forEach((bl, j) => { show(bl, E(p, 0.44, 0.48)); bl.classList.toggle("on", j === i && p > 0.46 && p < 0.8); bl.classList.toggle("done", j < i || p >= 0.8); });
        const bx = 380 + (i % 4) * 155 + 145 * clamp(k - i), by = 30 + Math.floor(i / 4) * 70; pk.style.transform = `translate(${bx - 9}px,${by}px)`; pk.style.opacity = p > 0.46 && p < 0.8 ? 1 : 0;
        show(info, E(p, 0.5, 0.56)); show(status, E(p, 0.82, 0.9));
      };
    };
  }

  // ------------------------------------------------------------------ scenes: triage record
  const FIELDS = [["age", "Age", " years"], ["sex", "Sex", ""], ["resp_rate", "Respiratory rate", " /min"], ["spo2", "SpO2", " %"], ["temperature_c", "Temperature", " °C"], ["heart_rate", "Heart rate", " /min"], ["sbp", "Systolic BP", " mmHg"], ["chief_complaint", "Chief complaint", ""]];
  function sTextIn(D) {
    return (b) => {
      const rec = D.text.rec;
      const form = el(b, `<div class="tv-form"><div class="kicker">Triage form · filled by the health worker</div>${FIELDS.map(([k, l]) => `<div class="f"><span>${l}</span><b data-k="${k}"></b></div>`).join("")}</div>`, at(60, 20, 520));
      const vals = FIELDS.map(([k, , u]) => (rec[k] === null || rec[k] === undefined || rec[k] === "" ? "not recorded" : rec[k] + u));
      const cells = $$("b", form), rows = $$(".f", form);
      const n1 = note(b, `No doctor's diagnosis is typed here: only vital signs and what the patient says. This is what a nurse records in the first minutes.`, 640, 60, 360, HEX.text);
      const n2 = note(b, `Impossible values (for example SpO2 above 100) are treated as missing. A temperature above 45 is read as Fahrenheit and converted.`, 640, 190, 360, HEX.text);
      return (p) => {
        FIELDS.forEach((f, i) => { const k = seg(p, 0.05 + i * 0.075, 0.13 + i * 0.075); const s = vals[i]; cells[i].textContent = s.slice(0, Math.round(s.length * k)) + (k > 0 && k < 1 ? "▍" : ""); rows[i].classList.toggle("on", k > 0 && k < 1); });
        show(n1, E(p, 0.3, 0.4)); show(n2, E(p, 0.6, 0.7));
      };
    };
  }
  function sTextTok(D) {
    return (b) => {
      const T = D.text, rec = T.rec, toks = T.toks;
      const src = el(b, `<div class="tv-form small"><div class="kicker">The record</div>${FIELDS.map(([k, l, u]) => `<div class="f" data-k="${k}"><span>${l}</span><b>${rec[k] === null || rec[k] === undefined ? "—" : rec[k] + u}</b></div>`).join("")}</div>`, at(30, 10, 330));
      const rows = Object.fromEntries($$(".f", src).map((r) => [r.dataset.k, r]));
      const ruler = el(b, `<div class="tv-ruler"><div class="kicker"></div><div class="line"></div><div class="mk"></div></div>`, at(390, 40, 330, 150));
      const tray = el(b, `<div class="tv-tray"><div class="kicker">Tokens the student reads</div></div>`, at(750, 10, 260, 300));
      const chips = toks.map((t, i) => chip(b, t.token, HEX.text, 0, 0, "tok"));
      const san = el(b, `<div class="tv-san"></div>`, at(390, 220, 330));
      const ex = T.removed.length ? { text: rec.chief_complaint, words: T.removed, real: true } : { text: "cough, ?pneumonia", words: ["pneumonia"], real: false };
      san.innerHTML = `<div class="kicker">${ex.real ? "Removed from this record" : "If the nurse had written a diagnosis"}</div><div class="txt">“${ex.text.replace(new RegExp(ex.words.join("|"), "ig"), (w) => `<s>${w}</s>`)}”</div><span>Diagnosis words are deleted before tokenising, otherwise the model could simply read the answer.</span>`;
      const foot = el(b, `<div class="tv-lab">Vocabulary of <b>50 tokens</b> · this record → <b>${toks.length} tokens</b> (at most 16) · no word order: each token names its own field, so a record is a set</div>`, at(30, 372, 980));
      const per = 0.66 / Math.max(1, toks.length);
      return (p) => {
        const cur = Math.floor(seg(p, 0.06, 0.72) * toks.length - 1e-9);
        Object.values(rows).forEach((r) => r.classList.remove("on"));
        toks.forEach((t, i) => {
          const k = E(p, 0.06 + i * per, 0.06 + (i + 0.8) * per); const c = chips[i];
          const key = t.field === "complaint" ? "chief_complaint" : t.field; const r = rows[key];
          const sx = 250, sy = 10 + 34 + FIELDS.findIndex((f) => f[0] === key) * 34; const tx = 762 + (i % 2) * 124, ty = 46 + Math.floor(i / 2) * 36;
          c.style.left = lerp(sx, tx, k) + "px"; c.style.top = lerp(sy, ty, k) + "px"; c.style.opacity = k > 0 ? 1 : 0;
          if (i === cur && p < 0.72 && r) r.classList.add("on");
        });
        // ruler for the token being made
        const t = toks[Math.max(0, cur)], edges = t && TD.V2_EDGES[t.field];
        if (t && p > 0.06 && p < 0.74) {
          ruler.style.opacity = 1; $(".kicker", ruler).textContent = edges ? `${TD.LABELS[t.field] || t.field}: ${t.value} falls in a band` : t.field === "complaint" ? "Complaint text: keyword found" : "Sex: one token";
          if (edges) {
            const lo = edges[0] - (edges[1] - edges[0]), hi = edges[edges.length - 1] + (edges[1] - edges[0]); const X = (v) => 10 + (clamp((v - lo) / (hi - lo))) * 310;
            const bi = edges.filter((e) => t.value >= e).length; const a = bi === 0 ? lo : edges[bi - 1], z = bi === edges.length ? hi : edges[bi];
            $(".line", ruler).innerHTML = `${edges.map((e) => `<i style="left:${X(e)}px"><span>${e}</span></i>`).join("")}<b style="left:${X(a)}px;width:${X(z) - X(a)}px"></b>`;
            $(".mk", ruler).style.left = X(t.value) + "px"; $(".mk", ruler).textContent = t.token; $(".mk", ruler).style.display = "";
          } else { $(".line", ruler).innerHTML = `<em>“${t.field === "complaint" ? rec.chief_complaint : rec.sex}” → <b>${t.token}</b></em>`; $(".mk", ruler).style.display = "none"; }
        } else ruler.style.opacity = 0;
        show(tray, E(p, 0.02, 0.08)); show(san, E(p, 0.76, 0.84)); show(foot, E(p, 0.86, 0.92));
      };
    };
  }
  function sTextEnc(D) {
    return (b) => {
      const T = D.text, toks = T.toks.length ? T.toks.map((t) => t.token) : ["[PAD]"], L = toks.length;
      const rowH = Math.min(34, 330 / L), y0 = 40;
      const list = toks.map((t, i) => chip(b, t, HEX.text, 120, y0 + i * rowH, "tok"));
      const arcs = el(b, `<svg class="tv-arcs" viewBox="0 0 110 ${L * rowH + 20}"></svg>`, at(8, y0, 110, L * rowH + 20));
      const blocks = [...Array(6)].map((_, i) => el(b, `<div class="tv-block v" style="--c:${HEX.text}"><span>${i + 1}</span></div>`, at(300 + i * 42, 40, 34, 300)));
      const bl = el(b, `<div class="tv-lab">6 ternary transformer blocks · dim 256 · 4 heads · learned from Bio_ClinicalBERT (110 M) by distillation</div>`, at(300, 350, 250));
      // inside a layer: real latent weights → ternary
      const qd = R.student_model.quant_demo, g = qd.layer_mean_abs, n = 12;
      const wbox = el(b, `<div class="tv-w"><div class="kicker">Inside block 1 · real weights</div><div class="g">${[...Array(n * n)].map(() => "<i></i>").join("")}</div><span class="cap"></span></div>`, at(590, 20, 200));
      const wc = $$(".g i", wbox), wcap = $(".cap", wbox);
      const eq = el(b, `<div class="tv-eq"></div>`, at(810, 30, 200));
      const cnt = el(b, `<div class="tv-count"><b>0</b><span>additions and subtractions in this forward pass</span><em>0 weight multiplications in the ternary layers</em><em class="ms"></em></div>`, at(812, 150, 200));
      const pk = packet(b, HEX.text);
      return (p) => {
        const k = seg(p, 0.08, 0.86) * 6, li = Math.min(5, Math.floor(k));
        blocks.forEach((bk, j) => { bk.classList.toggle("on", j === li && p > 0.08 && p < 0.86); bk.classList.toggle("done", j < li || p >= 0.86); });
        pk.style.transform = `translate(${300 + li * 42 + 8}px,${40 + 300 * clamp(k - li) - 9}px)`; pk.style.opacity = p > 0.08 && p < 0.86 ? 1 : 0;
        // attention arcs of the active layer (mean over 4 heads), real
        const A = T.out.attention[li]; let s = "";
        if (p > 0.08) for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
          if (i === j) continue; const w = (A[0][i][j] + A[1][i][j] + A[2][i][j] + A[3][i][j]) / 4; if (w < 0.12) continue;
          const ya = i * rowH + 12, yb = j * rowH + 12, r = Math.abs(yb - ya) / 2;
          s += `<path d="M108,${ya} C${108 - r * 1.1},${ya} ${108 - r * 1.1},${yb} 108,${yb}" stroke="${HEX.text}" stroke-width="${(w * 6).toFixed(2)}" fill="none" opacity="${(0.25 + w).toFixed(2)}"/>`;
        }
        arcs.innerHTML = s; arcs.style.opacity = p > 0.08 ? 1 : 0;
        list.forEach((c) => { c.style.opacity = 1; });
        // weights morph (latent shades → −1/0/+1)
        const m = E(p, 0.12, 0.34);
        wc.forEach((c, idx) => {
          const v = qd.latent[Math.floor(idx / n)][idx % n], t3 = Math.max(-1, Math.min(1, Math.round(v / g)));
          const a = clamp(Math.abs(v) / (3 * g));
          const lat = v >= 0 ? [29, 27, 44, a] : [180, 73, 45, a];
          const ter = t3 === 1 ? [29, 27, 44, 0.9] : t3 === -1 ? [180, 73, 45, 0.9] : [221, 213, 199, 0.6];
          const c4 = lat.map((x, q) => lerp(x, ter[q], m)); c.style.background = `rgba(${c4[0] | 0},${c4[1] | 0},${c4[2] | 0},${c4[3].toFixed(2)})`;
          c.textContent = m > 0.95 ? (t3 === 1 ? "+" : t3 === -1 ? "−" : "0") : "";
        });
        wcap.innerHTML = m < 0.5 ? `Trained values (first 12 × 12 of 256 × 256)` : `Each weight becomes <b>−1</b>, <b>0</b> or <b>+1</b> (γ = ${g.toFixed(4)})`;
        eq.innerHTML = `<div class="kicker">So one output needs</div>` + (p < 0.4 ? `<div class="f">y = w₁·x₁ + w₂·x₂ + …</div><span>multiply, then add</span>` :
          `<div class="f">y = γ · ( x₁ − x₂ + x₄ … )</div><span>+1 → add · −1 → subtract · 0 → skip</span>`);
        show(eq, E(p, 0.16, 0.22)); show(wbox, E(p, 0.06, 0.12)); show(bl, E(p, 0.1, 0.16));
        show(cnt, E(p, 0.42, 0.48)); $("b", cnt).textContent = fmt(T.out.adds * E(p, 0.46, 0.9));
        $(".ms", cnt).textContent = p > 0.9 ? `Measured just now in this browser: ${T.ms.toFixed(1)} ms` : "";
      };
    };
  }

  // ------------------------------------------------------------------ scenes: fusion, conflict, report
  function sFuseR(D) {
    return (b) => {
      const F = D.fusion, all = ["audio", "image", "text"];
      const rows = all.map((m, i) => {
        const r = F.rows.find((x) => x.m === m);
        return { m, r, e: el(b, `<div class="tv-frow ${r ? "" : "miss"}" style="--c:${HEX[m]}"><b>${NAME[m]}</b>${r ? `<span>says ${CL[r.top]} (${(r.pmax * 100).toFixed(0)} %) · quality ${r.q.toFixed(2)} · entropy ${r.H.toFixed(2)}</span><div class="rb"><i></i></div><em class="rv"></em>` : `<span>not provided</span><div class="rb"></div><em>—</em>`}</div>`, at(30, 30 + i * 70, 600)) };
      });
      const share = el(b, `<div class="tv-share"><div class="kicker">Weights α after a softmax over the inputs that are present</div><div class="bar">${all.map((m) => `<i style="background:${HEX[m]}" data-m="${m}"><span></span></i>`).join("")}</div></div>`, at(30, 260, 980));
      const eqs = el(b, `<div class="eq tv-eqbox">r = 3·quality + 2·top p − 2·entropy
α = softmax(r) over present inputs
missing input → α = 0, not zero-filled</div>`, at(660, 34, 350));
      const rmax = Math.max(...F.rows.map((r) => Math.abs(r.r)), 1);
      return (p) => {
        rows.forEach((o, i) => {
          show(o.e, E(p, 0.04 + i * 0.08, 0.12 + i * 0.08));
          if (o.r) { const k = E(p, 0.24 + i * 0.06, 0.44 + i * 0.06); $(".rb i", o.e).style.width = (clamp(o.r.r / rmax) * 100 * k) + "%"; $(".rv", o.e).textContent = "r = " + (o.r.r * k).toFixed(2); }
        });
        show(eqs, E(p, 0.2, 0.28)); show(share, E(p, 0.55, 0.6));
        const k = E(p, 0.6, 0.85);
        $$("i", share).forEach((seg2) => { const r = F.rows.find((x) => x.m === seg2.dataset.m); const a = r ? r.alpha : 0; const w = lerp(r ? 100 / F.rows.length : 0, a * 100, k); seg2.style.width = w + "%"; $("span", seg2).textContent = r ? `${NAME[r.m]} ${(lerp(1 / F.rows.length, a, k) * 100).toFixed(0)} %` : ""; });
      };
    };
  }
  function sFuseMix(D) {
    return (b) => {
      const F = D.fusion, n = F.rows.length;
      const cols = F.rows.map((r, i) => { const pc = probChart(b, 30, 4 + i * 140, 360, r.p, HEX[r.m], `${NAME[r.m]} · weight ${(r.alpha * 100).toFixed(0)} %${r.m === "text" ? " · real" : " · simulated"}`); pc.el.classList.add("compact"); return { r, pc, box: pc.el }; });
      const flow = el(b, `<svg class="tv-flow" viewBox="0 0 230 420">${F.rows.map((r, i) => `<path id="fl${i}" d="M0,${66 + i * 140} C120,${66 + i * 140} 110,${F.rows.length > 1 ? 190 : 66} 230,${F.rows.length > 1 ? 190 : 66}" stroke="${HEX[r.m]}" fill="none"/>`).join("")}</svg>`, at(400, 0, 230, 420));
      const paths = $$("path", flow);
      const dots = F.rows.map((r) => [...Array(5)].map(() => el(b, `<i class="tv-dot" style="background:${HEX[r.m]}"></i>`, at(0, 0))));
      const res = probChart(b, 650, n > 1 ? 110 : 4, 360, F.fused, HEX.fuse, "Combined answer");
      const eq = el(b, `<div class="tv-lab">fused = softmax( Σ α · log p ): an input with a bigger weight pulls the answer harder</div>`, at(650, 300, 360));
      return (p) => {
        cols.forEach((c, i) => { c.pc(seg(p, 0.02 + i * 0.05, 0.3 + i * 0.05)); c.box.style.opacity = 0.35 + 0.65 * clamp(c.r.alpha * n); });
        paths.forEach((pa, i) => { pa.style.strokeWidth = 1 + F.rows[i].alpha * 14; pa.style.opacity = 0.12 + 0.3 * E(p, 0.3, 0.4); });
        dots.forEach((ds, i) => ds.forEach((d, j) => {
          const t = ((p - 0.32) * 2.4 - j * 0.12); const on = t > 0 && t < 1 && p < 0.8; d.style.opacity = on ? 1 : 0;
          if (on) { const pt = paths[i].getPointAtLength(paths[i].getTotalLength() * t); d.style.transform = `translate(${400 + pt.x - 5}px,${pt.y - 5}px) scale(${0.6 + F.rows[i].alpha * 1.4})`; }
        }));
        res(seg(p, 0.5, 0.8)); show(eq, E(p, 0.82, 0.9));
      };
    };
  }
  function sConflict(D) {
    return (b) => {
      const F = D.fusion;
      const rows = F.rows.map((r, i) => el(b, `<div class="tv-crow" style="--c:${HEX[r.m]}"><b>${NAME[r.m]}</b><div class="bar"><i></i><u></u></div><span>${CL[r.top]} · ${(r.pmax * 100).toFixed(0)} %</span><em>${r.pmax >= 0.7 ? "confident" : "not confident"}</em></div>`, at(60, 40 + i * 70, 920)));
      const th = el(b, `<div class="tv-lab">threshold p ≥ 0.70</div>`, at(60 + 15 + 140 + 14 + 0.7 * 400 - 60, 12, 140));
      const verdict = el(b, F.conflict
        ? `<div class="warnbox tv-verdict"><b>Conflict.</b> ${F.confident.map((r) => `${NAME[r.m]} is confident about ${CL[r.top]}`).join("; ")}. The report will tell the health worker to review before acting.</div>`
        : `<div class="okbox tv-verdict"><b>No conflict.</b> ${F.confident.length ? `The confident inputs (${F.confident.map((r) => NAME[r.m].toLowerCase()).join(", ")}) agree.` : "No input is confident enough to raise a conflict."} The report can be read normally.</div>`, at(60, 270, 900));
      const rule = el(b, `<div class="tv-lab mono">conflict = at least 2 inputs with max p ≥ 0.7 and different top classes</div>`, at(60, 360, 900));
      return (p) => {
        rows.forEach((r, i) => { show(r, E(p, 0.04 + i * 0.08, 0.12 + i * 0.08)); const k = E(p, 0.15 + i * 0.08, 0.4 + i * 0.08); $(".bar i", r).style.width = (F.rows[i].pmax * 100 * k) + "%"; $("em", r).style.opacity = E(p, 0.45, 0.55); r.classList.toggle("conf", F.rows[i].pmax >= 0.7 && p > 0.5); });
        show(th, E(p, 0.1, 0.18)); show(verdict, E(p, 0.62, 0.72)); show(rule, E(p, 0.75, 0.82));
      };
    };
  }
  function sReport(D) {
    return (b) => {
      const F = D.fusion, k0 = F.top, rec = D.text && D.text.rec;
      const who = rec ? [rec.age ? `${rec.age} years` : "", rec.sex || ""].filter(Boolean).join(", ") : "no triage record";
      const paper = el(b, `<div class="tv-paper"><div class="kicker">Ternary-Diagnostic · decision-support report</div>
        <div class="l l0"><h4>Respiratory assessment</h4><span>Patient: ${who}${rec && rec.spo2 ? ` · SpO2 ${rec.spo2} %` : ""}</span></div>
        <div class="l l1 verdict"><b>${CL[k0]}</b><span>${(F.fused[k0] * 100).toFixed(1)} % · from ${F.rows.length} of 3 inputs</span></div>
        <div class="l l2">${F.rows.map((r) => `<div class="said" style="--c:${HEX[r.m]}"><b>${NAME[r.m]}</b> ${CL[r.top]} (${(r.pmax * 100).toFixed(0)} %) · weight ${(r.alpha * 100).toFixed(0)} %</div>`).join("")}</div>
        <div class="l l3">${F.conflict ? `<div class="warnbox">The inputs disagree. Review clinically before acting.</div>` : ""}${rec && rec.spo2 && rec.spo2 < 90 ? `<div class="warnbox">SpO2 below 90 %: a danger sign whatever the model says.</div>` : ""}
          <p class="small">Decision support, not a diagnosis: the health worker decides and refers when there are danger signs or the inputs disagree.</p></div>
        <div class="l l4 foot">3.44 MB model · ternary weights · computed on this laptop · 0 network calls</div></div>`, at(170, 6, 700));
      const ls = $$(".l", paper);
      return (p) => {
        const k = E(p, 0.02, 0.2); paper.style.transform = `translateY(${(1 - k) * 380}px)`; paper.style.opacity = k;
        ls.forEach((l, i) => show(l, E(p, 0.22 + i * 0.12, 0.32 + i * 0.12)));
      };
    };
  }
  function sFinale() {
    return (b) => {
      const sz = R.project.size, total = sz[sz.length - 1];
      const stats = [[3.44, 2, " MB", "deployed model", `from ${total[3]} MB in full precision`], [462, 0, " ms", "per diagnosis on a laptop CPU", "median, engine with its reference audio encoder"], [0, 0, "", "network calls", "a test blocks every socket"], [R.project.tests.total, 0, "", "automated tests passing", `full run in ${Math.round(R.project.tests.seconds)} s on a laptop`]];
      const els = stats.map((s, i) => el(b, `<div class="tv-big"><b></b><span>${s[3]}</span><em>${s[4]}</em></div>`, at(30 + i * 252, 60, 235)));
      const honest = note(b, `<b>What you just saw.</b> The triage-record branch ran our <b>trained ternary student</b> in this browser (checked against PyTorch). The sound and image preprocessing are the real steps of our pipeline. The lung-sound and X-ray answers and the reliability scores are <b>simulated</b> here: the audio student is trained (macro-F1 0.678) and the X-ray model has a first trained version, but neither is loaded into the engine yet. That is the first Semester 8 step.`, 30, 250, 980, HEX.fuse);
      return (p) => {
        els.forEach((e, i) => { show(e, E(p, 0.04 + i * 0.08, 0.14 + i * 0.08)); const s = stats[i]; $("b", e).textContent = (s[0] * E(p, 0.08 + i * 0.08, 0.4 + i * 0.08)).toFixed(s[1]) + s[2]; });
        show(honest, E(p, 0.5, 0.6));
      };
    };
  }
  function sMissing(D, m) {
    return (b) => {
      const ids = ["Input", "Preprocessing", "Encoder", "Projector", "Head", "Reliability"];
      const boxes = ids.map((t, i) => el(b, `<div class="tv-ghost" style="--c:${HEX[m]}">${t}</div>`, at(40 + i * 163, 90, 148, 80)));
      const msg = note(b, `<b>No ${NAME[m].toLowerCase()} for this patient.</b> The whole branch is skipped. Nothing is invented or filled with zeros: in fusion its weight is exactly <b>0 %</b>, and the other inputs share 100 %.`, 40, 220, 960, HEX[m]);
      return (p) => { boxes.forEach((bx, i) => { show(bx, E(p, 0.04 + i * 0.05, 0.12 + i * 0.05)); bx.classList.toggle("x", p > 0.4 + i * 0.04); }); show(msg, E(p, 0.55, 0.65)); };
    };
  }

  // ------------------------------------------------------------------ the script
  function script(D) {
    const S = [], has = D.has; const n = (id) => P.N[id].title;
    const add = (o) => S.push(o);
    add({ id: "intro", ch: "Start", nodes: [], kick: "The whole system", title: "One patient, three kinds of evidence", dur: 9, color: HEX.fuse, scene: mapScene(D, { intro: true, to: has.audio ? "a_in" : has.image ? "i_in" : "t_in", zoomFrom: 0.78,
        missing: ["audio", "image", "text"].filter((m) => !has[m]), sequence: [[0.18, 0.34, ["audio"]], [0.34, 0.48, ["image"]], [0.48, 0.62, ["text"]], [0.62, 0.76, ["shared"]]] }),
      beats: [[0, "A patient arrives at a rural clinic. The health worker may have a lung-sound recording, a chest X-ray and a triage record, or only some of them."],
        [0.18, "The lung sound travels down its own lane of six components…"], [0.34, "…so does the chest X-ray…"], [0.48, "…and so does the triage record."],
        [0.62, "The lanes meet in fusion, which uses only the inputs that are present, checks for disagreement and writes one report."], [0.78, "Let's follow this patient, one component at a time."]],
      tech: "Everything runs on a laptop CPU, offline. Deployed size 3.44 MB." });
    const lane = (m, list) => list.forEach((o) => add(Object.assign({ color: HEX[m], ch: NAME[m] }, o)));
    if (has.audio) lane("audio", [
      { id: "a_in", nodes: ["a_in"], kick: "Lung sound · component 1 of 6", title: n("a_in"), dur: 8, scene: sAudioIn(D), badge: "real", inL: "the patient's chest", outL: "80,000 samples", next: "4 kHz, band, chunks",
        beats: [[0, "The health worker places a digital stethoscope on the chest and records 20 seconds of breathing."], [0.32, "The computer stores the sound as numbers: 4,000 every second, 80,000 for this recording."], [0.7, "Any file is converted to the same form: one channel at 4 kHz. (This sound is synthetic, made for the demo.)"]],
        tech: "audio_inference.py · read WAV → mono → NaN to 0 → resample_poly to 4 kHz" },
      { id: "a_pre", nodes: ["a_pre"], kick: "Lung sound · component 2 of 6", title: n("a_pre"), dur: 13, scene: sAudioPre(D), badge: "real", inL: "80,000 samples", outL: "4 chunks of 20,000 samples", next: "Log-mel → ternary Mamba",
        beats: [[0, "First a band filter keeps 100 to 1,950 Hz, where breath sounds, crackles and wheezes are; heartbeat and hum are removed."], [0.22, "Then the recording is cut into 5-second chunks of 20,000 samples, with no overlap."],
          [0.5, `The model reads all ${D.audio.starts.length} chunks and averages their scores.`], [0.6, "Inside the model each chunk becomes a log-mel spectrogram, an image of the sound: 64 frequency bands by 157 time steps."],
          [0.74, "Six quality measures (noise, clipping, length, loudness, silence, flatness) are computed by the integration engine, not by Furqan's model, to tell fusion how far to trust this sound."]],
        tech: "resample_poly 4 kHz · Butterworth 100–1,950 Hz zero phase · 5 s chunks, zero-padded tail ≥ 0.5 s · loudness: RMS in training, whole-recording z-score in the plug-and-play script (D-16), clip ±10" },
      { id: "a_enc", nodes: ["a_enc"], kick: "Lung sound · component 3 of 6", title: n("a_enc"), dur: 12, scene: sAudioEnc(D), badge: "training", inL: "4 chunks", outL: "256 numbers", next: "Projector and head",
        beats: [[0, "Each chunk is first turned into a log-mel spectrogram: 64 frequency bands spaced as the ear hears them."], [0.28, "A 1D convolutional stem finds short patterns, such as the click of a crackle, and halves the time steps to 79."],
          [0.5, "Four ternary Mamba blocks read the sequence, alternating forwards and backwards, to catch longer patterns such as a wheeze."], [0.7, "Mean and top-8 pooling summarise everything in 256 numbers."], [0.84, "Furqan's 1.58-bit model is trained: 77.37 % accuracy, 0.678 macro-F1 at 0.438 MB, level with its teacher. It runs in the Python engine (TC-S06) but not in this browser site, so this output is simulated."]],
        tech: "log-mel 64 × 157 · stem.0 Conv1d 64→192 + stem.3 BitConv1d stride 2 · 4 ternary Mamba (in_proj, x_proj, dt_proj, out_proj ternary), d_model 192, d_state 16 · pool 0.7 mean + 0.3 top-8 · stem conv, depthwise conv, norms and classifier stored 16-bit · 1,206,915 parameters, 0.438 MB · 94.1 ms per chunk on our laptop (47.7 ms Colab)" },
      { id: "a_tail", nodes: ["a_proj", "a_head", "a_rel"], kick: "Lung sound · components 4–6", title: "Projector, head and reliability", dur: 11, scene: sTail(D, "audio"), badge: "sim", inL: "256 numbers", outL: "answer + reliability r", next: "Fusion",
        beats: [[0, "A small projector moves the 256 numbers into a space shared by all three inputs, so they can be compared."], [0.32, "A head gives this input's own answer. Its raw softmax is already well calibrated (ECE 0.047), so no temperature is applied yet."], [0.6, "Finally a reliability score says how far this input should be trusted, from the data quality and how sure the answer is."]],
        tech: "engine: adapter 256 → 384 → 256 · audio head Linear 256 → 3, refer if p < 0.60 · r = MLP[z, q, H, p_max]" },
    ]);
    if (has.image) {
      add({ id: "m_img", ch: NAME.image, nodes: [], kick: "Next lane", title: "The chest X-ray", dur: 4, color: HEX.image, scene: mapScene(D, { to: "i_in", zoomFrom: 0.15, missing: ["audio", "image", "text"].filter((m) => !has[m]) }),
        beats: [[0, "Next, the chest X-ray takes its own lane, at the same time as the sound."]], tech: "The three branches are independent: any one can be missing." });
      lane("image", [
        { id: "i_in", nodes: ["i_in"], kick: "Chest X-ray · component 1 of 6", title: n("i_in"), dur: 7, scene: sImageIn(D), badge: "real", inL: "the X-ray machine", outL: "grey image", next: "Quality, CLAHE, 224",
          beats: [[0, "The X-ray arrives as an ordinary picture file."], [0.3, "To the computer it is a grid of grey values from 0 (black) to 255 (white)."]], tech: "PNG or JPEG · converted to 8-bit grey · any size accepted" },
        { id: "i_pre", nodes: ["i_pre"], kick: "Chest X-ray · component 2 of 6", title: n("i_pre"), dur: 12, scene: sImagePre(D), badge: "real", inL: "grey image", outL: "224 × 224 image + quality flags", next: "Ternary ViT",
          beats: [[0, "First the image is checked: an image under 256 pixels or a blank one goes straight to Others, never to Healthy."], [0.28, "CLAHE then evens out contrast in small tiles, so details hidden in dark or bright areas show up."], [0.68, "The image is resized to 224 by 224 pixels and scaled to the range −1 to 1."]],
          tech: "step2_quality · step3_preprocess: CLAHE clip 2.0, 8 × 8 tiles · square resize 224 (INTER_AREA) · scale to [−1, 1]" },
        { id: "i_enc", nodes: ["i_enc"], kick: "Chest X-ray · component 3 of 6", title: n("i_enc"), dur: 12, scene: sImageEnc(D), badge: "training", inL: "224 × 224 image", outL: "192 → 256 numbers", next: "Projector and head",
          beats: [[0, "The vision transformer cuts the image into 196 squares of 16 by 16 pixels."], [0.16, "Each square becomes one token, like a word in a sentence."], [0.46, "Eight ternary transformer blocks let every square look at every other square: is this shadow next to a rib, or inside the lung?"], [0.82, "Hassaan's ternary student is trained (16 Dec); it is not loaded in this site, so this output is simulated."]],
          tech: "step4_encoder: patch 16, 196 + 1 tokens, dim 192, depth 8, 3 heads · qkv, attention output, MLP ternary · 3,696,835 parameters" },
        { id: "i_tail", nodes: ["i_proj", "i_head", "i_rel"], kick: "Chest X-ray · components 4–6", title: "Projector, head and reliability", dur: 10, scene: sTail(D, "image"), badge: "sim", inL: "encoder output", outL: "answer + reliability r", next: "Fusion",
          beats: [[0, "The same three steps as for the sound: into the shared space…"], [0.32, "…the X-ray's own answer…"], [0.6, "…and how far to trust it."]], tech: "engine: adapter 256 → 384 → 256 · X-ray head Linear 256 → 3, thresholds 0.35 / 0.65 / 0.85 · r = MLP[z, q, H, p_max]" },
      ]);
    }
    if (has.text) {
      add({ id: "m_txt", ch: NAME.text, nodes: [], kick: "Next lane", title: "The triage record", dur: 4, color: HEX.text, scene: mapScene(D, { to: "t_in", zoomFrom: 0.15, missing: ["audio", "image", "text"].filter((m) => !has[m]) }),
        beats: [[0, "Now the triage record. This branch runs our real trained ternary model, here in the browser."]], tech: "Exported from runs_clean_2026_12_13 (clean cohort) · browser port verified against PyTorch (max difference 0.0004)" });
      lane("text", [
        { id: "t_in", nodes: ["t_in"], kick: "Triage record · component 1 of 6", title: n("t_in"), dur: 8, scene: sTextIn(D), badge: "real", inL: "the health worker", outL: "7 fields + complaint", next: "Clinical tokenizer",
          beats: [[0, "The health worker fills in a short triage form: age, sex, vital signs and the patient's complaint in their own words."], [0.6, "Values that are impossible are treated as missing; Fahrenheit is converted automatically."]],
          tech: "tokenization/clinical_tokenizer.py · clean_values" },
        { id: "t_pre", nodes: ["t_pre"], kick: "Triage record · component 2 of 6", title: n("t_pre"), dur: 14, scene: sTextTok(D), badge: "real", inL: "the record", outL: `${D.text.toks.length} tokens`, next: "Ternary transformer",
          beats: [[0, "The tokenizer turns each value into a word from a small, fixed vocabulary of 50."], [0.12, "A number is placed in a clinical band, for example SpO2 91 falls in the band 90 to 92."], [0.5, "Complaint keywords such as cough or fever become their own tokens."],
            [0.76, "Diagnosis words are removed first, so the model cannot cheat by reading the answer."], [0.86, "The result is a short set of tokens; their order does not matter."]],
          tech: "vocabulary v2, 50 tokens · bisect_right over V2_EDGES · ≤ 16 tokens · diagnosis-word sanitising" },
        { id: "t_enc", nodes: ["t_enc"], kick: "Triage record · component 3 of 6", title: n("t_enc"), dur: 15, scene: sTextEnc(D), badge: "trained", inL: `${D.text.toks.length} tokens`, outL: "256 numbers", next: "Projector and head",
          beats: [[0, "The tokens enter six transformer blocks. This is the real trained model, running now."], [0.1, "In each block every token looks at the others. The curves on the left are the real attention of the block that is lit."],
            [0.16, "Inside, every weight has been turned into −1, 0 or +1: that is what 1.58-bit means."], [0.4, "So instead of multiplying, the model only adds, subtracts or skips. That is why it is small and fast."],
            [0.86, `This record took ${fmt(D.text.out.adds)} additions and no weight multiplications.`]],
          tech: "6 pre-norm blocks, d256, 4 heads, FFN 512 · BitLinear: absmean ternary weights, per-token absmax INT8 activations · distilled from Bio_ClinicalBERT (T = 2)" },
        { id: "t_tail", nodes: ["t_proj", "t_head", "t_rel"], kick: "Triage record · components 4–6", title: "Projector, head and reliability", dur: 11, scene: sTail(D, "text"), badge: "mixed", inL: "256 numbers", outL: "answer + reliability r", next: "Fusion",
          beats: [[0, "The record's 256-number summary, real values, moves into the shared space."], [0.32, "The head gives the record's own answer. These probabilities come from the trained model."], [0.6, "And a reliability score, simulated for now."]],
          tech: "head LN → Linear 256→128 → GELU → Linear 128→4 · test macro-F1 0.447 on the clean cohort (0.498 on the earlier, leaky cohort)" },
      ]);
    }
    ["audio", "image", "text"].filter((m) => !has[m]).forEach((m) => add({ id: "x_" + m, ch: NAME[m], nodes: [], kick: `${NAME[m]} · not provided`, title: "A missing input", dur: 6, color: HEX[m], scene: sMissing(D, m), badge: null,
      beats: [[0, `This patient has no ${NAME[m].toLowerCase()}.`], [0.5, "The system does not invent it. The branch is simply skipped and given zero weight."]], tech: "availability mask · α_m = 0 for missing m" }));
    add({ id: "m_fuse", ch: "Fusion", nodes: [], kick: "Where the lanes meet", title: "Fusion", dur: 4, color: HEX.fuse, scene: mapScene(D, { to: "fuse", zoomFrom: 0.15, zoomW: 700, missing: ["audio", "image", "text"].filter((m) => !has[m]) }),
      beats: [[0, "All the branches now meet in the fusion layer."]], tech: "models/fusion/set_fusion.py" });
    add({ id: "f_r", ch: "Fusion", nodes: ["fuse"], kick: "Fusion · step 1", title: "How much to trust each input", dur: 12, color: HEX.fuse, scene: sFuseR(D), badge: "sim", inL: "answers + r scores", outL: "weights α", next: "Combine",
      beats: [[0, "Each input arrives with its answer and its reliability score."], [0.24, "A better recording, a sharper image or a more certain answer gives a higher score."], [0.55, "A softmax turns the scores into weights that add up to 100 %. A missing input gets exactly 0 %."]],
      tech: "α_m = softmax over available m of r_m · availability_weights" });
    add({ id: "f_mix", ch: "Fusion", nodes: ["fuse"], kick: "Fusion · step 2", title: "Combining the answers", dur: 11, color: HEX.fuse, scene: sFuseMix(D), badge: "mixed", inL: "weights α", outL: "one combined answer", next: "Conflict check",
      beats: [[0, "Here are the separate answers, each shown with its weight."], [0.3, "They flow together; inputs with more weight pull harder."], [0.55, `The combined answer: ${CL[D.fusion.top]}, ${(D.fusion.fused[D.fusion.top] * 100).toFixed(1)} %.`]],
      tech: "logits = β·C(e) + (1 − β)·Σ α_m l_m, β = 0.5 · shown: the Σ α log p term; C(e) is trained in Semester 8" });
    add({ id: "f_conf", ch: "Fusion", nodes: ["conflict"], kick: "Safety step", title: n("conflict"), dur: 9, color: HEX.fuse, scene: sConflict(D), badge: null, inL: "each input's answer", outL: D.fusion.conflict ? "warning" : "no warning", next: "Report",
      beats: [[0, "Before the report, the system checks whether the inputs disagree."], [0.15, "An input counts as confident when its top probability is at least 70 %."], [0.6, D.fusion.conflict ? "Two confident inputs disagree, so the report will carry a warning instead of hiding it." : "No two confident inputs disagree, so there is no warning."]],
      tech: "detect_conflict: |{argmax p_m : max p_m ≥ 0.7}| ≥ 2" });
    add({ id: "rep", ch: "Report", nodes: ["report"], kick: "The output", title: n("report"), dur: 10, color: HEX.fuse, scene: sReport(D), badge: null, inL: "combined answer + checks", outL: "printed report", next: "the health worker",
      beats: [[0, "The laptop prints a one-page report for the health worker."], [0.3, "It shows the most likely condition, what each input said and how much it counted."], [0.66, "Danger signs and disagreements are stated plainly. The health worker decides."]],
      tech: "Gradio on 127.0.0.1 · local only · 0 network calls" });
    add({ id: "end", ch: "Report", nodes: [], kick: "In numbers", title: "Small, fast and offline", dur: 9, color: HEX.fuse, scene: sFinale(), badge: null,
      beats: [[0, "All of this fits in 3.44 MB, eleven times smaller than full precision…"], [0.2, "…takes under half a second on an ordinary laptop, and never uses the internet."], [0.5, "That is the whole pipeline, end to end."]], tech: `39.82 MB → 3.44 MB · 462 ms median · 425 MB peak memory · ${R.project.tests.total} tests` });
    return S;
  }

  // ------------------------------------------------------------------ the player
  const BADGE = { real: ["st-trained", "real processing"], trained: ["st-trained", "real trained model"], training: ["st-training", "student training"], sim: ["st-sim", "output simulated"], tested: ["st-tested", "trained · runs in Python engine, not in this site"], mixed: ["st-tested", "real + simulated"] };
  let D = null, S = [], starts = [], total = 0, t = 0, playing = false, speed = 1, cur = -1, upd = null, chrome = null, lastTs = 0, beatKey = "", stopEach = false, narrate = false;
  const root = () => $("#page-tour");
  function fit() {
    const st = $("#tvStage"); if (!st) return; const sc = $(".sc", st); if (!sc) return;
    const k = Math.min(st.clientWidth / W, (st.clientHeight || H) / H); sc.style.transform = `scale(${k})`;
    sc.style.left = ((st.clientWidth - W * k) / 2) + "px";
  }
  function build() {
    if (root().dataset.built) return; root().dataset.built = 1;
    const qs = new URLSearchParams(location.search);
    $("#tvCase").innerHTML = window.APP.PRESETS.map((pr, i) => `<option value="${i}">${pr.name}</option>`).join("");
    $("#tvCase").value = qs.get("case") || 0;
    $("#tvCase").addEventListener("change", () => load(+$("#tvCase").value));
    $("#tvPlay").addEventListener("click", toggle);
    $("#tvPrev").addEventListener("click", () => step(-1)); $("#tvNext").addEventListener("click", () => step(1));
    $("#tvRestart").addEventListener("click", () => { seek(0); play(); });
    $$("#tvSpeed button").forEach((bt) => bt.addEventListener("click", () => { speed = +bt.dataset.s; $$("#tvSpeed button").forEach((x) => x.classList.toggle("on", x === bt)); }));
    $("#tvStop").addEventListener("change", (e) => { stopEach = e.target.checked; });
    $("#tvVoice").addEventListener("change", (e) => { narrate = e.target.checked; if (!narrate && window.speechSynthesis) speechSynthesis.cancel(); beatKey = ""; });
    if (!window.speechSynthesis) $("#tvVoice").closest("label").style.display = "none";
    $("#tvFull").addEventListener("click", () => { const f = $(".film"); if (document.fullscreenElement) document.exitFullscreen(); else f.requestFullscreen && f.requestFullscreen(); });
    document.addEventListener("fullscreenchange", () => setTimeout(fit, 60));
    $("#tvTime").addEventListener("click", (e) => { const r = $("#tvTime").getBoundingClientRect(); seek(clamp((e.clientX - r.left) / r.width) * total); });
    $("#tvStage").addEventListener("click", () => toggle());
    window.addEventListener("resize", fit);
    document.addEventListener("keydown", (e) => {
      if (!root().classList.contains("on") || /input|select|textarea/i.test(e.target.tagName)) return;
      if (e.key === " ") { e.preventDefault(); toggle(); } else if (e.key === "ArrowRight") step(1); else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "f" || e.key === "F") $("#tvFull").click();
    });
    load(+$("#tvCase").value);
    requestAnimationFrame(loop);
    if (qs.get("t")) { seek(+qs.get("t")); } else if (qs.get("play")) play();
  }
  function load(ci) {
    pause(); D = prepare(ci); S = script(D); starts = []; total = 0; S.forEach((s) => { starts.push(total); total += s.dur; });
    // rail and timeline
    const groups = []; S.forEach((s, i) => { let g = groups[groups.length - 1]; if (!g || g.ch !== s.ch) groups.push(g = { ch: s.ch, color: s.color, items: [] }); g.items.push(i); });
    $("#tvRail").innerHTML = groups.map((g) => `<div class="grp" style="--c:${g.color}"><div class="gh">${g.ch}</div>${g.items.map((i) => `<button data-i="${i}"><i></i>${S[i].title}</button>`).join("")}</div>`).join("");
    $$("#tvRail button").forEach((bt) => bt.addEventListener("click", () => { seek(starts[+bt.dataset.i] + 0.001); }));
    $("#tvTime").innerHTML = `<div class="segs">${S.map((s) => `<i style="flex:${s.dur};--c:${s.color}"></i>`).join("")}</div><div class="fill"></div><div class="head"></div>
      <div class="chs">${groups.map((g) => `<span style="flex:${g.items.reduce((a, i) => a + S[i].dur, 0)}">${g.items.reduce((a, i) => a + S[i].dur, 0) >= 14 ? g.ch : ""}</span>`).join("")}</div>`;
    cur = -1; seek(0);
  }
  function enter(i) {
    cur = i; const s = S[i]; const st = $("#tvStage"); st.innerHTML = "";
    const bd = s.badge && BADGE[s.badge];
    chrome = el(st, `<div class="sc" style="--c:${s.color}">
      <div class="sc-head"><div class="kicker" style="color:${s.color}">${s.kick}</div><h3>${s.title}</h3>${bd ? `<span class="tag ${bd[0]}"><i></i>${bd[1]}</span>` : ""}</div>
      <div class="sc-body"></div>
      ${s.inL ? `<div class="sc-in"><span>IN</span>${s.inL}</div>` : ""}${s.outL ? `<div class="sc-out"><span>OUT</span>${s.outL}<b>next → ${s.next}</b></div>` : ""}</div>`);
    upd = s.scene($(".sc-body", chrome)) || (() => {});
    fit();
    $$("#tvRail button").forEach((bt) => { const j = +bt.dataset.i; bt.classList.toggle("on", j === i); bt.classList.toggle("done", j < i); });
    const on = $(`#tvRail button[data-i="${i}"]`); if (on) on.scrollIntoView({ block: "nearest" });
    $("#tvTech").textContent = s.tech || "";
    if (s.nodes.length) { $("#tvOpen").style.display = ""; $("#tvOpen").onclick = (e) => { e.stopPropagation(); pause(); window.APP.openNode(s.nodes[0]); }; } else $("#tvOpen").style.display = "none";
  }
  function render() {
    let i = starts.findIndex((s0, j) => t >= s0 && t < s0 + S[j].dur); if (i < 0) i = S.length - 1;
    if (i !== cur) enter(i);
    const s = S[i], p = clamp((t - starts[i]) / s.dur);
    const hd = $(".sc-head", chrome), bd = $(".sc-body", chrome), ci = $(".sc-in", chrome), co = $(".sc-out", chrome);
    const a = E(p, 0, 0.06); hd.style.opacity = a; hd.style.transform = `translateY(${(1 - a) * -12}px)`;
    const b = E(p, 0.01, 0.08); bd.style.opacity = b * (1 - 0.5 * E(p, 0.97, 1)); bd.style.transform = `scale(${lerp(0.95, 1, b)})`;
    if (ci) { ci.style.opacity = E(p, 0, 0.08) * (1 - 0.6 * E(p, 0.2, 0.3)); ci.style.transform = `translateX(${(1 - E(p, 0, 0.1)) * -60}px)`; }
    if (co) { const o = E(p, 0.88, 0.95); co.style.opacity = o; co.style.transform = `translateX(${(1 - o) * 60}px)`; }
    upd(p);
    // caption
    const beat = s.beats.filter((x) => p >= x[0]).pop() || s.beats[0]; const key = s.id + beat[0];
    if (key !== beatKey) {
      beatKey = key; const cap = $("#tvCap"); cap.classList.remove("in"); void cap.offsetWidth; cap.textContent = beat[1]; cap.classList.add("in");
      if (narrate && playing && window.speechSynthesis) { speechSynthesis.cancel(); const u = new SpeechSynthesisUtterance(beat[1].replace(/…/g, ", ")); u.rate = 1.02 * Math.min(speed, 1.4); speechSynthesis.speak(u); }
    }
    $(".fill", $("#tvTime")).style.width = (t / total * 100) + "%"; $(".head", $("#tvTime")).style.left = (t / total * 100) + "%";
    $("#tvClock").textContent = `${mmss(t)} / ${mmss(total)} · step ${i + 1} of ${S.length}`;
    $("#tvPrev").disabled = i <= 0; $("#tvNext").disabled = i >= S.length - 1;
  }
  const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  function seek(nt) { t = clamp(nt, 0, total - 1e-3); render(); }
  function step(d) { const i = clamp(cur + d, 0, S.length - 1); seek(starts[i] + 0.001); }
  function play() { if (t >= total - 0.01) t = 0; playing = true; $("#tvPlay").textContent = "❚❚ Pause"; $("#page-tour").classList.add("playing"); }
  function pause() { playing = false; $("#tvPlay") && ($("#tvPlay").textContent = "▶ Play"); $("#page-tour").classList.remove("playing"); if (window.speechSynthesis) speechSynthesis.cancel(); }
  function toggle() { playing ? pause() : play(); }
  function loop(ts) {
    const dt = lastTs ? Math.min(0.1, (ts - lastTs) / 1000) : 0; lastTs = ts;
    if (playing && root().classList.contains("on")) {
      const before = cur; let nt = t + dt * speed;
      if (stopEach && cur >= 0 && nt >= starts[cur] + S[cur].dur) { nt = starts[cur] + S[cur].dur - 1e-3; pause(); }
      if (nt >= total) { nt = total - 1e-3; pause(); }
      t = nt; render(); void before;
    } else if (playing) pause();
    requestAnimationFrame(loop);
  }
  window.Tour = { build, pause };
})();
