/* Clinical tokenizer (scheme v2) and the trained ternary text student, ported from
   implementation/ternary_diagnostic/models/text/tokenizer.py and models/text/encoder.py.
   The arithmetic follows BitLinear exactly: per-token absmax INT8 activations, ternary weights times
   one absmean scale, round-half-to-even like torch.round. tools/verify_model.js checks it against PyTorch. */
(function (global) {
  "use strict";

  // ------------------------------------------------------------------ tokenizer
  const SEX_TOKENS = ["sex_female", "sex_male"];
  const COMPLAINT_TOKENS = ["cough", "shortness_of_breath", "fever", "chest_pain", "wheeze", "sputum",
                            "haemoptysis", "sore_throat", "confusion"];
  const OTHER = "other_complaint";
  const V2_FIELDS = [["age", "age"], ["resp_rate", "rr"], ["spo2", "spo2"], ["temperature_c", "temp"],
                     ["heart_rate", "hr"], ["sbp", "sbp"]];
  const V2_EDGES = { age: [30, 40, 50, 65, 75], resp_rate: [12, 16, 21, 25, 30], spo2: [88, 90, 92, 94, 96],
                     temperature_c: [36.0, 36.6, 37.0, 37.5, 38.0, 39.0], heart_rate: [60, 75, 90, 101, 115],
                     sbp: [90, 110, 130, 140, 160] };
  const PLAUSIBLE = { age: [0, 120], resp_rate: [1, 80], spo2: [50, 100], temperature_c: [30, 45],
                      heart_rate: [20, 250], sbp: [40, 300] };
  const NUMERIC = ["age", "resp_rate", "spo2", "temperature_c", "heart_rate", "sbp"];
  const LABELS = { age: "Age", resp_rate: "Respiratory rate", spo2: "SpO2", temperature_c: "Temperature",
                   heart_rate: "Heart rate", sbp: "Systolic BP" };

  const SOB_EXTRA = "|\\bdifficulty in breathing|\\bdifficult breathing|\\btrouble breathing|\\bdib\\b|\\bsoa\\b";
  const PATTERNS = {
    cough: /\bcough/,
    shortness_of_breath: new RegExp("\\bsob\\b|short(ness)? of breath|\\bdyspn|\\bdifficulty breathing|\\bbreathless|\\bdoe\\b" +
                                    "|\\brespiratory distress|\\bresp distress" + SOB_EXTRA),
    fever: /\bfever|\bfebrile|\bpyrexia|\bchills\b/,
    chest_pain: /\bchest pain|\bcp\b|\bchest tightness|\bpleuritic/,
    wheeze: /\bwheez/,
    sputum: /\bsputum|\bphlegm|\bproductive cough/,
    haemoptysis: /\bha?emoptysis|\bcough(ing)? (up )?blood/,
    sore_throat: /\bsore throat|\bthroat pain/,
    confusion: /\bconfus|\baltered mental|\bams\b|\bdelirium|\bletharg/,
  };
  const DIAGNOSIS = /\b(pneumonia|pna|copd|emphysema|asthma(tic)?|bronchitis|bronchiolitis|bronchiectasis|pharyngitis|tonsillitis|laryngitis|sinusitis|uri|urti|lrti|influenza|flu|covid(-?19)?|pleural effusion|effusion|pulmonary fibrosis|fibrosis|atelectasis|tuberculosis|tb)\b(\s+(exacerbation|exac|flare))?/gi;

  function fmtG(v) { return String(v); }
  function bandNames(prefix, edges) {
    const mid = [];
    for (let i = 0; i < edges.length - 1; i++) mid.push(`${prefix}_${fmtG(edges[i])}_${fmtG(edges[i + 1])}`);
    return [`${prefix}_lt${fmtG(edges[0])}`, ...mid, `${prefix}_ge${fmtG(edges[edges.length - 1])}`];
  }
  const BAND_NAMES = {};
  V2_FIELDS.forEach(([f, p]) => { BAND_NAMES[f] = bandNames(p, V2_EDGES[f]); });

  function bisectRight(arr, x) { let i = 0; while (i < arr.length && arr[i] <= x) i++; return i; }
  function missing(v) { return v === null || v === undefined || v === "" || Number.isNaN(Number(v)); }

  function cleanValues(rec) {
    const out = {};
    for (const f of NUMERIC) {
      let v = missing(rec[f]) ? null : Number(rec[f]);
      if (f === "temperature_c" && v !== null && v > 45) v = (v - 32) * 5 / 9;   // Fahrenheit
      if (v !== null && (v < PLAUSIBLE[f][0] || v > PLAUSIBLE[f][1])) v = null;
      out[f] = v;
    }
    return out;
  }
  function sexToken(sex) {
    if (!sex) return null;
    const s = String(sex).trim().toLowerCase();
    if (["f", "female", "woman"].includes(s)) return SEX_TOKENS[0];
    if (["m", "male", "man"].includes(s)) return SEX_TOKENS[1];
    return null;
  }
  function sanitize(text) {
    const parts = String(text || "").split(/\s*[,;/]\s*/);
    const kept = parts.map((p) => p.replace(DIAGNOSIS, " ").replace(/\s{2,}/g, " ").replace(/^[ -]+|[ -]+$/g, ""));
    return kept.filter((p) => p).join(", ");
  }
  function removedDiagnosisWords(text) {
    const found = String(text || "").match(DIAGNOSIS);
    return found ? found.map((s) => s.trim()) : [];
  }
  function detect(text) {
    const low = String(text || "").toLowerCase();
    return COMPLAINT_TOKENS.filter((t) => PATTERNS[t].test(low));
  }
  function complaints(rec) {
    const c = sanitize(rec.chief_complaint);
    const found = new Set([...(rec.complaints || []), ...detect(c)]);
    let ordered = COMPLAINT_TOKENS.filter((t) => found.has(t));
    if (!ordered.length && c) ordered = [OTHER];
    return ordered;
  }
  function v2Token(field, v) {
    if (v === null || (field === "age" && v < 18)) return null;
    return BAND_NAMES[field][bisectRight(V2_EDGES[field], v)];
  }
  /** Returns [{token, field, value}] in the model's order (max 16). */
  function tokenize(rec, maxTokens = 16) {
    const v = cleanValues(rec);
    const fields = [["age", v2Token("age", v.age), v.age], ["sex", sexToken(rec.sex), rec.sex],
                    ["resp_rate", v2Token("resp_rate", v.resp_rate), v.resp_rate],
                    ["spo2", v2Token("spo2", v.spo2), v.spo2],
                    ["temperature_c", v2Token("temperature_c", v.temperature_c), v.temperature_c],
                    ["heart_rate", v2Token("heart_rate", v.heart_rate), v.heart_rate],
                    ["sbp", v2Token("sbp", v.sbp), v.sbp]];
    const out = fields.filter((f) => f[1]).map(([field, token, value]) => ({ token, field, value }));
    complaints(rec).forEach((t) => out.push({ token: t, field: "complaint", value: null }));
    return out.slice(0, maxTokens);
  }
  function qualityFeatures(rec) {
    const v = cleanValues(rec);
    const present = NUMERIC.map((f) => v[f] !== null).concat([sexToken(rec.sex) !== null]);
    const comp = complaints(rec).filter((c) => c !== OTHER);
    return [present.filter(Boolean).length / present.length, comp.length / COMPLAINT_TOKENS.length,
            (sanitize(rec.chief_complaint) || (rec.complaints || []).length) ? 1 : 0,
            v.spo2 !== null ? 1 : 0, v.resp_rate !== null ? 1 : 0, v.temperature_c !== null ? 1 : 0];
  }
  function serialize(rec) {
    const v = cleanValues(rec);
    const head = [];
    if (v.age !== null) head.push(`Age ${v.age.toFixed(0)}`);
    const st = sexToken(rec.sex);
    if (st) head.push(st === SEX_TOKENS[0] ? "female" : "male");
    const vit = [];
    for (const [label, key, unit] of [["Respiratory rate", "resp_rate", ""], ["SpO2", "spo2", "%"],
                                      ["temperature", "temperature_c", " C"], ["heart rate", "heart_rate", ""],
                                      ["systolic BP", "sbp", ""]]) {
      if (v[key] !== null) vit.push(`${label} ${key === "temperature_c" ? v[key].toFixed(1) : v[key].toFixed(0)}${unit}`);
    }
    const text = sanitize(rec.chief_complaint);
    const comp = (rec.complaints || []).map((c) => c.replace(/_/g, " ")).concat(text ? [text] : []).join(", ");
    const parts = [];
    if (head.length) parts.push(head.join(", ") + ".");
    if (vit.length) parts.push(vit.join(", ") + ".");
    if (comp) parts.push(`Chief complaint: ${comp}.`);
    return parts.join(" ") || "No triage information recorded.";
  }

  // ------------------------------------------------------------------ model
  function b64bytes(s) {
    if (typeof atob === "function") {
      const bin = atob(s); const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    return new Uint8Array(Buffer.from(s, "base64"));
  }
  function loadModel(spec) {
    const T = {};
    for (const [key, t] of Object.entries(spec.tensors)) {
      const bytes = b64bytes(t.data);
      const n = t.shape.reduce((a, b) => a * b, 1);
      if (t.kind === "f32") {
        T[key] = { shape: t.shape, data: new Float32Array(bytes.buffer, bytes.byteOffset, n) };
      } else {
        const q = new Int8Array(n);
        for (let i = 0; i < n; i++) q[i] = ((bytes[i >> 2] >> ((i & 3) * 2)) & 3) - 1;
        T[key] = { shape: t.shape, q, scale: t.scale };
      }
    }
    return { spec, T };
  }

  const roundEven = (x) => { const r = Math.round(x); return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };
  function erf(x) { // Abramowitz-Stegun 7.1.26 refined with one Newton-free series switch; |err| < 1.2e-7
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.5 * x);
    const y = 1 - t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
              t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return s * y;
  }
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function layerNorm(x, w, b, eps = 1e-5) {
    const n = x.length; let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
    let v = 0; for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; } v /= n;
    const inv = 1 / Math.sqrt(v + eps); const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * w[i] + b[i];
    return out;
  }
  /** BitLinear: absmax INT8 activations (per token), ternary weights, one scale. Returns output and stats. */
  function bitLinear(x, W, bits = 8, eps = 1e-5) {
    const [outF, inF] = W.shape; const qmax = (1 << (bits - 1)) - 1;
    let amax = 0; for (let i = 0; i < inF; i++) amax = Math.max(amax, Math.abs(x[i]));
    const step = Math.max(amax, eps) / qmax;
    const xi = new Float32Array(inF);
    for (let i = 0; i < inF; i++) xi[i] = Math.min(qmax, Math.max(-qmax - 1, roundEven(x[i] / step)));
    const out = new Float32Array(outF); const q = W.q; const s = step * W.scale;
    let adds = 0;
    for (let o = 0; o < outF; o++) {
      let acc = 0; const base = o * inF;
      for (let i = 0; i < inF; i++) { const w = q[base + i]; if (w === 1) { acc += xi[i]; adds++; } else if (w === -1) { acc -= xi[i]; adds++; } }
      out[o] = acc * s;
    }
    return { out, adds, macsDense: outF * inF };
  }
  function linear(x, W, b) {
    const [outF, inF] = W.shape; const out = new Float32Array(outF);
    for (let o = 0; o < outF; o++) { let acc = b ? b.data[o] : 0; const base = o * inF; for (let i = 0; i < inF; i++) acc += W.data[base + i] * x[i]; out[o] = acc; }
    return out;
  }

  /** Full forward pass. Returns probabilities, logits, attention maps and per-layer traces. */
  function forward(model, ids) {
    const { spec, T } = model; const D = spec.dim, H = spec.heads, hd = D / H;
    let toks = ids.length ? ids.slice() : [0];
    const L = toks.length;
    let x = toks.map((id) => T["encoder.embedding.weight"].data.slice(id * D, id * D + D));
    const attention = [], layers = []; let adds = 0, dense = 0;
    for (let l = 0; l < spec.depth; l++) {
      const p = `encoder.blocks.${l}.`;
      const h = x.map((r) => layerNorm(r, T[p + "norm1.weight"].data, T[p + "norm1.bias"].data));
      const proj = (name) => h.map((r) => { const y = bitLinear(r, T[p + name + ".weight"], spec.activation_bits, spec.eps); adds += y.adds; dense += y.macsDense; return y.out; });
      const Q = proj("attn.q"), K = proj("attn.k"), V = proj("attn.v");
      const ctx = Array.from({ length: L }, () => new Float32Array(D));
      const maps = [];
      for (let hh = 0; hh < H; hh++) {
        const map = [];
        for (let i = 0; i < L; i++) {
          const sc = new Float64Array(L); let mx = -Infinity;
          for (let j = 0; j < L; j++) { let s = 0; for (let d = 0; d < hd; d++) s += Q[i][hh * hd + d] * K[j][hh * hd + d]; s /= Math.sqrt(hd); sc[j] = s; mx = Math.max(mx, s); }
          let z = 0; for (let j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
          for (let j = 0; j < L; j++) sc[j] /= z;
          map.push(Array.from(sc));
          for (let d = 0; d < hd; d++) { let a = 0; for (let j = 0; j < L; j++) a += sc[j] * V[j][hh * hd + d]; ctx[i][hh * hd + d] = a; }
        }
        maps.push(map);
      }
      attention.push(maps);
      const o = ctx.map((r) => { const y = bitLinear(r, T[p + "attn.o.weight"], spec.activation_bits, spec.eps); adds += y.adds; dense += y.macsDense; return y.out; });
      x = x.map((r, i) => r.map((v, d) => v + o[i][d]));
      const h2 = x.map((r) => layerNorm(r, T[p + "norm2.weight"].data, T[p + "norm2.bias"].data));
      const m = h2.map((r) => {
        const a = bitLinear(r, T[p + "mlp.fc1.weight"], spec.activation_bits, spec.eps); adds += a.adds; dense += a.macsDense;
        const g = a.out.map(gelu);
        const bb = bitLinear(g, T[p + "mlp.fc2.weight"], spec.activation_bits, spec.eps); adds += bb.adds; dense += bb.macsDense;
        return bb.out;
      });
      x = x.map((r, i) => r.map((v, d) => v + m[i][d]));
      const pooled = new Float32Array(D); x.forEach((r) => r.forEach((v, d) => { pooled[d] += v / L; }));
      let norm = 0; pooled.forEach((v) => { norm += v * v; });
      layers.push({ norm: Math.sqrt(norm) });
    }
    const xn = x.map((r) => layerNorm(r, T["encoder.norm.weight"].data, T["encoder.norm.bias"].data));
    const z = new Float32Array(D); xn.forEach((r) => r.forEach((v, d) => { z[d] += v / L; }));
    const h = layerNorm(z, T["head.net.0.weight"].data, T["head.net.0.bias"].data);
    const h1 = linear(h, T["head.net.1.weight"], T["head.net.1.bias"]).map(gelu);
    const logits = Array.from(linear(h1, T["head.net.4.weight"], T["head.net.4.bias"]));
    const mx = Math.max(...logits); const e = logits.map((v) => Math.exp(v - mx)); const s = e.reduce((a, b) => a + b, 0);
    return { probs: e.map((v) => v / s), logits, attention, layers, embedding: Array.from(z), adds, dense };
  }

  global.TD = global.TD || {};
  Object.assign(global.TD, { tokenize, qualityFeatures, serialize, sanitize, removedDiagnosisWords, cleanValues,
    loadModel, forward, LABELS, COMPLAINT_TOKENS, V2_EDGES, BAND_NAMES, gelu });
})(typeof window !== "undefined" ? window : globalThis);
