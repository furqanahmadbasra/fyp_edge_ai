/* Lung-sound and radiograph front ends: synthetic examples, real preprocessing steps of our pipeline
   (Furqan: 4 kHz, non-overlapping 5 s chunks, log-mel; Hassaan: quality flags, CLAHE, square 224 px resize, ViT patches;
   letterbox and the six quality measures are the integration engine's). */
(function (g) {
  "use strict";
  // Furqan's audio contract (audio_inference.py): 4 kHz, 5 s chunks of 20,000 samples, no overlap, every chunk read.
  const SR = 4000, WIN = 5, REF_DUR = 20, MIN_TAIL = 0.5;

  // ---------------------------------------------------------------- random
  function rng(seed) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }
  function gauss(r) { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ---------------------------------------------------------------- synthetic lung sounds
  /** kind: normal | crackles | wheeze. Returns Float32Array at SR (4 kHz). */
  function synthLung(kind, seconds = 20, seed = 7) {
    const r = rng(seed); const n = seconds * SR; const x = new Float32Array(n);
    const cycle = kind === "wheeze" ? 4.2 : 3.6, insp = kind === "wheeze" ? 1.4 : 1.5;
    // breath noise: white noise through two one-pole low-pass stages (~300 Hz)
    let a = 0, b = 0; const k = Math.exp(-2 * Math.PI * 320 / SR);
    for (let i = 0; i < n; i++) {
      const t = (i / SR) % cycle;
      const env = t < insp ? Math.sin(Math.PI * t / insp) ** 1.4 : (t < cycle - 0.4 ? 0.55 * Math.sin(Math.PI * (t - insp) / (cycle - 0.4 - insp)) ** 1.6 : 0);
      a = k * a + (1 - k) * gauss(r); b = k * b + (1 - k) * a;
      x[i] = b * env * 9 + gauss(r) * 0.004;
    }
    if (kind === "crackles") {
      for (let c = 0; c * cycle < seconds; c++) {
        const count = 5 + Math.floor(r() * 6);
        for (let j = 0; j < count; j++) {
          const t0 = c * cycle + insp * (0.45 + 0.5 * r()); const i0 = Math.floor(t0 * SR);
          const f = 280 + r() * 500, dur = 0.006 + r() * 0.012, amp = 0.35 + r() * 0.45;
          for (let i = 0; i < dur * SR && i0 + i < n; i++) { const tt = i / SR; x[i0 + i] += amp * Math.exp(-tt / (dur / 3)) * Math.sin(2 * Math.PI * f * tt); }
        }
      }
    }
    if (kind === "wheeze") {
      for (let i = 0; i < n; i++) {
        const t = (i / SR) % cycle; const tt = i / SR;
        if (t > insp + 0.15 && t < cycle - 0.5) {
          const e = Math.sin(Math.PI * (t - insp - 0.15) / (cycle - 0.65 - insp)) ** 0.8;
          const f = 420 + 25 * Math.sin(2 * Math.PI * 5 * tt);
          x[i] += e * (0.22 * Math.sin(2 * Math.PI * f * tt) + 0.07 * Math.sin(4 * Math.PI * f * tt));
        }
      }
    }
    return normalize(x);
  }
  function normalize(x, peak = 0.95) { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); const s = peak / (m + 1e-8); return x.map((v) => v * s); }

  /** Chunk starts as Furqan's preprocess_raw_wav_to_chunks: non-overlapping 5 s chunks; the last piece is zero-padded
   *  and kept only if it holds at least 0.5 s (a recording shorter than 5 s still gives one chunk). */
  function windowStarts(nSamples, win = WIN * SR) {
    const starts = [];
    for (let s0 = 0; s0 < nSamples; s0 += win) { if (s0 > 0 && nSamples - s0 < MIN_TAIL * SR) break; starts.push(s0); }
    return starts.length ? starts : [0];
  }
  /** Every chunk is read; chunk logits are averaged per recording, then per patient. Returns all indices. */
  function selectWindows(count) { return [...Array(count).keys()]; }
  /** Six quality measures (preprocessing/audio.py audio_quality_features). */
  function audioQuality(x, duration) {
    const frame = Math.round(0.025 * SR); const nF = Math.floor(x.length / frame); const e = [];
    for (let f = 0; f < nF; f++) { let s0 = 0; for (let i = 0; i < frame; i++) s0 += x[f * frame + i] ** 2; e.push(s0 / frame + 1e-12); }
    const db = e.map((v) => 10 * Math.log10(v)).sort((p, q) => p - q);
    const pct = (p) => db[Math.min(db.length - 1, Math.max(0, Math.round((p / 100) * (db.length - 1))))];
    const snr = pct(90) - pct(10);
    let peak = 0, ms = 0; for (const v of x) { peak = Math.max(peak, Math.abs(v)); ms += v * v; } ms /= x.length;
    let clip = 0; for (const v of x) if (Math.abs(v) >= 0.999 * peak) clip++; clip /= x.length;
    const level = 10 * Math.log10(ms + 1e-12); const mx = db[db.length - 1];
    const silence = db.filter((v) => v < mx - 50).length / db.length;
    const sp = powerSpectrum(x.subarray(0, Math.min(x.length, 8192)));
    let lg = 0, mean = 0; sp.forEach((v) => { lg += Math.log(v); mean += v; }); lg /= sp.length; mean /= sp.length;
    return [Math.min(Math.max(snr / 40, 0), 1), Math.min(clip * 100, 1), Math.min(duration / REF_DUR, 1),
            Math.min(Math.max((level + 60) / 60, 0), 1), silence, Math.exp(lg) / mean];
  }

  // ---------------------------------------------------------------- FFT / spectrogram
  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const ur = re[i + k], ui = im[i + k], vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci, vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
          re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }
  function powerSpectrum(x) {
    let n = 1; while (n < x.length) n <<= 1;
    const re = new Float64Array(n), im = new Float64Array(n); re.set(x);
    fft(re, im); const out = new Float64Array(n / 2 + 1);
    for (let i = 0; i <= n / 2; i++) out[i] = re[i] * re[i] + im[i] * im[i] + 1e-12;
    return out;
  }
  // Slaney mel scale (librosa default), as in Furqan's StudentLogMelFrontend
  const F_SP = 200 / 3, MIN_LOG_HZ = 1000, MIN_LOG_MEL = MIN_LOG_HZ / F_SP, LOGSTEP = Math.log(6.4) / 27;
  const hzToMel = (f) => (f < MIN_LOG_HZ ? f / F_SP : MIN_LOG_MEL + Math.log(f / MIN_LOG_HZ) / LOGSTEP);
  const melToHz = (m) => (m < MIN_LOG_MEL ? m * F_SP : MIN_LOG_HZ * Math.exp(LOGSTEP * (m - MIN_LOG_MEL)));
  function melBank(nMels = 64, nFft = 256, fmin = 50, fmax = 2000) {
    const a = hzToMel(fmin), b = hzToMel(fmax), pts = [];
    for (let i = 0; i < nMels + 2; i++) pts.push(melToHz(a + (b - a) * i / (nMels + 1)));
    const freqs = [...Array(nFft / 2 + 1).keys()].map((k) => k * SR / nFft);
    return [...Array(nMels).keys()].map((m) => {
      const lo = pts[m], c = pts[m + 1], hi = pts[m + 2], area = 2 / (hi - lo);
      return freqs.map((f) => Math.max(0, Math.min((f - lo) / (c - lo), (hi - f) / (hi - c))) * area);
    });
  }
  /** 64 x T log-mel picture: n_fft 256, hop 128, Hann, centred with reflect padding, 64 Slaney bands 50-2,000 Hz,
   *  10 log10, then standardised to mean 0 / sd 1. A 5 s chunk (20,000 samples) gives 64 x 157. */
  function logMel(x, nMels = 64) {
    const N = 256, hop = 128, len = x.length, bank = melBank(nMels, N);
    const frames = Math.floor(len / hop) + 1, win = new Float64Array(N).map((_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N));
    const at = (i) => { if (len < 2) return 0; while (i < 0 || i >= len) i = i < 0 ? -i : 2 * len - 2 - i; return x[i]; };
    const out = new Float32Array(nMels * frames); let sum = 0;
    for (let f = 0; f < frames; f++) {
      const re = new Float64Array(N), im = new Float64Array(N);
      for (let i = 0; i < N; i++) re[i] = at(f * hop + i - N / 2) * win[i];
      fft(re, im); const pw = new Float64Array(N / 2 + 1);
      for (let k = 0; k <= N / 2; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < nMels; m++) { let e = 0; const w = bank[m]; for (let k = 0; k <= N / 2; k++) e += w[k] * pw[k]; const v = 10 * Math.log10(Math.max(e, 1e-10)); out[m * frames + f] = v; sum += v; }
    }
    const mean = sum / out.length; let vs = 0; for (const v of out) vs += (v - mean) ** 2; const sd = Math.sqrt(vs / out.length) + 1e-5;
    for (let i = 0; i < out.length; i++) out[i] = (out[i] - mean) / sd;
    return { data: out, frames, nMels };
  }
  function drawSpectrogram(cv, x) {
    const { data, frames, nMels } = logMel(x); const bins = nMels; const ctx = cv.getContext("2d");
    const img = ctx.createImageData(frames, bins);
    for (let f = 0; f < frames; f++) for (let b = 0; b < bins; b++) {
      const t = Math.min(1, Math.max(0, (data[b * frames + f] + 2.5) / 5));
      const o = ((bins - 1 - b) * frames + f) * 4;
      // paper-to-ink colour scale
      img.data[o] = 247 - t * 218; img.data[o + 1] = 243 - t * 216; img.data[o + 2] = 236 - t * 192; img.data[o + 3] = 255;
    }
    const tmp = document.createElement("canvas"); tmp.width = frames; tmp.height = bins; tmp.getContext("2d").putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.clearRect(0, 0, cv.width, cv.height); ctx.drawImage(tmp, 0, 0, cv.width, cv.height);
  }
  function drawWave(cv, x, { color = "#B4492D", windows = [], chosen = [] } = {}) {
    const ctx = cv.getContext("2d"); const W = cv.width, H = cv.height; ctx.clearRect(0, 0, W, H);
    const per = x.length / W;
    windows.forEach((st, i) => {
      const x0 = (st / x.length) * W, w = (WIN * SR / x.length) * W; const on = chosen.includes(i);
      ctx.fillStyle = on ? "rgba(180,73,45,.10)" : "rgba(29,27,44,.03)"; ctx.fillRect(x0, 0, w, H);
      ctx.strokeStyle = on ? "#B4492D" : "#cfc6b6"; ctx.lineWidth = on ? 1.5 : 1; ctx.strokeRect(x0 + .5, (i % 2) * 4 + .5, w - 1, H - 9);
      ctx.fillStyle = on ? "#B4492D" : "#999"; ctx.font = "700 10px Manrope, sans-serif"; ctx.fillText(`c${i + 1}${on ? " ✓" : ""}`, x0 + 4, H - 6 - (i % 2) * 4);
    });
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath();
    for (let px = 0; px < W; px++) {
      let lo = 1, hi = -1; const a = Math.floor(px * per), b = Math.floor((px + 1) * per);
      for (let i = a; i < b; i++) { lo = Math.min(lo, x[i]); hi = Math.max(hi, x[i]); }
      ctx.moveTo(px + .5, H / 2 - hi * (H / 2 - 6)); ctx.lineTo(px + .5, H / 2 - lo * (H / 2 - 6));
    }
    ctx.stroke();
  }
  let actx = null, playing = null;
  function play(x, onEnd) {
    actx = actx || new (window.AudioContext || window.webkitAudioContext)();
    if (playing) { try { playing.stop(); } catch (e) { /* already stopped */ } playing = null; }
    const buf = actx.createBuffer(1, x.length, SR); buf.copyToChannel(Float32Array.from(x), 0);
    const src = actx.createBufferSource(); src.buffer = buf; src.connect(actx.destination); src.start(); playing = src;
    src.onended = () => { playing = null; onEnd && onEnd(); };
    return () => { try { src.stop(); } catch (e) { /* ignore */ } };
  }
  async function decodeFile(file) {
    actx = actx || new (window.AudioContext || window.webkitAudioContext)();
    const buf = await actx.decodeAudioData(await file.arrayBuffer());
    // average the channels and box-filter down to 4 kHz (an illustration of resample_poly, not a bit-exact copy)
    const chs = [...Array(buf.numberOfChannels).keys()].map((c) => buf.getChannelData(c)); const L = chs[0].length;
    const mono = new Float32Array(L); for (const ch of chs) for (let i = 0; i < L; i++) mono[i] += (Number.isFinite(ch[i]) ? ch[i] : 0) / chs.length;
    const ratio = buf.sampleRate / SR; const n = Math.floor(L / ratio); const out = new Float32Array(n);
    for (let i = 0; i < n; i++) { const a = Math.floor(i * ratio), b = Math.max(a + 1, Math.floor((i + 1) * ratio)); let s = 0; for (let j = a; j < b; j++) s += mono[j]; out[i] = s / (b - a); }
    return normalize(out);
  }

  // ---------------------------------------------------------------- synthetic radiograph phantom
  /** kind: clear | consolidation | hyperinflation. Returns {w,h,data:Uint8ClampedArray gray}. */
  function phantom(kind, size = 512, seed = 3) {
    const r = rng(seed); const W = size, H = size; const d = new Float32Array(W * H);
    const hyper = kind === "hyperinflation";
    const apex = 0.15, dia = hyper ? 0.83 : 0.75, W0 = hyper ? 0.150 : 0.132;
    const smooth = (t) => (t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t));
    // lung field: tapered apex, widest at the base, domed diaphragm, sharp lateral costophrenic angle
    function lung(x, y, side) {
      const cx = 0.5 + side * (hyper ? 0.175 : 0.165);
      const base = dia - (hyper ? 0.015 : 0.06) * Math.cos(Math.min(1, Math.abs(x - cx) / 0.15) * Math.PI / 2) - (side > 0 ? 0 : 0.012);
      if (y < apex || y > base) return 0;
      const f = Math.min(1, (y - apex) / (0.55 * (base - apex)));
      const hw = W0 * Math.pow(Math.sin(Math.PI / 2 * f), 0.55) * (1 + 0.12 * (y - apex));
      const off = side * 0.02 * (y - apex);
      const d = Math.abs(x - cx - off) / Math.max(hw, 1e-3);
      if (d > 1) return 0;
      // heart notch on the left lung (image right)
      if (side > 0 && Math.abs(x - 0.52) < 0.11 && y > 0.48) return 0;
      return smooth((1 - d) * 5) * smooth((base - y) * 30) * smooth((y - apex) * 25);
    }
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const x = i / W, y = j / H; let v = 0.05;
      const torso = Math.pow(Math.abs(x - 0.5) / (0.45 - 0.08 * Math.max(0, 0.25 - y)), 4) + Math.pow(Math.abs(y - 0.62) / 0.58, 4);
      if (torso < 1) v = 0.50 - 0.10 * torso;
      if (y < 0.14 && Math.abs(x - 0.5) < 0.07) v = 0.48;              // neck
      const L = Math.max(lung(x, y, -1), lung(x, y, 1));
      v -= L * (hyper ? 0.36 : 0.30) * (0.85 + 0.15 * (y - apex));
      // vascular markings (fainter in the hyperinflated lung)
      if (L > 0) v += (hyper ? 0.012 : 0.03) * Math.max(0, Math.sin(x * 210 + Math.sin(y * 37) * 3) * Math.sin(y * 160 + x * 20)) * (1 - Math.abs(x - 0.5) * 2);
      const heart = Math.pow((x - 0.535) / 0.125, 2) + Math.pow((y - 0.64) / 0.135, 2); if (heart < 1) v = Math.max(v, 0.47 - 0.05 * heart);
      if (Math.abs(x - 0.5) < 0.032 && y > 0.10) v = Math.max(v, 0.52 + 0.035 * Math.sin(y * 95));   // spine
      // posterior ribs: arcs that fall laterally, spacing wider when hyperinflated
      const dx = Math.abs(x - 0.5);
      for (let k = 0; k < 10; k++) {
        const y0 = 0.17 + k * (hyper ? 0.064 : 0.056); const ry = y0 + 0.11 * Math.pow(dx / 0.38, 1.7) - 0.03 * Math.sin(Math.PI * dx / 0.38);
        const dd = Math.abs(y - ry); if (dx > 0.045 && dx < 0.40 && dd < 0.009) v += 0.075 * (1 - dd / 0.009) * (0.6 + 0.4 * L);
      }
      const cy = 0.16 + 0.06 * Math.pow(dx / 0.3, 1.3); if (Math.abs(y - cy) < 0.0095 && dx > 0.04 && dx < 0.3) v += 0.11;   // clavicles
      if (kind === "consolidation") {
        const c = Math.pow((x - 0.32) / 0.085, 2) + Math.pow((y - 0.63) / 0.075, 2);
        if (c < 1.8 && L > 0) v += 0.19 * smooth(1 - c / 1.8) * (0.8 + 0.2 * Math.sin(x * 150) * Math.sin(y * 130));
      }
      d[j * W + i] = v;
    }
    // blur (box, 2 passes) and noise
    const blur = (src) => { const o = new Float32Array(src.length); for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) { let s0 = 0, c = 0; for (let dj = -2; dj <= 2; dj++) for (let di = -2; di <= 2; di++) { const ii = i + di, jj = j + dj; if (ii >= 0 && jj >= 0 && ii < W && jj < H) { s0 += src[jj * W + ii]; c++; } } o[j * W + i] = s0 / c; } return o; };
    let b = blur(blur(d));
    const out = new Uint8ClampedArray(W * H);
    for (let k = 0; k < W * H; k++) out[k] = Math.round(255 * Math.min(1, Math.max(0, b[k] * 1.25 + gauss(r) * 0.012)));
    return { w: W, h: H, data: out };
  }
  function grayFromImage(img, maxSide = 512) {
    const s0 = Math.min(1, maxSide / Math.max(img.width, img.height));
    const w = Math.round(img.width * s0), h = Math.round(img.height * s0);
    const c = document.createElement("canvas"); c.width = w; c.height = h; const ctx = c.getContext("2d"); ctx.drawImage(img, 0, 0, w, h);
    const px = ctx.getImageData(0, 0, w, h).data; const out = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) out[i] = Math.round((px[i * 4] + px[i * 4 + 1] + px[i * 4 + 2]) / 3);
    return { w, h, data: out };
  }
  /** CLAHE as in OpenCV (clip limit relative to the uniform bin count, bilinear interpolation of tile LUTs). */
  function clahe(img, clip = 2.0, grid = 8) {
    const { w, h, data } = img; const tw = Math.ceil(w / grid), th = Math.ceil(h / grid);
    const luts = [];
    for (let ty = 0; ty < grid; ty++) for (let tx = 0; tx < grid; tx++) {
      const hist = new Float64Array(256); let n = 0;
      for (let y = ty * th; y < Math.min(h, (ty + 1) * th); y++) for (let x = tx * tw; x < Math.min(w, (tx + 1) * tw); x++) { hist[data[y * w + x]]++; n++; }
      const limit = Math.max(1, clip * n / 256); let excess = 0;
      for (let i = 0; i < 256; i++) if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
      const add = excess / 256; let cum = 0; const lut = new Uint8ClampedArray(256);
      for (let i = 0; i < 256; i++) { cum += hist[i] + add; lut[i] = Math.round((cum / Math.max(1, n)) * 255); }
      luts.push(lut);
    }
    const out = new Uint8ClampedArray(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const gx = (x + 0.5) / tw - 0.5, gy = (y + 0.5) / th - 0.5;
      const x0 = Math.max(0, Math.min(grid - 1, Math.floor(gx))), y0 = Math.max(0, Math.min(grid - 1, Math.floor(gy)));
      const x1 = Math.min(grid - 1, x0 + 1), y1 = Math.min(grid - 1, y0 + 1);
      const fx = Math.min(1, Math.max(0, gx - x0)), fy = Math.min(1, Math.max(0, gy - y0)); const v = data[y * w + x];
      const a = luts[y0 * grid + x0][v], b = luts[y0 * grid + x1][v], c = luts[y1 * grid + x0][v], d = luts[y1 * grid + x1][v];
      out[y * w + x] = Math.round((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy);
    }
    return { w, h, data: out };
  }
  /** Hassaan's step3_preprocess: square resize to size x size (aspect ratio not kept, cv2.INTER_AREA). */
  function squareResize(img, size = 224) {
    const c = toCanvas(img); const o = document.createElement("canvas"); o.width = size; o.height = size;
    const ctx = o.getContext("2d"); ctx.imageSmoothingQuality = "high"; ctx.drawImage(c, 0, 0, size, size);
    const px = ctx.getImageData(0, 0, size, size).data; const out = new Uint8ClampedArray(size * size);
    for (let i = 0; i < size * size; i++) out[i] = px[i * 4];
    return { w: size, h: size, data: out };
  }
  /** Hassaan's step2_quality: too small if the shorter side is under 256 px, blank if the pixel SD is under 5. */
  function xrayFlags(img) {
    let m = 0; for (const v of img.data) m += v; m /= img.data.length; let vs = 0; for (const v of img.data) vs += (v - m) ** 2;
    const sd = Math.sqrt(vs / img.data.length), tooSmall = Math.min(img.w, img.h) < 256, blank = sd < 5;
    return { sd, tooSmall, blank, usable: !tooSmall && !blank };
  }
  /** Engine reference preprocessing: longer side to `size`, shorter side padded with black (preprocessing/image.py). */
  function letterbox(img, size = 224) {
    const c = toCanvas(img); const s0 = size / Math.max(img.w, img.h);
    const nw = Math.max(1, Math.round(img.w * s0)), nh = Math.max(1, Math.round(img.h * s0));
    const o = document.createElement("canvas"); o.width = size; o.height = size; const ctx = o.getContext("2d");
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, size, size); ctx.imageSmoothingQuality = "high";
    ctx.drawImage(c, Math.floor((size - nw) / 2), Math.floor((size - nh) / 2), nw, nh);
    const px = ctx.getImageData(0, 0, size, size).data; const out = new Uint8ClampedArray(size * size);
    for (let i = 0; i < size * size; i++) out[i] = px[i * 4];
    return { w: size, h: size, data: out };
  }
  function toCanvas(img, cv) {
    const c = cv || document.createElement("canvas"); c.width = img.w; c.height = img.h; const ctx = c.getContext("2d");
    const id = ctx.createImageData(img.w, img.h);
    for (let i = 0; i < img.w * img.h; i++) { const v = img.data[i]; id.data[i * 4] = v; id.data[i * 4 + 1] = v; id.data[i * 4 + 2] = v; id.data[i * 4 + 3] = 255; }
    ctx.putImageData(id, 0, 0); return c;
  }
  /** Six measures in [0,1] on the raw image (preprocessing/image.py image_quality_features). */
  function imageQuality(img) {
    const { w, h, data } = img; let mean = 0; for (const v of data) mean += v / 255; mean /= data.length;
    let vs = 0; for (const v of data) vs += (v / 255 - mean) ** 2; const std = Math.sqrt(vs / data.length);
    let lm = 0, lv = 0, ln = 0; const lap = [];
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) { const c = data[y * w + x] / 255 * 4 - data[(y - 1) * w + x] / 255 - data[(y + 1) * w + x] / 255 - data[y * w + x - 1] / 255 - data[y * w + x + 1] / 255; lap.push(c); lm += c; ln++; }
    lm /= ln; for (const c of lap) lv += (c - lm) ** 2; lv /= ln;
    const hist = new Float64Array(256); for (const v of data) hist[v]++;
    let ent = 0; for (const c of hist) if (c > 0) { const p = c / data.length; ent -= p * Math.log2(p); }
    let dark = 0, bright = 0; for (const v of data) { if (v < 10) dark++; if (v > 245) bright++; }
    return [mean, Math.min(std * 2, 1), dark / data.length, bright / data.length, Math.min(Math.log10(1 + lv * 1e4) / 4, 1), ent / 8];
  }

  g.Media = { SR, WIN, synthLung, windowStarts, selectWindows, audioQuality, logMel, drawSpectrogram, drawWave, play, decodeFile,
              phantom, grayFromImage, clahe, letterbox, squareResize, xrayFlags, toCanvas, imageQuality };
})(window);
