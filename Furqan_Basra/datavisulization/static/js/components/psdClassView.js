import { fetchPsdByClass } from '../api.js';

let cachedPsd = null;

const CLASS_STYLE = {
  Healthy: { stroke: '#34d399', fill: 'rgba(52, 211, 153, 0.13)', dot: 'dot-normal' },
  COPD: { stroke: '#eab308', fill: 'rgba(234, 179, 8, 0.13)', dot: 'dot-copd' },
  Pneumonia: { stroke: '#f43f5e', fill: 'rgba(244, 63, 94, 0.14)', dot: 'dot-pneumonia' },
};

function drawPsdPlot(canvas, data, { showIqr = true, hoverX = null } = {}) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(360, Math.floor(rect.width));
  const height = Math.max(260, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const freqs = data.freqs_hz || [];
  const series = data.series || [];
  if (freqs.length === 0 || series.length === 0) return null;

  const padL = 52;
  const padR = 18;
  const padT = 18;
  const padB = 30;
  const plotW = Math.max(120, width - padL - padR);
  const plotH = Math.max(100, height - padT - padB);

  const maxF = 2000;
  const allVals = series.flatMap((s) => [...s.q25_db, ...s.q75_db]);
  const minDb = Math.floor(Math.max(-95, Math.min(...allVals) - 4) / 10) * 10;
  const maxDb = Math.ceil(Math.min(0, Math.max(...allVals) + 4) / 10) * 10;

  const fx = (f) => padL + (Math.max(0, Math.min(maxF, f)) / maxF) * plotW;
  const fy = (db) => padT + ((maxDb - Math.max(minDb, Math.min(maxDb, db))) / Math.max(1, maxDb - minDb)) * plotH;

  // Clinical frequency band shading (100–650 Hz crackle/low & 650–1600 Hz wheeze/mid)
  ctx.fillStyle = 'rgba(56, 189, 248, 0.045)';
  ctx.fillRect(fx(100), padT, fx(650) - fx(100), plotH);
  ctx.fillStyle = 'rgba(255, 255, 255, 0.02)';
  ctx.fillRect(fx(650), padT, fx(1600) - fx(650), plotH);

  // Band top captions
  ctx.fillStyle = '#6e788a';
  ctx.font = '10px Geist Mono, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText('Low / Crackle (100–650 Hz)', (fx(100) + fx(650)) / 2, padT + 4);
  ctx.fillText('Mid / Wheeze (650–1600 Hz)', (fx(650) + fx(1600)) / 2, padT + 4);

  // Horizontal grid
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let db = maxDb; db >= minDb; db -= 10) {
    const y = fy(db);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${db} dB`, padL - 8, y);
  }

  // X-axis frequency ticks
  ctx.textBaseline = 'top';
  for (const f of [0, 100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]) {
    const x = fx(f);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.textAlign = f === 0 ? 'left' : f === 2000 ? 'right' : 'center';
    ctx.fillText(f >= 1000 ? `${(f / 1000).toFixed(2).replace(/\.00$/, '')}kHz` : `${f}Hz`, x, padT + plotH + 8);
  }

  // IQR bands first
  if (showIqr) {
    for (const s of series) {
      const style = CLASS_STYLE[s.name] || { fill: 'rgba(56,189,248,0.12)' };
      ctx.beginPath();
      for (let i = 0; i < freqs.length; i++) {
        const x = fx(freqs[i]);
        const y = fy(s.q75_db[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = freqs.length - 1; i >= 0; i--) {
        ctx.lineTo(fx(freqs[i]), fy(s.q25_db[i]));
      }
      ctx.closePath();
      ctx.fillStyle = style.fill;
      ctx.fill();
    }
  }

  // Mean curves
  for (const s of series) {
    const style = CLASS_STYLE[s.name] || { stroke: '#38bdf8' };
    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const x = fx(freqs[i]);
      const y = fy(s.mean_db[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = style.stroke;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  if (hoverX !== null && hoverX >= padL && hoverX <= padL + plotW) {
    const targetF = ((hoverX - padL) / plotW) * maxF;
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < freqs.length; i++) {
      const d = Math.abs(freqs[i] - targetF);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    const bx = fx(freqs[best]);
    ctx.strokeStyle = 'rgba(241, 245, 249, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(bx, padT);
    ctx.lineTo(bx, padT + plotH);
    ctx.stroke();

    const vals = {};
    for (const s of series) {
      const style = CLASS_STYLE[s.name] || { stroke: '#38bdf8' };
      const y = fy(s.mean_db[best]);
      ctx.fillStyle = style.stroke;
      ctx.beginPath();
      ctx.arc(bx, y, 4, 0, Math.PI * 2);
      ctx.fill();
      vals[s.name] = s.mean_db[best];
    }
    return { freqHz: freqs[best], vals };
  }

  return null;
}

export function buildPsdClassView() {
  const root = document.createElement('div');
  root.className = 'space-y-4';

  root.innerHTML = `
    <section class="surface-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
        <div>
          <h2 class="text-sm font-semibold text-primary">Power Spectral Density (Welch PSD Averaged by Class)</h2>
          <p class="text-[11px] text-muted mt-0.5">Equal patient weighting across all 190 clean patients (normalized spectral shape, 0–2,000 Hz)</p>
        </div>
        <label class="inline-flex items-center gap-2 text-xs text-secondary cursor-pointer">
          <input type="checkbox" class="psd-iqr-toggle rounded" checked style="accent-color: var(--accent)" />
          <span>Show Q25–Q75 IQR bands</span>
        </label>
      </div>

      <div class="psd-legend flex flex-wrap items-center gap-2 text-xs">
        <span class="meta-chip animate-pulse">Computing Welch PSD across 190 patients…</span>
      </div>

      <div class="relative h-[380px] rounded-lg inset-well p-2 cursor-crosshair">
        <canvas class="psd-class-canvas w-full h-full block"></canvas>
        <div class="psd-tooltip hidden pointer-events-none absolute top-3 px-3 py-1.5 rounded-lg popover-surface text-[11px] font-mono text-primary space-y-0.5"></div>
      </div>
    </section>
  `;

  const iqrToggle = root.querySelector('.psd-iqr-toggle');
  const legendEl = root.querySelector('.psd-legend');
  const canvas = root.querySelector('.psd-class-canvas');
  const tooltip = root.querySelector('.psd-tooltip');

  let psdData = cachedPsd;

  function redraw(hoverX = null) {
    if (!psdData) return null;
    canvas._customRedraw = () => drawPsdPlot(canvas, psdData, { showIqr: iqrToggle.checked });
    return drawPsdPlot(canvas, psdData, { showIqr: iqrToggle.checked, hoverX });
  }

  iqrToggle.addEventListener('change', () => redraw(null));

  canvas.addEventListener('mousemove', (e) => {
    if (!psdData) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const hit = redraw(x);
    if (hit) {
      tooltip.innerHTML = `
        <div class="text-secondary mb-0.5">${hit.freqHz.toFixed(1)} Hz</div>
        ${Object.entries(hit.vals)
          .map(([k, v]) => `<div><span class="inline-block w-1.5 h-1.5 rounded-full ${CLASS_STYLE[k]?.dot || 'dot-all'} mr-1.5"></span>${k}: <strong>${v.toFixed(1)} dB</strong></div>`)
          .join('')}
      `;
      tooltip.style.left = `${Math.min(rect.width - 170, Math.max(58, x + 12))}px`;
      tooltip.classList.remove('hidden');
    } else {
      tooltip.classList.add('hidden');
    }
  });
  canvas.addEventListener('mouseleave', () => {
    tooltip.classList.add('hidden');
    redraw(null);
  });

  async function load() {
    try {
      if (!psdData) {
        psdData = await fetchPsdByClass();
        cachedPsd = psdData;
      }
      legendEl.innerHTML = psdData.series
        .map(
          (s) => `
        <span class="clinical-pill font-mono">
          <span class="w-2 h-2 rounded-full ${CLASS_STYLE[s.name]?.dot || 'dot-all'}"></span>
          <span>${s.name}</span>
          <span class="text-muted">${s.n_patients} pts · ${s.n_chunks_sampled} clips</span>
        </span>
      `
        )
        .join('');
      requestAnimationFrame(() => redraw(null));
    } catch (err) {
      legendEl.innerHTML = `<span class="text-xs text-secondary">Failed: ${err.message}</span>`;
    }
  }

  load();
  return root;
}
