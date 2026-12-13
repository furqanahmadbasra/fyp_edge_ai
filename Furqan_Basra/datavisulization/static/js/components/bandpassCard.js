import { state } from '../state.js';
import { fetchBandpassComparison } from '../api.js';
import { diagnosisBadgeHtml } from '../utils/format.js';
import { toggleRawAudioPlay } from '../audioPlayer.js';

function drawDualWaveCanvas(canvas, data) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, Math.floor(rect.width));
  const height = Math.max(150, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const halfH = height / 2;
  const peak = Math.max(data.shared_peak || 1e-5, 1e-5);

  const drawLane = (mins, maxs, yOffset, color, label) => {
    const midY = yOffset + halfH / 2;
    const scaleY = (halfH * 0.4) / peak;

    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    const n = mins.length;
    ctx.fillStyle = color;
    for (let i = 0; i < n; i++) {
      const x = (i / n) * width;
      const w = Math.max(1.2, width / n - 0.5);
      const yTop = midY - maxs[i] * scaleY;
      const yBot = midY - mins[i] * scaleY;
      ctx.fillRect(x, yTop, w, Math.max(1.4, yBot - yTop));
    }

    ctx.fillStyle = '#9aa4b2';
    ctx.font = '10px Geist Mono, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(label, 10, yOffset + 7);
  };

  drawLane(data.before_mins, data.before_maxs, 0, 'rgba(154, 164, 178, 0.55)', 'BEFORE · Raw 4 kHz (DC removed)');
  ctx.strokeStyle = 'rgba(255,255,255,0.08)';
  ctx.beginPath();
  ctx.moveTo(0, halfH);
  ctx.lineTo(width, halfH);
  ctx.stroke();
  drawLane(data.after_mins, data.after_maxs, halfH, 'rgba(56, 189, 248, 0.85)', 'AFTER · 5th-Order Butterworth (100–1,950 Hz)');
}

function drawDualPsdCanvas(canvas, data, hoverX = null) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, Math.floor(rect.width));
  const height = Math.max(150, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const padL = 44;
  const padR = 14;
  const padT = 12;
  const padB = 24;
  const plotW = Math.max(100, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);

  const freqs = data.psd_freqs_hz || [];
  const beforeDb = data.psd_before_db || [];
  const afterDb = data.psd_after_db || [];
  if (freqs.length === 0) return null;

  const maxF = 2000;
  const minDb = -90;
  const maxDb = 0;

  const fx = (f) => padL + (Math.max(0, Math.min(maxF, f)) / maxF) * plotW;
  const fy = (db) => padT + ((maxDb - Math.max(minDb, Math.min(maxDb, db))) / (maxDb - minDb)) * plotH;

  // Shaded stopbands (<100 Hz heartbeat/rub & >1950 Hz rolloff)
  ctx.fillStyle = 'rgba(244, 63, 94, 0.08)';
  ctx.fillRect(fx(0), padT, fx(100) - fx(0), plotH);
  ctx.fillRect(fx(1950), padT, fx(2000) - fx(1950), plotH);

  // Cutoff vertical dashed lines
  ctx.save();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = 'rgba(244, 63, 94, 0.45)';
  ctx.beginPath();
  ctx.moveTo(fx(100), padT);
  ctx.lineTo(fx(100), padT + plotH);
  ctx.moveTo(fx(1950), padT);
  ctx.lineTo(fx(1950), padT + plotH);
  ctx.stroke();
  ctx.restore();

  // Grid & axes
  ctx.strokeStyle = 'rgba(255,255,255,0.06)';
  ctx.fillStyle = '#6e788a';
  ctx.font = '10px Geist Mono, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const db of [0, -30, -60, -90]) {
    const y = fy(db);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${db}dB`, padL - 6, y);
  }

  ctx.textBaseline = 'top';
  for (const f of [0, 100, 500, 1000, 1500, 2000]) {
    const x = fx(f);
    ctx.textAlign = f === 0 ? 'left' : f === 2000 ? 'right' : 'center';
    ctx.fillText(f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${f}`, x, padT + plotH + 6);
  }

  const drawCurve = (vals, stroke, dash = []) => {
    ctx.save();
    ctx.setLineDash(dash);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    for (let i = 0; i < freqs.length; i++) {
      const x = fx(freqs[i]);
      const y = fy(vals[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  drawCurve(beforeDb, 'rgba(154, 164, 178, 0.6)', [4, 3]);
  drawCurve(afterDb, '#38bdf8');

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
    ctx.strokeStyle = 'rgba(241,245,249,0.45)';
    ctx.beginPath();
    ctx.moveTo(bx, padT);
    ctx.lineTo(bx, padT + plotH);
    ctx.stroke();
    return { freqHz: freqs[best], before: beforeDb[best], after: afterDb[best] };
  }
  return null;
}

export function buildBandpassCard(item) {
  const cardKey = `${item.dataset_id}:${item.index}`;
  const isThisPlaying = state.playingKey === cardKey && !state.audio.paused;

  const card = document.createElement('article');
  card.className = 'surface-card p-5 space-y-3.5';

  card.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
      <div class="flex flex-wrap items-center gap-2 min-w-0">
        <span class="meta-chip font-mono">#${item.index + 1}</span>
        <span class="text-[13px] font-semibold text-primary font-mono truncate max-w-[320px]" title="${item.rel_path}">${item.filename}</span>
        ${diagnosisBadgeHtml(item)}
        <span class="meta-chip font-mono">${item.patient_id}</span>
        <span class="meta-chip">${item.device_or_mode}</span>
      </div>

      <button type="button" class="raw-play-btn h-8 px-3 rounded-lg accent-btn text-xs font-medium inline-flex items-center gap-1.5">
        <span>${isThisPlaying ? 'Pause' : 'Play'}</span>
      </button>
    </div>

    <div class="bp-metrics flex flex-wrap items-center gap-2 text-[11px] font-mono text-secondary">
      <span class="meta-chip animate-pulse">Applying 5th-order Butterworth (100–1,950 Hz)…</span>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
      <div class="rounded-lg inset-well p-2">
        <div class="h-44 relative"><canvas class="bp-wave-canvas w-full h-full block"></canvas></div>
      </div>
      <div class="rounded-lg inset-well p-2">
        <div class="flex items-center justify-between px-2 pb-1 text-[10px] font-mono text-muted">
          <span>Welch PSD · Before (dashed) vs After (solid)</span>
          <span>Stopband &lt;100 / &gt;1950 Hz</span>
        </div>
        <div class="h-40 relative cursor-crosshair">
          <canvas class="bp-psd-canvas w-full h-full block"></canvas>
          <div class="bp-tooltip hidden pointer-events-none absolute top-1.5 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
        </div>
      </div>
    </div>
  `;

  const playBtn = card.querySelector('.raw-play-btn');
  const metricsEl = card.querySelector('.bp-metrics');
  const waveCanvas = card.querySelector('.bp-wave-canvas');
  const psdCanvas = card.querySelector('.bp-psd-canvas');
  const tooltip = card.querySelector('.bp-tooltip');

  let bpData = item._bandpassCache || null;
  if (isThisPlaying) state.playingCardCtx = { item, rawBtnEl: playBtn };
  playBtn.addEventListener('click', () => toggleRawAudioPlay(item, playBtn));

  function redrawAll() {
    if (!bpData) return;
    waveCanvas._customRedraw = () => drawDualWaveCanvas(waveCanvas, bpData);
    psdCanvas._customRedraw = () => drawDualPsdCanvas(psdCanvas, bpData);
    drawDualWaveCanvas(waveCanvas, bpData);
    drawDualPsdCanvas(psdCanvas, bpData);
  }

  psdCanvas.addEventListener('mousemove', (e) => {
    if (!bpData) return;
    const rect = psdCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const pt = drawDualPsdCanvas(psdCanvas, bpData, x);
    if (pt) {
      tooltip.textContent = `${pt.freqHz.toFixed(0)} Hz · Before ${pt.before.toFixed(1)}dB → After ${pt.after.toFixed(1)}dB`;
      tooltip.style.left = `${Math.min(rect.width - 210, Math.max(48, x + 8))}px`;
      tooltip.classList.remove('hidden');
    } else {
      tooltip.classList.add('hidden');
    }
  });
  psdCanvas.addEventListener('mouseleave', () => {
    tooltip.classList.add('hidden');
    if (bpData) drawDualPsdCanvas(psdCanvas, bpData, null);
  });

  async function load() {
    try {
      if (!bpData) {
        bpData = await fetchBandpassComparison({ datasetId: item.dataset_id, index: item.index });
        item._bandpassCache = bpData;
      }
      metricsEl.innerHTML = `
        <span class="h-[22px] inline-flex items-center px-2 rounded-md accent-active border">&lt;100 Hz removed <strong class="ml-1">${bpData.low_removed_pct}%</strong></span>
        <span class="meta-chip">100–1950 Hz retained <strong class="text-primary ml-1">${bpData.lung_retained_pct}%</strong></span>
        <span class="meta-chip">&gt;1950 Hz removed <strong class="text-primary ml-1">${bpData.high_removed_pct}%</strong></span>
        <span class="meta-chip">RMS <strong class="text-primary ml-1">${bpData.rms_before} → ${bpData.rms_after}</strong></span>
        <span class="meta-chip">Window ${bpData.duration_shown_sec}s @ 4 kHz</span>
      `;
      requestAnimationFrame(redrawAll);
    } catch (err) {
      metricsEl.innerHTML = `<span class="text-xs text-secondary">Failed: ${err.message}</span>`;
    }
  }

  load();
  return card;
}
