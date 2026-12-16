import { state } from '../state.js';
import { fetchRawDft } from '../api.js';
import { diagnosisBadgeHtml } from '../utils/format.js';
import { toggleRawAudioPlay } from '../audioPlayer.js';
import { drawDftSpectrum } from './dftCanvas.js';

export function buildDftCard(item) {
  const cardKey = `${item.dataset_id}:${item.index}`;
  const isThisPlaying = state.playingKey === cardKey && !state.audio.paused;

  const card = document.createElement('article');
  card.className = 'surface-card p-5 space-y-3.5';

  const canZoom2k = item.sample_rate > 4500;

  card.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
      <div class="flex flex-wrap items-center gap-2 min-w-0">
        <span class="meta-chip font-mono">#${item.index + 1}</span>
        <span class="text-[13px] font-semibold text-primary font-mono truncate max-w-[320px]" title="${item.rel_path}">${item.filename}</span>
        ${diagnosisBadgeHtml(item)}
        <span class="meta-chip font-mono">${item.patient_id}</span>
        <span class="meta-chip">${item.device_or_mode}</span>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
          <button type="button" data-scale="db" class="dft-scale-btn h-full px-2.5 rounded-md accent-active border border-transparent">dB</button>
          <button type="button" data-scale="linear" class="dft-scale-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent">Linear</button>
        </div>

        ${
          canZoom2k
            ? `<div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
                 <button type="button" data-range="full" class="dft-range-btn h-full px-2.5 rounded-md accent-active border border-transparent">Full (${(item.sample_rate / 2000).toFixed(1)}kHz)</button>
                 <button type="button" data-range="2khz" class="dft-range-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent">0–2 kHz</button>
               </div>`
            : ''
        }

        <button type="button" class="raw-play-btn h-8 px-3 rounded-lg accent-btn text-xs font-medium inline-flex items-center gap-1.5">
          <span>${isThisPlaying ? 'Pause' : 'Play'}</span>
        </button>
      </div>
    </div>

    <div class="dft-metrics flex flex-wrap items-center gap-2 text-[11px] font-mono text-secondary">
      <span class="meta-chip animate-pulse">Computing Real DFT (rFFT)…</span>
    </div>

    <div class="relative h-44 rounded-lg inset-well overflow-hidden cursor-crosshair">
      <canvas class="dft-canvas w-full h-full block"></canvas>
      <div class="dft-tooltip hidden pointer-events-none absolute top-2 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
    </div>
  `;

  const playBtn = card.querySelector('.raw-play-btn');
  const metricsEl = card.querySelector('.dft-metrics');
  const canvas = card.querySelector('.dft-canvas');
  const tooltip = card.querySelector('.dft-tooltip');
  const scaleBtns = card.querySelectorAll('.dft-scale-btn');
  const rangeBtns = card.querySelectorAll('.dft-range-btn');

  let scale = 'db';
  let maxFreqMode = 'full';
  let dftData = item._dftCache || null;

  if (isThisPlaying) {
    state.playingCardCtx = { item, rawBtnEl: playBtn };
  }

  playBtn.addEventListener('click', () => toggleRawAudioPlay(item, playBtn));

  function renderMetrics(data) {
    const b = data.band_energy_pct || {};
    metricsEl.innerHTML = `
      <span class="meta-chip">Nyquist <strong class="text-primary ml-1">${data.nyquist_hz.toLocaleString()} Hz</strong></span>
      <span class="meta-chip">Peak <strong class="text-primary ml-1">${data.dominant_freq_hz.toLocaleString()} Hz</strong></span>
      <span class="meta-chip">Centroid <strong class="text-primary ml-1">${data.spectral_centroid_hz.toLocaleString()} Hz</strong></span>
      <span class="meta-chip" title="Heartbeat / skin friction band">&lt;100 Hz <strong class="text-primary ml-1">${b.below_100hz}%</strong></span>
      <span class="h-[22px] inline-flex items-center px-2 rounded-md accent-active border text-[11px]" title="Clinical lung sound band">100–2000 Hz <strong class="ml-1">${b.lung_100_2000hz}%</strong></span>
      <span class="meta-chip" title="Above 2 kHz">&gt;2000 Hz <strong class="text-primary ml-1">${b.above_2000hz}%</strong></span>
    `;
  }

  function redraw(hoverX = null) {
    if (!dftData) return null;
    canvas._dftRedraw = () => drawDftSpectrum(canvas, dftData, { scale, maxFreqMode });
    return drawDftSpectrum(canvas, dftData, { scale, maxFreqMode, hoverX });
  }

  scaleBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      scale = btn.dataset.scale;
      scaleBtns.forEach((b) => {
        const active = b.dataset.scale === scale;
        b.className = active
          ? 'dft-scale-btn h-full px-2.5 rounded-md accent-active border border-transparent'
          : 'dft-scale-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      redraw();
    });
  });

  rangeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      maxFreqMode = btn.dataset.range;
      rangeBtns.forEach((b) => {
        const active = b.dataset.range === maxFreqMode;
        b.className = active
          ? 'dft-range-btn h-full px-2.5 rounded-md accent-active border border-transparent'
          : 'dft-range-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      redraw();
    });
  });

  canvas.addEventListener('mousemove', (e) => {
    if (!dftData) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const pt = redraw(x);
    if (pt) {
      const valStr = scale === 'linear' ? pt.v.toFixed(4) : `${pt.v.toFixed(1)} dB`;
      tooltip.textContent = `${pt.f.toFixed(1)} Hz · ${valStr}`;
      tooltip.style.left = `${Math.min(rect.width - 134, Math.max(46, x + 10))}px`;
      tooltip.classList.remove('hidden');
    } else {
      tooltip.classList.add('hidden');
    }
  });

  canvas.addEventListener('mouseleave', () => {
    tooltip.classList.add('hidden');
    redraw(null);
  });

  async function loadDft() {
    try {
      if (!dftData) {
        dftData = await fetchRawDft({ datasetId: item.dataset_id, index: item.index, bins: 360 });
        item._dftCache = dftData;
      }
      renderMetrics(dftData);
      requestAnimationFrame(() => redraw(null));
    } catch (err) {
      metricsEl.innerHTML = `<span class="text-xs text-secondary">Failed computing DFT: ${err.message}</span>`;
    }
  }

  loadDft();
  return card;
}

export function redrawVisibleDftCanvases() {
  document.querySelectorAll('.dft-canvas').forEach((canvas) => {
    if (typeof canvas._dftRedraw === 'function') {
      canvas._dftRedraw();
    }
  });
}
