import { state } from '../state.js';
import { fetchSlaneyLogMel } from '../api.js';
import { diagnosisBadgeHtml } from '../utils/format.js';
import { toggleRawAudioPlay } from '../audioPlayer.js';
import { drawSpectrogramHeatmap } from './heatmapCanvas.js';

export function buildLogMelCard(item) {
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

      <div class="flex items-center gap-2">
        <div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
          <button type="button" data-hop="128" class="mel-hop-btn h-full px-2.5 rounded-md accent-active border border-transparent" title="Exact CompactStudentMamba hop=128">64 × 157</button>
          <button type="button" data-hop="80" class="mel-hop-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent" title="Fine 20ms hop=80">64 × 251</button>
        </div>

        <button type="button" class="raw-play-btn h-8 px-3 rounded-lg accent-btn text-xs font-medium inline-flex items-center gap-1.5">
          <span>${isThisPlaying ? 'Pause' : 'Play'}</span>
        </button>
      </div>
    </div>

    <div class="mel-metrics flex flex-wrap items-center gap-2 text-[11px] font-mono text-secondary">
      <span class="meta-chip animate-pulse">Computing 50–2,000 Hz Slaney Log-Mel…</span>
    </div>

    <div class="relative h-52 rounded-lg inset-well overflow-hidden cursor-crosshair">
      <canvas class="mel-canvas w-full h-full block"></canvas>
      <div class="mel-tooltip hidden pointer-events-none absolute top-2 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
    </div>
  `;

  const playBtn = card.querySelector('.raw-play-btn');
  const metricsEl = card.querySelector('.mel-metrics');
  const canvas = card.querySelector('.mel-canvas');
  const tooltip = card.querySelector('.mel-tooltip');
  const hopBtns = card.querySelectorAll('.mel-hop-btn');

  let hopLength = 128;
  let melData = null;

  if (isThisPlaying) state.playingCardCtx = { item, rawBtnEl: playBtn };
  playBtn.addEventListener('click', () => toggleRawAudioPlay(item, playBtn));

  function redraw(hoverPos = null) {
    if (!melData) return null;
    canvas._customRedraw = () =>
      drawSpectrogramHeatmap(canvas, melData, { yLabelsHz: melData.mel_center_hz });
    return drawSpectrogramHeatmap(canvas, melData, {
      hoverPos,
      yLabelsHz: melData.mel_center_hz,
    });
  }

  canvas.addEventListener('mousemove', (e) => {
    if (!melData) return;
    const rect = canvas.getBoundingClientRect();
    const pos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    const hit = redraw(pos);
    if (hit) {
      tooltip.textContent = `${hit.timeSec.toFixed(2)}s · ${hit.freqHz.toFixed(0)} Hz · ${hit.val.toFixed(2)} z`;
      tooltip.style.left = `${Math.min(rect.width - 170, Math.max(52, pos.x + 10))}px`;
      tooltip.classList.remove('hidden');
    } else {
      tooltip.classList.add('hidden');
    }
  });
  canvas.addEventListener('mouseleave', () => {
    tooltip.classList.add('hidden');
    redraw(null);
  });

  async function load(hop) {
    hopLength = hop;
    item._logmelCache = item._logmelCache || {};
    try {
      if (!item._logmelCache[hop]) {
        metricsEl.innerHTML = `<span class="meta-chip animate-pulse">Computing Slaney Log-Mel (hop=${hop})…</span>`;
        item._logmelCache[hop] = await fetchSlaneyLogMel({
          datasetId: item.dataset_id,
          index: item.index,
          hopLength: hop,
        });
      }
      melData = item._logmelCache[hop];
      metricsEl.innerHTML = `
        <span class="h-[22px] inline-flex items-center px-2 rounded-md accent-active border">Slaney Log-Mel 50–2,000 Hz</span>
        <span class="meta-chip">Tensor <strong class="text-primary ml-1">${melData.shape[0]} × ${melData.shape[1]}</strong></span>
        <span class="meta-chip">n_fft <strong class="text-primary ml-1">${melData.n_fft}</strong> · hop <strong class="text-primary">${melData.hop_length}</strong></span>
        <span class="meta-chip">Valid <strong class="text-primary ml-1">${(melData.valid_samples / 4000).toFixed(2)}s / 5.0s</strong></span>
        <span class="meta-chip">Per-clip z-norm</span>
      `;
      requestAnimationFrame(() => redraw(null));
    } catch (err) {
      metricsEl.innerHTML = `<span class="text-xs text-secondary">Failed: ${err.message}</span>`;
    }
  }

  hopBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const h = parseInt(btn.dataset.hop, 10);
      if (h === hopLength) return;
      hopBtns.forEach((b) => {
        const active = parseInt(b.dataset.hop, 10) === h;
        b.className = active
          ? 'mel-hop-btn h-full px-2.5 rounded-md accent-active border border-transparent'
          : 'mel-hop-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      load(h);
    });
  });

  load(128);
  return card;
}
