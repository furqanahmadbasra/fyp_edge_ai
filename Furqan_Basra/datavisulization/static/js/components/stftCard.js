import { state } from '../state.js';
import { fetchStftSpectrogram } from '../api.js';
import { diagnosisBadgeHtml } from '../utils/format.js';
import { toggleRawAudioPlay } from '../audioPlayer.js';
import { drawSpectrogramHeatmap } from './heatmapCanvas.js';

export function buildStftCard(item) {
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

    <div class="stft-metrics flex flex-wrap items-center gap-2 text-[11px] font-mono text-secondary">
      <span class="meta-chip animate-pulse">Computing Linear STFT Spectrogram…</span>
    </div>

    <div class="relative h-52 rounded-lg inset-well overflow-hidden cursor-crosshair">
      <canvas class="stft-canvas w-full h-full block"></canvas>
      <div class="stft-tooltip hidden pointer-events-none absolute top-2 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
    </div>
  `;

  const playBtn = card.querySelector('.raw-play-btn');
  const metricsEl = card.querySelector('.stft-metrics');
  const canvas = card.querySelector('.stft-canvas');
  const tooltip = card.querySelector('.stft-tooltip');

  let stftData = item._stftCache || null;
  if (isThisPlaying) state.playingCardCtx = { item, rawBtnEl: playBtn };
  playBtn.addEventListener('click', () => toggleRawAudioPlay(item, playBtn));

  function redraw(hoverPos = null) {
    if (!stftData) return null;
    canvas._customRedraw = () => drawSpectrogramHeatmap(canvas, stftData);
    return drawSpectrogramHeatmap(canvas, stftData, { hoverPos });
  }

  canvas.addEventListener('mousemove', (e) => {
    if (!stftData) return;
    const rect = canvas.getBoundingClientRect();
    const pos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    const hit = redraw(pos);
    if (hit) {
      tooltip.textContent = `${hit.timeSec.toFixed(2)}s · ${hit.freqHz.toFixed(0)} Hz · ${hit.val.toFixed(1)} dB`;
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

  async function load() {
    try {
      if (!stftData) {
        stftData = await fetchStftSpectrogram({ datasetId: item.dataset_id, index: item.index });
        item._stftCache = stftData;
      }
      metricsEl.innerHTML = `
        <span class="h-[22px] inline-flex items-center px-2 rounded-md accent-active border">Linear STFT 0–2,000 Hz</span>
        <span class="meta-chip">n_fft <strong class="text-primary ml-1">${stftData.n_fft}</strong></span>
        <span class="meta-chip">hop <strong class="text-primary ml-1">${stftData.hop_length}</strong></span>
        <span class="meta-chip">Matrix <strong class="text-primary ml-1">${stftData.freq_bins} × ${stftData.time_frames}</strong></span>
        <span class="meta-chip">Duration <strong class="text-primary ml-1">${stftData.duration_sec}s</strong></span>
      `;
      requestAnimationFrame(() => redraw(null));
    } catch (err) {
      metricsEl.innerHTML = `<span class="text-xs text-secondary">Failed: ${err.message}</span>`;
    }
  }

  load();
  return card;
}
