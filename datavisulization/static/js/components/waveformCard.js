import { state } from '../state.js';
import { diagnosisBadgeHtml, formatTime } from '../utils/format.js';
import { seekAndPlayWaveform, toggleWaveformPlay } from '../audioPlayer.js';
import { animateWaveformIntro, drawWaveform, getAudioProgress } from './waveformCanvas.js';

export function buildWaveformCard(item) {
  const cardKey = `${item.dataset_id}:${item.index}`;
  const isThisPlaying = state.playingKey === cardKey && !state.audio.paused;

  const card = document.createElement('article');
  card.className = 'surface-card p-5';

  card.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 mb-4 border-b" style="border-color: var(--border-subtle)">
      <div class="flex flex-wrap items-center gap-2 min-w-0">
        <span class="meta-chip font-mono">#${item.index + 1}</span>
        <span class="text-[13px] font-semibold text-primary font-mono truncate max-w-[320px]" title="${item.rel_path}">${item.filename}</span>
        ${diagnosisBadgeHtml(item)}
        <span class="meta-chip font-mono">${item.patient_id}</span>
        <span class="meta-chip">${item.device_or_mode}</span>
        <span class="meta-chip">Loc ${item.chest_location}</span>
      </div>

      <div class="flex items-center gap-3 text-[11px] font-mono text-secondary">
        <span title="Native Sample Rate">${item.sample_rate.toLocaleString()} Hz</span>
        <span title="Channels">${item.channels}ch · ${item.subtype}</span>
        <span title="Duration">${item.duration_sec.toFixed(2)}s</span>
        <span title="Raw RMS">RMS ${item.rms.toFixed(4)}</span>
        <span title="Raw DC Offset">DC ${item.dc_offset >= 0 ? '+' : ''}${item.dc_offset.toFixed(4)}</span>
      </div>
    </div>

    <div class="flex items-center gap-3.5">
      <button
        type="button"
        class="play-btn w-10 h-10 shrink-0 rounded-full accent-btn flex items-center justify-center"
        title="Play / Pause raw audio"
      >
        ${
          isThisPlaying
            ? `<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><path d="M5 4h3v12H5V4zm7 0h3v12h-3V4z"/></svg>`
            : `<svg class="w-4 h-4 translate-x-0.5" fill="currentColor" viewBox="0 0 20 20"><path d="M6.3 3.8A1 1 0 005 4.6v10.8a1 1 0 001.3.8l9.5-5.4a1 1 0 000-1.7L6.3 3.8z"/></svg>`
        }
      </button>

      <div class="relative flex-1 h-28 rounded-lg inset-well overflow-hidden cursor-crosshair">
        <canvas class="waveform-canvas w-full h-full block"></canvas>
        <div class="hover-tooltip hidden pointer-events-none absolute top-2 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
      </div>

      <div class="w-24 shrink-0 text-right font-mono text-[11px] text-muted leading-relaxed">
        <div class="time-display text-primary font-medium">${isThisPlaying ? formatTime(state.audio.currentTime) : '00:00.0'}</div>
        <div>/ ${formatTime(item.duration_sec)}</div>
      </div>
    </div>
  `;

  const canvas = card.querySelector('.waveform-canvas');
  const playBtn = card.querySelector('.play-btn');
  const timeEl = card.querySelector('.time-display');
  const tooltip = card.querySelector('.hover-tooltip');

  requestAnimationFrame(() => {
    if (isThisPlaying) drawWaveform(canvas, item, getAudioProgress(item));
    else if (item._introPlayed) drawWaveform(canvas, item, 0);
    else {
      item._introPlayed = true;
      animateWaveformIntro(canvas, item);
    }
  });

  if (isThisPlaying) {
    state.playingCardCtx = { item, canvas, timeEl, btnEl: playBtn };
  }

  playBtn.addEventListener('click', () => toggleWaveformPlay(item, canvas, timeEl, playBtn));

  canvas.addEventListener('click', (e) => {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    seekAndPlayWaveform(item, canvas, timeEl, playBtn, ratio);
  });

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    tooltip.textContent = formatTime(ratio * item.duration_sec);
    tooltip.style.left = `${Math.min(rect.width - 58, Math.max(8, e.clientX - rect.left + 8))}px`;
    tooltip.classList.remove('hidden');
  });

  canvas.addEventListener('mouseleave', () => tooltip.classList.add('hidden'));

  return card;
}
