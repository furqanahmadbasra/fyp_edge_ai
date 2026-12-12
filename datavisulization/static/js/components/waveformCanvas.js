import { filterTabItems, getActiveTab, prefersReducedMotion, state } from '../state.js';

export function getAudioProgress(item) {
  if (!item.duration_sec || item.duration_sec <= 0) return 0;
  return Math.max(0, Math.min(1, state.audio.currentTime / item.duration_sec));
}

/** Smoothly grow bars from the zero line on first paint (ease-out expo, ~600ms). */
export function animateWaveformIntro(canvas, item, duration = 600) {
  if (prefersReducedMotion()) {
    drawWaveform(canvas, item, 0, 1);
    return;
  }
  const start = performance.now();
  const tick = (now) => {
    if (!canvas.isConnected) return;
    const t = Math.min(1, (now - start) / duration);
    const eased = t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
    drawWaveform(canvas, item, 0, eased);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

export function drawWaveform(canvas, item, progress = 0, amp = 1) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(300, Math.floor(rect.width));
  const height = Math.max(80, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const cs = getComputedStyle(document.documentElement);
  const gridColor = cs.getPropertyValue('--wave-grid').trim();
  const idleTop = cs.getPropertyValue('--wave-idle-top').trim();
  const idleMid = cs.getPropertyValue('--wave-idle-mid').trim();
  const idleBot = cs.getPropertyValue('--wave-idle-bot').trim();
  const playedTop = cs.getPropertyValue('--wave-played-top').trim();
  const playedBot = cs.getPropertyValue('--wave-played-bot').trim();
  const playheadColor = cs.getPropertyValue('--wave-playhead').trim();

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // 1. ICBHI Crackle/Wheeze Cycle Bands
  if (item.cycles && item.cycles.length > 0 && item.duration_sec > 0) {
    for (const c of item.cycles) {
      const x1 = (c.start / item.duration_sec) * width;
      const x2 = (c.end / item.duration_sec) * width;
      const w = Math.max(1, x2 - x1);
      if (c.crackle && c.wheeze) {
        ctx.fillStyle = 'rgba(244, 63, 94, 0.12)';
      } else if (c.crackle) {
        ctx.fillStyle = 'rgba(234, 179, 8, 0.11)';
      } else if (c.wheeze) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.11)';
      } else {
        continue;
      }
      ctx.fillRect(x1, 0, w, height);
    }
  }

  // 2. Subtle horizontal guide lines
  const midY = height / 2;
  ctx.strokeStyle = gridColor;
  ctx.lineWidth = 1;
  for (const y of [height * 0.25, midY, height * 0.75]) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }

  // 3. Smooth vertical gradient waveform bars with rounded caps
  const mins = item.mins || [];
  const maxs = item.maxs || [];
  const n = mins.length;
  if (n === 0) return;

  const idleGrad = ctx.createLinearGradient(0, 0, 0, height);
  idleGrad.addColorStop(0, idleTop);
  idleGrad.addColorStop(0.5, idleMid);
  idleGrad.addColorStop(1, idleBot);

  const playedGrad = ctx.createLinearGradient(0, 0, 0, height);
  playedGrad.addColorStop(0, playedTop);
  playedGrad.addColorStop(1, playedBot);

  const peak = Math.max(item.peak_abs || 0, 1e-5);
  const scaleY = ((height * 0.43) / peak) * amp;
  const playX = progress * width;

  for (let i = 0; i < n; i++) {
    const x = (i / n) * width;
    const barW = Math.max(1.3, width / n - 0.55);
    const yTop = midY - maxs[i] * scaleY;
    const yBot = midY - mins[i] * scaleY;
    const barH = Math.max(1.8, yBot - yTop);
    const isPlayed = x <= playX && progress > 0;

    ctx.globalAlpha = isPlayed ? 0.96 : 0.74;
    ctx.fillStyle = isPlayed ? playedGrad : idleGrad;
    if (ctx.roundRect) {
      ctx.beginPath();
      ctx.roundRect(x, yTop, barW, barH, Math.min(2, barW / 2));
      ctx.fill();
    } else {
      ctx.fillRect(x, yTop, barW, barH);
    }
  }
  ctx.globalAlpha = 1;

  // 4. Glowing Playhead
  if (progress > 0 && progress < 1) {
    ctx.save();
    ctx.shadowColor = idleTop;
    ctx.shadowBlur = 8;
    ctx.strokeStyle = playheadColor;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(playX, 4);
    ctx.lineTo(playX, height - 4);
    ctx.stroke();
    ctx.restore();
  }
}

export function redrawVisibleCanvases() {
  const tab = getActiveTab();
  if (!tab || tab.viewMode === 'raw_data') return;
  const filtered = filterTabItems(tab);
  document.querySelectorAll('.waveform-canvas').forEach((canvas, idx) => {
    if (filtered[idx]) {
      const isThis = state.playingKey === `${filtered[idx].dataset_id}:${filtered[idx].index}`;
      drawWaveform(canvas, filtered[idx], isThis ? getAudioProgress(filtered[idx]) : 0);
    }
  });
}
