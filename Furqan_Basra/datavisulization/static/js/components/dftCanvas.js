/**
 * High-DPI DFT (Discrete Fourier Transform) Magnitude Spectrum Canvas Renderer.
 * Supports dB / Linear scale, Full Nyquist vs 0–2 kHz Lung Band zoom, and hover crosshair.
 */

export function drawDftSpectrum(canvas, dftData, options = {}) {
  const {
    scale = 'db',       // 'db' | 'linear'
    maxFreqMode = 'full', // 'full' | '2khz'
    hoverX = null,
  } = options;

  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, Math.floor(rect.width));
  const height = Math.max(120, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const cs = getComputedStyle(document.documentElement);
  const gridColor = cs.getPropertyValue('--wave-grid').trim();
  const textMuted = cs.getPropertyValue('--text-muted').trim() || '#64748b';
  const strokeTop = cs.getPropertyValue('--wave-idle-top').trim() || '#5eead4';
  const strokeMid = cs.getPropertyValue('--wave-idle-mid').trim() || '#38bdf8';
  const strokeBot = cs.getPropertyValue('--wave-idle-bot').trim() || '#818cf8';
  const playheadColor = cs.getPropertyValue('--wave-playhead').trim() || '#f8fafc';

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const padL = 42;
  const padR = 14;
  const padT = 12;
  const padB = 24;
  const plotW = Math.max(100, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);

  const freqs = dftData.freqs_hz || [];
  const mags = scale === 'linear' ? dftData.mag_linear || [] : dftData.mag_db || [];
  const nyquist = dftData.nyquist_hz || 2000;
  const maxFreq = maxFreqMode === '2khz' ? Math.min(2000, nyquist) : nyquist;

  if (freqs.length === 0 || maxFreq <= 0) return null;

  const freqToX = (f) => padL + (Math.max(0, Math.min(maxFreq, f)) / maxFreq) * plotW;
  const valToY = (v) => {
    if (scale === 'linear') {
      const clamped = Math.max(0, Math.min(1, v));
      return padT + (1 - clamped) * plotH;
    }
    // dB range: [-100 dB, 0 dB]
    const clamped = Math.max(-100, Math.min(0, v));
    return padT + ((0 - clamped) / 100) * plotH;
  };

  // 1. Shaded Clinical Lung Band (100 Hz – 2000 Hz)
  const lungX1 = freqToX(100);
  const lungX2 = freqToX(Math.min(2000, maxFreq));
  if (lungX2 > lungX1) {
    ctx.fillStyle = 'rgba(56, 189, 248, 0.06)';
    ctx.fillRect(lungX1, padT, lungX2 - lungX1, plotH);
  }

  // 2. Horizontal grid lines & Y-axis labels
  ctx.strokeStyle = gridColor;
  ctx.fillStyle = textMuted;
  ctx.font = '10px JetBrains Mono, monospace';
  ctx.lineWidth = 1;

  const yTicks = scale === 'linear' ? [1.0, 0.5, 0.0] : [0, -25, -50, -75, -100];
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const t of yTicks) {
    const y = valToY(t);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(scale === 'linear' ? t.toFixed(1) : `${t}dB`, padL - 6, y);
  }

  // 3. Vertical frequency ticks & X-axis labels
  const xTickCount = 5;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= xTickCount; i++) {
    const f = (maxFreq * i) / xTickCount;
    const x = freqToX(f);
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    const label = f >= 1000 ? `${(f / 1000).toFixed(1)}k` : `${Math.round(f)}`;
    ctx.textAlign = i === xTickCount ? 'right' : i === 0 ? 'left' : 'center';
    ctx.fillText(`${label}Hz`, i === xTickCount ? x + 4 : x, padT + plotH + 6);
  }

  // 4. Filter visible points up to maxFreq
  const pts = [];
  for (let i = 0; i < freqs.length; i++) {
    if (freqs[i] > maxFreq) break;
    pts.push({ f: freqs[i], v: mags[i], x: freqToX(freqs[i]), y: valToY(mags[i]) });
  }
  if (pts.length === 0) return null;

  // 5. Gradient filled area under DFT spectrum (strict 10% accent family)
  const fillGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  fillGrad.addColorStop(0, 'rgba(56, 189, 248, 0.28)');
  fillGrad.addColorStop(0.6, 'rgba(56, 189, 248, 0.10)');
  fillGrad.addColorStop(1, 'rgba(56, 189, 248, 0.01)');

  ctx.beginPath();
  ctx.moveTo(pts[0].x, padT + plotH);
  for (const p of pts) ctx.lineTo(p.x, p.y);
  ctx.lineTo(pts[pts.length - 1].x, padT + plotH);
  ctx.closePath();
  ctx.fillStyle = fillGrad;
  ctx.fill();

  // 6. Crisp spectrum line
  const lineGrad = ctx.createLinearGradient(padL, 0, padL + plotW, 0);
  lineGrad.addColorStop(0, strokeTop);
  lineGrad.addColorStop(0.5, strokeMid);
  lineGrad.addColorStop(1, strokeBot);

  ctx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    if (i === 0) ctx.moveTo(pts[i].x, pts[i].y);
    else ctx.lineTo(pts[i].x, pts[i].y);
  }
  ctx.strokeStyle = lineGrad;
  ctx.lineWidth = 1.8;
  ctx.stroke();

  // 7. Dominant peak marker
  if (dftData.dominant_freq_hz > 0 && dftData.dominant_freq_hz <= maxFreq) {
    const px = freqToX(dftData.dominant_freq_hz);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = 'rgba(125, 211, 252, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // 8. Hover crosshair + closest bin lookup
  let hoveredPoint = null;
  if (hoverX !== null && hoverX >= padL && hoverX <= padL + plotW) {
    const targetF = ((hoverX - padL) / plotW) * maxFreq;
    let best = pts[0];
    let bestDist = Math.abs(pts[0].f - targetF);
    for (let i = 1; i < pts.length; i++) {
      const dist = Math.abs(pts[i].f - targetF);
      if (dist < bestDist) {
        best = pts[i];
        bestDist = dist;
      }
    }
    hoveredPoint = best;

    ctx.save();
    ctx.strokeStyle = playheadColor;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(best.x, padT);
    ctx.lineTo(best.x, padT + plotH);
    ctx.stroke();

    ctx.globalAlpha = 1;
    ctx.fillStyle = strokeTop;
    ctx.beginPath();
    ctx.arc(best.x, best.y, 3.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  return hoveredPoint;
}
