/**
 * Shared High-DPI 2D Time-Frequency Spectrogram Heatmap Renderer
 * Used by STFT Linear Spectrogram, Slaney Log-Mel Card, and 3-Class Comparison.
 * Uses a cohesive 60-30-10 dark scientific colormap (Obsidian -> Deep Marine -> Sky -> Ice White).
 */

const COLOR_STOPS = [
  [0.0, [8, 10, 14]],
  [0.24, [13, 35, 62]],
  [0.52, [2, 132, 199]],
  [0.78, [56, 189, 248]],
  [0.92, [186, 230, 253]],
  [1.0, [248, 250, 252]],
];

function sampleColormap(t) {
  const c = Math.max(0, Math.min(1, t));
  for (let i = 0; i < COLOR_STOPS.length - 1; i++) {
    const [t0, rgb0] = COLOR_STOPS[i];
    const [t1, rgb1] = COLOR_STOPS[i + 1];
    if (c >= t0 && c <= t1) {
      const f = (c - t0) / Math.max(1e-6, t1 - t0);
      return [
        Math.round(rgb0[0] + (rgb1[0] - rgb0[0]) * f),
        Math.round(rgb0[1] + (rgb1[1] - rgb0[1]) * f),
        Math.round(rgb0[2] + (rgb1[2] - rgb0[2]) * f),
      ];
    }
  }
  return COLOR_STOPS[COLOR_STOPS.length - 1][1];
}

export function drawSpectrogramHeatmap(canvas, data, options = {}) {
  const { hoverPos = null, yLabelsHz = null } = options;

  const matrix = data.matrix || [];
  const nRows = matrix.length;
  const nCols = nRows > 0 ? matrix[0].length : 0;
  if (nRows === 0 || nCols === 0) return null;

  const rect = canvas.getBoundingClientRect();
  const width = Math.max(260, Math.floor(rect.width));
  const height = Math.max(150, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;

  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const padL = 48;
  const padR = 46;
  const padT = 10;
  const padB = 24;
  const plotW = Math.max(80, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);

  const vMin = data.v_min ?? -80;
  const vMax = data.v_max ?? 0;
  const vSpan = Math.max(1e-6, vMax - vMin);

  // Offscreen pixel buffer (nCols x nRows, row 0 = lowest frequency at bottom)
  const off = document.createElement('canvas');
  off.width = nCols;
  off.height = nRows;
  const offCtx = off.getContext('2d');
  const img = offCtx.createImageData(nCols, nRows);
  const px = img.data;

  for (let r = 0; r < nRows; r++) {
    const destY = nRows - 1 - r;
    const rowArr = matrix[r];
    for (let c = 0; c < nCols; c++) {
      const norm = (rowArr[c] - vMin) / vSpan;
      const [R, G, B] = sampleColormap(norm);
      const idx = (destY * nCols + c) * 4;
      px[idx] = R;
      px[idx + 1] = G;
      px[idx + 2] = B;
      px[idx + 3] = 255;
    }
  }
  offCtx.putImageData(img, 0, 0);

  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, padL, padT, plotW, plotH);

  // Plot hairline border
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, plotW, plotH);

  // Y-axis frequency ticks (Hz)
  ctx.fillStyle = '#9aa4b2';
  ctx.font = '10px Geist Mono, monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';

  const fMin = data.f_min_hz ?? 0;
  const fMax = data.f_max_hz ?? 2000;
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const frac = i / yTicks;
    const y = padT + (1 - frac) * plotH;
    let freqVal;
    if (yLabelsHz && yLabelsHz.length === nRows) {
      const binIdx = Math.min(nRows - 1, Math.round(frac * (nRows - 1)));
      freqVal = yLabelsHz[binIdx];
    } else {
      freqVal = fMin + frac * (fMax - fMin);
    }
    const label = freqVal >= 1000 ? `${(freqVal / 1000).toFixed(1)}k` : `${Math.round(freqVal)}`;
    ctx.fillText(`${label}Hz`, padL - 6, y);
  }

  // X-axis time ticks (s) — adaptive count so narrow 3-column heatmaps never crowd
  const duration = data.duration_sec || 5.0;
  const xTicks = plotW < 250 ? 2 : 5;
  ctx.textBaseline = 'top';
  for (let i = 0; i <= xTicks; i++) {
    const frac = i / xTicks;
    const x = padL + frac * plotW;
    const t = frac * duration;
    ctx.textAlign = i === 0 ? 'left' : i === xTicks ? 'right' : 'center';
    ctx.fillText(`${t.toFixed(1)}s`, x, padT + plotH + 6);
  }

  // Colorbar strip on right
  const cbX = padL + plotW + 10;
  const cbW = 8;
  const cbGrad = ctx.createLinearGradient(0, padT + plotH, 0, padT);
  for (const [stop, [R, G, B]] of COLOR_STOPS) {
    cbGrad.addColorStop(stop, `rgb(${R},${G},${B})`);
  }
  ctx.fillStyle = cbGrad;
  ctx.fillRect(cbX, padT, cbW, plotH);
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.strokeRect(cbX, padT, cbW, plotH);

  ctx.fillStyle = '#6e788a';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText(String(vMax), cbX + cbW + 4, padT);
  ctx.textBaseline = 'bottom';
  ctx.fillText(String(vMin), cbX + cbW + 4, padT + plotH);

  // Hover crosshair readout
  if (
    hoverPos &&
    hoverPos.x >= padL &&
    hoverPos.x <= padL + plotW &&
    hoverPos.y >= padT &&
    hoverPos.y <= padT + plotH
  ) {
    const fx = (hoverPos.x - padL) / plotW;
    const fy = 1 - (hoverPos.y - padT) / plotH;
    const col = Math.min(nCols - 1, Math.max(0, Math.floor(fx * nCols)));
    const row = Math.min(nRows - 1, Math.max(0, Math.floor(fy * nRows)));
    const val = matrix[row][col];
    const freqHz =
      yLabelsHz && yLabelsHz.length === nRows
        ? yLabelsHz[row]
        : fMin + (row / Math.max(1, nRows - 1)) * (fMax - fMin);
    const timeSec = fx * duration;

    ctx.save();
    ctx.strokeStyle = 'rgba(241, 245, 249, 0.55)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(hoverPos.x, padT);
    ctx.lineTo(hoverPos.x, padT + plotH);
    ctx.moveTo(padL, hoverPos.y);
    ctx.lineTo(padL + plotW, hoverPos.y);
    ctx.stroke();
    ctx.restore();

    return { timeSec, freqHz, val, unit: data.unit || 'dB' };
  }

  return null;
}
