/**
 * Crisp White + Emerald Green + Crimson Red pure SVG chart builders
 * Zero external chart dependencies — instant render, vector-sharp for presentations.
 */

export function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Horizontal comparison bar chart (ideal for Accuracy, Macro-F1, AUROC, CPU ms, Disk MB)
 * @param {Array<{label:string, value:number, display:string, tone:'green'|'red'|'neutral', sub?:string}>} items
 */
export function renderHorizontalBarChart(items, { maxValue = null, unit = '' } = {}) {
  if (!items || !items.length) {
    return '<div class="text-xs text-slate-400 py-6 text-center">No data available.</div>';
  }
  const computedMax = maxValue ?? Math.max(...items.map((i) => Number(i.value) || 0), 1);

  return `
    <div class="space-y-3">
      ${items
        .map((item) => {
          const pct = Math.max(2, Math.min(100, ((Number(item.value) || 0) / computedMax) * 100));
          const barClass =
            item.tone === 'green'
              ? 'bg-emerald-600'
              : item.tone === 'red'
              ? 'bg-red-500'
              : 'bg-slate-600';
          const textClass =
            item.tone === 'green'
              ? 'text-emerald-700 font-bold'
              : item.tone === 'red'
              ? 'text-red-700 font-bold'
              : 'text-slate-700 font-semibold';
          return `
            <div class="space-y-1">
              <div class="flex items-center justify-between gap-2 text-xs">
                <div class="truncate font-medium text-slate-800">
                  ${escapeHtml(item.label)}
                  ${item.sub ? `<span class="text-[11px] text-slate-400 font-normal ml-1">${escapeHtml(item.sub)}</span>` : ''}
                </div>
                <span class="font-mono ${textClass} shrink-0">${escapeHtml(item.display)}${unit}</span>
              </div>
              <div class="w-full h-2.5 rounded-full bg-slate-100 overflow-hidden border border-slate-200/70">
                <div class="h-full rounded-full ${barClass} transition-all duration-300" style="width:${pct.toFixed(1)}%"></div>
              </div>
            </div>
          `;
        })
        .join('')}
    </div>
  `;
}

/**
 * Pure SVG Dual-Line Chart for Train vs Validation Loss OR Validation F1 vs AUROC across Epochs
 */
export function renderEpochLineChart(rows, {
  seriesAKey,
  seriesALabel,
  seriesAColor = '#16a34a',
  seriesBKey,
  seriesBLabel,
  seriesBColor = '#dc2626',
  yMin = null,
  yMax = null,
  highlightBestBy = null, // 'max' on seriesA or 'min' on seriesB
  height = 220,
} = {}) {
  if (!rows || rows.length < 2) {
    return '<div class="text-xs text-slate-400 py-10 text-center">No epoch log found for this fold.</div>';
  }

  const width = 560;
  const pad = { top: 20, right: 20, bottom: 32, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const valsA = rows.map((r) => Number(r[seriesAKey]));
  const valsB = rows.map((r) => Number(r[seriesBKey]));
  const allVals = [...valsA, ...valsB].filter((v) => Number.isFinite(v));

  let minV = yMin !== null ? yMin : Math.min(...allVals);
  let maxV = yMax !== null ? yMax : Math.max(...allVals);
  if (maxV <= minV) {
    maxV = minV + 1;
  } else if (yMin === null || yMax === null) {
    const margin = (maxV - minV) * 0.1;
    if (yMin === null) minV = Math.max(0, minV - margin);
    if (yMax === null) maxV = maxV + margin;
  }

  const epochs = rows.map((r) => r.epoch);
  const minE = Math.min(...epochs);
  const maxE = Math.max(...epochs);
  const spanE = Math.max(1, maxE - minE);

  const sx = (ep) => pad.left + ((ep - minE) / spanE) * plotW;
  const sy = (v) => pad.top + plotH - ((v - minV) / (maxV - minV)) * plotH;

  const pathA = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${sx(r.epoch).toFixed(1)},${sy(r[seriesAKey]).toFixed(1)}`).join(' ');
  const pathB = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${sx(r.epoch).toFixed(1)},${sy(r[seriesBKey]).toFixed(1)}`).join(' ');

  // Horizontal grid lines (4 ticks)
  const yTicks = [0, 0.33, 0.66, 1].map((t) => minV + t * (maxV - minV));
  const gridSvg = yTicks
    .map((v) => {
      const y = sy(v).toFixed(1);
      return `
        <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3" />
        <text x="${pad.left - 8}" y="${Number(y) + 3.5}" text-anchor="end" font-size="10" fill="#64748b" font-family="Geist Mono, monospace">${v.toFixed(2)}</text>
      `;
    })
    .join('');

  // X ticks
  const step = Math.max(1, Math.ceil(rows.length / 6));
  const xTicks = rows.filter((_, idx) => idx === 0 || idx === rows.length - 1 || idx % step === 0);
  const xTickSvg = xTicks
    .map((r) => {
      const x = sx(r.epoch).toFixed(1);
      return `<text x="${x}" y="${height - 10}" text-anchor="middle" font-size="10" fill="#64748b" font-family="Geist Mono, monospace">Ep ${r.epoch}</text>`;
    })
    .join('');

  // Highlight best epoch marker
  let bestSvg = '';
  if (highlightBestBy === 'score' && rows[0].score !== undefined) {
    let bestRow = rows[0];
    for (const r of rows) {
      if (r.score > bestRow.score) bestRow = r;
    }
    const bx = sx(bestRow.epoch).toFixed(1);
    const by = sy(bestRow[seriesAKey]).toFixed(1);
    bestSvg = `
      <line x1="${bx}" y1="${pad.top}" x2="${bx}" y2="${height - pad.bottom}" stroke="#16a34a" stroke-width="1.2" stroke-dasharray="4,3" opacity="0.65" />
      <circle cx="${bx}" cy="${by}" r="4.5" fill="#16a34a" stroke="#ffffff" stroke-width="2" />
      <text x="${Number(bx) > width - 110 ? Number(bx) - 8 : Number(bx) + 8}" y="${pad.top + 11}" text-anchor="${Number(bx) > width - 110 ? 'end' : 'start'}" font-size="10" font-weight="700" fill="#15803d" font-family="Geist Mono, monospace">Best Ep ${bestRow.epoch}</text>
    `;
  }

  return `
    <div>
      <div class="flex items-center justify-between gap-3 mb-2 text-[11px]">
        <div class="flex items-center gap-4">
          <span class="inline-flex items-center gap-1.5 font-semibold text-slate-700">
            <span class="w-3 h-1 rounded-full" style="background:${seriesAColor}"></span>${escapeHtml(seriesALabel)}
          </span>
          <span class="inline-flex items-center gap-1.5 font-semibold text-slate-700">
            <span class="w-3 h-1 rounded-full" style="background:${seriesBColor}"></span>${escapeHtml(seriesBLabel)}
          </span>
        </div>
        <span class="font-mono text-slate-400">${rows.length} epochs</span>
      </div>
      <svg viewBox="0 0 ${width} ${height}" class="w-full h-auto block">
        ${gridSvg}
        ${xTickSvg}
        ${bestSvg}
        <path d="${pathB}" fill="none" stroke="${seriesBColor}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />
        <path d="${pathA}" fill="none" stroke="${seriesAColor}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" />
      </svg>
    </div>
  `;
}

/**
 * Interactive 3x3 Confusion Matrix Heatmap (Green diagonal = Correct, Red off-diagonal = Errors)
 */
export function renderConfusionMatrix(cm, classNames = null) {
  if (!cm || !Array.isArray(cm) || cm.length < 2) {
    return '<div class="text-xs text-slate-400 py-8 text-center">Confusion matrix not available.</div>';
  }
  const n = cm.length;
  const labels =
    classNames && classNames.length === n
      ? classNames
      : n === 4
      ? ['Healthy', 'COPD', 'Pneumonia', 'Other']
      : ['Healthy', 'COPD', 'Pneumonia'];

  const rowSums = cm.map((row) => row.reduce((a, b) => a + b, 0));
  const total = rowSums.reduce((a, b) => a + b, 0);
  let correct = 0;
  for (let i = 0; i < n; i++) correct += Number(cm[i]?.[i] ?? 0);

  return `
    <div class="space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
        <span>Rows = <strong>True Diagnosis</strong> · Columns = <strong>Model Prediction</strong></span>
        <span class="font-mono font-semibold text-emerald-700">${correct}/${total} Correct (${total ? ((correct / total) * 100).toFixed(1) : '0.0'}%)</span>
      </div>
      <div class="grid gap-2 items-center" style="grid-template-columns: minmax(96px, auto) repeat(${n}, minmax(0, 1fr));">
        <div></div>
        ${labels.map((cn) => `<div class="text-center text-[11px] font-bold uppercase tracking-wider text-slate-500 pb-1">Pred ${escapeHtml(cn)}</div>`).join('')}
        ${cm
          .map((row, rIdx) => {
            const rSum = Math.max(1, rowSums[rIdx]);
            return `
              <div class="text-right pr-2 text-xs font-bold text-slate-700 whitespace-nowrap">True ${escapeHtml(labels[rIdx])}</div>
              ${row
                .map((val, cIdx) => {
                  const pct = (val / rSum) * 100;
                  const isDiag = rIdx === cIdx;
                  let bg, text, border;
                  if (isDiag) {
                    const alpha = Math.max(0.14, Math.min(0.92, val / rSum));
                    bg = `rgba(22, 163, 74, ${alpha.toFixed(2)})`;
                    text = alpha > 0.55 ? '#ffffff' : '#14532d';
                    border = '#86efac';
                  } else if (val === 0) {
                    bg = '#f8fafc';
                    text = '#94a3b8';
                    border = '#e2e8f0';
                  } else {
                    const alpha = Math.max(0.12, Math.min(0.85, (val / rSum) * 1.4));
                    bg = `rgba(220, 38, 38, ${alpha.toFixed(2)})`;
                    text = alpha > 0.5 ? '#ffffff' : '#991b1b';
                    border = '#fca5a5';
                  }
                  return `
                    <div class="cm-cell border" style="background:${bg}; color:${text}; border-color:${border};" title="True ${labels[rIdx]} -> Pred ${labels[cIdx]}: ${val} patients (${pct.toFixed(1)}%)">
                      <div class="text-lg font-bold font-mono leading-none">${val}</div>
                      <div class="text-[10.5px] font-mono mt-1 opacity-90">${pct.toFixed(1)}%</div>
                    </div>
                  `;
                })
                .join('')}
            `;
          })
          .join('')}
      </div>
      <div class="flex flex-wrap items-center gap-4 text-[11px] text-slate-500 pt-1">
        <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded bg-emerald-600 inline-block"></span>Green Diagonal = Correct Diagnosis</span>
        <span class="inline-flex items-center gap-1.5"><span class="w-3 h-3 rounded bg-red-500 inline-block"></span>Red Off-Diagonal = Misclassification</span>
      </div>
    </div>
  `;
}

/**
 * Per-Fold vertical bar chart (Green for strong folds, Red if below 0.60 F1 / 70% Acc)
 */
export function renderPerFoldChart(perFold, metricKey = 'acc') {
  if (!perFold || !perFold.length) {
    return '<div class="text-xs text-slate-400 py-8 text-center">Per-fold breakdown not recorded for this run.</div>';
  }
  const isPct = metricKey === 'acc' || metricKey === 'pneu';
  const maxV = isPct ? 100 : 1.0;

  const cols = Math.min(5, perFold.length);

  return `
    <div class="grid gap-3 items-end h-44 pt-4" style="grid-template-columns: repeat(${cols}, minmax(0, 1fr));">
      ${perFold
        .map((f) => {
          const val = Number(f[metricKey] ?? 0);
          const pct = Math.max(4, Math.min(100, (val / maxV) * 100));
          const good = isPct ? val >= 75 : val >= 0.65;
          const barBg = good ? 'bg-emerald-600' : 'bg-red-500';
          const textCol = good ? 'text-emerald-700' : 'text-red-700';
          const disp = isPct ? `${val.toFixed(1)}%` : val.toFixed(4);
          return `
            <div class="flex flex-col items-center h-full justify-end gap-1.5">
              <div class="text-[11px] font-mono font-bold ${textCol}">${disp}</div>
              <div class="w-full max-w-[54px] flex-1 bg-slate-100 rounded-t-lg border border-slate-200 flex items-end overflow-hidden">
                <div class="w-full ${barBg} rounded-t-md transition-all duration-300" style="height:${pct.toFixed(1)}%"></div>
              </div>
              <div class="text-center leading-tight">
                <div class="text-[11px] font-semibold text-slate-700">${escapeHtml(f.fold)}</div>
                <div class="text-[10px] font-mono text-slate-400">${f.pts} pts</div>
              </div>
            </div>
          `;
        })
        .join('')}
    </div>
  `;
}
