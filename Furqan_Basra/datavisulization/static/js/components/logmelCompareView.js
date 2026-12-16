import { fetchLogMelComparison } from '../api.js';
import { drawSpectrogramHeatmap } from './heatmapCanvas.js';

export function buildLogMelCompareView() {
  const root = document.createElement('div');
  root.className = 'space-y-4';

  root.innerHTML = `
    <section class="surface-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
        <div>
          <h2 class="text-sm font-semibold text-primary">50–2,000 Hz Slaney Log-Mel Comparison (Exact Model Input)</h2>
          <p class="text-[11px] text-muted mt-0.5">Side-by-side Healthy vs. COPD vs. Pneumonia heatmaps seen by CompactStudentMamba</p>
        </div>

        <div class="flex flex-wrap items-center gap-2">
          <div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
            <button type="button" data-hop="128" class="cmp-hop-btn h-full px-2.5 rounded-md accent-active border border-transparent">64 × 157</button>
            <button type="button" data-hop="80" class="cmp-hop-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent">64 × 251</button>
          </div>
          <button type="button" class="cmp-prev-btn h-8 px-3 rounded-lg control-surface text-xs text-secondary hover:text-primary">← Prev Trio</button>
          <span class="cmp-idx-label meta-chip font-mono">Trio #1</span>
          <button type="button" class="cmp-next-btn h-8 px-3 rounded-lg accent-btn text-xs font-medium">Next Trio →</button>
        </div>
      </div>

      <div class="cmp-grid grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div class="surface-card p-4"><div class="skeleton h-56"></div></div>
        <div class="surface-card p-4"><div class="skeleton h-56"></div></div>
        <div class="surface-card p-4"><div class="skeleton h-56"></div></div>
      </div>
    </section>
  `;

  const grid = root.querySelector('.cmp-grid');
  const idxLabel = root.querySelector('.cmp-idx-label');
  const prevBtn = root.querySelector('.cmp-prev-btn');
  const nextBtn = root.querySelector('.cmp-next-btn');
  const hopBtns = root.querySelectorAll('.cmp-hop-btn');

  let sampleIdx = 0;
  let hopLength = 128;

  const dotMap = { Healthy: 'dot-normal', COPD: 'dot-copd', Pneumonia: 'dot-pneumonia' };

  async function load() {
    idxLabel.textContent = `Trio #${sampleIdx + 1}`;
    prevBtn.disabled = sampleIdx === 0;
    grid.innerHTML = [0, 1, 2]
      .map(() => `<div class="rounded-xl inset-well p-4"><div class="skeleton h-56"></div></div>`)
      .join('');

    try {
      const data = await fetchLogMelComparison({ sampleIdx, hopLength });
      grid.innerHTML = '';

      for (const c of data.cards) {
        const panel = document.createElement('div');
        panel.className = 'rounded-xl inset-well p-3.5 space-y-2.5';
        panel.innerHTML = `
          <div class="flex items-center justify-between gap-2">
            <span class="clinical-pill">
              <span class="w-1.5 h-1.5 rounded-full ${dotMap[c.disease] || 'dot-all'}"></span>
              <span>${c.disease}</span>
            </span>
            <span class="font-mono text-[10px] text-muted">${c.shape[0]} × ${c.shape[1]}</span>
          </div>
          <div class="flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-secondary">
            <span class="meta-chip">${c.hospital}</span>
            <span class="meta-chip">Pt ${c.patient_id}</span>
            <span class="meta-chip">${c.split}</span>
          </div>
          <div class="relative h-56 rounded-lg overflow-hidden cursor-crosshair" style="background: var(--bg-inset)">
            <canvas class="cmp-mel-canvas w-full h-full block"></canvas>
            <div class="cmp-tooltip hidden pointer-events-none absolute top-2 px-2 py-0.5 rounded-md popover-surface text-[10px] font-mono text-primary"></div>
          </div>
          <div class="text-[10px] font-mono text-muted truncate" title="${c.filename}">${c.filename}</div>
        `;

        const canvas = panel.querySelector('.cmp-mel-canvas');
        const tooltip = panel.querySelector('.cmp-tooltip');

        const redraw = (hoverPos = null) => {
          canvas._customRedraw = () =>
            drawSpectrogramHeatmap(canvas, c, { yLabelsHz: c.mel_center_hz });
          return drawSpectrogramHeatmap(canvas, c, { hoverPos, yLabelsHz: c.mel_center_hz });
        };

        canvas.addEventListener('mousemove', (e) => {
          const rect = canvas.getBoundingClientRect();
          const pos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
          const hit = redraw(pos);
          if (hit) {
            tooltip.textContent = `${hit.timeSec.toFixed(2)}s · ${hit.freqHz.toFixed(0)} Hz · ${hit.val.toFixed(2)} z`;
            tooltip.style.left = `${Math.min(rect.width - 156, Math.max(48, pos.x + 8))}px`;
            tooltip.classList.remove('hidden');
          } else {
            tooltip.classList.add('hidden');
          }
        });
        canvas.addEventListener('mouseleave', () => {
          tooltip.classList.add('hidden');
          redraw(null);
        });

        grid.appendChild(panel);
        requestAnimationFrame(() => redraw(null));
      }
    } catch (err) {
      grid.innerHTML = `<div class="col-span-3 p-6 text-sm text-secondary">Failed: ${err.message}</div>`;
    }
  }

  prevBtn.addEventListener('click', () => {
    if (sampleIdx > 0) {
      sampleIdx -= 1;
      load();
    }
  });
  nextBtn.addEventListener('click', () => {
    sampleIdx += 1;
    load();
  });

  hopBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const h = parseInt(btn.dataset.hop, 10);
      if (h === hopLength) return;
      hopLength = h;
      hopBtns.forEach((b) => {
        const active = parseInt(b.dataset.hop, 10) === hopLength;
        b.className = active
          ? 'cmp-hop-btn h-full px-2.5 rounded-md accent-active border border-transparent'
          : 'cmp-hop-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      load();
    });
  });

  load();
  return root;
}
