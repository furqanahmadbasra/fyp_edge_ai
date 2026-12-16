import { fetchTsneEmbedding } from '../api.js';

const DISEASE_COLORS = {
  Healthy: '#34d399',
  COPD: '#eab308',
  Pneumonia: '#f43f5e',
};

const HOSPITAL_COLORS = {
  ICBHI: '#38bdf8',
  KAUH: '#a78bfa',
  BRACETS: '#fb923c',
};

function drawTsneScatter(canvas, data, { colorBy = 'disease', hoverPos = null } = {}) {
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(360, Math.floor(rect.width));
  const height = Math.max(320, Math.floor(rect.height));
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
    canvas.width = width * dpr;
    canvas.height = height * dpr;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const pts = data.points || [];
  if (pts.length === 0) return null;

  const pad = 34;
  const plotW = Math.max(120, width - pad * 2);
  const plotH = Math.max(120, height - pad * 2);

  const px = (x) => pad + ((x + 1.08) / 2.16) * plotW;
  const py = (y) => pad + ((1.08 - y) / 2.16) * plotH;

  // Faint quadrant grid
  ctx.strokeStyle = 'rgba(255,255,255,0.05)';
  ctx.lineWidth = 1;
  for (const t of [-0.5, 0, 0.5]) {
    ctx.beginPath();
    ctx.moveTo(px(t), pad);
    ctx.lineTo(px(t), pad + plotH);
    ctx.moveTo(pad, py(t));
    ctx.lineTo(pad + plotW, py(t));
    ctx.stroke();
  }

  const palette = colorBy === 'hospital' ? HOSPITAL_COLORS : DISEASE_COLORS;
  let hovered = null;
  let bestDist = 14;

  for (const p of pts) {
    const cx = px(p.x);
    const cy = py(p.y);
    const key = colorBy === 'hospital' ? p.hospital : p.disease;
    const col = palette[key] || '#38bdf8';

    if (hoverPos) {
      const d = Math.hypot(cx - hoverPos.x, cy - hoverPos.y);
      if (d < bestDist) {
        bestDist = d;
        hovered = { ...p, cx, cy, col };
      }
    }

    const r = Math.min(8, Math.max(4, 3.5 + Math.log2(p.n_chunks + 1) * 0.7));
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = col;
    ctx.globalAlpha = 0.82;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(8, 10, 14, 0.75)';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  if (hovered) {
    ctx.beginPath();
    ctx.arc(hovered.cx, hovered.cy, 10, 0, Math.PI * 2);
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  return hovered;
}

export function buildTsneView() {
  const root = document.createElement('div');
  root.className = 'space-y-4';

  root.innerHTML = `
    <section class="surface-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
        <div>
          <h2 class="text-sm font-semibold text-primary">t-SNE Patient Acoustic Embedding (190 Clean Patients)</h2>
          <p class="text-[11px] text-muted mt-0.5">Compare clustering by Disease vs. Hospital/Stethoscope to inspect domain shift</p>
        </div>

        <div class="flex flex-wrap items-center gap-2">
          <div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-xs font-medium">
            <button type="button" data-color="disease" class="tsne-color-btn h-full px-3 rounded-md accent-active border border-transparent">Color by Disease</button>
            <button type="button" data-color="hospital" class="tsne-color-btn h-full px-3 rounded-md text-secondary hover:text-primary border border-transparent">Color by Hospital</button>
          </div>

          <div class="h-8 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
            <button type="button" data-perp="15" class="tsne-perp-btn h-full px-2 rounded-md text-secondary hover:text-primary border border-transparent">p=15</button>
            <button type="button" data-perp="25" class="tsne-perp-btn h-full px-2 rounded-md accent-active border border-transparent">p=25</button>
            <button type="button" data-perp="35" class="tsne-perp-btn h-full px-2 rounded-md text-secondary hover:text-primary border border-transparent">p=35</button>
          </div>
        </div>
      </div>

      <div class="tsne-meta flex flex-wrap items-center justify-between gap-3">
        <div class="tsne-legend flex flex-wrap items-center gap-2 text-xs">
          <span class="meta-chip animate-pulse">Running 68-dim Slaney acoustic t-SNE on 190 patients…</span>
        </div>
        <div class="tsne-scores flex flex-wrap items-center gap-2 text-[11px] font-mono"></div>
      </div>

      <div class="relative h-[430px] rounded-lg inset-well overflow-hidden cursor-crosshair">
        <canvas class="tsne-canvas w-full h-full block"></canvas>
        <div class="tsne-tooltip hidden pointer-events-none absolute px-3 py-2 rounded-lg popover-surface text-[11px] font-mono text-primary space-y-0.5"></div>
      </div>
    </section>
  `;

  const colorBtns = root.querySelectorAll('.tsne-color-btn');
  const perpBtns = root.querySelectorAll('.tsne-perp-btn');
  const legendEl = root.querySelector('.tsne-legend');
  const scoresEl = root.querySelector('.tsne-scores');
  const canvas = root.querySelector('.tsne-canvas');
  const tooltip = root.querySelector('.tsne-tooltip');

  let colorBy = 'disease';
  let perplexity = 25;
  let tsneData = null;

  function renderLegend() {
    const palette = colorBy === 'hospital' ? HOSPITAL_COLORS : DISEASE_COLORS;
    legendEl.innerHTML = Object.entries(palette)
      .map(
        ([k, col]) => `
      <span class="clinical-pill">
        <span class="w-2 h-2 rounded-full" style="background: ${col}"></span>
        <span>${k}</span>
      </span>
    `
      )
      .join('') + `<span class="meta-chip font-mono">Dot size = log(chunks)</span>`;
  }

  function redraw(hoverPos = null) {
    if (!tsneData) return null;
    canvas._customRedraw = () => drawTsneScatter(canvas, tsneData, { colorBy });
    return drawTsneScatter(canvas, tsneData, { colorBy, hoverPos });
  }

  canvas.addEventListener('mousemove', (e) => {
    if (!tsneData) return;
    const rect = canvas.getBoundingClientRect();
    const pos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
    const hit = redraw(pos);
    if (hit) {
      tooltip.innerHTML = `
        <div class="font-semibold text-primary">Patient ${hit.patient_id}</div>
        <div class="text-secondary">Disease: <strong class="text-primary">${hit.disease}</strong></div>
        <div class="text-secondary">Hospital: <strong class="text-primary">${hit.hospital}</strong> · ${hit.n_chunks} chunks</div>
        <div class="text-muted">Split: ${hit.split}</div>
      `;
      tooltip.style.left = `${Math.min(rect.width - 195, Math.max(12, pos.x + 14))}px`;
      tooltip.style.top = `${Math.min(rect.height - 86, Math.max(12, pos.y - 12))}px`;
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
    legendEl.innerHTML = `<span class="meta-chip animate-pulse">Computing t-SNE (perplexity=${perplexity})…</span>`;
    try {
      tsneData = await fetchTsneEmbedding({ perplexity });
      renderLegend();
      scoresEl.innerHTML = `
        <span class="meta-chip">Silhouette (Disease): <strong class="text-primary ml-1">${tsneData.silhouette_disease}</strong></span>
        <span class="meta-chip">Silhouette (Hospital): <strong class="text-primary ml-1">${tsneData.silhouette_hospital}</strong></span>
        <span class="meta-chip">${tsneData.n_patients} pts · ${tsneData.feature_dim}d → 2d</span>
      `;
      requestAnimationFrame(() => redraw(null));
    } catch (err) {
      legendEl.innerHTML = `<span class="text-xs text-secondary">Failed: ${err.message}</span>`;
    }
  }

  colorBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      colorBy = btn.dataset.color;
      colorBtns.forEach((b) => {
        const active = b.dataset.color === colorBy;
        b.className = active
          ? 'tsne-color-btn h-full px-3 rounded-md accent-active border border-transparent'
          : 'tsne-color-btn h-full px-3 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      renderLegend();
      redraw(null);
    });
  });

  perpBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = parseInt(btn.dataset.perp, 10);
      if (p === perplexity) return;
      perplexity = p;
      perpBtns.forEach((b) => {
        const active = parseInt(b.dataset.perp, 10) === perplexity;
        b.className = active
          ? 'tsne-perp-btn h-full px-2 rounded-md accent-active border border-transparent'
          : 'tsne-perp-btn h-full px-2 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      load();
    });
  });

  load();
  return root;
}
