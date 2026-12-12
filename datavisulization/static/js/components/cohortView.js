import { fetchCohortOverview } from '../api.js';

let cachedCohort = null;

export function buildCohortView() {
  const root = document.createElement('div');
  root.className = 'space-y-5';

  root.innerHTML = `
    <div class="cohort-summary grid grid-cols-2 lg:grid-cols-4 gap-3.5">
      <div class="surface-card p-4"><div class="skeleton h-12"></div></div>
      <div class="surface-card p-4"><div class="skeleton h-12"></div></div>
      <div class="surface-card p-4"><div class="skeleton h-12"></div></div>
      <div class="surface-card p-4"><div class="skeleton h-12"></div></div>
    </div>

    <div class="grid grid-cols-1 xl:grid-cols-2 gap-4">
      <!-- 1. Class Distribution (Patients vs Chunks) -->
      <section class="surface-card p-5 space-y-4">
        <div class="flex items-center justify-between gap-2 pb-3 border-b" style="border-color: var(--border-subtle)">
          <div>
            <h2 class="text-sm font-semibold text-primary">Class Distribution · Patients vs. Chunks</h2>
            <p class="text-[11px] text-muted mt-0.5">Severe imbalance across 3 active clinical classes</p>
          </div>
          <span class="meta-chip font-mono">190 pts · 7,434 chunks</span>
        </div>
        <div class="class-dist-body space-y-4"></div>
      </section>

      <!-- 2. Hospital x Disease Heatmap -->
      <section class="surface-card p-5 space-y-4">
        <div class="flex items-center justify-between gap-2 pb-3 border-b" style="border-color: var(--border-subtle)">
          <div>
            <h2 class="text-sm font-semibold text-primary">Hospital × Disease Heatmap</h2>
            <p class="text-[11px] text-muted mt-0.5">Multi-hospital clinical diversity across 3 countries</p>
          </div>
          <div class="h-7 inline-flex items-center rounded-lg inset-well p-0.5 text-[11px] font-mono">
            <button type="button" data-hm="patients" class="hm-mode-btn h-full px-2.5 rounded-md accent-active border border-transparent">Patients</button>
            <button type="button" data-hm="chunks" class="hm-mode-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent">Chunks</button>
          </div>
        </div>
        <div class="heatmap-body"></div>
      </section>

      <!-- 3. Chunks-Per-Patient Histogram -->
      <section class="surface-card p-5 space-y-4">
        <div class="flex items-center justify-between gap-2 pb-3 border-b" style="border-color: var(--border-subtle)">
          <div>
            <h2 class="text-sm font-semibold text-primary">Chunks-Per-Patient Histogram</h2>
            <p class="text-[11px] text-muted mt-0.5">Why patient-disjoint 5-fold CV &amp; patient-capped sampling are mandatory</p>
          </div>
          <span class="cpp-badge meta-chip font-mono whitespace-nowrap shrink-0">—</span>
        </div>
        <div class="cpp-bars space-y-2.5"></div>
        <div class="cpp-footer flex flex-wrap gap-2 pt-2 border-t text-[11px] font-mono text-secondary" style="border-color: var(--border-subtle)"></div>
      </section>

      <!-- 4. Valid-Audio-Length vs Zero-Padding Distribution -->
      <section class="surface-card p-5 space-y-4">
        <div class="flex items-center justify-between gap-2 pb-3 border-b" style="border-color: var(--border-subtle)">
          <div>
            <h2 class="text-sm font-semibold text-primary">Valid Audio vs. Zero-Padding (5.0s Clips)</h2>
            <p class="text-[11px] text-muted mt-0.5">Real breath duration tracked via valid_samples mask</p>
          </div>
          <span class="dur-badge meta-chip font-mono whitespace-nowrap shrink-0">—</span>
        </div>
        <div class="dur-bars space-y-2.5"></div>
        <div class="dur-footer flex flex-wrap gap-2 pt-2 border-t text-[11px] font-mono text-secondary" style="border-color: var(--border-subtle)"></div>
      </section>
    </div>
  `;

  const summaryEl = root.querySelector('.cohort-summary');
  const classBody = root.querySelector('.class-dist-body');
  const heatmapBody = root.querySelector('.heatmap-body');
  const hmBtns = root.querySelectorAll('.hm-mode-btn');
  const cppBadge = root.querySelector('.cpp-badge');
  const cppBars = root.querySelector('.cpp-bars');
  const cppFooter = root.querySelector('.cpp-footer');
  const durBadge = root.querySelector('.dur-badge');
  const durBars = root.querySelector('.dur-bars');
  const durFooter = root.querySelector('.dur-footer');

  let hmMode = 'patients';
  let cohortData = cachedCohort;

  const dotForDisease = (name) => {
    const n = name.toLowerCase();
    if (n === 'healthy') return 'dot-normal';
    if (n === 'copd') return 'dot-copd';
    if (n === 'pneumonia') return 'dot-pneumonia';
    return 'dot-other';
  };

  function renderHeatmap(data) {
    const rows = data.hospital_disease_heatmap || [];
    const diseases = ['Healthy', 'COPD', 'Pneumonia'];
    const allVals = rows.flatMap((r) => r.cells.map((c) => (hmMode === 'patients' ? c.patients : c.chunks)));
    const maxVal = Math.max(1, ...allVals);

    let html = `
      <div class="overflow-x-auto">
        <table class="w-full text-xs border-separate" style="border-spacing: 6px;">
          <thead>
            <tr class="text-[11px] font-mono text-muted">
              <th class="text-left font-medium py-1 px-2">Hospital</th>
              ${diseases.map((d) => `<th class="text-center font-medium py-1 px-2"><span class="inline-flex items-center gap-1.5"><span class="w-1.5 h-1.5 rounded-full ${dotForDisease(d)}"></span>${d}</span></th>`).join('')}
              <th class="text-right font-medium py-1 px-2">Total</th>
            </tr>
          </thead>
          <tbody>
    `;

    for (const r of rows) {
      const rowTotal = hmMode === 'patients' ? r.total_patients : r.total_chunks;
      html += `<tr><td class="font-semibold text-primary px-2 py-2.5">${r.hospital}</td>`;
      for (const c of r.cells) {
        const val = hmMode === 'patients' ? c.patients : c.chunks;
        const alpha = (0.08 + (val / maxVal) * 0.48).toFixed(2);
        const subText = hmMode === 'patients' ? `${c.chunks.toLocaleString()} ch` : `${c.patients} pts`;
        html += `
          <td class="text-center rounded-lg py-2.5 px-3 border" style="background: rgba(56, 189, 248, ${alpha}); border-color: rgba(56, 189, 248, ${Math.min(0.65, Number(alpha) + 0.15).toFixed(2)})">
            <div class="font-mono text-sm font-semibold text-primary">${val.toLocaleString()}</div>
            <div class="font-mono text-[10px] text-secondary mt-0.5">${subText}</div>
          </td>
        `;
      }
      html += `<td class="text-right font-mono text-secondary px-2 py-2.5">${rowTotal.toLocaleString()}</td></tr>`;
    }
    html += `</tbody></table></div>`;
    heatmapBody.innerHTML = html;
  }

  function renderAll(data) {
    const t = data.totals;
    summaryEl.innerHTML = `
      <div class="surface-card p-4">
        <div class="eyebrow">Active 3-Class Patients</div>
        <div class="text-2xl font-semibold font-mono text-primary mt-1.5">${t.active_3class_patients.toLocaleString()}</div>
        <div class="text-[11px] text-muted mt-1">Zero patient leakage across folds</div>
      </div>
      <div class="surface-card p-4">
        <div class="eyebrow">Active 5s Chunks</div>
        <div class="text-2xl font-semibold font-mono mt-1.5" style="color: var(--accent-text)">${t.active_3class_chunks.toLocaleString()}</div>
        <div class="text-[11px] text-muted mt-1">+ ${t.archived_other_chunks.toLocaleString()} archived Other</div>
      </div>
      <div class="surface-card p-4">
        <div class="eyebrow">Real Breath Content</div>
        <div class="text-2xl font-semibold font-mono text-primary mt-1.5">${data.valid_duration.real_audio_pct}%</div>
        <div class="text-[11px] text-muted mt-1">${data.valid_duration.zero_pad_pct}% masked zero-padding</div>
      </div>
      <div class="surface-card p-4">
        <div class="eyebrow">Chunks / Patient Span</div>
        <div class="text-2xl font-semibold font-mono text-primary mt-1.5">${data.chunks_per_patient.summary.min}–${data.chunks_per_patient.summary.max}</div>
        <div class="text-[11px] text-muted mt-1">Median ${data.chunks_per_patient.summary.median} · p90 ${data.chunks_per_patient.summary.p90}</div>
      </div>
    `;

    // 1. Class distribution bars (Patients vs Chunks)
    classBody.innerHTML = data.class_distribution
      .map(
        (c) => `
      <div class="space-y-1.5">
        <div class="flex items-center justify-between text-xs">
          <span class="inline-flex items-center gap-2 font-semibold text-primary">
            <span class="w-2 h-2 rounded-full ${dotForDisease(c.name)}"></span>
            ${c.name}
          </span>
          <span class="font-mono text-[11px] text-secondary">${c.patients} pts (${c.patient_pct}%) · ${c.chunks.toLocaleString()} chunks (${c.chunk_pct}%)</span>
        </div>
        <div class="space-y-1.5">
          <div class="flex items-center gap-2.5 text-[10px] font-mono">
            <span class="w-14 text-muted">Patients</span>
            <div class="flex-1 h-2.5 rounded-full inset-well overflow-hidden">
              <div class="h-full rounded-full" style="width: ${c.patient_pct}%; background: rgba(154, 164, 178, 0.55)"></div>
            </div>
            <span class="w-10 text-right text-secondary">${c.patient_pct}%</span>
          </div>
          <div class="flex items-center gap-2.5 text-[10px] font-mono">
            <span class="w-14 text-muted">Chunks</span>
            <div class="flex-1 h-2.5 rounded-full inset-well overflow-hidden">
              <div class="h-full rounded-full" style="width: ${c.chunk_pct}%; background: var(--accent)"></div>
            </div>
            <span class="w-10 text-right" style="color: var(--accent-text)">${c.chunk_pct}%</span>
          </div>
        </div>
      </div>
    `
      )
      .join('');

    // 2. Heatmap
    renderHeatmap(data);

    // 3. Chunks-per-patient histogram
    const cpp = data.chunks_per_patient;
    cppBadge.textContent = `Median ${cpp.summary.median} · Max ${cpp.summary.max}`;
    const maxCpp = Math.max(1, ...cpp.histogram.map((b) => b.patients));
    cppBars.innerHTML = cpp.histogram
      .map((b) => {
        const w = ((b.patients / maxCpp) * 100).toFixed(1);
        const breakdown = `ICBHI ${b.by_hospital.ICBHI} · KAUH ${b.by_hospital.KAUH} · BRACETS ${b.by_hospital.BRACETS}`;
        return `
        <div class="flex items-center gap-3 text-[11px] font-mono" title="${breakdown}">
          <span class="w-16 text-secondary shrink-0">${b.bucket}</span>
          <div class="flex-1 h-5 rounded-md inset-well overflow-hidden relative">
            <div class="h-full rounded-md" style="width: ${w}%; background: rgba(56, 189, 248, 0.42)"></div>
            <span class="absolute right-2 top-1/2 -translate-y-1/2 text-[10px] text-primary hidden sm:inline">${breakdown}</span>
          </div>
          <span class="w-14 text-right text-primary shrink-0">${b.patients} pts</span>
        </div>
      `;
      })
      .join('');
    cppFooter.innerHTML = `
      <span class="meta-chip">ICBHI med <strong class="text-primary ml-1">${cpp.summary.by_hospital_median.ICBHI}</strong></span>
      <span class="meta-chip">KAUH med <strong class="text-primary ml-1">${cpp.summary.by_hospital_median.KAUH}</strong></span>
      <span class="meta-chip">BRACETS med <strong class="text-primary ml-1">${cpp.summary.by_hospital_median.BRACETS}</strong></span>
    `;

    // 4. Valid audio length / zero-padding histogram
    const vd = data.valid_duration;
    durBadge.textContent = `${vd.full_pct}% Full 5.0s`;
    const maxDur = Math.max(1, ...vd.histogram.map((b) => b.chunks));
    durBars.innerHTML = vd.histogram
      .map((b) => {
        const w = ((b.chunks / maxDur) * 100).toFixed(1);
        const fill = b.is_full ? 'var(--accent)' : 'rgba(154, 164, 178, 0.45)';
        return `
        <div class="flex items-center gap-3 text-[11px] font-mono">
          <span class="w-20 text-secondary shrink-0">${b.bucket}</span>
          <div class="flex-1 h-5 rounded-md inset-well overflow-hidden">
            <div class="h-full rounded-md" style="width: ${w}%; background: ${fill}"></div>
          </div>
          <span class="w-28 text-right text-primary shrink-0">${b.chunks.toLocaleString()} (${b.pct}%)</span>
        </div>
      `;
      })
      .join('');
    durFooter.innerHTML = Object.entries(vd.by_hospital)
      .map(
        ([h, v]) =>
          `<span class="meta-chip">${h} avg <strong class="text-primary ml-1">${v.mean_sec}s</strong> (${v.full_pct}% full)</span>`
      )
      .join('');
  }

  hmBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      hmMode = btn.dataset.hm;
      hmBtns.forEach((b) => {
        const active = b.dataset.hm === hmMode;
        b.className = active
          ? 'hm-mode-btn h-full px-2.5 rounded-md accent-active border border-transparent'
          : 'hm-mode-btn h-full px-2.5 rounded-md text-secondary hover:text-primary border border-transparent';
      });
      if (cohortData) renderHeatmap(cohortData);
    });
  });

  async function load() {
    try {
      if (!cohortData) {
        cohortData = await fetchCohortOverview();
        cachedCohort = cohortData;
      }
      renderAll(cohortData);
    } catch (err) {
      summaryEl.innerHTML = `<div class="col-span-4 surface-card p-6 text-sm text-secondary">Failed loading cohort data: ${err.message}</div>`;
    }
  }

  load();
  return root;
}
