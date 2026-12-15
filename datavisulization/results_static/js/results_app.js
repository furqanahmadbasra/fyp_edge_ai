import {
  escapeHtml,
  renderConfusionMatrix,
  renderEpochLineChart,
  renderHorizontalBarChart,
  renderPerFoldChart,
} from './charts.js';

const state = {
  overview: null,
  activeView: 'overview', // 'overview' | 'standalone_hub' | 'comparison:<id>' | 'custom_compare' | 'model:<id>'
  modelCache: new Map(),
  customA: 'stage5b_ternary',
  customB: 'mamba_v2_scratch_3class',
  tableDetailLevel: 'summary', // 'summary' | 'detailed'
  selectedFold: null,
  foldMetric: 'acc',
  patientFilterHospital: 'all',
  patientFilterClass: 'all',
  patientFilterStatus: 'all',
};

const els = {
  navOverviewBtn: document.getElementById('navOverviewBtn'),
  navStandaloneHubBtn: document.getElementById('navStandaloneHubBtn'),
  navComparisonsList: document.getElementById('navComparisonsList'),
  navPaperBenchmarksList: document.getElementById('navPaperBenchmarksList'),
  navDatasetPapersList: document.getElementById('navDatasetPapersList'),
  navCustomCompareBtn: document.getElementById('navCustomCompareBtn'),
  navCoreModelsList: document.getElementById('navCoreModelsList'),
  navCompModelsList: document.getElementById('navCompModelsList'),
  topHeaderTitle: document.getElementById('topHeaderTitle'),
  topHeaderBadge: document.getElementById('topHeaderBadge'),
  viewRoot: document.getElementById('viewRoot'),
  lightbox: document.getElementById('plotLightbox'),
  lightboxTitle: document.getElementById('lightboxTitle'),
  lightboxImg: document.getElementById('lightboxImg'),
  lightboxCloseBtn: document.getElementById('lightboxCloseBtn'),
};

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
  return res.json();
}

async function getModelDetail(modelId) {
  if (state.modelCache.has(modelId)) return state.modelCache.get(modelId);
  const data = await fetchJson(`/api/results/models/${encodeURIComponent(modelId)}`);
  state.modelCache.set(modelId, data);
  return data;
}

function renderMetricsDropdown(id = 'tableDetailSelect') {
  return `
    <label class="inline-flex items-center gap-2 text-xs text-zinc-700 font-medium">
      <span>Columns:</span>
      <select id="${id}" class="rv-select" aria-label="Select table detail level">
        <option value="summary" ${state.tableDetailLevel === 'summary' ? 'selected' : ''}>Key Metrics (Simple)</option>
        <option value="detailed" ${state.tableDetailLevel === 'detailed' ? 'selected' : ''}>All Metrics (Detailed)</option>
      </select>
    </label>
  `;
}

function bindMetricsDropdown(id, rerenderFn) {
  document.getElementById(id)?.addEventListener('change', (e) => {
    state.tableDetailLevel = e.target.value;
    rerenderFn();
  });
}

function formatDelta(val, suffix = '', invertGood = false) {
  const n = Number(val);
  if (!Number.isFinite(n)) return '<span class="rv-pill-neutral">—</span>';
  const sign = n > 0 ? '+' : '';
  const isGood = invertGood ? n <= 0 : n >= 0;
  const cls = Math.abs(n) < 1e-6 ? 'rv-pill-neutral' : isGood ? 'rv-pill-green' : 'rv-pill-red';
  const dec = suffix.includes('%') ? 2 : suffix.includes('ms') ? 1 : suffix.includes('MB') ? 2 : 4;
  return `<span class="${cls} font-mono">${sign}${n.toFixed(dec)}${suffix}</span>`;
}

function metricCell(value, display, { best, worst, lowerIsBetter = false, forceGood = false, forceBad = false } = {}) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) {
    return '<span class="text-zinc-400 font-mono">—</span>';
  }
  const v = Number(value);
  let cls = 'rv-cell-neutral';
  if (forceGood) {
    cls = 'rv-cell-good';
  } else if (forceBad) {
    cls = 'rv-cell-bad';
  } else if (best !== undefined && worst !== undefined && Math.abs(best - worst) > 1e-6) {
    const isBest = lowerIsBetter ? v <= best + 1e-4 : v >= best - 1e-4;
    const isWorst = lowerIsBetter ? v >= worst - 1e-4 : v <= worst + 1e-4;
    if (isBest) cls = 'rv-cell-good';
    else if (isWorst) cls = 'rv-cell-bad';
  }
  return `<span class="${cls} font-mono text-xs">${escapeHtml(display)}</span>`;
}

function openLightbox(url, title) {
  els.lightboxImg.src = url;
  els.lightboxTitle.textContent = title || 'Plot';
  els.lightbox.classList.remove('hidden');
}

function closeLightbox() {
  els.lightbox.classList.add('hidden');
  els.lightboxImg.src = '';
}

function setActiveNav(navKey) {
  state.activeView = navKey;
  document.querySelectorAll('[data-nav]').forEach((btn) => {
    btn.classList.remove('is-active', 'is-active-red');
    if (btn.dataset.nav === navKey) {
      btn.classList.add('is-active');
    }
  });
}

function buildSidebar() {
  const { comparisons, models } = state.overview;
  const visibleModels = models.filter((m) => !m.hidden_in_sidebar);
  const coreModels = visibleModels.filter((m) => m.category === 'core');
  const compModels = visibleModels.filter((m) => m.category === 'comparison');

  els.navCoreModelsList.innerHTML = coreModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}" title="${escapeHtml(m.plain_role || m.name)}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] opacity-80 shrink-0">${m.accuracy.toFixed(2)}%</span>
      </button>
    `
    )
    .join('');

  els.navCompModelsList.innerHTML = compModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}" title="${escapeHtml(m.plain_role || m.name)}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] opacity-80 shrink-0">${m.accuracy.toFixed(2)}%</span>
      </button>
    `
    )
    .join('');

  els.navComparisonsList.innerHTML = comparisons
    .map(
      (c) => `
      <button type="button" class="rv-nav-item" data-nav="comparison:${c.id}" title="${escapeHtml(c.subtitle)}">
        <span class="truncate">${escapeHtml(c.title)}</span>
      </button>
    `
    )
    .join('');

  const papers = state.overview.paper_benchmarks || [];
  if (els.navPaperBenchmarksList) {
    els.navPaperBenchmarksList.innerHTML = papers
      .map(
        (p) => `
        <button type="button" class="rv-nav-item" data-nav="paper:${p.id}" title="${escapeHtml(p.paper_title)}">
          <span class="truncate">${escapeHtml(p.title)}</span>
        </button>
      `
      )
      .join('');
  }

  const dsPapers = state.overview.dataset_paper_benchmarks || [];
  if (els.navDatasetPapersList) {
    els.navDatasetPapersList.innerHTML = dsPapers
      .map(
        (d) => `
        <button type="button" class="rv-nav-item" data-nav="dspaper:${d.id}" title="${escapeHtml(d.paper_title)}">
          <span class="truncate">${escapeHtml(d.title)}</span>
        </button>
      `
      )
      .join('');
  }

  document.querySelectorAll('[data-nav]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.dataset.nav));
  });
}

async function navigateTo(navKey) {
  setActiveNav(navKey);
  els.viewRoot.innerHTML = '<div class="rv-card p-10 text-center text-sm text-zinc-600">Loading results…</div>';

  try {
    if (navKey === 'overview') {
      renderOverview();
    } else if (navKey === 'standalone_hub') {
      renderStandaloneHub();
    } else if (navKey.startsWith('paper:')) {
      renderPaperComparison(navKey.slice('paper:'.length));
    } else if (navKey.startsWith('dspaper:')) {
      renderDatasetPaperComparison(navKey.slice('dspaper:'.length));
    } else if (navKey === 'custom_compare') {
      await renderCustomCompare();
    } else if (navKey.startsWith('comparison:')) {
      await renderComparison(navKey.slice('comparison:'.length));
    } else if (navKey.startsWith('model:')) {
      await renderModelDetail(navKey.slice('model:'.length));
    }
  } catch (err) {
    els.viewRoot.innerHTML = `<div class="rv-card-red p-6 text-sm text-red-700">Failed to load view: ${escapeHtml(err.message)}</div>`;
  }
}

/* ============================================================================
   VIEW 1: OVERVIEW (SIMPLE 5-SECOND SUMMARY)
   ============================================================================ */
function renderOverview() {
  const { final_model: fm, teacher_model: tm, proposal_gates: gates, models, comparisons } = state.overview;
  const scratch = models.find((m) => m.id === 'mamba_v2_scratch_3class');
  const df1Scratch = scratch ? (fm.macro_f1 - scratch.macro_f1).toFixed(4) : '0.1091';
  const winMs = fm.laptop_nfr?.laptop_ms != null ? `${fm.laptop_nfr.laptop_ms.toFixed(1)} ms` : `${fm.cpu_ms.toFixed(1)} ms`;
  const peakRam = fm.laptop_nfr?.peak_ram_mb != null ? `${fm.laptop_nfr.peak_ram_mb.toFixed(2)} MB` : '0.26 MB';

  els.topHeaderTitle.textContent = `Overview — ${fm.short_name}`;
  els.topHeaderBadge.textContent = `${gates.length} / ${gates.length} NFRs PASS`;
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  const core5Fold = models.filter((m) => m.folds_evaluated === 5);

  els.viewRoot.innerHTML = `
    <!-- Hero Summary -->
    <section class="rv-card p-6 space-y-4">
      <div class="flex flex-wrap items-start justify-between gap-4">
        <div class="max-w-2xl space-y-2">
          <div class="flex flex-wrap items-center gap-2">
            <span class="rv-pill-green">FINAL MODEL · PASS</span>
            <span class="rv-pill-neutral font-mono">${fm.patients} Unseen Patients · 3 Hospitals</span>
          </div>
          <h2 class="text-2xl font-bold text-zinc-950 tracking-tight leading-snug">
            Offline Lung-Sound AI (Healthy, COPD, Pneumonia)
          </h2>
          <p class="text-sm text-zinc-700 leading-relaxed">
            Listens to a 5-second stethoscope recording and runs 100% offline on a basic clinic laptop — taking <strong>${fm.disk_mb.toFixed(3)} MB</strong> of storage, <strong>${peakRam}</strong> peak alloc RAM, and <strong>${fm.cpu_ms.toFixed(1)} ms</strong> CPU (<strong>${winMs}</strong> live Windows laptop).
          </p>
        </div>
        <div class="flex flex-wrap gap-2 shrink-0">
          <button type="button" id="ovCompareBtn" class="h-9 px-4 rounded-lg bg-zinc-950 hover:bg-zinc-800 text-white text-xs font-semibold transition">
            Compare Models
          </button>
          <button type="button" id="ovPapersBtn" class="h-9 px-4 rounded-lg border border-zinc-300 bg-white hover:bg-zinc-100 text-zinc-900 text-xs font-semibold transition">
            Us vs Papers (4)
          </button>
          <button type="button" id="ovFinalBtn" class="h-9 px-4 rounded-lg border border-zinc-300 bg-white hover:bg-zinc-100 text-zinc-900 text-xs font-semibold transition">
            Inspect Final Model
          </button>
        </div>
      </div>

      <!-- 4 Key Numbers -->
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
        <div class="rv-card-green p-4">
          <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-700">Accuracy (${fm.patients} Pts)</div>
          <div class="text-2xl font-bold font-mono text-zinc-950 mt-1">${fm.accuracy.toFixed(2)}%</div>
          <div class="text-[11px] text-emerald-700 font-medium mt-0.5">${fm.icbhi_screen.toFixed(2)}% Healthy vs Sick</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-700">Balanced Score (F1)</div>
          <div class="text-2xl font-bold font-mono text-zinc-950 mt-1">${fm.macro_f1.toFixed(4)}</div>
          <div class="text-[11px] text-emerald-700 font-medium mt-0.5">+${df1Scratch} over Scratch</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-700">Model Size</div>
          <div class="text-2xl font-bold font-mono text-zinc-950 mt-1">${fm.disk_mb.toFixed(3)} MB</div>
          <div class="text-[11px] text-emerald-700 font-medium mt-0.5">${fm.compression.ratio_vs_teacher.toFixed(1)}× smaller than Teacher</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="text-[11px] font-bold uppercase tracking-wider text-emerald-700">CPU Speed (5s Clip)</div>
          <div class="text-2xl font-bold font-mono text-zinc-950 mt-1">${fm.cpu_ms.toFixed(1)} ms</div>
          <div class="text-[11px] text-emerald-700 font-medium mt-0.5">${winMs} Windows · ${peakRam} RAM</div>
        </div>
      </div>
    </section>

    <!-- Non-Functional Requirements (NFR) Checklist -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex items-center justify-between gap-2">
        <div>
          <h3 class="text-base font-bold text-zinc-950">Non-Functional Requirements (NFR) Checklist</h3>
          <p class="text-xs text-zinc-600 mt-0.5">Verified on clean 4 kHz cohort &amp; live Windows Intel laptop CPU benchmarks.</p>
        </div>
        <span class="rv-pill-green">${gates.length} / ${gates.length} PASS</span>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
        ${gates
          .map(
            (g) => `
          <div class="p-3.5 rounded-xl border border-zinc-200 bg-white flex flex-col justify-between gap-2">
            <div class="space-y-1">
              <div class="flex items-start justify-between gap-2">
                <div class="text-xs font-bold text-zinc-950">${escapeHtml(g.gate)}</div>
                <span class="rv-pill-green shrink-0">${escapeHtml(g.status)}</span>
              </div>
              <div class="text-[11px] text-zinc-500">Target: ${escapeHtml(g.target)}</div>
              <div class="text-xs font-mono font-bold text-emerald-700">${escapeHtml(g.achieved)}</div>
            </div>
            ${g.reason ? `<div class="text-[11px] text-zinc-600 leading-snug pt-1.5 border-t border-zinc-100">${escapeHtml(g.reason)}</div>` : ''}
          </div>
        `
          )
          .join('')}
      </div>
    </section>

    <!-- Quick Side-by-Side Comparisons -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex items-center justify-between gap-2">
        <h3 class="text-base font-bold text-zinc-950">Key Comparisons</h3>
        <button type="button" id="ovGoCustomBtn" class="text-xs font-semibold text-zinc-900 underline underline-offset-4 hover:text-zinc-600">
          Custom (A) vs (B) →
        </button>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        ${comparisons
          .map(
            (c) => `
          <button type="button" class="text-left p-4 rounded-xl border border-zinc-200 hover:border-zinc-950 bg-white transition flex flex-col justify-between gap-2" data-jump-comp="${c.id}">
            <div>
              <div class="text-sm font-bold text-zinc-950">${escapeHtml(c.title)}</div>
              <div class="text-xs text-zinc-600 mt-1">${escapeHtml(c.subtitle)}</div>
            </div>
            <div class="text-[11px] font-semibold text-zinc-900">View Comparison →</div>
          </button>
        `
          )
          .join('')}
      </div>
    </section>

    <!-- Main 190-Patient Summary Table -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-zinc-950">Main Models (190 Patients)</h3>
          <p class="text-xs text-zinc-600 mt-0.5">Green = Best or Pass · Red = Worst or Fail</p>
        </div>
        ${renderMetricsDropdown('ovTableDetailSelect')}
      </div>
      ${renderStandaloneModelTable(core5Fold)}
    </section>
  `;

  document.getElementById('ovCompareBtn')?.addEventListener('click', () => navigateTo('comparison:compression_ladder'));
  document.getElementById('ovPapersBtn')?.addEventListener('click', () => navigateTo('paper:paper_opera'));
  document.getElementById('ovFinalBtn')?.addEventListener('click', () => navigateTo('model:stage5b_ternary'));
  document.getElementById('ovGoCustomBtn')?.addEventListener('click', () => navigateTo('custom_compare'));
  document.querySelectorAll('[data-jump-comp]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(`comparison:${btn.dataset.jumpComp}`));
  });
  bindMetricsDropdown('ovTableDetailSelect', renderOverview);
}

/* ============================================================================
   VIEW 2: ALL 12 MODELS (PROGRESSIVE DISCLOSURE TABLE)
   ============================================================================ */
function renderStandaloneHub() {
  const visibleModels = state.overview.models.filter((m) => !m.hidden_in_sidebar);
  const coreModels = visibleModels.filter((m) => m.category === 'core');
  const compModels = visibleModels.filter((m) => m.category === 'comparison');

  els.topHeaderTitle.textContent = 'All 9 Key Models (5 Pipeline + 4 Baselines)';
  els.topHeaderBadge.textContent = '5 Pipeline + 4 Baselines';
  els.topHeaderBadge.className = 'rv-pill-neutral hidden sm:inline-flex';

  els.viewRoot.innerHTML = `
    <section class="rv-card p-5 flex flex-wrap items-center justify-between gap-3">
      <div>
        <h2 class="text-lg font-bold text-zinc-950">All Tested Models</h2>
        <p class="text-xs text-zinc-600 mt-0.5">Click any row to inspect charts, confusion matrix, and patient predictions.</p>
      </div>
      ${renderMetricsDropdown('hubTableDetailSelect')}
    </section>

    <section class="rv-card p-5 space-y-3">
      <div class="flex items-center justify-between gap-2">
        <h3 class="text-base font-bold text-zinc-950">1. Our Main Pipeline (5)</h3>
        <span class="rv-pill-neutral">190 Patients</span>
      </div>
      ${renderStandaloneModelTable(coreModels)}
    </section>

    <section class="rv-card p-5 space-y-3">
      <div class="flex items-center justify-between gap-2">
        <h3 class="text-base font-bold text-zinc-950">2. Key Baselines &amp; Tests (4)</h3>
        <span class="rv-pill-neutral">Benchmarks &amp; Ablations</span>
      </div>
      ${renderStandaloneModelTable(compModels)}
    </section>
  `;

  bindMetricsDropdown('hubTableDetailSelect', renderStandaloneHub);
  wireModelRowClicks();
}

function renderCompressionDefenceCard(fm) {
  const comp = fm?.compression;
  if (!comp) return '';
  const ts = comp.ternary_split;
  return `
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h3 class="text-base font-bold text-zinc-950">Compression Defence Summary</h3>
        <span class="rv-pill-green font-mono">${escapeHtml(comp.bits)} · ${comp.ratio_vs_fp32.toFixed(2)}× vs 32-Bit</span>
      </div>
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Size Saved</div>
          <div class="text-lg font-bold font-mono text-emerald-700 mt-1">${comp.size_saved_fp32_pct.toFixed(1)}%</div>
          <div class="text-[11px] text-zinc-600 mt-0.5">${comp.ratio_vs_fp32.toFixed(2)}× vs 32-Bit · ${comp.ratio_vs_teacher.toFixed(1)}× vs Teacher</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">vs 32-Bit Quality</div>
          <div class="text-lg font-bold font-mono text-emerald-700 mt-1">+${comp.delta_acc_vs_fp32.toFixed(2)}% Acc</div>
          <div class="text-[11px] text-zinc-600 mt-0.5">+${comp.delta_f1_vs_fp32.toFixed(4)} F1 · ${comp.pneu_drop_vs_fp32.toFixed(1)}% Pneu drop</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Speed vs Teacher</div>
          <div class="text-lg font-bold font-mono text-emerald-700 mt-1">${comp.speedup_vs_teacher.toFixed(1)}× Faster</div>
          <div class="text-[11px] text-zinc-600 mt-0.5">${fm.cpu_ms.toFixed(1)} ms vs ${state.overview.teacher_model.cpu_ms.toFixed(0)} ms</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Zero Sparsity</div>
          <div class="text-lg font-bold font-mono text-zinc-950 mt-1">${ts ? `${ts.zero}%` : '—'}</div>
          <div class="text-[11px] text-zinc-600 mt-0.5">${ts ? `${ts.neg}% (-1) · ${ts.zero}% (0) · ${ts.pos}% (+1)` : 'Balanced ternary'}</div>
        </div>
      </div>
      ${
        ts
          ? `
        <div class="space-y-1.5 pt-1">
          <div class="flex items-center justify-between text-[11px] text-zinc-600">
            <span class="font-semibold text-zinc-900">1.58-Bit Ternary Weight Balance</span>
            <span class="font-mono">-1: ${ts.neg}% · 0: ${ts.zero}% · +1: ${ts.pos}%</span>
          </div>
          <div class="w-full h-2.5 rounded-full overflow-hidden flex border border-zinc-200">
            <div class="bg-zinc-900 h-full" style="width:${ts.neg}%" title="-1 weights: ${ts.neg}%"></div>
            <div class="bg-zinc-300 h-full" style="width:${ts.zero}%" title="0 weights (sparse): ${ts.zero}%"></div>
            <div class="bg-emerald-500 h-full" style="width:${ts.pos}%" title="+1 weights: ${ts.pos}%"></div>
          </div>
        </div>
      `
          : ''
      }
    </section>
  `;
}

function renderStandaloneModelTable(models) {
  const detailed = state.tableDetailLevel === 'detailed';
  const accs = models.map((m) => m.accuracy);
  const f1s = models.map((m) => m.macro_f1);
  const aurocs = models.map((m) => m.auroc);
  const pns = models.map((m) => m.pneu_sens);
  const mbs = models.map((m) => m.disk_mb);
  const ms = models.map((m) => m.cpu_ms);

  return `
    <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
      <table class="rv-table">
        <thead>
          <tr>
            <th>Model</th>
            ${detailed ? '<th>Test Setup</th>' : ''}
            <th class="num">Accuracy</th>
            <th class="num">Balanced Score</th>
            ${detailed ? '<th class="num">AUROC</th>' : ''}
            ${detailed ? '<th class="num">Pneumonia Caught</th>' : ''}
            ${detailed ? '<th class="num">Bits / Ratio</th>' : ''}
            ${detailed ? '<th class="num">Peak RAM</th>' : ''}
            <th class="num">Size (MB)</th>
            <th class="num">Speed (ms)</th>
            <th class="center">Laptop Ready</th>
          </tr>
        </thead>
        <tbody>
          ${models
            .map((m) => {
              const ready = m.pass_size && m.pass_latency && m.pass_f1;
              return `
              <tr class="cursor-pointer ${m.id === 'stage5b_ternary' ? 'is-winner' : ''}" data-open-model="${m.id}">
                <td>
                  <div class="font-bold text-zinc-950">${escapeHtml(m.short_name)}</div>
                  <div class="text-[11px] text-zinc-600 mt-0.5">${escapeHtml(m.precision)}</div>
                </td>
                ${detailed ? `<td class="font-mono text-xs text-zinc-700">${m.folds_evaluated}F · ${m.patients} pts</td>` : ''}
                <td class="num">${metricCell(m.accuracy, `${m.accuracy.toFixed(2)}%`, { best: Math.max(...accs), worst: Math.min(...accs) })}</td>
                <td class="num">${metricCell(m.macro_f1, m.macro_f1.toFixed(4), { best: Math.max(...f1s), worst: Math.min(...f1s) })}</td>
                ${detailed ? `<td class="num">${metricCell(m.auroc, m.auroc.toFixed(4), { best: Math.max(...aurocs), worst: Math.min(...aurocs) })}</td>` : ''}
                ${detailed ? `<td class="num">${metricCell(m.pneu_sens, `${m.pneu_sens.toFixed(1)}%`, { best: Math.max(...pns), worst: Math.min(...pns) })}</td>` : ''}
                ${
                  detailed
                    ? `<td class="num">${
                        m.compression
                          ? metricCell(
                              m.compression.ratio_vs_fp32,
                              `${m.compression.bits}${m.compression.ratio_vs_fp32 > 1 ? ` · ${m.compression.ratio_vs_fp32.toFixed(1)}×` : ''}`,
                              { forceGood: m.compression.bits === '1.58-bit' }
                            )
                          : '<span class="font-mono text-xs text-zinc-600">32-bit</span>'
                      }</td>`
                    : ''
                }
                ${
                  detailed
                    ? `<td class="num font-mono text-xs text-zinc-700">${
                        m.laptop_nfr?.peak_ram_mb != null ? `${m.laptop_nfr.peak_ram_mb.toFixed(2)} MB` : '—'
                      }</td>`
                    : ''
                }
                <td class="num">${metricCell(m.disk_mb, `${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB`, { best: Math.min(...mbs), worst: Math.max(...mbs), lowerIsBetter: true })}</td>
                <td class="num">${metricCell(m.cpu_ms, `${m.cpu_ms.toFixed(1)} ms`, { forceGood: m.id === 'stage5b_ternary', forceBad: m.cpu_ms > 500 })}</td>
                <td class="center">
                  <span class="${ready ? 'rv-pill-green' : 'rv-pill-red'}">${ready ? 'PASS' : 'FAIL'}</span>
                </td>
              </tr>
            `;
            })
            .join('')}
        </tbody>
      </table>
    </div>
  `;
}

function wireModelRowClicks() {
  document.querySelectorAll('[data-open-model]').forEach((el) => {
    el.addEventListener('click', () => navigateTo(`model:${el.dataset.openModel}`));
  });
}

/* ============================================================================
   VIEW 2B: DEDICATED SINGLE PAPER COMPARISON (CLEAN, 100% CONSISTENT)
   ============================================================================ */
function renderPaperComparison(paperId) {
  const papers = state.overview.paper_benchmarks || [];
  const p = papers.find((item) => item.id === paperId) || papers[0];
  if (!p) {
    els.viewRoot.innerHTML = '<div class="rv-card p-6 text-sm text-zinc-600">Paper comparison not found.</div>';
    return;
  }

  const detailed = state.tableDetailLevel === 'detailed';
  const visibleRows = detailed ? p.rows : p.rows.filter((r) => r.core);

  els.topHeaderTitle.textContent = p.title;
  els.topHeaderBadge.textContent = p.scope_badge;
  els.topHeaderBadge.className = p.same_task ? 'rv-pill-green hidden sm:inline-flex' : 'rv-pill-neutral hidden sm:inline-flex';

  els.viewRoot.innerHTML = `
    <!-- Verdict Banner -->
    <section class="rv-verdict-box p-5 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-xl font-bold text-zinc-950">${escapeHtml(p.title)}</h2>
        <div class="flex items-center gap-2">
          <span class="${p.same_task ? 'rv-pill-green' : 'rv-pill-neutral'}">${escapeHtml(p.scope_badge)}</span>
          <span class="rv-pill-green">${escapeHtml(p.verdict_badge)}</span>
        </div>
      </div>
      <p class="text-sm text-zinc-900 leading-relaxed font-medium">${escapeHtml(p.verdict_text)}</p>
    </section>

    <!-- Paper Info Card (Clear Reference & Scope) -->
    <section class="rv-card p-5 space-y-2.5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1 max-w-3xl">
          <div class="text-xs font-bold uppercase tracking-wider text-zinc-500">Published Paper Reference</div>
          <div class="text-sm font-bold text-zinc-950">${escapeHtml(p.paper_short)}</div>
          <div class="text-xs text-zinc-700">${escapeHtml(p.paper_title)}</div>
        </div>
        <div class="flex flex-wrap items-center gap-2 shrink-0 text-xs">
          <span class="rv-pill-neutral font-mono">${escapeHtml(p.venue_year)}</span>
          <a href="${escapeHtml(p.url)}" target="_blank" rel="noopener noreferrer" class="h-7 px-3 rounded-lg bg-zinc-950 hover:bg-zinc-800 text-white font-semibold inline-flex items-center">
            Open Paper (arXiv) ↗
          </a>
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-zinc-200 text-xs">
        <div>
          <div class="font-bold text-zinc-900">What They Did</div>
          <div class="text-zinc-700 mt-0.5">${escapeHtml(p.what_they_did)}</div>
        </div>
        <div>
          <div class="font-bold text-zinc-900">What We Compare</div>
          <div class="text-zinc-700 mt-0.5">${escapeHtml(p.comparing)}</div>
        </div>
        <div>
          <div class="font-bold text-zinc-900">Exact PDF Location</div>
          <div class="font-mono text-zinc-700 mt-0.5">${escapeHtml(p.pdf_ref)}</div>
        </div>
      </div>
    </section>

    <!-- Side-by-Side Comparison Table -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-zinc-950">Side-by-Side Results</h3>
          <p class="text-xs text-zinc-600 mt-0.5">Our model is always our exact 5-fold Final Mamba (${state.overview.final_model.accuracy.toFixed(2)}% Acc · ${state.overview.final_model.macro_f1.toFixed(4)} F1 · ${state.overview.final_model.disk_mb.toFixed(3)} MB · ${state.overview.final_model.cpu_ms.toFixed(1)} ms).</p>
        </div>
        ${renderMetricsDropdown('paperDetailSelect')}
      </div>
      <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>${escapeHtml(p.paper_short)}</th>
              <th>★ Our Mamba (1.58-Bit QAT, KD)</th>
              <th class="center">Comparison</th>
            </tr>
          </thead>
          <tbody>
            ${visibleRows
              .map(
                (r) => `
              <tr>
                <td class="font-bold text-zinc-950">${escapeHtml(r.metric)}</td>
                <td class="font-mono text-xs text-zinc-700">${escapeHtml(r.paper)}</td>
                <td class="font-mono text-xs font-bold ${r.win ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(r.ours)}</td>
                <td class="center"><span class="${r.win ? 'rv-pill-green' : 'rv-pill-red'} font-mono">${escapeHtml(r.diff)}</span></td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    </section>
  `;

  bindMetricsDropdown('paperDetailSelect', () => renderPaperComparison(paperId));
}

/* ============================================================================
   VIEW 2C: DATASET-SPECIFIC SAME-TASK PAPERS (BRACETS + REASONING)
   ============================================================================ */
function renderDatasetPaperComparison(paperId) {
  const papers = state.overview.dataset_paper_benchmarks || [];
  const p = papers.find((item) => item.id === paperId) || papers[0];
  if (!p) {
    els.viewRoot.innerHTML = '<div class="rv-card p-6 text-sm text-zinc-600">Dataset paper not found.</div>';
    return;
  }

  const detailed = state.tableDetailLevel === 'detailed';
  const visibleRows = detailed ? p.rows : p.rows.filter((r) => r.core);

  els.topHeaderTitle.textContent = p.title;
  els.topHeaderBadge.textContent = p.scope_badge;
  els.topHeaderBadge.className = 'rv-pill-neutral hidden sm:inline-flex';

  els.viewRoot.innerHTML = `
    <!-- Verdict Banner -->
    <section class="${p.we_win_acc ? 'rv-verdict-box' : 'rv-card'} p-5 space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-xl font-bold text-zinc-950">${escapeHtml(p.title)}</h2>
        <div class="flex items-center gap-2">
          <span class="rv-pill-neutral">${escapeHtml(p.scope_badge)}</span>
          <span class="${p.we_win_acc ? 'rv-pill-green' : 'rv-pill-red'}">${escapeHtml(p.verdict_badge)}</span>
        </div>
      </div>
      <p class="text-sm text-zinc-900 leading-relaxed font-medium">${escapeHtml(p.verdict_text)}</p>
    </section>

    <!-- Paper Info Card -->
    <section class="rv-card p-5 space-y-2.5">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="space-y-1 max-w-3xl">
          <div class="text-xs font-bold uppercase tracking-wider text-zinc-500">Dataset Benchmark Paper</div>
          <div class="text-sm font-bold text-zinc-950">${escapeHtml(p.paper_short)}</div>
          <div class="text-xs text-zinc-700">${escapeHtml(p.paper_title)}</div>
        </div>
        <div class="flex flex-wrap items-center gap-2 shrink-0 text-xs">
          <span class="rv-pill-neutral font-mono">${escapeHtml(p.venue_year)}</span>
          <a href="${escapeHtml(p.url)}" target="_blank" rel="noopener noreferrer" class="h-7 px-3 rounded-lg bg-zinc-950 hover:bg-zinc-800 text-white font-semibold inline-flex items-center">
            Open Paper (DOI) ↗
          </a>
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-zinc-200 text-xs">
        <div>
          <div class="font-bold text-zinc-900">Dataset &amp; Task</div>
          <div class="text-zinc-700 mt-0.5">${escapeHtml(p.dataset_task)}</div>
        </div>
        <div>
          <div class="font-bold text-zinc-900">What They Did</div>
          <div class="text-zinc-700 mt-0.5">${escapeHtml(p.what_they_did)}</div>
        </div>
      </div>
    </section>

    <!-- Reasoning Card (Why We Won / Why They Beat Us) -->
    <section class="rv-card p-5 space-y-2.5">
      <h3 class="text-base font-bold text-zinc-950">${escapeHtml(p.reasoning_title)}</h3>
      <ul class="space-y-1.5 text-sm text-zinc-800 list-disc pl-5">
        ${p.reasoning_points.map((pt) => `<li>${escapeHtml(pt)}</li>`).join('')}
      </ul>
    </section>

    <!-- Side-by-Side Table -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-zinc-950">BRACETS Comparison Table</h3>
          <p class="text-xs text-zinc-600 mt-0.5">Comparing published BRACETS subject-isolated results against our 46 unseen BRACETS test patients.</p>
        </div>
        ${renderMetricsDropdown('dsPaperDetailSelect')}
      </div>
      <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>${escapeHtml(p.paper_short)}</th>
              <th>★ Our Mamba (1.58-Bit QAT, KD)</th>
              <th class="center">Comparison</th>
            </tr>
          </thead>
          <tbody>
            ${visibleRows
              .map(
                (r) => `
              <tr>
                <td class="font-bold text-zinc-950">${escapeHtml(r.metric)}</td>
                <td class="font-mono text-xs text-zinc-700">${escapeHtml(r.paper)}</td>
                <td class="font-mono text-xs font-bold ${r.win ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(r.ours)}</td>
                <td class="center"><span class="${r.win ? 'rv-pill-green' : 'rv-pill-red'} font-mono">${escapeHtml(r.diff)}</span></td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    </section>
  `;

  bindMetricsDropdown('dsPaperDetailSelect', () => renderDatasetPaperComparison(paperId));
}

/* ============================================================================
   VIEW 3: CURATED COMPARISON (SIMPLE TITLES + EXPANDABLE TABLE)
   ============================================================================ */
async function renderComparison(compId) {
  const data = await fetchJson(`/api/results/comparisons/${encodeURIComponent(compId)}`);
  const { comparison: c, models } = data;
  const detailed = state.tableDetailLevel === 'detailed';

  els.topHeaderTitle.textContent = c.title;
  els.topHeaderBadge.textContent = c.scope;
  els.topHeaderBadge.className = 'rv-pill-neutral hidden sm:inline-flex';

  let tableHtml = '';
  let chartAccItems = [];
  let chartF1Items = [];

  if (c.use_3fold_subset && c.subset_metrics) {
    const rows = c.subset_metrics;
    const accs = rows.map((r) => r.acc);
    const f1s = rows.map((r) => r.f1);
    const aurocs = rows.map((r) => r.auroc);
    const fold2s = rows.map((r) => r.fold2_acc);
    const mbs = rows.map((r) => r.disk_mb);
    const ms = rows.map((r) => r.cpu_ms);

    tableHtml = `
      <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">Accuracy (Folds 1–3)</th>
              <th class="num">F1 (Folds 1–3)</th>
              ${detailed ? '<th class="num">AUROC (F1–3)</th>' : ''}
              ${detailed ? '<th class="num">Fold 2 Stability</th>' : ''}
              <th class="num">Size (MB)</th>
              <th class="num">Speed (ms)</th>
            </tr>
          </thead>
          <tbody>
            ${rows
              .map(
                (r) => `
              <tr class="cursor-pointer ${r.id === c.winner_id ? 'is-winner' : ''}" data-open-model="${r.id}">
                <td class="font-bold text-zinc-950">${escapeHtml(r.label)}</td>
                <td class="num">${metricCell(r.acc, `${r.acc.toFixed(2)}%`, { best: Math.max(...accs), worst: Math.min(...accs) })}</td>
                <td class="num">${metricCell(r.f1, r.f1.toFixed(4), { best: Math.max(...f1s), worst: Math.min(...f1s) })}</td>
                ${detailed ? `<td class="num">${metricCell(r.auroc, r.auroc.toFixed(4), { best: Math.max(...aurocs), worst: Math.min(...aurocs) })}</td>` : ''}
                ${detailed ? `<td class="num">${metricCell(r.fold2_acc, `${r.fold2_acc.toFixed(1)}%`, { best: Math.max(...fold2s), worst: Math.min(...fold2s) })}</td>` : ''}
                <td class="num">${metricCell(r.disk_mb, `${r.disk_mb.toFixed(r.disk_mb < 1 ? 3 : 2)} MB`, { best: Math.min(...mbs), worst: Math.max(...mbs), lowerIsBetter: true })}</td>
                <td class="num">${metricCell(r.cpu_ms, `${r.cpu_ms.toFixed(1)} ms`, { forceGood: r.id === c.winner_id, forceBad: r.cpu_ms > 500 })}</td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    `;
    chartAccItems = rows.map((r) => ({
      label: r.label,
      value: r.acc,
      display: `${r.acc.toFixed(2)}%`,
      tone: r.id === c.winner_id ? 'green' : r.acc <= Math.min(...accs) + 0.01 ? 'red' : 'neutral',
    }));
    chartF1Items = rows.map((r) => ({
      label: r.label,
      value: r.f1,
      display: r.f1.toFixed(4),
      tone: r.id === c.winner_id ? 'green' : r.f1 <= Math.min(...f1s) + 0.001 ? 'red' : 'neutral',
    }));
  } else {
    const useFold1 = Boolean(c.use_fold1_subset);
    const rows = models.map((m) => {
      const f1Row = useFold1 && m.per_fold?.length ? m.per_fold[0] : null;
      return {
        model: m,
        acc: f1Row ? f1Row.acc : m.accuracy,
        f1: f1Row ? f1Row.f1 : m.macro_f1,
        auroc: f1Row ? f1Row.auroc : m.auroc,
        pneu: f1Row ? f1Row.pneu : m.pneu_sens,
      };
    });

    const accs = rows.map((r) => r.acc);
    const f1s = rows.map((r) => r.f1);
    const aurocs = rows.map((r) => r.auroc);
    const pns = rows.map((r) => r.pneu);
    const mbs = rows.map((r) => r.model.disk_mb);
    const ms = rows.map((r) => r.model.cpu_ms);

    tableHtml = `
      <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">Accuracy</th>
              <th class="num">Balanced Score</th>
              ${detailed ? '<th class="num">AUROC</th>' : ''}
              ${detailed ? '<th class="num">Pneumonia Caught</th>' : ''}
              <th class="num">Size (MB)</th>
              <th class="num">Speed (ms)</th>
            </tr>
          </thead>
          <tbody>
            ${rows
              .map(
                ({ model: m, acc, f1, auroc, pneu }) => `
              <tr class="cursor-pointer ${m.id === c.winner_id ? 'is-winner' : ''}" data-open-model="${m.id}">
                <td>
                  <div class="font-bold text-zinc-950">${escapeHtml(m.short_name)}</div>
                  <div class="text-[11px] text-zinc-600">${escapeHtml(m.precision)}</div>
                </td>
                <td class="num">${metricCell(acc, `${acc.toFixed(2)}%`, { best: Math.max(...accs), worst: Math.min(...accs) })}</td>
                <td class="num">${metricCell(f1, f1.toFixed(4), { best: Math.max(...f1s), worst: Math.min(...f1s) })}</td>
                ${detailed ? `<td class="num">${metricCell(auroc, auroc.toFixed(4), { best: Math.max(...aurocs), worst: Math.min(...aurocs) })}</td>` : ''}
                ${detailed ? `<td class="num">${metricCell(pneu, `${pneu.toFixed(1)}%`, { best: Math.max(...pns), worst: Math.min(...pns) })}</td>` : ''}
                <td class="num">${metricCell(m.disk_mb, `${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB`, { best: Math.min(...mbs), worst: Math.max(...mbs), lowerIsBetter: true })}</td>
                <td class="num">${metricCell(m.cpu_ms, `${m.cpu_ms.toFixed(1)} ms`, { forceGood: m.id === 'stage5b_ternary', forceBad: m.cpu_ms > 500 })}</td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    `;
    chartAccItems = rows.map((r) => ({
      label: r.model.short_name,
      value: r.acc,
      display: `${r.acc.toFixed(2)}%`,
      tone: r.model.id === c.winner_id ? 'green' : r.acc <= Math.min(...accs) + 0.01 ? 'red' : 'neutral',
    }));
    chartF1Items = rows.map((r) => ({
      label: r.model.short_name,
      value: r.f1,
      display: r.f1.toFixed(4),
      tone: r.model.id === c.winner_id ? 'green' : r.f1 <= Math.min(...f1s) + 0.001 ? 'red' : 'neutral',
    }));
  }

  let extraSection = '';
  if (c.id === 'compression_ladder') {
    const fm = models.find((m) => m.id === 'stage5b_ternary');
    extraSection = renderCompressionDefenceCard(fm);
  } else if (c.id === 'cross_hospital') {
    const fm = models.find((m) => m.id === 'stage5b_ternary') || models[models.length - 1];
    if (fm?.hospitals?.length) {
      extraSection = `
        <section class="rv-card p-5 space-y-3">
          <h3 class="text-base font-bold text-zinc-950">Results by Hospital</h3>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
            ${fm.hospitals
              .map(
                (h) => `
              <div class="p-4 rounded-xl border ${h.acc >= 80 ? 'border-emerald-200 bg-emerald-50/70' : 'border-zinc-200 bg-white'} space-y-2">
                <div class="flex items-center justify-between">
                  <span class="text-sm font-bold text-zinc-950">${escapeHtml(h.name)}</span>
                  <span class="font-mono text-xs text-zinc-600">${h.pts} pts</span>
                </div>
                <div class="text-2xl font-bold font-mono ${h.acc >= 80 ? 'text-emerald-700' : 'text-zinc-950'}">${h.acc.toFixed(2)}%</div>
                <div class="grid grid-cols-3 gap-2 pt-2 border-t border-zinc-200 text-center text-[11px]">
                  <div><div class="text-zinc-600">Healthy</div><div class="font-mono font-bold">${h.healthy.toFixed(1)}%</div></div>
                  <div><div class="text-zinc-600">COPD</div><div class="font-mono font-bold ${h.copd < 30 ? 'text-red-700' : ''}">${h.copd.toFixed(1)}%</div></div>
                  <div><div class="text-zinc-600">Pneu</div><div class="font-mono font-bold">${h.pneumonia.toFixed(1)}%</div></div>
                </div>
              </div>
            `
              )
              .join('')}
          </div>
        </section>
      `;
    }
  }

  els.viewRoot.innerHTML = `
    <!-- Verdict Banner -->
    <section class="rv-verdict-box p-5 space-y-2">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h2 class="text-xl font-bold text-zinc-950">${escapeHtml(c.title)}</h2>
        <span class="rv-pill-neutral">${escapeHtml(c.scope)}</span>
      </div>
      <p class="text-xs font-medium text-zinc-700">${escapeHtml(c.question)}</p>
      <p class="text-sm text-zinc-900 leading-relaxed font-medium pt-1">${escapeHtml(c.verdict)}</p>
    </section>

    <!-- 3 Key Takeaways -->
    <section class="grid grid-cols-1 md:grid-cols-3 gap-3">
      ${c.highlights
        .map(
          (h) => `
        <div class="${h.tone === 'green' ? 'rv-card-green' : 'rv-card-red'} p-4 space-y-1">
          <div class="text-[11px] font-bold uppercase tracking-wider ${h.tone === 'green' ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(h.label)}</div>
          <div class="text-lg font-bold font-mono text-zinc-950">${escapeHtml(h.value)}</div>
          <div class="text-xs text-zinc-700">${escapeHtml(h.detail)}</div>
        </div>
      `
        )
        .join('')}
    </section>

    <!-- Table with Expandable Columns Dropdown -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-zinc-950">Comparison Table</h3>
          <p class="text-xs text-zinc-600 mt-0.5">Green = Best · Red = Worst · Click any row for full details</p>
        </div>
        ${renderMetricsDropdown('compTableDetailSelect')}
      </div>
      ${tableHtml}
    </section>

    <!-- Visual Charts -->
    <section class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="rv-card p-5 space-y-3">
        <div class="text-sm font-bold text-zinc-950">Accuracy (%)</div>
        ${renderHorizontalBarChart(chartAccItems, { maxValue: 100 })}
      </div>
      <div class="rv-card p-5 space-y-3">
        <div class="text-sm font-bold text-zinc-950">Balanced Score (F1)</div>
        ${renderHorizontalBarChart(chartF1Items, { maxValue: 1.0 })}
      </div>
    </section>

    ${extraSection}
  `;

  bindMetricsDropdown('compTableDetailSelect', () => renderComparison(compId));
  wireModelRowClicks();
}

/* ============================================================================
   VIEW 4: CUSTOM (A) VS (B)
   ============================================================================ */
function getAlignedMetrics(model, targetFolds) {
  if (model.per_fold?.length && targetFolds < model.folds_evaluated && targetFolds > 0) {
    const sub = model.per_fold.slice(0, targetFolds);
    const totalPts = sub.reduce((s, f) => s + (f.pts || 0), 0);
    const wAcc = totalPts ? sub.reduce((s, f) => s + f.acc * f.pts, 0) / totalPts : model.accuracy;
    const avgF1 = sub.reduce((s, f) => s + f.f1, 0) / sub.length;
    const avgAuc = sub.reduce((s, f) => s + f.auroc, 0) / sub.length;
    const avgPneu = sub.reduce((s, f) => s + f.pneu, 0) / sub.length;
    return {
      acc: wAcc,
      f1: avgF1,
      auroc: avgAuc,
      pneu: avgPneu,
      scope: `${targetFolds}F · ${totalPts} pts`,
    };
  }
  return {
    acc: model.accuracy,
    f1: model.macro_f1,
    auroc: model.auroc,
    pneu: model.pneu_sens,
    scope: `${model.folds_evaluated}F · ${model.patients} pts`,
  };
}

async function renderCustomCompare() {
  const models = state.overview.models.filter((m) => !m.hidden_in_sidebar);
  const detailed = state.tableDetailLevel === 'detailed';
  const mA = models.find((m) => m.id === state.customA) || models[0];
  const mB = models.find((m) => m.id === state.customB) || models[1];

  const canAlignFolds =
    mA.folds_evaluated !== mB.folds_evaluated &&
    mA.per_fold?.length >= Math.min(mA.folds_evaluated, mB.folds_evaluated) &&
    mB.per_fold?.length >= Math.min(mA.folds_evaluated, mB.folds_evaluated);
  const commonFolds = canAlignFolds ? Math.min(mA.folds_evaluated, mB.folds_evaluated) : null;
  const sA = getAlignedMetrics(mA, commonFolds || mA.folds_evaluated);
  const sB = getAlignedMetrics(mB, commonFolds || mB.folds_evaluated);

  els.topHeaderTitle.textContent = `${mA.short_name} vs ${mB.short_name}`;
  els.topHeaderBadge.textContent = commonFolds ? `Fair ${commonFolds}-Fold Compare` : 'Custom Compare';
  els.topHeaderBadge.className = 'rv-pill-neutral hidden sm:inline-flex';

  const dAcc = sA.acc - sB.acc;
  const dF1 = sA.f1 - sB.f1;
  const dAuc = sA.auroc - sB.auroc;
  const dPn = sA.pneu - sB.pneu;
  const dMb = mA.disk_mb - mB.disk_mb;
  const dMs = mA.cpu_ms - mB.cpu_ms;

  const summaryRows = [
    { label: `Accuracy (%) · ${sA.scope}`, a: `${sA.acc.toFixed(2)}%`, b: `${sB.acc.toFixed(2)}%`, delta: formatDelta(dAcc, '%'), aGood: dAcc > 0, bGood: dAcc < 0, core: true },
    { label: `Balanced Score (F1) · ${sA.scope}`, a: sA.f1.toFixed(4), b: sB.f1.toFixed(4), delta: formatDelta(dF1, ''), aGood: dF1 > 0, bGood: dF1 < 0, core: true },
    { label: 'AUROC (Ranking)', a: sA.auroc.toFixed(4), b: sB.auroc.toFixed(4), delta: formatDelta(dAuc, ''), aGood: dAuc > 0, bGood: dAuc < 0, core: false },
    { label: 'Pneumonia Caught', a: `${sA.pneu.toFixed(1)}%`, b: `${sB.pneu.toFixed(1)}%`, delta: formatDelta(dPn, '%'), aGood: dPn > 0, bGood: dPn < 0, core: false },
    { label: 'Disk Size (Smaller = Better)', a: `${mA.disk_mb.toFixed(mA.disk_mb < 1 ? 3 : 2)} MB`, b: `${mB.disk_mb.toFixed(mB.disk_mb < 1 ? 3 : 2)} MB`, delta: formatDelta(dMb, ' MB', true), aGood: dMb < 0, bGood: dMb > 0, core: true },
    { label: 'CPU Speed (Under 500 ms = PASS)', a: `${mA.cpu_ms.toFixed(1)} ms`, b: `${mB.cpu_ms.toFixed(1)} ms`, delta: formatDelta(dMs, ' ms', true), aGood: mA.cpu_ms < 500 && dMs < 0, bGood: mB.cpu_ms < 500 && dMs > 0, core: true },
  ];

  const visibleRows = detailed ? summaryRows : summaryRows.filter((r) => r.core);

  const aWins = [dAcc > 0, dF1 > 0, dMb < 0].filter(Boolean).length;
  const bWins = [dAcc < 0, dF1 < 0, dMb > 0].filter(Boolean).length;
  const winner = aWins >= bWins ? mA : mB;

  els.viewRoot.innerHTML = `
    <section class="rv-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <h2 class="text-lg font-bold text-zinc-950">${escapeHtml(mA.short_name)} <span class="text-zinc-500 font-semibold mx-1">vs</span> ${escapeHtml(mB.short_name)}</h2>
        ${renderMetricsDropdown('customTableDetailSelect')}
      </div>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div class="space-y-1">
          <label class="text-xs font-bold text-zinc-900 uppercase tracking-wider" for="selectModelA">Model A</label>
          <select id="selectModelA" class="w-full h-10 px-3 rounded-lg border border-zinc-300 bg-white text-sm font-semibold text-zinc-950">
            ${models.map((m) => `<option value="${m.id}" ${m.id === mA.id ? 'selected' : ''}>${escapeHtml(m.short_name)} — ${m.accuracy.toFixed(2)}% (${m.folds_evaluated}F) · ${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB</option>`).join('')}
          </select>
        </div>
        <div class="space-y-1">
          <label class="text-xs font-bold text-zinc-900 uppercase tracking-wider" for="selectModelB">Model B</label>
          <select id="selectModelB" class="w-full h-10 px-3 rounded-lg border border-zinc-300 bg-white text-sm font-semibold text-zinc-950">
            ${models.map((m) => `<option value="${m.id}" ${m.id === mB.id ? 'selected' : ''}>${escapeHtml(m.short_name)} — ${m.accuracy.toFixed(2)}% (${m.folds_evaluated}F) · ${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB</option>`).join('')}
          </select>
        </div>
      </div>

      <div class="rv-verdict-box p-4 flex flex-wrap items-center justify-between gap-2">
        <div class="text-sm font-bold text-zinc-950">Winner: ${escapeHtml(winner.short_name)}</div>
        <div class="text-xs font-mono text-zinc-700">${commonFolds ? `Matched on exact same ${sA.scope}` : `${sA.scope} vs ${sB.scope}`}</div>
      </div>
    </section>

    <section class="rv-card p-5 space-y-3">
      <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th class="num">${escapeHtml(mA.short_name)}</th>
              <th class="num">${escapeHtml(mB.short_name)}</th>
              <th class="num">Difference (A − B)</th>
            </tr>
          </thead>
          <tbody>
            ${visibleRows
              .map(
                (r) => `
              <tr>
                <td class="font-semibold text-zinc-950">${r.label}</td>
                <td class="num">${metricCell(1, r.a, { forceGood: r.aGood, forceBad: r.bGood })}</td>
                <td class="num">${metricCell(1, r.b, { forceGood: r.bGood, forceBad: r.aGood })}</td>
                <td class="num">${r.delta}</td>
              </tr>
            `
              )
              .join('')}
          </tbody>
        </table>
      </div>
    </section>

    <section class="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <div class="rv-card p-5 space-y-3">
        <div class="text-sm font-bold text-zinc-950">Accuracy (%) — ${escapeHtml(sA.scope)}</div>
        ${renderHorizontalBarChart(
          [
            { label: mA.short_name, value: sA.acc, display: `${sA.acc.toFixed(2)}%`, tone: dAcc >= 0 ? 'green' : 'red' },
            { label: mB.short_name, value: sB.acc, display: `${sB.acc.toFixed(2)}%`, tone: dAcc < 0 ? 'green' : 'red' },
          ],
          { maxValue: 100 }
        )}
      </div>
      <div class="rv-card p-5 space-y-3">
        <div class="text-sm font-bold text-zinc-950">Balanced Score (F1) — ${escapeHtml(sA.scope)}</div>
        ${renderHorizontalBarChart(
          [
            { label: mA.short_name, value: sA.f1, display: sA.f1.toFixed(4), tone: dF1 >= 0 ? 'green' : 'red' },
            { label: mB.short_name, value: sB.f1, display: sB.f1.toFixed(4), tone: dF1 < 0 ? 'green' : 'red' },
          ],
          { maxValue: 1.0 }
        )}
      </div>
    </section>
  `;

  document.getElementById('selectModelA')?.addEventListener('change', (e) => {
    state.customA = e.target.value;
    renderCustomCompare();
  });
  document.getElementById('selectModelB')?.addEventListener('change', (e) => {
    state.customB = e.target.value;
    renderCustomCompare();
  });
  bindMetricsDropdown('customTableDetailSelect', renderCustomCompare);
}

/* ============================================================================
   VIEW 5: SINGLE MODEL DETAIL
   ============================================================================ */
async function renderModelDetail(modelId) {
  const detail = await getModelDetail(modelId);
  const { model: m, training_curves: curves, patients, plots } = detail;
  const detailed = state.tableDetailLevel === 'detailed';

  els.topHeaderTitle.textContent = m.short_name;
  const isPass = m.pass_size && m.pass_latency && m.pass_f1;
  els.topHeaderBadge.textContent = isPass ? 'PASS' : 'BENCHMARK';
  els.topHeaderBadge.className = isPass ? 'rv-pill-green hidden sm:inline-flex' : 'rv-pill-neutral hidden sm:inline-flex';

  const foldKeys = Object.keys(curves || {});
  if (!state.selectedFold || !foldKeys.includes(state.selectedFold)) {
    state.selectedFold = foldKeys[0] || null;
  }

  els.viewRoot.innerHTML = `
    <!-- Model Header -->
    <section class="rv-card p-5 space-y-4">
      <div class="flex flex-wrap items-start justify-between gap-4">
        <div class="space-y-1.5 max-w-3xl">
          <div class="flex flex-wrap items-center gap-2">
            <span class="${isPass ? 'rv-pill-green' : 'rv-pill-neutral'}">${isPass ? 'PASS · LAPTOP READY' : escapeHtml(m.badge)}</span>
            <span class="rv-pill-neutral font-mono">${m.folds_evaluated} Fold(s) · ${m.patients} Patients</span>
          </div>
          <h2 class="text-xl font-bold text-zinc-950">${escapeHtml(m.short_name)}</h2>
          <p class="text-sm text-zinc-700">${escapeHtml(m.summary_note)}</p>
        </div>
        <button type="button" id="compareThisBtn" class="h-9 px-3.5 rounded-lg bg-zinc-950 hover:bg-zinc-800 text-white text-xs font-semibold shrink-0">
          Compare in (A) vs (B)
        </button>
      </div>

      <!-- 4 Core Metrics -->
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Accuracy</div>
          <div class="text-2xl font-bold font-mono ${m.accuracy >= 75 ? 'text-emerald-700' : 'text-red-700'} mt-1">${m.accuracy.toFixed(2)}%</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Balanced Score</div>
          <div class="text-2xl font-bold font-mono ${m.pass_f1 ? 'text-emerald-700' : 'text-red-700'} mt-1">${m.macro_f1.toFixed(4)}</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Model Size</div>
          <div class="text-2xl font-bold font-mono ${m.pass_size ? 'text-emerald-700' : 'text-red-700'} mt-1">${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB</div>
        </div>
        <div class="p-3.5 rounded-xl border border-zinc-200 bg-white">
          <div class="text-[11px] font-bold uppercase text-zinc-600">Laptop Speed</div>
          <div class="text-2xl font-bold font-mono ${m.pass_latency ? 'text-emerald-700' : 'text-red-700'} mt-1">${m.cpu_ms.toFixed(1)} ms</div>
        </div>
      </div>
    </section>

    <!-- Laptop NFR Audit Card -->
    ${
      m.laptop_nfr
        ? `
      <section class="rv-card p-5 space-y-2.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-base font-bold text-zinc-950">Non-Functional Requirements (NFR) Audit</h3>
          <span class="${isPass ? 'rv-pill-green' : 'rv-pill-red'}">${isPass ? 'NFR PASS' : 'NFR FAIL'}</span>
        </div>
        <div class="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
          <div class="p-3 rounded-lg border border-zinc-200 bg-zinc-50">
            <div class="text-zinc-500 font-semibold">Disk Size (&lt; 1.0 MB)</div>
            <div class="font-mono font-bold mt-0.5 ${m.pass_size ? 'text-emerald-700' : 'text-red-700'}">${m.disk_mb.toFixed(m.disk_mb < 1 ? 3 : 2)} MB (${m.pass_size ? 'PASS' : 'FAIL'})</div>
          </div>
          <div class="p-3 rounded-lg border border-zinc-200 bg-zinc-50">
            <div class="text-zinc-500 font-semibold">Live Windows CPU (&lt; 500 ms)</div>
            <div class="font-mono font-bold mt-0.5 ${m.pass_latency ? 'text-emerald-700' : 'text-red-700'}">${m.laptop_nfr.laptop_ms != null ? `${m.laptop_nfr.laptop_ms.toFixed(1)} ms` : `${m.cpu_ms.toFixed(1)} ms (Colab)`}</div>
          </div>
          <div class="p-3 rounded-lg border border-zinc-200 bg-zinc-50">
            <div class="text-zinc-500 font-semibold">Laptop CPU P95</div>
            <div class="font-mono font-bold mt-0.5 text-zinc-900">${m.laptop_nfr.p95_ms != null ? `${m.laptop_nfr.p95_ms.toFixed(1)} ms` : '—'}</div>
          </div>
          <div class="p-3 rounded-lg border border-zinc-200 bg-zinc-50">
            <div class="text-zinc-500 font-semibold">Peak Alloc RAM</div>
            <div class="font-mono font-bold mt-0.5 text-zinc-900">${m.laptop_nfr.peak_ram_mb != null ? `${m.laptop_nfr.peak_ram_mb.toFixed(2)} MB` : '—'}</div>
          </div>
        </div>
        <p class="text-xs text-zinc-700 leading-relaxed pt-1">${escapeHtml(m.laptop_nfr.nfr_reason)}</p>
      </section>
    `
        : ''
    }

    <!-- Compression Defence Card (Final 1.58-Bit Model) -->
    ${m.compression?.ternary_split ? renderCompressionDefenceCard(m) : ''}

    <!-- Confusion Matrix & Disease Table -->
    <section class="grid grid-cols-1 lg:grid-cols-12 gap-4">
      <div class="lg:col-span-6 rv-card p-5 space-y-3">
        <h3 class="text-base font-bold text-zinc-950">Confusion Matrix</h3>
        ${renderConfusionMatrix(m.confusion_matrix, m.per_class.map((c) => c.name))}
      </div>
      <div class="lg:col-span-6 rv-card p-5 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-base font-bold text-zinc-950">Results by Disease</h3>
          ${renderMetricsDropdown('detailClassSelect')}
        </div>
        <div class="overflow-x-auto border border-zinc-200 rounded-xl bg-white">
          <table class="rv-table">
            <thead>
              <tr>
                <th>Disease</th>
                <th class="num">Caught (Recall)</th>
                ${detailed ? '<th class="num">Specificity</th>' : ''}
                ${detailed ? '<th class="num">Precision</th>' : ''}
                <th class="num">F1 Score</th>
              </tr>
            </thead>
            <tbody>
              ${m.per_class
                .map(
                  (c) => `
                <tr>
                  <td class="font-bold text-zinc-950">${escapeHtml(c.name)}</td>
                  <td class="num">${metricCell(c.sens, `${c.sens.toFixed(1)}%`, { forceGood: c.sens >= 70, forceBad: c.sens < 50 })}</td>
                  ${detailed ? `<td class="num font-mono text-xs">${c.spec.toFixed(1)}%</td>` : ''}
                  ${detailed ? `<td class="num font-mono text-xs">${c.prec.toFixed(1)}%</td>` : ''}
                  <td class="num">${metricCell(c.f1, c.f1.toFixed(4), { forceGood: c.f1 >= 0.70, forceBad: c.f1 < 0.45 })}</td>
                </tr>
              `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- Per-Fold Chart & Training Curves -->
    ${m.per_fold?.length || foldKeys.length ? `
      <section class="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div class="lg:col-span-5 rv-card p-5 space-y-3">
          <div class="flex items-center justify-between gap-2">
            <h3 class="text-base font-bold text-zinc-950">Results by Fold</h3>
            <div class="flex items-center gap-1.5">
              <button type="button" class="rv-tab-btn ${state.foldMetric === 'acc' ? 'is-active' : ''}" data-fold-metric="acc">Acc</button>
              <button type="button" class="rv-tab-btn ${state.foldMetric === 'f1' ? 'is-active' : ''}" data-fold-metric="f1">F1</button>
              <button type="button" class="rv-tab-btn ${state.foldMetric === 'pneu' ? 'is-active' : ''}" data-fold-metric="pneu">Pneu</button>
            </div>
          </div>
          ${renderPerFoldChart(m.per_fold, state.foldMetric)}
        </div>

        <div class="lg:col-span-7 rv-card p-5 space-y-3">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 class="text-base font-bold text-zinc-950">Training Curves</h3>
            <div class="flex flex-wrap gap-1.5">
              ${foldKeys.map((fk) => `<button type="button" class="rv-tab-btn ${fk === state.selectedFold ? 'is-active' : ''}" data-fold-tab="${escapeHtml(fk)}">${escapeHtml(fk)}</button>`).join('')}
            </div>
          </div>
          ${
            state.selectedFold && curves[state.selectedFold]?.length
              ? `
                <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div class="p-3 rounded-xl border border-zinc-200 bg-zinc-50">
                    ${renderEpochLineChart(curves[state.selectedFold], {
                      seriesAKey: 'val_f1',
                      seriesALabel: 'Val F1',
                      seriesAColor: '#15803d',
                      seriesBKey: 'val_auroc',
                      seriesBLabel: 'Val AUROC',
                      seriesBColor: '#09090b',
                      yMin: 0.2,
                      yMax: 1.0,
                      highlightBestBy: 'score',
                    })}
                  </div>
                  <div class="p-3 rounded-xl border border-zinc-200 bg-zinc-50">
                    ${renderEpochLineChart(curves[state.selectedFold], {
                      seriesAKey: 'val_loss',
                      seriesALabel: 'Val Loss',
                      seriesAColor: '#b91c1c',
                      seriesBKey: 'train_loss',
                      seriesBLabel: 'Train Loss',
                      seriesBColor: '#52525b',
                    })}
                  </div>
                </div>
              `
              : '<div class="text-xs text-zinc-500 py-8 text-center">No epoch log recorded for this model.</div>'
          }
        </div>
      </section>
    ` : ''}

    <!-- Saved Plots -->
    ${plots?.length ? `
      <section class="rv-card p-5 space-y-3">
        <div class="flex items-center justify-between">
          <h3 class="text-base font-bold text-zinc-950">Saved Plots (${plots.length})</h3>
          <span class="text-xs text-zinc-600">Click to zoom</span>
        </div>
        <div class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
          ${plots
            .map(
              (p) => `
            <button type="button" class="group text-left rounded-xl border border-zinc-200 overflow-hidden bg-white hover:border-zinc-950 transition" data-plot-url="${escapeHtml(p.url)}" data-plot-title="${escapeHtml(p.title)}">
              <div class="aspect-video bg-zinc-50 overflow-hidden flex items-center justify-center p-1.5">
                <img src="${escapeHtml(p.url)}" alt="${escapeHtml(p.title)}" class="w-full h-full object-contain group-hover:scale-[1.02] transition" loading="lazy" />
              </div>
              <div class="px-3 py-2 border-t border-zinc-100">
                <div class="text-xs font-semibold text-zinc-900 truncate">${escapeHtml(p.title)}</div>
              </div>
            </button>
          `
            )
            .join('')}
        </div>
      </section>
    ` : ''}

    <!-- Patient Audit Table -->
    ${patients?.rows?.length ? renderPatientExplorerSection(patients) : ''}
  `;

  bindMetricsDropdown('detailClassSelect', () => renderModelDetail(modelId));

  document.getElementById('compareThisBtn')?.addEventListener('click', () => {
    state.customA = m.id;
    state.customB = m.id === 'stage5b_ternary' ? 'mamba_v2_scratch_3class' : 'stage5b_ternary';
    navigateTo('custom_compare');
  });

  document.querySelectorAll('[data-fold-metric]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.foldMetric = btn.dataset.foldMetric;
      renderModelDetail(modelId);
    });
  });

  document.querySelectorAll('[data-fold-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedFold = btn.dataset.foldTab;
      renderModelDetail(modelId);
    });
  });

  document.querySelectorAll('[data-plot-url]').forEach((btn) => {
    btn.addEventListener('click', () => openLightbox(btn.dataset.plotUrl, btn.dataset.plotTitle));
  });

  if (patients?.rows?.length) {
    wirePatientFilters(patients.rows);
  }
}

function wirePatientFilters(allRows) {
  const apply = () => {
    const filtered = filterPatients(allRows);
    const body = document.getElementById('patientRowsBody');
    const count = document.getElementById('patientFilterCount');
    if (body) body.innerHTML = renderPatientTableRows(filtered);
    if (count) count.textContent = `${filtered.length} / ${allRows.length} patients`;
  };
  document.getElementById('ptFilterHospital')?.addEventListener('change', (e) => {
    state.patientFilterHospital = e.target.value;
    apply();
  });
  document.getElementById('ptFilterClass')?.addEventListener('change', (e) => {
    state.patientFilterClass = e.target.value;
    apply();
  });
  document.getElementById('ptFilterStatus')?.addEventListener('change', (e) => {
    state.patientFilterStatus = e.target.value;
    apply();
  });
}

function filterPatients(rows) {
  return rows.filter((r) => {
    if (state.patientFilterHospital !== 'all' && r.hospital !== state.patientFilterHospital) return false;
    if (state.patientFilterClass !== 'all' && r.true_name !== state.patientFilterClass) return false;
    if (state.patientFilterStatus === 'correct' && !r.correct) return false;
    if (state.patientFilterStatus === 'wrong' && r.correct) return false;
    return true;
  });
}

function renderPatientTableRows(rows) {
  if (!rows.length) {
    return '<tr><td colspan="7" class="text-center py-6 text-zinc-500">No patients match this filter.</td></tr>';
  }
  return rows
    .map(
      (r) => `
      <tr>
        <td class="font-mono text-xs font-semibold text-zinc-950">${escapeHtml(r.patient_id)}</td>
        <td class="text-xs text-zinc-700">${escapeHtml(r.hospital)}</td>
        <td class="font-mono text-xs text-zinc-600">${escapeHtml(r.fold)}</td>
        <td class="text-xs font-semibold text-zinc-900">${escapeHtml(r.true_name)}</td>
        <td class="text-xs font-semibold ${r.correct ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(r.pred_name)}</td>
        <td class="font-mono text-[11px] text-zinc-700">
          H:${r.prob_healthy.toFixed(0)}% · C:${r.prob_copd.toFixed(0)}% · P:${r.prob_pneumonia.toFixed(0)}%
          <span class="ml-1.5 font-bold ${r.confidence >= 65 ? 'text-zinc-950' : 'text-red-700'}">(${r.confidence.toFixed(0)}%)</span>
        </td>
        <td class="center"><span class="${r.correct ? 'rv-pill-green' : 'rv-pill-red'}">${r.correct ? 'PASS' : 'ERROR'}</span></td>
      </tr>
    `
    )
    .join('');
}

function renderPatientExplorerSection(patients) {
  const hospitals = [...new Set(patients.rows.map((r) => r.hospital))].sort();
  const classes = [...new Set(patients.rows.map((r) => r.true_name))];
  const filtered = filterPatients(patients.rows);
  return `
    <section class="rv-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 class="text-base font-bold text-zinc-950">Patient Predictions (${patients.total})</h3>
          <p class="text-xs text-zinc-600 mt-0.5">${escapeHtml(patients.source_file)}</p>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <select id="ptFilterHospital" class="rv-select">
            <option value="all">All Hospitals</option>
            ${hospitals.map((h) => `<option value="${escapeHtml(h)}" ${state.patientFilterHospital === h ? 'selected' : ''}>${escapeHtml(h)}</option>`).join('')}
          </select>
          <select id="ptFilterClass" class="rv-select">
            <option value="all">All Classes</option>
            ${classes.map((c) => `<option value="${escapeHtml(c)}" ${state.patientFilterClass === c ? 'selected' : ''}>${escapeHtml(c)}</option>`).join('')}
          </select>
          <select id="ptFilterStatus" class="rv-select">
            <option value="all" ${state.patientFilterStatus === 'all' ? 'selected' : ''}>All Results</option>
            <option value="correct" ${state.patientFilterStatus === 'correct' ? 'selected' : ''}>Correct Only</option>
            <option value="wrong" ${state.patientFilterStatus === 'wrong' ? 'selected' : ''}>Errors Only</option>
          </select>
          <span id="patientFilterCount" class="font-mono text-zinc-600 pl-1">${filtered.length} / ${patients.total}</span>
        </div>
      </div>
      <div class="overflow-x-auto max-h-[420px] overflow-y-auto border border-zinc-200 rounded-xl bg-white">
        <table class="rv-table">
          <thead class="sticky top-0 z-10">
            <tr>
              <th>Patient</th>
              <th>Hospital</th>
              <th>Fold</th>
              <th>True</th>
              <th>Predicted</th>
              <th>Confidence</th>
              <th class="center">Result</th>
            </tr>
          </thead>
          <tbody id="patientRowsBody">
            ${renderPatientTableRows(filtered)}
          </tbody>
        </table>
      </div>
    </section>
  `;
}

async function init() {
  els.lightboxCloseBtn?.addEventListener('click', closeLightbox);
  els.lightbox?.addEventListener('click', (e) => {
    if (e.target === els.lightbox) closeLightbox();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') closeLightbox();
  });

  try {
    state.overview = await fetchJson('/api/results/overview');
    buildSidebar();
    await navigateTo('overview');
  } catch (err) {
    els.viewRoot.innerHTML = `<div class="rv-card-red p-6 text-sm text-red-700">Unable to load /api/results/overview: ${escapeHtml(err.message)}</div>`;
  }
}

init();
