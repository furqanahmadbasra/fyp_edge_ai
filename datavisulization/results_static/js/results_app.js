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
    return '<span class="text-slate-400 font-mono">—</span>';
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
      const isCompModel =
        navKey.startsWith('model:stage4') ||
        navKey.startsWith('model:transformer') ||
        navKey.startsWith('model:ablation') ||
        navKey.startsWith('model:mamba_v2_scratch_4class');
      btn.classList.add(isCompModel ? 'is-active-red' : 'is-active');
    }
  });
}

function buildSidebar() {
  const { comparisons, models } = state.overview;
  const coreModels = models.filter((m) => m.category === 'core');
  const compModels = models.filter((m) => m.category === 'comparison');

  els.navCoreModelsList.innerHTML = coreModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}" title="${escapeHtml(m.plain_role || m.name)}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] ${m.id === 'stage5b_ternary' ? 'text-emerald-700 font-bold' : m.macro_f1 < 0.63 ? 'text-red-600' : 'text-slate-500'} shrink-0">${m.macro_f1.toFixed(3)}</span>
      </button>
    `
    )
    .join('');

  els.navCompModelsList.innerHTML = compModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}" title="${escapeHtml(m.plain_role || m.name)}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] ${m.macro_f1 < 0.55 ? 'text-red-600 font-semibold' : 'text-slate-500'} shrink-0">${m.macro_f1.toFixed(3)}</span>
      </button>
    `
    )
    .join('');

  els.navComparisonsList.innerHTML = comparisons
    .map(
      (c) => `
      <button type="button" class="rv-nav-item" data-nav="comparison:${c.id}" title="${escapeHtml(c.subtitle)}">
        <span class="flex items-center gap-2 min-w-0">
          <span class="w-2 h-2 rounded-full bg-emerald-500 shrink-0"></span>
          <span class="truncate">${escapeHtml(c.title)}</span>
        </span>
      </button>
    `
    )
    .join('');

  document.querySelectorAll('[data-nav]').forEach((btn) => {
    btn.addEventListener('click', () => navigateTo(btn.dataset.nav));
  });
}

async function navigateTo(navKey) {
  setActiveNav(navKey);
  els.viewRoot.innerHTML = '<div class="rv-card p-10 text-center text-sm text-slate-500">Loading verified clean 4 kHz results…</div>';

  try {
    if (navKey === 'overview') {
      renderOverview();
    } else if (navKey === 'standalone_hub') {
      renderStandaloneHub();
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
   VIEW 1: PROJECT OVERVIEW (CRYSTAL CLEAR FOR ANY NEWCOMER)
   ============================================================================ */
function renderOverview() {
  const { final_model: fm, proposal_gates: gates, models, comparisons } = state.overview;

  els.topHeaderTitle.textContent = 'Project Overview · Clean 4 kHz Lung-Sound AI';
  els.topHeaderBadge.textContent = 'All 6 Proposal Gates PASS';
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  const core5Fold = models.filter((m) => m.folds_evaluated === 5);

  els.viewRoot.innerHTML = `
    <!-- Plain-English Introduction for First-Time Readers -->
    <section class="rv-card p-6 space-y-4">
      <div class="flex flex-wrap items-start justify-between gap-4">
        <div class="max-w-3xl space-y-2">
          <div class="flex flex-wrap items-center gap-2">
            <span class="rv-pill-green">FINAL DEPLOYED EDGE MODEL</span>
            <span class="rv-pill-neutral font-mono">Clean 4 kHz Dataset · 190 Unseen Patients · 0 Leakage</span>
          </div>
          <h2 class="text-2xl font-bold text-slate-900 tracking-tight leading-snug">
            Offline Lung-Sound AI: Diagnoses Healthy, COPD &amp; Pneumonia in 0.44 MB &amp; 48 ms
          </h2>
          <p class="text-sm text-slate-600 leading-relaxed">
            <strong>In simple words:</strong> Our AI listens to a 5-second stethoscope clip and predicts whether an unseen patient is <strong>Healthy, has COPD, or has Pneumonia</strong>. Tested across <strong>190 unseen patients from 3 hospitals</strong> — runs offline on any basic rural-clinic laptop (no internet, no GPU).
          </p>
        </div>
        <div class="flex flex-wrap gap-2 shrink-0">
          <button type="button" id="openStandaloneHubBtn" class="h-9 px-4 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-800 text-xs font-semibold cursor-pointer">
            See All 12 Models
          </button>
          <button type="button" id="openFinalModelBtn" class="h-9 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shadow-xs cursor-pointer">
            Open Final Model →
          </button>
        </div>
      </div>

      <!-- 5 Hero KPI Cards -->
      <div class="grid grid-cols-2 lg:grid-cols-5 gap-3.5 pt-2">
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Overall Accuracy</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.accuracy.toFixed(2)}%</div>
          <div class="text-[11.5px] text-emerald-700 mt-1">147 of 190 patients right</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Balanced Score (F1)</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.macro_f1.toFixed(4)}</div>
          <div class="text-[11.5px] text-emerald-700 mt-1">#1 Best (all 3 diseases equal)</div>
        </div>
        <div class="rv-card p-4">
          <div class="rv-eyebrow">With 'Refer to Doctor'</div>
          <div class="text-2xl font-bold font-mono text-slate-900 mt-1">86.67%</div>
          <div class="text-[11.5px] text-slate-500 mt-1">Sends uncertain cases to doctor</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Model File Size</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.disk_mb} MB</div>
          <div class="text-[11.5px] text-emerald-700 mt-1">257× smaller than Big Teacher</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Speed (Laptop CPU)</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.cpu_ms} ms</div>
          <div class="text-[11.5px] text-emerald-700 mt-1">10× faster than 500 ms limit</div>
        </div>
      </div>

      <!-- Plain-English Quick Decoder for Newcomers -->
      <div class="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-slate-100 text-xs">
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200/80">
          <div class="font-bold text-slate-900">Why Macro-F1 matters most?</div>
          <div class="text-slate-600 mt-0.5 leading-relaxed">COPD has 105 patients while Pneumonia has only 17. Macro-F1 weights Healthy, COPD, and Pneumonia equally (1/3 each).</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200/80">
          <div class="font-bold text-slate-900">From Scratch vs. Distillation?</div>
          <div class="text-slate-600 mt-0.5 leading-relaxed"><strong>Scratch</strong> = trained alone on our lung data. <strong>Distillation</strong> = guided by our large pretrained Audio DASS Teacher (deleted before deployment).</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 border border-slate-200/80">
          <div class="font-bold text-slate-900">Clinical Safety Referral Gate</div>
          <div class="text-slate-600 mt-0.5 leading-relaxed">If confidence is below <strong>65%</strong>, the app says <em>"Not Sure → Refer to Doctor"</em>, raising diagnosed accuracy to <strong>86.67%</strong> (0.7452 F1).</div>
        </div>
      </div>
    </section>

    <!-- Row 2: 5-Fold Macro-F1 Bar Chart + Proposal Gates -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between gap-2">
          <div>
            <div class="rv-eyebrow">All 5 Folds · Exact Same 190 Unseen Patients</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">3-Class Macro-F1 Across Full 5-Fold Models</h3>
          </div>
          <span class="rv-pill-green">Higher = Better</span>
        </div>
        ${renderHorizontalBarChart(
          core5Fold.map((m) => ({
            label: m.short_name,
            sub: `${m.disk_mb} MB · ${m.cpu_ms > 1000 ? '>1,500' : m.cpu_ms} ms`,
            value: m.macro_f1,
            display: m.macro_f1.toFixed(4),
            tone: m.id === 'stage5b_ternary' ? 'green' : m.macro_f1 < 0.63 ? 'red' : 'neutral',
          })),
          { maxValue: 0.75 }
        )}
      </section>

      <section class="rv-card p-5 space-y-3">
        <div class="flex items-center justify-between gap-2">
          <div>
            <div class="rv-eyebrow">FYP Proposal Table 3 Requirements</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">Edge Deployment Verification Checklist</h3>
          </div>
          <span class="rv-pill-green">6 / 6 PASS</span>
        </div>
        <div class="overflow-x-auto">
          <table class="rv-table">
            <thead>
              <tr>
                <th>Requirement</th>
                <th>Target</th>
                <th>Our 1.58-Bit Result</th>
                <th class="center">Status</th>
              </tr>
            </thead>
            <tbody>
              ${gates
                .map(
                  (g) => `
                  <tr>
                    <td class="font-semibold text-slate-800">${escapeHtml(g.gate)}</td>
                    <td class="font-mono text-xs text-slate-500">${escapeHtml(g.target)}</td>
                    <td class="font-mono text-xs font-semibold text-emerald-700">${escapeHtml(g.achieved)}</td>
                    <td class="center"><span class="${g.status === 'PASS' ? 'rv-pill-green' : 'rv-pill-red'}">${escapeHtml(g.status)}</span></td>
                  </tr>
                `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- Row 3: Key FYP Comparisons Grid -->
    <section class="space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div class="rv-eyebrow">Compare Results · Key FYP Defense Proofs</div>
          <h3 class="text-base font-bold text-slate-900 mt-0.5">6 Essential Comparisons With Green / Red Tables &amp; Final Verdicts</h3>
        </div>
        <button type="button" id="openCustomCompareShortcut" class="h-8 px-3 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 text-red-700 text-xs font-semibold cursor-pointer">
          Open Custom A vs. B →
        </button>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        ${comparisons
          .map(
            (c) => `
            <button type="button" data-open-comp="${c.id}" class="rv-card p-5 text-left hover:border-emerald-400 transition-all cursor-pointer flex flex-col justify-between gap-3">
              <div>
                <div class="text-[11px] font-mono text-emerald-700 font-semibold">${escapeHtml(c.scope)}</div>
                <div class="text-sm font-bold text-slate-900 mt-1">${escapeHtml(c.title)}</div>
                <div class="text-xs text-slate-600 mt-1.5 leading-relaxed">${escapeHtml(c.question || c.subtitle)}</div>
              </div>
              <div class="flex items-center justify-between pt-3 border-t border-slate-100 text-xs font-semibold text-emerald-700">
                <span>View Green/Red Table &amp; Verdict</span>
                <span>→</span>
              </div>
            </button>
          `
          )
          .join('')}
      </div>
    </section>
  `;

  document.getElementById('openFinalModelBtn')?.addEventListener('click', () => navigateTo('model:stage5b_ternary'));
  document.getElementById('openStandaloneHubBtn')?.addEventListener('click', () => navigateTo('standalone_hub'));
  document.getElementById('openCustomCompareShortcut')?.addEventListener('click', () => navigateTo('custom_compare'));
  document.querySelectorAll('[data-open-comp]').forEach((b) => b.addEventListener('click', () => navigateTo(`comparison:${b.dataset.openComp}`)));
}

/* ============================================================================
   VIEW 2: STANDALONE RESULTS HUB — TWO CLEAR SECTIONS (FINAL PIPELINE vs COMPARISONS)
   ============================================================================ */
function renderStandaloneModelTable(modelsList, isCoreSection) {
  const bestAcc = Math.max(...modelsList.map((m) => m.accuracy));
  const worstAcc = Math.min(...modelsList.map((m) => m.accuracy));
  const bestF1 = Math.max(...modelsList.map((m) => m.macro_f1));
  const worstF1 = Math.min(...modelsList.map((m) => m.macro_f1));
  const bestAuc = Math.max(...modelsList.map((m) => m.auroc));
  const worstAuc = Math.min(...modelsList.map((m) => m.auroc));

  return `
    <div class="overflow-x-auto">
      <table class="rv-table">
        <thead>
          <tr>
            <th>Model &amp; What It Is</th>
            <th class="center">Test Setup</th>
            <th class="num">Model Size</th>
            <th class="num">Laptop Speed</th>
            <th class="num">Accuracy</th>
            <th class="num">Balanced Score (F1)</th>
            <th class="num">Ranking (AUROC)</th>
            <th class="center">Fits Rural Laptop?</th>
          </tr>
        </thead>
        <tbody>
          ${modelsList
            .map((m) => {
              const isWinner = m.id === 'stage5b_ternary';
              const edgePass = m.pass_size && m.pass_latency && m.pass_f1;
              return `
                <tr class="${isWinner ? 'is-winner' : ''} cursor-pointer" data-open-model="${m.id}">
                  <td class="max-w-md">
                    <div class="flex flex-wrap items-center gap-2">
                      <span class="font-bold text-slate-900">${escapeHtml(m.short_name)}</span>
                      <span class="${isWinner ? 'rv-pill-green' : isCoreSection ? 'rv-pill-neutral' : 'rv-pill-red'} text-[10px]">${escapeHtml(m.badge)}</span>
                    </div>
                    <div class="text-xs text-slate-500 mt-1 leading-snug">${escapeHtml(m.plain_role || m.precision)}</div>
                  </td>
                  <td class="center font-mono text-xs text-slate-600">
                    <div>${m.classes || 3}-Class</div>
                    <div class="text-[11px] text-slate-400">${m.folds_evaluated}F · ${m.patients} pts</div>
                  </td>
                  <td class="num">${metricCell(m.disk_mb, `${m.disk_mb} MB`, { forceGood: m.disk_mb <= 1.0, forceBad: m.disk_mb > 10.0 })}</td>
                  <td class="num">${metricCell(m.cpu_ms, m.cpu_ms > 1000 ? '>1,500 ms' : `${m.cpu_ms} ms`, { forceGood: m.cpu_ms <= 50, forceBad: m.cpu_ms > 500 })}</td>
                  <td class="num">${metricCell(m.accuracy, `${m.accuracy.toFixed(2)}%`, { best: bestAcc, worst: worstAcc })}</td>
                  <td class="num">${metricCell(m.macro_f1, m.macro_f1.toFixed(4), { best: bestF1, worst: worstF1 })}</td>
                  <td class="num">${metricCell(m.auroc, m.auroc.toFixed(4), { best: bestAuc, worst: worstAuc })}</td>
                  <td class="center"><span class="${edgePass ? 'rv-pill-green' : 'rv-pill-red'}">${edgePass ? 'YES' : 'NO'}</span></td>
                </tr>
              `;
            })
            .join('')}
        </tbody>
      </table>
    </div>
  `;
}

function renderStandaloneHub() {
  const { models } = state.overview;
  const coreModels = models.filter((m) => m.category === 'core');
  const compModels = models.filter((m) => m.category === 'comparison');

  els.topHeaderTitle.textContent = 'Standalone Results · Two Clear Sections';
  els.topHeaderBadge.textContent = '12 Clean 4 kHz Models';
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  els.viewRoot.innerHTML = `
    <section class="rv-card p-5 bg-slate-50 flex flex-wrap items-center justify-between gap-3">
      <div class="text-sm text-slate-700 leading-relaxed">
        <strong>How to explore:</strong> All verified clean <code class="font-mono text-xs bg-white px-1.5 py-0.5 rounded border border-slate-200">4 kHz</code> runs are split cleanly into <strong>Section 1 (Our Final Pipeline)</strong> and <strong>Section 2 (Comparison &amp; Ablation Models)</strong>. Click any row to inspect its training curves, confusion matrix, and per-patient predictions.
      </div>
      <span class="rv-pill-green shrink-0">Green = Best / Pass · Red = Weak / Fail</span>
    </section>

    <!-- SECTION 1: OUR FINAL PIPELINE -->
    <section class="rv-card p-5 space-y-4 border-t-4" style="border-top-color: #16a34a;">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div class="rv-eyebrow text-emerald-700">Section 1 · Our Final Audio Pipeline (5 Runs)</div>
          <h2 class="text-lg font-bold text-slate-900 mt-0.5">Our Core Mamba Pipeline Progression (From Scratch → Teacher → 32-Bit → 8-Bit → FINAL 1.58-Bit)</h2>
          <p class="text-xs text-slate-500 mt-0.5">All 5 models evaluated on the exact same 190 unseen patients across 5 folds (3-Class: Healthy / COPD / Pneumonia, 0 patient leakage).</p>
        </div>
        <span class="rv-pill-green">Click any row for Deep Dive</span>
      </div>
      ${renderStandaloneModelTable(coreModels, true)}
    </section>

    <!-- SECTION 2: COMPARISON & ABLATION MODELS -->
    <section class="rv-card p-5 space-y-4 border-t-4" style="border-top-color: #dc2626;">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div class="rv-eyebrow text-red-700">Section 2 · External Baselines &amp; Alternative Architectures (7 Runs)</div>
          <h2 class="text-lg font-bold text-slate-900 mt-0.5">Comparison Models (OPERA-CE CNN, Transformers, 4-Class Ablation, Raw SincNet &amp; Lossless STFT)</h2>
          <p class="text-xs text-slate-500 mt-0.5">Alternative models tested on our exact clean 4 kHz dataset to prove why every design choice in Section 1 won.</p>
        </div>
        <span class="rv-pill-red">Benchmarks &amp; Ablations</span>
      </div>
      ${renderStandaloneModelTable(compModels, false)}
    </section>
  `;

  document.querySelectorAll('[data-open-model]').forEach((r) => r.addEventListener('click', () => navigateTo(`model:${r.dataset.openModel}`)));
}

/* ============================================================================
   VIEW 3: CURATED FYP COMPARISONS (GREEN/RED CELLS + CLEAR FINAL VERDICT)
   ============================================================================ */
async function renderComparison(compId) {
  const data = await fetchJson(`/api/results/comparisons/${encodeURIComponent(compId)}`);
  const { comparison: comp, models } = data;

  els.topHeaderTitle.textContent = `Compare · ${comp.title}`;
  els.topHeaderBadge.textContent = comp.scope;
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  let rows = models.map((m) => ({
    id: m.id,
    label: m.short_name,
    role: m.plain_role || m.precision,
    acc: m.accuracy,
    f1: m.macro_f1,
    auroc: m.auroc,
    pneu: m.pneu_sens,
    ece: m.ece ?? null,
    cpu_ms: m.cpu_ms,
    disk_mb: m.disk_mb,
  }));

  if (comp.use_3fold_subset && comp.subset_metrics) {
    rows = comp.subset_metrics.map((s) => {
      const mObj = models.find((x) => x.id === s.id);
      return {
        id: s.id,
        label: s.label,
        role: mObj?.plain_role || '',
        acc: s.acc,
        f1: s.f1,
        auroc: s.auroc,
        pneu: null,
        ece: null,
        cpu_ms: s.cpu_ms,
        disk_mb: s.disk_mb,
        fold2_acc: s.fold2_acc,
      };
    });
  } else if (comp.use_fold1_subset) {
    rows = models.map((m) => {
      const f1Obj = (m.per_fold || []).find((f) => f.fold === 'Fold 1');
      return {
        id: m.id,
        label: m.short_name,
        role: m.plain_role || m.precision,
        acc: f1Obj ? f1Obj.acc : m.accuracy,
        f1: f1Obj ? f1Obj.f1 : m.macro_f1,
        auroc: f1Obj ? f1Obj.auroc : m.auroc,
        pneu: f1Obj ? f1Obj.pneu : m.pneu_sens,
        ece: null,
        cpu_ms: m.cpu_ms,
        disk_mb: m.disk_mb,
      };
    });
  }

  const bestAcc = Math.max(...rows.map((r) => r.acc));
  const worstAcc = Math.min(...rows.map((r) => r.acc));
  const bestF1 = Math.max(...rows.map((r) => r.f1));
  const worstF1 = Math.min(...rows.map((r) => r.f1));
  const bestAuc = Math.max(...rows.map((r) => r.auroc));
  const worstAuc = Math.min(...rows.map((r) => r.auroc));
  const bestDisk = Math.min(...rows.map((r) => r.disk_mb));
  const worstDisk = Math.max(...rows.map((r) => r.disk_mb));
  const bestCpu = Math.min(...rows.map((r) => r.cpu_ms));
  const worstCpu = Math.max(...rows.map((r) => r.cpu_ms));

  const showEceCol = comp.id === 'three_class_vs_four_class';
  const bestEce = showEceCol ? Math.min(...rows.map((r) => r.ece ?? 1)) : null;
  const worstEce = showEceCol ? Math.max(...rows.map((r) => r.ece ?? 0)) : null;

  let hospitalSection = '';
  if (comp.id === 'cross_hospital') {
    const finalM = models.find((m) => m.id === 'stage5b_ternary');
    const fp32M = models.find((m) => m.id === 'stage5a_fp32');
    if (finalM && finalM.hospitals?.length) {
      hospitalSection = `
        <section class="rv-card p-5 space-y-4">
          <div>
            <div class="rv-eyebrow">Per-Hospital 3-Class Breakdown (190 Unseen Patients)</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">ICBHI (Portugal/Greece) vs. KAUH (Jordan) vs. BRACETS (Portugal)</h3>
          </div>
          <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
            ${finalM.hospitals
              .map((h) => {
                const fp = (fp32M?.hospitals || []).find((x) => x.name === h.name);
                const dAcc = fp ? h.acc - fp.acc : 0;
                return `
                  <div class="rv-card p-4 space-y-3">
                    <div class="flex items-center justify-between">
                      <span class="text-sm font-bold text-slate-900">${escapeHtml(h.name)}</span>
                      <span class="rv-pill-neutral font-mono">${h.pts} unseen pts</span>
                    </div>
                    <div class="flex items-baseline gap-2">
                      <span class="text-2xl font-bold font-mono text-emerald-700">${h.acc.toFixed(2)}%</span>
                      ${fp ? formatDelta(dAcc, '%') : ''}
                    </div>
                    <div class="space-y-1.5 text-xs pt-2 border-t border-slate-100">
                      <div class="flex justify-between"><span class="text-slate-500">Healthy Recall</span><span class="font-mono font-semibold text-emerald-700">${h.healthy.toFixed(1)}%</span></div>
                      <div class="flex justify-between"><span class="text-slate-500">COPD Recall</span><span class="font-mono font-semibold ${h.copd < 30 ? 'text-red-600' : 'text-emerald-700'}">${h.copd.toFixed(1)}%</span></div>
                      <div class="flex justify-between"><span class="text-slate-500">Pneumonia Recall</span><span class="font-mono font-semibold ${h.pneumonia < 40 ? 'text-red-600' : 'text-emerald-700'}">${h.pneumonia.toFixed(1)}%</span></div>
                    </div>
                  </div>
                `;
              })
              .join('')}
          </div>
        </section>
      `;
    }
  }

  els.viewRoot.innerHTML = `
    <!-- Research Question Header -->
    <section class="rv-card p-5 space-y-1.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="rv-pill-green font-mono">${escapeHtml(comp.scope)}</span>
        <span class="text-xs text-slate-500">Green Cell = Best / Above Target · Red Cell = Weakest / Below Target</span>
      </div>
      <h2 class="text-xl font-bold text-slate-900 pt-1">${escapeHtml(comp.title)}</h2>
      ${comp.question ? `<p class="text-sm text-slate-600"><strong>Question Answered:</strong> ${escapeHtml(comp.question)}</p>` : ''}
    </section>

    <!-- Main Green/Red Comparison Table (Put Front and Center!) -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <h3 class="text-sm font-bold text-slate-900">Side-by-Side Comparison Table (Click Any Row for Full Deep Dive)</h3>
        <div class="flex items-center gap-2 text-[11px]">
          <span class="rv-pill-green">Green = Best / Pass</span>
          <span class="rv-pill-red">Red = Weakest / Fail</span>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">Model Size</th>
              <th class="num">Laptop Speed</th>
              <th class="num">Accuracy</th>
              <th class="num">Balanced Score (F1)</th>
              <th class="num">Ranking (AUROC)</th>
              ${comp.use_3fold_subset ? '<th class="num">Fold 2 Stability</th>' : showEceCol ? '<th class="num">Confidence Error (ECE)</th>' : '<th class="num">Pneumonia Caught</th>'}
            </tr>
          </thead>
          <tbody>
            ${rows
              .map((r) => {
                const isWin = r.id === comp.winner_id;
                return `
                  <tr class="${isWin ? 'is-winner' : ''} cursor-pointer" data-open-model="${r.id}">
                    <td class="max-w-sm">
                      <div class="flex flex-wrap items-center gap-1.5">
                        <span class="font-bold text-slate-900">${escapeHtml(r.label)}</span>
                        ${isWin ? '<span class="rv-pill-green text-[10px]">WINNER</span>' : ''}
                      </div>
                      ${r.role ? `<div class="text-[11.5px] text-slate-500 mt-0.5 leading-snug">${escapeHtml(r.role)}</div>` : ''}
                    </td>
                    <td class="num">${metricCell(r.disk_mb, `${r.disk_mb} MB`, { best: bestDisk, worst: worstDisk, lowerIsBetter: true, forceGood: r.disk_mb <= 1.0, forceBad: r.disk_mb > 10.0 })}</td>
                    <td class="num">${metricCell(r.cpu_ms, r.cpu_ms > 1000 ? '>1,500 ms' : `${r.cpu_ms} ms`, { best: bestCpu, worst: worstCpu, lowerIsBetter: true, forceBad: r.cpu_ms > 500 })}</td>
                    <td class="num">${metricCell(r.acc, `${r.acc.toFixed(2)}%`, { best: bestAcc, worst: worstAcc })}</td>
                    <td class="num">${metricCell(r.f1, r.f1.toFixed(4), { best: bestF1, worst: worstF1 })}</td>
                    <td class="num">${metricCell(r.auroc, r.auroc.toFixed(4), { best: bestAuc, worst: worstAuc })}</td>
                    ${
                      comp.use_3fold_subset
                        ? `<td class="num">${metricCell(r.fold2_acc, `${r.fold2_acc.toFixed(1)}%`, { forceGood: r.fold2_acc >= 80, forceBad: r.fold2_acc < 65 })}</td>`
                        : showEceCol
                        ? `<td class="num">${metricCell(r.ece, r.ece !== null ? r.ece.toFixed(4) : '—', { best: bestEce, worst: worstEce, lowerIsBetter: true })}</td>`
                        : `<td class="num">${metricCell(r.pneu, r.pneu !== null ? `${r.pneu.toFixed(1)}%` : '—', { forceGood: r.pneu !== null && r.pneu >= 52, forceBad: r.pneu !== null && r.pneu < 45 })}</td>`
                    }
                  </tr>
                `;
              })
              .join('')}
          </tbody>
        </table>
      </div>
    </section>

    <!-- Prominent FINAL VERDICT Box + 3 Key Highlights -->
    <section class="rv-verdict-box p-6 space-y-4">
      <div class="flex items-center gap-2">
        <span class="rv-pill-green">FINAL VERDICT</span>
        <span class="text-xs font-semibold text-emerald-800">Plain-English Takeaway for Examiners &amp; Readers</span>
      </div>
      <p class="text-sm text-slate-800 leading-relaxed font-medium">${escapeHtml(comp.verdict)}</p>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-3.5 pt-1">
        ${(comp.highlights || [])
          .map(
            (h) => `
            <div class="${h.tone === 'green' ? 'rv-card-green' : 'rv-card-red'} p-4">
              <div class="rv-eyebrow ${h.tone === 'green' ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(h.label)}</div>
              <div class="text-xl font-bold font-mono ${h.tone === 'green' ? 'text-emerald-800' : 'text-red-800'} mt-1">${escapeHtml(h.value)}</div>
              <div class="text-xs ${h.tone === 'green' ? 'text-emerald-700' : 'text-red-700'} mt-1 leading-snug">${escapeHtml(h.detail)}</div>
            </div>
          `
          )
          .join('')}
      </div>
    </section>

    ${hospitalSection}

    <!-- Visual Charts: Macro-F1 & CPU Speed -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-bold text-slate-900">Macro-F1 Visual Comparison</h3>
          <span class="rv-pill-green">Green = Best · Red = Weakest</span>
        </div>
        ${renderHorizontalBarChart(
          rows.map((r) => ({
            label: r.label,
            value: r.f1,
            display: r.f1.toFixed(4),
            tone: r.f1 >= bestF1 - 0.001 ? 'green' : r.f1 <= worstF1 + 0.01 ? 'red' : 'neutral',
          })),
          { maxValue: Math.max(0.9, bestF1 + 0.05) }
        )}
      </section>

      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-bold text-slate-900">CPU Speed (ms per 5s Clip · Lower = Better)</h3>
          <span class="rv-pill-neutral font-mono">Budget &lt; 500 ms</span>
        </div>
        ${renderHorizontalBarChart(
          rows.map((r) => ({
            label: r.label,
            sub: `${r.disk_mb} MB`,
            value: Math.min(r.cpu_ms, 600),
            display: r.cpu_ms > 1000 ? '>1,500 ms (FAIL)' : `${r.cpu_ms} ms`,
            tone: r.cpu_ms <= 50 ? 'green' : r.cpu_ms >= 90 ? 'red' : 'neutral',
          })),
          { maxValue: Math.max(120, Math.min(600, Math.max(...rows.map((r) => r.cpu_ms)))) }
        )}
      </section>
    </div>
  `;

  document.querySelectorAll('[data-open-model]').forEach((r) => r.addEventListener('click', () => navigateTo(`model:${r.dataset.openModel}`)));
}

/* ============================================================================
   VIEW 4: CUSTOM HEAD-TO-HEAD COMPARISON (MODEL A vs MODEL B + AUTO VERDICT)
   ============================================================================ */
async function renderCustomCompare() {
  const { models } = state.overview;
  els.topHeaderTitle.textContent = 'Custom Side-by-Side Comparison (Model A vs. Model B)';
  els.topHeaderBadge.textContent = 'Green = A Better · Red = A Worse';
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  const [detailA, detailB] = await Promise.all([getModelDetail(state.customA), getModelDetail(state.customB)]);
  const a = detailA.model;
  const b = detailB.model;

  const optsHtml = (selected) =>
    models
      .map(
        (m) =>
          `<option value="${m.id}" ${m.id === selected ? 'selected' : ''}>[${m.category === 'core' ? 'Final Pipeline' : 'Comparison'}] ${escapeHtml(m.short_name)} (${m.classes || 3}-Class · ${m.folds_evaluated}F · F1=${m.macro_f1.toFixed(3)})</option>`
      )
      .join('');

  const f1Diff = a.macro_f1 - b.macro_f1;
  const accDiff = a.accuracy - b.accuracy;
  const winnerName = f1Diff >= 0 ? a.short_name : b.short_name;

  els.viewRoot.innerHTML = `
    <section class="rv-card p-5 space-y-3">
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label class="rv-eyebrow text-emerald-700 block mb-1.5">Model A (Primary)</label>
          <select id="selectModelA" class="w-full h-10 px-3 rounded-lg border border-emerald-300 bg-emerald-50/40 text-sm font-semibold text-slate-900">
            ${optsHtml(state.customA)}
          </select>
          <p class="text-xs text-slate-500 mt-1.5">${escapeHtml(a.plain_role || '')}</p>
        </div>
        <div>
          <label class="rv-eyebrow text-red-700 block mb-1.5">Model B (Baseline / Alternative)</label>
          <select id="selectModelB" class="w-full h-10 px-3 rounded-lg border border-red-300 bg-red-50/40 text-sm font-semibold text-slate-900">
            ${optsHtml(state.customB)}
          </select>
          <p class="text-xs text-slate-500 mt-1.5">${escapeHtml(b.plain_role || '')}</p>
        </div>
      </div>
      ${
        a.patients !== b.patients || (a.classes || 3) !== (b.classes || 3)
          ? `<div class="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3.5 py-2.5">
              <strong>Fairness Note:</strong> Model A was evaluated on <strong>${a.classes || 3} classes / ${a.patients} patients (${a.folds_evaluated} folds)</strong> while Model B was evaluated on <strong>${b.classes || 3} classes / ${b.patients} patients (${b.folds_evaluated} folds)</strong>. For exact same-patient subsets, use our 6 Curated Comparisons in the left sidebar.
            </div>`
          : ''
      }
    </section>

    <!-- Auto Verdict Banner -->
    <section class="rv-verdict-box p-5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="rv-pill-green">HEAD-TO-HEAD VERDICT</span>
        <span class="text-xs font-mono text-slate-600">Winner on Macro-F1: <strong class="text-emerald-700">${escapeHtml(winnerName)}</strong></span>
      </div>
      <p class="text-sm text-slate-800 mt-2 leading-relaxed">
        <strong>${escapeHtml(a.short_name)}</strong> scores <strong>${accDiff >= 0 ? '+' : ''}${accDiff.toFixed(2)}%</strong> Accuracy and <strong>${f1Diff >= 0 ? '+' : ''}${f1Diff.toFixed(4)}</strong> Macro-F1 compared to <strong>${escapeHtml(b.short_name)}</strong> (${a.disk_mb} MB vs ${b.disk_mb} MB on disk; ${a.cpu_ms > 1000 ? '>1,500' : a.cpu_ms} ms vs ${b.cpu_ms > 1000 ? '>1,500' : b.cpu_ms} ms CPU).
      </p>
    </section>

    <!-- Delta Table -->
    <section class="rv-card p-5">
      <h3 class="text-sm font-bold text-slate-900 mb-3">Metric-by-Metric Comparison (Green = Model A Better · Red = Model A Worse)</h3>
      <div class="overflow-x-auto">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th class="num">Model A · ${escapeHtml(a.short_name)}</th>
              <th class="num">Model B · ${escapeHtml(b.short_name)}</th>
              <th class="center">Difference (A − B)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="font-semibold">Accuracy (Higher = Better)</td>
              <td class="num font-mono font-bold">${a.accuracy.toFixed(2)}%</td>
              <td class="num font-mono">${b.accuracy.toFixed(2)}%</td>
              <td class="center">${formatDelta(a.accuracy - b.accuracy, '%')}</td>
            </tr>
            <tr>
              <td class="font-semibold">Macro-F1 (Main Balanced Score · Higher = Better)</td>
              <td class="num font-mono font-bold">${a.macro_f1.toFixed(4)}</td>
              <td class="num font-mono">${b.macro_f1.toFixed(4)}</td>
              <td class="center">${formatDelta(a.macro_f1 - b.macro_f1, '')}</td>
            </tr>
            <tr>
              <td class="font-semibold">AUROC (Ranking Quality · Higher = Better)</td>
              <td class="num font-mono font-bold">${a.auroc.toFixed(4)}</td>
              <td class="num font-mono">${b.auroc.toFixed(4)}</td>
              <td class="center">${formatDelta(a.auroc - b.auroc, '')}</td>
            </tr>
            <tr>
              <td class="font-semibold">Pneumonia Recall (Higher = Better)</td>
              <td class="num font-mono font-bold">${a.pneu_sens.toFixed(1)}%</td>
              <td class="num font-mono">${b.pneu_sens.toFixed(1)}%</td>
              <td class="center">${formatDelta(a.pneu_sens - b.pneu_sens, '%')}</td>
            </tr>
            <tr>
              <td class="font-semibold">Disk Size (Lower = Better)</td>
              <td class="num font-mono font-bold">${a.disk_mb} MB</td>
              <td class="num font-mono">${b.disk_mb} MB</td>
              <td class="center">${formatDelta(a.disk_mb - b.disk_mb, ' MB', true)}</td>
            </tr>
            <tr>
              <td class="font-semibold">CPU Speed (Lower = Better)</td>
              <td class="num font-mono font-bold">${a.cpu_ms > 1000 ? '>1,500' : a.cpu_ms} ms</td>
              <td class="num font-mono">${b.cpu_ms > 1000 ? '>1,500' : b.cpu_ms} ms</td>
              <td class="center">${formatDelta(a.cpu_ms - b.cpu_ms, ' ms', true)}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <!-- Side-by-Side Confusion Matrices -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-3">
        <div class="rv-eyebrow text-emerald-700">Model A Confusion Matrix</div>
        <h3 class="text-sm font-bold text-slate-900">${escapeHtml(a.short_name)} (${a.patients} Unseen Pts)</h3>
        ${renderConfusionMatrix(a.confusion_matrix)}
      </section>
      <section class="rv-card p-5 space-y-3">
        <div class="rv-eyebrow text-red-700">Model B Confusion Matrix</div>
        <h3 class="text-sm font-bold text-slate-900">${escapeHtml(b.short_name)} (${b.patients} Unseen Pts)</h3>
        ${renderConfusionMatrix(b.confusion_matrix)}
      </section>
    </div>
  `;

  document.getElementById('selectModelA')?.addEventListener('change', (e) => {
    state.customA = e.target.value;
    renderCustomCompare();
  });
  document.getElementById('selectModelB')?.addEventListener('change', (e) => {
    state.customB = e.target.value;
    renderCustomCompare();
  });
}

/* ============================================================================
   VIEW 5: STANDALONE MODEL DEEP DIVE
   ============================================================================ */
async function renderModelDetail(modelId) {
  const detail = await getModelDetail(modelId);
  const { model: m, training_curves: tc, patients, plots } = detail;
  const nClasses = m.classes || (m.confusion_matrix?.length ?? 3);

  els.topHeaderTitle.textContent = m.short_name;
  els.topHeaderBadge.textContent = m.category === 'core' ? 'Our Final Pipeline' : 'Comparison Model';
  els.topHeaderBadge.className = `${m.category === 'core' ? 'rv-pill-green' : 'rv-pill-red'} hidden sm:inline-flex`;

  const foldKeys = tc.available ? Object.keys(tc.folds) : [];
  if (!state.selectedFold || !foldKeys.includes(state.selectedFold)) {
    state.selectedFold = foldKeys[0] || null;
  }
  const activeCurveRows = state.selectedFold ? tc.folds[state.selectedFold] : [];

  els.viewRoot.innerHTML = `
    <!-- Model Header & Plain-English Summary -->
    <section class="rv-card p-6 border-l-4" style="border-left-color: ${m.id === 'stage5b_ternary' ? '#16a34a' : m.category === 'comparison' ? '#dc2626' : '#0f172a'};">
      <div class="flex flex-wrap items-center gap-2 mb-2">
        <span class="${m.id === 'stage5b_ternary' ? 'rv-pill-green' : m.category === 'comparison' ? 'rv-pill-red' : 'rv-pill-neutral'}">${escapeHtml(m.badge)}</span>
        <span class="rv-pill-neutral font-mono">${escapeHtml(m.precision)}</span>
        <span class="rv-pill-neutral font-mono">${nClasses}-Class · ${m.folds_evaluated} Fold(s) · ${m.patients} Unseen Patients</span>
      </div>
      <h2 class="text-xl font-bold text-slate-900">${escapeHtml(m.name)}</h2>
      ${m.plain_role ? `<p class="mt-1.5 text-sm font-medium text-slate-800">${escapeHtml(m.plain_role)}</p>` : ''}
      <p class="mt-1.5 text-sm text-slate-600 leading-relaxed">${escapeHtml(m.summary_note)}</p>
      <div class="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-xs text-slate-500 font-mono">
        <span><strong>Front-End:</strong> ${escapeHtml(m.frontend)}</span>
        <span><strong>Backbone:</strong> ${escapeHtml(m.backbone)}</span>
      </div>

      <div class="grid grid-cols-2 md:grid-cols-6 gap-3 mt-5">
        <div class="${m.accuracy >= 75 ? 'rv-card-green' : m.accuracy < 60 ? 'rv-card-red' : 'rv-card'} p-3.5">
          <div class="rv-eyebrow">Accuracy</div>
          <div class="text-xl font-bold font-mono text-slate-900 mt-1">${m.accuracy.toFixed(2)}%</div>
        </div>
        <div class="${m.macro_f1 >= 0.65 ? 'rv-card-green' : 'rv-card-red'} p-3.5">
          <div class="rv-eyebrow ${m.macro_f1 >= 0.65 ? 'text-emerald-700' : 'text-red-700'}">Macro-F1</div>
          <div class="text-xl font-bold font-mono ${m.macro_f1 >= 0.65 ? 'text-emerald-800' : 'text-red-800'} mt-1">${m.macro_f1.toFixed(4)}</div>
        </div>
        <div class="rv-card p-3.5">
          <div class="rv-eyebrow">AUROC</div>
          <div class="text-xl font-bold font-mono text-slate-900 mt-1">${m.auroc.toFixed(4)}</div>
        </div>
        <div class="${m.pneu_sens >= 50 ? 'rv-card-green' : 'rv-card-red'} p-3.5">
          <div class="rv-eyebrow ${m.pneu_sens >= 50 ? 'text-emerald-700' : 'text-red-700'}">Pneu Recall</div>
          <div class="text-xl font-bold font-mono ${m.pneu_sens >= 50 ? 'text-emerald-800' : 'text-red-800'} mt-1">${m.pneu_sens.toFixed(1)}%</div>
        </div>
        <div class="${m.disk_mb <= 1.0 ? 'rv-card-green' : m.disk_mb > 10 ? 'rv-card-red' : 'rv-card'} p-3.5">
          <div class="rv-eyebrow">Disk Size</div>
          <div class="text-xl font-bold font-mono mt-1">${m.disk_mb} MB</div>
        </div>
        <div class="${m.cpu_ms <= 50 ? 'rv-card-green' : m.cpu_ms > 500 ? 'rv-card-red' : 'rv-card'} p-3.5">
          <div class="rv-eyebrow">CPU Speed</div>
          <div class="text-xl font-bold font-mono mt-1">${m.cpu_ms > 1000 ? '>1,500' : m.cpu_ms} ms</div>
        </div>
      </div>

      ${
        m.referral_gate
          ? `
        <div class="mt-4 p-4 rounded-xl bg-emerald-50 border border-emerald-200 flex flex-wrap items-center justify-between gap-3">
          <div class="text-xs text-emerald-900 leading-relaxed">
            <strong>Verified Confidence Honesty &amp; Safety Gate:</strong> 10-bin Expected Calibration Error (ECE) = <strong class="font-mono">${m.ece.toFixed(4)}</strong>. When confidence &lt; <strong>${Math.round(m.referral_gate.cutoff * 100)}%</strong>, the model outputs <code class="font-mono bg-white px-1.5 py-0.5 rounded border border-emerald-200">UNCERTAIN_REFER_TO_DOCTOR</code> (${m.referral_gate.referred_pts} ambiguous pts referred), lifting automated Accuracy to <strong>${m.referral_gate.acc}%</strong> and Macro-F1 to <strong>${m.referral_gate.macro_f1}</strong> on ${m.referral_gate.coverage}% of patients!
          </div>
          <span class="rv-pill-green shrink-0">ECE = ${m.ece.toFixed(4)}</span>
        </div>
      `
          : ''
      }
    </section>

    <!-- LIVE TRAIN vs VALIDATION EPOCH CURVES -->
    <section class="rv-card p-5 space-y-4">
      <div class="flex flex-wrap items-center justify-between gap-3">
        <div>
          <div class="rv-eyebrow">Live Parsed Training Log (${tc.available ? escapeHtml(tc.source_file) : 'No Epoch Log'})</div>
          <h3 class="text-base font-bold text-slate-900 mt-0.5">Train vs. Validation Curves Across Epochs</h3>
        </div>
        <div class="flex flex-wrap items-center gap-1.5" id="curveFoldTabs">
          ${foldKeys
            .map(
              (fk) => `<button type="button" data-curve-fold="${fk}" class="rv-tab-btn ${fk === state.selectedFold ? 'is-active' : ''}">${escapeHtml(fk.replace('_', ' ').toUpperCase())}</button>`
            )
            .join('')}
        </div>
      </div>

      ${
        tc.available
          ? `
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div class="p-4 rounded-xl border border-slate-200 bg-slate-50/50">
            <div class="text-xs font-bold text-slate-800 mb-2">Training Loss vs. Validation Loss</div>
            ${renderEpochLineChart(activeCurveRows, {
              seriesAKey: 'tr_loss',
              seriesALabel: 'Train Loss',
              seriesAColor: '#16a34a',
              seriesBKey: 'va_loss',
              seriesBLabel: 'Validation Loss',
              seriesBColor: '#dc2626',
            })}
          </div>
          <div class="p-4 rounded-xl border border-slate-200 bg-slate-50/50">
            <div class="text-xs font-bold text-slate-800 mb-2">Validation Macro-F1 vs. Validation AUROC</div>
            ${renderEpochLineChart(activeCurveRows, {
              seriesAKey: 'val_f1',
              seriesALabel: 'Val Macro-F1',
              seriesAColor: '#16a34a',
              seriesBKey: 'val_auroc',
              seriesBLabel: 'Val AUROC',
              seriesBColor: '#0f172a',
              yMin: 0,
              yMax: 1,
              highlightBestBy: 'score',
            })}
          </div>
        </div>
      `
          : '<div class="text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-xl p-5">This stage did not save an epoch-by-epoch training log (e.g., Post-Training Quantization requires 0 training epochs). See saved plots and test metrics below.</div>'
      }
    </section>

    <!-- UNSEEN TEST CONFUSION MATRIX + PER-CLASS CLINICAL TABLE -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-3">
        <div class="rv-eyebrow">Unseen Test Set (${m.patients} Patients)</div>
        <h3 class="text-base font-bold text-slate-900">${nClasses}×${nClasses} Confusion Matrix</h3>
        ${renderConfusionMatrix(m.confusion_matrix)}
      </section>

      <section class="rv-card p-5 space-y-4">
        <div class="rv-eyebrow">Clinical Safety Breakdown</div>
        <h3 class="text-base font-bold text-slate-900">Per-Class Sensitivity, Specificity, Precision &amp; F1</h3>
        <div class="overflow-x-auto">
          <table class="rv-table">
            <thead>
              <tr>
                <th>Class</th>
                <th class="num">Sensitivity</th>
                <th class="num">Specificity</th>
                <th class="num">Precision</th>
                <th class="num">Class F1</th>
              </tr>
            </thead>
            <tbody>
              ${(m.per_class || [])
                .map(
                  (c) => `
                  <tr>
                    <td class="font-bold text-slate-900">${escapeHtml(c.name)}</td>
                    <td class="num font-mono font-semibold ${c.sens >= 70 ? 'text-emerald-700' : c.sens < 50 ? 'text-red-600' : ''}">${c.sens.toFixed(2)}%</td>
                    <td class="num font-mono">${c.spec.toFixed(2)}%</td>
                    <td class="num font-mono">${c.prec.toFixed(2)}%</td>
                    <td class="num font-mono font-bold ${c.f1 >= 0.70 ? 'text-emerald-700' : c.f1 < 0.45 ? 'text-red-600' : ''}">${c.f1.toFixed(4)}</td>
                  </tr>
                `
                )
                .join('')}
            </tbody>
          </table>
        </div>

        ${
          m.per_fold && m.per_fold.length > 1
            ? `
          <div class="pt-3 border-t border-slate-200 space-y-3">
            <div class="flex items-center justify-between">
              <div class="text-xs font-bold text-slate-800">Per-Fold Unseen Test Breakdown</div>
              <div class="flex gap-1">
                ${['acc', 'f1', 'auroc', 'pneu']
                  .map(
                    (k) => `<button type="button" data-fold-metric="${k}" class="rv-tab-btn text-[11px] ${state.foldMetric === k ? 'is-active' : ''}">${k.toUpperCase()}</button>`
                  )
                  .join('')}
              </div>
            </div>
            ${renderPerFoldChart(m.per_fold, state.foldMetric)}
          </div>
        `
            : ''
        }
      </section>
    </div>

    <!-- SAVED REAL PNG PLOTS FROM OUTPUT FOLDER -->
    ${
      plots && plots.length
        ? `
      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <div>
            <div class="rv-eyebrow">Directly Served From Verified Output Folder</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">Saved Run Plots (${plots.length} PNGs · Click to Zoom)</h3>
          </div>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          ${plots
            .map(
              (p) => `
              <button type="button" data-zoom-url="${p.url}" data-zoom-title="${escapeHtml(p.label)}" class="rv-card p-3 text-left hover:border-emerald-400 transition-all cursor-pointer group">
                <div class="aspect-[4/3] bg-slate-50 rounded-lg overflow-hidden border border-slate-100 flex items-center justify-center">
                  <img src="${p.url}" alt="${escapeHtml(p.label)}" class="w-full h-full object-contain group-hover:scale-[1.02] transition-transform" loading="lazy" />
                </div>
                <div class="mt-2.5 text-xs font-semibold text-slate-800 truncate">${escapeHtml(p.label)}</div>
                <div class="text-[10.5px] font-mono text-slate-400 truncate">${escapeHtml(p.filename)}</div>
              </button>
            `
            )
            .join('')}
        </div>
      </section>
    `
        : ''
    }

    <!-- LIVE UNSEEN PATIENT CONFIDENCE EXPLORER (IF CSV AVAILABLE) -->
    ${patients.available ? renderPatientExplorerSection(patients) : ''}
  `;

  document.querySelectorAll('[data-curve-fold]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedFold = btn.dataset.curveFold;
      renderModelDetail(modelId);
    });
  });

  document.querySelectorAll('[data-fold-metric]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.foldMetric = btn.dataset.foldMetric;
      renderModelDetail(modelId);
    });
  });

  document.querySelectorAll('[data-zoom-url]').forEach((btn) => {
    btn.addEventListener('click', () => openLightbox(btn.dataset.zoomUrl, btn.dataset.zoomTitle));
  });

  if (patients.available) {
    ['ptFilterHospital', 'ptFilterClass', 'ptFilterStatus'].forEach((id) => {
      document.getElementById(id)?.addEventListener('change', () => {
        state.patientFilterHospital = document.getElementById('ptFilterHospital').value;
        state.patientFilterClass = document.getElementById('ptFilterClass').value;
        state.patientFilterStatus = document.getElementById('ptFilterStatus').value;
        const tbody = document.getElementById('patientRowsBody');
        const countEl = document.getElementById('patientFilterCount');
        if (tbody && countEl) {
          const filtered = filterPatients(patients.rows);
          countEl.textContent = `${filtered.length} / ${patients.total} patients`;
          tbody.innerHTML = renderPatientTableRows(filtered);
        }
      });
    });
  }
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
    return '<tr><td colspan="7" class="text-center text-slate-400 py-6">No patients match the selected filters.</td></tr>';
  }
  return rows
    .slice(0, 200)
    .map(
      (r) => `
      <tr>
        <td class="font-mono text-xs font-semibold text-slate-800">${escapeHtml(r.patient_id)}</td>
        <td class="text-xs text-slate-600">${escapeHtml(r.hospital)}</td>
        <td class="font-mono text-xs text-slate-500">${escapeHtml(r.fold)}</td>
        <td class="text-xs font-semibold">${escapeHtml(r.true_name)}</td>
        <td class="text-xs font-semibold ${r.correct ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(r.pred_name)}</td>
        <td class="font-mono text-[11px] text-slate-600">
          H:${r.prob_healthy.toFixed(0)}% · C:${r.prob_copd.toFixed(0)}% · P:${r.prob_pneumonia.toFixed(0)}%
          <span class="ml-1.5 font-bold ${r.confidence >= 65 ? 'text-slate-900' : 'text-red-600'}">(${r.confidence.toFixed(0)}%)</span>
        </td>
        <td class="center"><span class="${r.correct ? 'rv-pill-green' : 'rv-pill-red'}">${r.correct ? 'CORRECT' : 'ERROR'}</span></td>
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
          <div class="rv-eyebrow">Live Patient-Level Softmax Confidence Audit (${escapeHtml(patients.source_file)})</div>
          <h3 class="text-base font-bold text-slate-900 mt-0.5">Unseen Patient Predictions &amp; Confidence Explorer</h3>
        </div>
        <div class="flex flex-wrap items-center gap-2 text-xs">
          <select id="ptFilterHospital" class="h-8 px-2.5 rounded-lg border border-slate-200 bg-white text-slate-700">
            <option value="all">All Hospitals</option>
            ${hospitals.map((h) => `<option value="${escapeHtml(h)}" ${state.patientFilterHospital === h ? 'selected' : ''}>${escapeHtml(h)}</option>`).join('')}
          </select>
          <select id="ptFilterClass" class="h-8 px-2.5 rounded-lg border border-slate-200 bg-white text-slate-700">
            <option value="all">All Classes</option>
            ${classes.map((c) => `<option value="${escapeHtml(c)}" ${state.patientFilterClass === c ? 'selected' : ''}>${escapeHtml(c)}</option>`).join('')}
          </select>
          <select id="ptFilterStatus" class="h-8 px-2.5 rounded-lg border border-slate-200 bg-white text-slate-700">
            <option value="all" ${state.patientFilterStatus === 'all' ? 'selected' : ''}>Correct &amp; Errors</option>
            <option value="correct" ${state.patientFilterStatus === 'correct' ? 'selected' : ''}>Correct Only (Green)</option>
            <option value="wrong" ${state.patientFilterStatus === 'wrong' ? 'selected' : ''}>Errors Only (Red)</option>
          </select>
          <span id="patientFilterCount" class="font-mono text-slate-500 pl-1">${filtered.length} / ${patients.total} patients</span>
        </div>
      </div>
      <div class="overflow-x-auto max-h-[420px] overflow-y-auto border border-slate-200 rounded-xl">
        <table class="rv-table">
          <thead class="sticky top-0 z-10">
            <tr>
              <th>Patient ID</th>
              <th>Hospital</th>
              <th>Fold</th>
              <th>True Class</th>
              <th>Predicted</th>
              <th>Softmax Confidence</th>
              <th class="center">Audit</th>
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
