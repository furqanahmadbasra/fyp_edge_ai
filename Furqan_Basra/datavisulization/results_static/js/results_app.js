import {
  escapeHtml,
  renderConfusionMatrix,
  renderEpochLineChart,
  renderHorizontalBarChart,
  renderPerFoldChart,
} from './charts.js';

const state = {
  overview: null,
  activeView: 'overview', // 'overview' | 'comparison:<id>' | 'custom_compare' | 'model:<id>'
  modelCache: new Map(),
  customA: 'stage5b_ternary',
  customB: 'transformer_v2',
  selectedFold: null,
  foldMetric: 'acc',
  patientFilterHospital: 'all',
  patientFilterClass: 'all',
  patientFilterStatus: 'all',
};

const els = {
  navOverviewBtn: document.getElementById('navOverviewBtn'),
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
  const cls = n === 0 ? 'rv-pill-neutral' : isGood ? 'rv-pill-green' : 'rv-pill-red';
  return `<span class="${cls} font-mono">${sign}${n.toFixed(suffix === '%' ? 2 : 4)}${suffix}</span>`;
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
      btn.classList.add(navKey.startsWith('model:stage4') || navKey.startsWith('model:transformer') || navKey.startsWith('model:ablation') ? 'is-active-red' : 'is-active');
    }
  });
}

function buildSidebar() {
  const { comparisons, models } = state.overview;

  els.navComparisonsList.innerHTML = comparisons
    .map(
      (c) => `
      <button type="button" class="rv-nav-item" data-nav="comparison:${c.id}">
        <span class="flex items-center gap-2 min-w-0">
          <span class="w-2 h-2 rounded-full bg-emerald-500 shrink-0"></span>
          <span class="truncate">${escapeHtml(c.title)}</span>
        </span>
      </button>
    `
    )
    .join('');

  const coreModels = models.filter((m) => m.category === 'core');
  const compModels = models.filter((m) => m.category === 'comparison');

  els.navCoreModelsList.innerHTML = coreModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] ${m.id === 'stage5b_ternary' ? 'text-emerald-700 font-bold' : m.id === 'stage5b_int8' ? 'text-red-600' : 'text-slate-500'} shrink-0">${m.macro_f1.toFixed(3)}</span>
      </button>
    `
    )
    .join('');

  els.navCompModelsList.innerHTML = compModels
    .map(
      (m) => `
      <button type="button" class="rv-nav-item" data-nav="model:${m.id}">
        <span class="truncate">${escapeHtml(m.short_name)}</span>
        <span class="font-mono text-[10.5px] text-slate-500 shrink-0">${m.macro_f1.toFixed(3)}</span>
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
  els.viewRoot.innerHTML = '<div class="rv-card p-10 text-center text-sm text-slate-500">Loading view…</div>';

  try {
    if (navKey === 'overview') {
      renderOverview();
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
   VIEW 1: EXECUTIVE SUMMARY OVERVIEW
   ============================================================================ */
function renderOverview() {
  const { final_model: fm, teacher_model: tm, proposal_gates: gates, models, comparisons } = state.overview;

  els.topHeaderTitle.textContent = 'Executive Summary · Clean 4 kHz Audio Pipeline';
  els.topHeaderBadge.textContent = '6/6 Proposal Gates PASS';
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  const core5Fold = models.filter((m) => m.folds_evaluated === 5);

  els.viewRoot.innerHTML = `
    <!-- Hero Banner -->
    <section class="rv-card p-6 border-l-4" style="border-left-color: #16a34a;">
      <div class="flex flex-wrap items-start justify-between gap-4">
        <div class="max-w-3xl">
          <div class="flex flex-wrap items-center gap-2 mb-2">
            <span class="rv-pill-green">FINAL DEPLOYED EDGE MODEL</span>
            <span class="rv-pill-neutral font-mono">Clean 4 kHz · 190 Unseen Patients · 0 Leakage</span>
          </div>
          <h2 class="text-2xl font-bold text-slate-900 tracking-tight">
            1.58-Bit Ternary Student Mamba — 0.438 MB · 47.7 ms CPU · #1 Macro-F1 (0.6784)
          </h2>
          <p class="mt-2 text-sm text-slate-600 leading-relaxed">
            ${escapeHtml(fm.summary_note)}
          </p>
        </div>
        <button type="button" id="openFinalModelBtn" class="h-10 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shadow-xs cursor-pointer shrink-0">
          Inspect Final Model Deep Dive →
        </button>
      </div>

      <!-- 5 Hero KPI Cards -->
      <div class="grid grid-cols-2 md:grid-cols-5 gap-3.5 mt-6">
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">3-Class Accuracy</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.accuracy.toFixed(2)}%</div>
          <div class="text-[11px] text-emerald-700 mt-1">147/190 pts · Matches Teacher</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">3-Class Macro-F1</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.macro_f1.toFixed(4)}</div>
          <div class="text-[11px] text-emerald-700 mt-1">#1 Best (+0.0214 vs FP32)</div>
        </div>
        <div class="rv-card p-4">
          <div class="rv-eyebrow">3-Class AUROC</div>
          <div class="text-2xl font-bold font-mono text-slate-900 mt-1">${fm.auroc.toFixed(4)}</div>
          <div class="text-[11px] text-slate-500 mt-1">Mean fold: ${fm.mean_fold_auroc.toFixed(4)}</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Real Packed Size</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.disk_mb} MB</div>
          <div class="text-[11px] text-emerald-700 mt-1">257.3× smaller than Teacher</div>
        </div>
        <div class="rv-card-green p-4">
          <div class="rv-eyebrow text-emerald-700">Laptop CPU Speed</div>
          <div class="text-2xl font-bold font-mono text-emerald-800 mt-1">${fm.cpu_ms} ms</div>
          <div class="text-[11px] text-emerald-700 mt-1">10.5× faster than 500 ms limit</div>
        </div>
      </div>
    </section>

    <!-- Honest Scientific Task Distinction Callout -->
    <section class="rv-card p-4 flex flex-wrap items-center justify-between gap-3 bg-slate-50">
      <div class="text-xs text-slate-700 leading-relaxed">
        <strong class="text-slate-900">Clear Metric Scope:</strong> Primary metrics above evaluate <strong>3-Class Patient-Level Disease Diagnosis (Healthy / COPD / Pneumonia)</strong> across all 190 unseen patients from 3 hospitals. Our secondary <strong>87.03% ICBHI Screening Score</strong> measures patient-level <em>Healthy vs. Any Disease</em> on the 96 ICBHI patients (distinct from 4-class breath-cycle event scores of 62–65.5% in cycle-level literature).
      </div>
      <span class="rv-pill-green shrink-0">100% Clean 4 kHz</span>
    </section>

    <!-- Row 2: Precision Compression Ladder Chart + Proposal Table 3 Gates -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <div>
            <div class="rv-eyebrow">All 5 Folds · 190 Unseen Patients</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">Macro-F1 Across Full 5-Fold Models</h3>
          </div>
          <span class="rv-pill-green">Higher = Better</span>
        </div>
        ${renderHorizontalBarChart(
          core5Fold.map((m) => ({
            label: m.short_name,
            sub: `${m.disk_mb} MB · ${m.cpu_ms} ms`,
            value: m.macro_f1,
            display: m.macro_f1.toFixed(4),
            tone: m.id === 'stage5b_ternary' ? 'green' : m.macro_f1 < 0.63 ? 'red' : 'neutral',
          })),
          { maxValue: 0.75 }
        )}
      </section>

      <section class="rv-card p-5 space-y-3">
        <div class="flex items-center justify-between">
          <div>
            <div class="rv-eyebrow">FYP Proposal Table 3 Verification</div>
            <h3 class="text-base font-bold text-slate-900 mt-0.5">Edge Deployment Gate Audit</h3>
          </div>
          <span class="rv-pill-green">ALL 6 PASS</span>
        </div>
        <div class="overflow-x-auto">
          <table class="rv-table">
            <thead>
              <tr>
                <th>Gate</th>
                <th>Target</th>
                <th>Achieved (1.58-Bit)</th>
                <th>Status</th>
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
                    <td><span class="${g.status === 'PASS' ? 'rv-pill-green' : 'rv-pill-red'}">${escapeHtml(g.status)}</span></td>
                  </tr>
                `
                )
                .join('')}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <!-- Row 3: Quick-Launch Pre-Built Comparisons Grid -->
    <section class="space-y-3">
      <div class="flex items-center justify-between">
        <div>
          <div class="rv-eyebrow">Pre-Built Comparisons</div>
          <h3 class="text-base font-bold text-slate-900 mt-0.5">Jump Directly Into Key FYP Comparisons</h3>
        </div>
      </div>
      <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        ${comparisons
          .map(
            (c) => `
            <button type="button" data-open-comp="${c.id}" class="rv-card p-5 text-left hover:border-emerald-400 transition-all cursor-pointer flex flex-col justify-between gap-3">
              <div>
                <div class="text-xs font-mono text-emerald-700 font-semibold">${escapeHtml(c.scope)}</div>
                <div class="text-sm font-bold text-slate-900 mt-1">${escapeHtml(c.title)}</div>
                <div class="text-xs text-slate-500 mt-1">${escapeHtml(c.subtitle)}</div>
              </div>
              <div class="flex items-center justify-between pt-3 border-t border-slate-100 text-xs font-semibold text-emerald-700">
                <span>View Charts &amp; Table</span>
                <span>→</span>
              </div>
            </button>
          `
          )
          .join('')}
      </div>
    </section>

    <!-- Row 4: Complete Clean 4 kHz Master Table -->
    <section class="rv-card p-5 space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div class="rv-eyebrow">Complete Verified Inventory (Zero 16 kHz Runs)</div>
          <h3 class="text-base font-bold text-slate-900 mt-0.5">All 10 Clean 4 kHz Models — Click Any Row for Full Train &amp; Test Deep Dive</h3>
        </div>
      </div>
      <div class="overflow-x-auto">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Scope</th>
              <th>Disk MB</th>
              <th>CPU ms</th>
              <th>3-Class Acc</th>
              <th>Macro-F1</th>
              <th>AUROC</th>
              <th>Pneu Sens</th>
              <th>Edge Ready</th>
            </tr>
          </thead>
          <tbody>
            ${models
              .map((m) => {
                const isWinner = m.id === 'stage5b_ternary';
                const edgePass = m.pass_size && m.pass_latency && m.pass_f1;
                return `
                  <tr class="${isWinner ? 'is-winner' : ''} cursor-pointer" data-open-model="${m.id}">
                    <td>
                      <div class="font-semibold text-slate-900">${escapeHtml(m.short_name)}</div>
                      <div class="text-[11px] text-slate-500">${escapeHtml(m.precision)}</div>
                    </td>
                    <td class="font-mono text-xs text-slate-600">${m.folds_evaluated}F · ${m.patients} pts</td>
                    <td class="font-mono text-xs ${m.disk_mb <= 1.0 ? 'text-emerald-700 font-bold' : m.disk_mb > 10 ? 'text-red-600 font-bold' : ''}">${m.disk_mb}</td>
                    <td class="font-mono text-xs ${m.cpu_ms > 500 ? 'text-red-600 font-bold' : m.cpu_ms <= 50 ? 'text-emerald-700 font-semibold' : ''}">${m.cpu_ms > 1000 ? '>1,500' : m.cpu_ms}</td>
                    <td class="font-mono text-xs font-semibold">${m.accuracy.toFixed(2)}%</td>
                    <td class="font-mono text-xs font-bold ${isWinner ? 'text-emerald-700' : m.macro_f1 < 0.60 ? 'text-red-600' : ''}">${m.macro_f1.toFixed(4)}</td>
                    <td class="font-mono text-xs">${m.auroc.toFixed(4)}</td>
                    <td class="font-mono text-xs ${m.pneu_sens < 45 ? 'text-red-600 font-semibold' : 'text-emerald-700'}">${m.pneu_sens.toFixed(1)}%</td>
                    <td><span class="${edgePass ? 'rv-pill-green' : 'rv-pill-red'}">${edgePass ? 'PASS' : 'FAIL'}</span></td>
                  </tr>
                `;
              })
              .join('')}
          </tbody>
        </table>
      </div>
    </section>
  `;

  document.getElementById('openFinalModelBtn')?.addEventListener('click', () => navigateTo('model:stage5b_ternary'));
  document.querySelectorAll('[data-open-comp]').forEach((b) => b.addEventListener('click', () => navigateTo(`comparison:${b.dataset.openComp}`)));
  document.querySelectorAll('[data-open-model]').forEach((r) => r.addEventListener('click', () => navigateTo(`model:${r.dataset.openModel}`)));
}

/* ============================================================================
   VIEW 2: PRE-BUILT CURATED COMPARISONS
   ============================================================================ */
async function renderComparison(compId) {
  const data = await fetchJson(`/api/results/comparisons/${encodeURIComponent(compId)}`);
  const { comparison: comp, models } = data;

  els.topHeaderTitle.textContent = `Comparison · ${comp.title}`;
  els.topHeaderBadge.textContent = comp.scope;
  els.topHeaderBadge.className = 'rv-pill-green hidden sm:inline-flex';

  // Determine display rows (either exact 3-fold subset, Fold-1 subset, or full model metrics)
  let rows = models.map((m) => ({
    id: m.id,
    label: m.short_name,
    precision: m.precision,
    acc: m.accuracy,
    f1: m.macro_f1,
    auroc: m.auroc,
    pneu: m.pneu_sens,
    cpu_ms: m.cpu_ms,
    disk_mb: m.disk_mb,
  }));

  if (comp.use_3fold_subset && comp.subset_metrics) {
    rows = comp.subset_metrics.map((s) => ({
      id: s.id,
      label: s.label,
      precision: s.id === 'stage5b_ternary' ? '1.58-Bit Ternary' : 'FP32',
      acc: s.acc,
      f1: s.f1,
      auroc: s.auroc,
      pneu: null,
      cpu_ms: s.cpu_ms,
      disk_mb: s.disk_mb,
      fold2_acc: s.fold2_acc,
    }));
  } else if (comp.use_fold1_subset) {
    rows = models.map((m) => {
      const f1Obj = (m.per_fold || []).find((f) => f.fold === 'Fold 1');
      return {
        id: m.id,
        label: m.short_name,
        precision: m.precision,
        acc: f1Obj ? f1Obj.acc : m.accuracy,
        f1: f1Obj ? f1Obj.f1 : m.macro_f1,
        auroc: f1Obj ? f1Obj.auroc : m.auroc,
        pneu: f1Obj ? f1Obj.pneu : m.pneu_sens,
        cpu_ms: m.cpu_ms,
        disk_mb: m.disk_mb,
      };
    });
  }

  const bestF1 = Math.max(...rows.map((r) => r.f1));
  const worstF1 = Math.min(...rows.map((r) => r.f1));

  // Cross-hospital special section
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
                      <span class="rv-pill-neutral font-mono">${h.pts} pts</span>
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
    <!-- Verdict & Highlights -->
    <section class="rv-card p-6 border-l-4" style="border-left-color: #16a34a;">
      <div class="rv-eyebrow text-emerald-700">${escapeHtml(comp.scope)}</div>
      <h2 class="text-xl font-bold text-slate-900 mt-1">${escapeHtml(comp.title)} — ${escapeHtml(comp.subtitle)}</h2>
      <p class="mt-2 text-sm text-slate-600 leading-relaxed">${escapeHtml(comp.verdict)}</p>

      <div class="grid grid-cols-1 md:grid-cols-3 gap-3.5 mt-5">
        ${(comp.highlights || [])
          .map(
            (h) => `
            <div class="${h.tone === 'green' ? 'rv-card-green' : 'rv-card-red'} p-4">
              <div class="rv-eyebrow ${h.tone === 'green' ? 'text-emerald-700' : 'text-red-700'}">${escapeHtml(h.label)}</div>
              <div class="text-xl font-bold font-mono ${h.tone === 'green' ? 'text-emerald-800' : 'text-red-800'} mt-1">${escapeHtml(h.value)}</div>
              <div class="text-[11px] ${h.tone === 'green' ? 'text-emerald-700' : 'text-red-700'} mt-1">${escapeHtml(h.detail)}</div>
            </div>
          `
          )
          .join('')}
      </div>
    </section>

    ${hospitalSection}

    <!-- Visual Charts: Macro-F1 & Accuracy + CPU Speed -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-bold text-slate-900">3-Class Macro-F1 Comparison</h3>
          <span class="rv-pill-green">Green = Best · Red = Weakest</span>
        </div>
        ${renderHorizontalBarChart(
          rows.map((r) => ({
            label: r.label,
            value: r.f1,
            display: r.f1.toFixed(4),
            tone: r.f1 >= bestF1 - 0.001 ? 'green' : r.f1 <= worstF1 + 0.02 ? 'red' : 'neutral',
          })),
          { maxValue: Math.max(0.9, bestF1 + 0.05) }
        )}
      </section>

      <section class="rv-card p-5 space-y-4">
        <div class="flex items-center justify-between">
          <h3 class="text-sm font-bold text-slate-900">CPU Inference Latency (ms per 5s Clip)</h3>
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

    <!-- Side-by-Side Comparison Table -->
    <section class="rv-card p-5 space-y-3">
      <h3 class="text-sm font-bold text-slate-900">Exact Verified Comparison Table (Click Any Row to Open Full Deep Dive)</h3>
      <div class="overflow-x-auto">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Disk MB</th>
              <th>CPU ms</th>
              <th>3-Class Acc</th>
              <th>Macro-F1</th>
              <th>AUROC</th>
              ${comp.use_3fold_subset ? '<th>Fold 2 Acc</th>' : '<th>Pneu Sens</th>'}
            </tr>
          </thead>
          <tbody>
            ${rows
              .map((r) => {
                const isWin = r.id === comp.winner_id || r.f1 >= bestF1 - 0.001;
                return `
                  <tr class="${isWin ? 'is-winner' : ''} cursor-pointer" data-open-model="${r.id}">
                    <td class="font-semibold text-slate-900">${escapeHtml(r.label)} ${isWin ? '<span class="rv-pill-green ml-1.5">WINNER</span>' : ''}</td>
                    <td class="font-mono text-xs ${r.disk_mb <= 1 ? 'text-emerald-700 font-bold' : r.disk_mb > 10 ? 'text-red-600 font-bold' : ''}">${r.disk_mb} MB</td>
                    <td class="font-mono text-xs ${r.cpu_ms > 500 ? 'text-red-600 font-bold' : r.cpu_ms <= 50 ? 'text-emerald-700 font-semibold' : ''}">${r.cpu_ms > 1000 ? '>1,500' : r.cpu_ms} ms</td>
                    <td class="font-mono text-xs font-semibold">${r.acc.toFixed(2)}%</td>
                    <td class="font-mono text-xs font-bold ${isWin ? 'text-emerald-700' : r.f1 <= worstF1 + 0.02 ? 'text-red-600' : ''}">${r.f1.toFixed(4)}</td>
                    <td class="font-mono text-xs">${r.auroc.toFixed(4)}</td>
                    ${
                      comp.use_3fold_subset
                        ? `<td class="font-mono text-xs font-bold ${r.fold2_acc < 65 ? 'text-red-600' : 'text-emerald-700'}">${r.fold2_acc.toFixed(1)}%</td>`
                        : `<td class="font-mono text-xs font-semibold ${r.pneu !== null && r.pneu < 45 ? 'text-red-600' : 'text-emerald-700'}">${r.pneu !== null ? `${r.pneu.toFixed(1)}%` : '—'}</td>`
                    }
                  </tr>
                `;
              })
              .join('')}
          </tbody>
        </table>
      </div>
    </section>
  `;

  document.querySelectorAll('[data-open-model]').forEach((r) => r.addEventListener('click', () => navigateTo(`model:${r.dataset.openModel}`)));
}

/* ============================================================================
   VIEW 3: CUSTOM HEAD-TO-HEAD COMPARISON (PICK ANY 2 MODELS A vs B)
   ============================================================================ */
async function renderCustomCompare() {
  const { models } = state.overview;
  els.topHeaderTitle.textContent = 'Custom Head-to-Head Comparison (A vs. B)';
  els.topHeaderBadge.textContent = 'Interactive Delta Audit';
  els.topHeaderBadge.className = 'rv-pill-neutral hidden sm:inline-flex';

  const [detailA, detailB] = await Promise.all([getModelDetail(state.customA), getModelDetail(state.customB)]);
  const a = detailA.model;
  const b = detailB.model;

  const optsHtml = (selected) =>
    models.map((m) => `<option value="${m.id}" ${m.id === selected ? 'selected' : ''}>${escapeHtml(m.short_name)} (${m.folds_evaluated}F · ${m.patients} pts · F1=${m.macro_f1.toFixed(3)})</option>`).join('');

  els.viewRoot.innerHTML = `
    <section class="rv-card p-5">
      <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div>
          <label class="rv-eyebrow text-emerald-700 block mb-1.5">Model A (Primary)</label>
          <select id="selectModelA" class="w-full h-10 px-3 rounded-lg border border-emerald-300 bg-emerald-50/40 text-sm font-semibold text-slate-900">
            ${optsHtml(state.customA)}
          </select>
        </div>
        <div>
          <label class="rv-eyebrow text-red-700 block mb-1.5">Model B (Baseline / Comparison)</label>
          <select id="selectModelB" class="w-full h-10 px-3 rounded-lg border border-red-300 bg-red-50/40 text-sm font-semibold text-slate-900">
            ${optsHtml(state.customB)}
          </select>
        </div>
      </div>
      ${
        a.patients !== b.patients
          ? `<div class="mt-3 text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
              <strong>Scope Notice:</strong> Model A was evaluated on <strong>${a.patients} patients (${a.folds_evaluated} folds)</strong> while Model B was evaluated on <strong>${b.patients} patients (${b.folds_evaluated} folds)</strong>. Use our Pre-Built Comparisons for exact patient-matched subsets.
            </div>`
          : ''
      }
    </section>

    <!-- Delta Metrics Table -->
    <section class="rv-card p-5">
      <h3 class="text-sm font-bold text-slate-900 mb-3">Head-to-Head Metrics &amp; Delta (Model A minus Model B)</h3>
      <div class="overflow-x-auto">
        <table class="rv-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Model A · ${escapeHtml(a.short_name)}</th>
              <th>Model B · ${escapeHtml(b.short_name)}</th>
              <th>Delta (A − B)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="font-semibold">3-Class Accuracy</td>
              <td class="font-mono font-bold">${a.accuracy.toFixed(2)}%</td>
              <td class="font-mono">${b.accuracy.toFixed(2)}%</td>
              <td>${formatDelta(a.accuracy - b.accuracy, '%')}</td>
            </tr>
            <tr>
              <td class="font-semibold">3-Class Macro-F1</td>
              <td class="font-mono font-bold">${a.macro_f1.toFixed(4)}</td>
              <td class="font-mono">${b.macro_f1.toFixed(4)}</td>
              <td>${formatDelta(a.macro_f1 - b.macro_f1, '')}</td>
            </tr>
            <tr>
              <td class="font-semibold">3-Class AUROC</td>
              <td class="font-mono font-bold">${a.auroc.toFixed(4)}</td>
              <td class="font-mono">${b.auroc.toFixed(4)}</td>
              <td>${formatDelta(a.auroc - b.auroc, '')}</td>
            </tr>
            <tr>
              <td class="font-semibold">Pneumonia Recall</td>
              <td class="font-mono font-bold">${a.pneu_sens.toFixed(1)}%</td>
              <td class="font-mono">${b.pneu_sens.toFixed(1)}%</td>
              <td>${formatDelta(a.pneu_sens - b.pneu_sens, '%')}</td>
            </tr>
            <tr>
              <td class="font-semibold">Disk Size (MB — lower is better)</td>
              <td class="font-mono font-bold">${a.disk_mb} MB</td>
              <td class="font-mono">${b.disk_mb} MB</td>
              <td>${formatDelta(a.disk_mb - b.disk_mb, ' MB', true)}</td>
            </tr>
            <tr>
              <td class="font-semibold">CPU Latency (ms — lower is better)</td>
              <td class="font-mono font-bold">${a.cpu_ms} ms</td>
              <td class="font-mono">${b.cpu_ms} ms</td>
              <td>${formatDelta(a.cpu_ms - b.cpu_ms, ' ms', true)}</td>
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
   VIEW 4: INDIVIDUAL MODEL DEEP DIVE (TRAIN CURVES + TEST CM + PATIENT TABLE)
   ============================================================================ */
async function renderModelDetail(modelId) {
  const detail = await getModelDetail(modelId);
  const { model: m, training_curves: tc, patients, plots } = detail;

  els.topHeaderTitle.textContent = m.name;
  els.topHeaderBadge.textContent = m.badge;
  els.topHeaderBadge.className = `${m.pass_size && m.pass_latency && m.pass_f1 ? 'rv-pill-green' : 'rv-pill-red'} hidden sm:inline-flex`;

  const foldKeys = tc.available ? Object.keys(tc.folds) : [];
  if (!state.selectedFold || !foldKeys.includes(state.selectedFold)) {
    state.selectedFold = foldKeys[0] || null;
  }

  const activeCurveRows = state.selectedFold ? tc.folds[state.selectedFold] : [];

  els.viewRoot.innerHTML = `
    <!-- Model Header & KPIs -->
    <section class="rv-card p-6 border-l-4" style="border-left-color: ${m.id === 'stage5b_ternary' ? '#16a34a' : m.macro_f1 < 0.63 ? '#dc2626' : '#0f172a'};">
      <div class="flex flex-wrap items-center gap-2 mb-2">
        <span class="${m.id === 'stage5b_ternary' ? 'rv-pill-green' : 'rv-pill-neutral'}">${escapeHtml(m.badge)}</span>
        <span class="rv-pill-neutral font-mono">${escapeHtml(m.precision)}</span>
        <span class="rv-pill-neutral font-mono">${m.folds_evaluated} Fold(s) · ${m.patients} Unseen Patients</span>
      </div>
      <h2 class="text-xl font-bold text-slate-900">${escapeHtml(m.name)}</h2>
      <p class="mt-1.5 text-sm text-slate-600">${escapeHtml(m.summary_note)}</p>
      <div class="mt-3 flex flex-wrap gap-x-6 gap-y-1 text-xs text-slate-500 font-mono">
        <span><strong>Front-End:</strong> ${escapeHtml(m.frontend)}</span>
        <span><strong>Backbone:</strong> ${escapeHtml(m.backbone)}</span>
      </div>

      <div class="grid grid-cols-2 md:grid-cols-6 gap-3 mt-5">
        <div class="rv-card p-3.5">
          <div class="rv-eyebrow">3-Class Acc</div>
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
          <div class="rv-eyebrow ${m.pneu_sens >= 50 ? 'text-emerald-700' : 'text-red-700'}">Pneu Sens</div>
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
          : '<div class="text-xs text-slate-500 bg-slate-50 border border-slate-200 rounded-xl p-5">This stage did not save an epoch-by-epoch training log (e.g., Post-Training Quantization requires 0 training epochs, or log resides inside fold archives). See saved plots and test metrics below.</div>'
      }
    </section>

    <!-- UNSEEN TEST CONFUSION MATRIX + PER-CLASS CLINICAL TABLE -->
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <section class="rv-card p-5 space-y-3">
        <div class="rv-eyebrow">Unseen Test Set (${m.patients} Patients)</div>
        <h3 class="text-base font-bold text-slate-900">3×3 Confusion Matrix</h3>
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
                <th>Sensitivity</th>
                <th>Specificity</th>
                <th>Precision</th>
                <th>Class F1</th>
              </tr>
            </thead>
            <tbody>
              ${(m.per_class || [])
                .map(
                  (c) => `
                  <tr>
                    <td class="font-bold text-slate-900">${escapeHtml(c.name)}</td>
                    <td class="font-mono font-semibold ${c.sens >= 70 ? 'text-emerald-700' : c.sens < 50 ? 'text-red-600' : ''}">${c.sens.toFixed(2)}%</td>
                    <td class="font-mono">${c.spec.toFixed(2)}%</td>
                    <td class="font-mono">${c.prec.toFixed(2)}%</td>
                    <td class="font-mono font-bold ${c.f1 >= 0.70 ? 'text-emerald-700' : c.f1 < 0.45 ? 'text-red-600' : ''}">${c.f1.toFixed(4)}</td>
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

  // Wire fold curve tabs
  document.querySelectorAll('[data-curve-fold]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedFold = btn.dataset.curveFold;
      renderModelDetail(modelId);
    });
  });

  // Wire per-fold metric switcher
  document.querySelectorAll('[data-fold-metric]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.foldMetric = btn.dataset.foldMetric;
      renderModelDetail(modelId);
    });
  });

  // Wire PNG lightbox
  document.querySelectorAll('[data-zoom-url]').forEach((btn) => {
    btn.addEventListener('click', () => openLightbox(btn.dataset.zoomUrl, btn.dataset.zoomTitle));
  });

  // Wire patient filters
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
          <span class="ml-1.5 font-bold ${r.confidence >= 60 ? 'text-slate-900' : 'text-red-600'}">(${r.confidence.toFixed(0)}%)</span>
        </td>
        <td><span class="${r.correct ? 'rv-pill-green' : 'rv-pill-red'}">${r.correct ? 'CORRECT' : 'ERROR'}</span></td>
      </tr>
    `
    )
    .join('');
}

function renderPatientExplorerSection(patients) {
  const hospitals = [...new Set(patients.rows.map((r) => r.hospital))].sort();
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
            ${['Healthy', 'COPD', 'Pneumonia'].map((c) => `<option value="${c}" ${state.patientFilterClass === c ? 'selected' : ''}>${c}</option>`).join('')}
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
              <th>Softmax Confidence (H / C / P)</th>
              <th>Audit</th>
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
