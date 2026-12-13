import { CLASS_OPTIONS, filterTabItems, getActiveTab, state } from '../state.js';
import { buildDistributionBar } from '../utils/format.js';
import { buildWaveformCard } from './waveformCard.js';
import { buildRawDataCard } from './rawDataCard.js';
import { buildDftCard } from './dftCard.js';
import { buildBandpassCard } from './bandpassCard.js';
import { buildStftCard } from './stftCard.js';
import { buildLogMelCard } from './logmelCard.js';
import { buildCohortView } from './cohortView.js';
import { buildPsdClassView } from './psdClassView.js';
import { buildLogMelCompareView } from './logmelCompareView.js';
import { buildTsneView } from './tsneView.js';

const activeToolbar = document.getElementById('activeToolbar');
const activeTabTitle = document.getElementById('activeTabTitle');
const activeTabStats = document.getElementById('activeTabStats');
const icbhiLegend = document.getElementById('icbhiLegend');
const toolbarClassFilterBar = document.getElementById('toolbarClassFilterBar');
const classDistBar = document.getElementById('classDistBar');
const searchFilterInput = document.getElementById('searchFilterInput');
const topProgress = document.getElementById('topProgress');

const viewDropdownRoot = document.getElementById('viewDropdownRoot');
const viewDropdownBtn = document.getElementById('viewDropdownBtn');
const viewDropdownMenu = document.getElementById('viewDropdownMenu');
const viewDropdownLabel = document.getElementById('viewDropdownLabel');
const viewDropdownIcon = document.getElementById('viewDropdownIcon');
const viewDropdownChevron = document.getElementById('viewDropdownChevron');

const emptyState = document.getElementById('emptyState');
const waveformContainer = document.getElementById('waveformContainer');
const loadMoreWrap = document.getElementById('loadMoreWrap');
const loadMoreBtn = document.getElementById('loadMoreBtn');

const VIEW_META = {
  waveform: {
    label: 'Waveform',
    title: 'Raw Waveforms',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M3 12h3l2.5-6 3.5 12 2.5-8 2 2H21" /></svg>`,
  },
  dft: {
    label: 'DFT Spectrum',
    title: 'DFT Frequency Spectrum',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M4 19V5m4 14V9m4 10V7m4 12v-6m4 6v-3" /></svg>`,
  },
  bandpass: {
    label: 'Bandpass Filter',
    title: 'Before vs. After Bandpass (100–1,950 Hz)',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M3 17l5-10 4 7 4-5 5 8" /></svg>`,
  },
  stft: {
    label: 'STFT Spectrogram',
    title: 'STFT Linear Spectrogram',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M4 5h16v14H4zM4 10h16M4 14h16M10 5v14M15 5v14" /></svg>`,
  },
  logmel: {
    label: 'Slaney Log-Mel',
    title: '50–2,000 Hz Slaney Log-Mel (Model Input)',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M3 6h18v12H3zM7 10h10M7 14h6" /></svg>`,
  },
  raw_data: {
    label: 'Actual .wav Data',
    title: 'Actual .wav Data',
    icon: `<svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M4 6h16M4 10h16M4 14h16M4 18h16" /></svg>`,
  },
};

const CARD_BUILDERS = {
  waveform: buildWaveformCard,
  dft: buildDftCard,
  bandpass: buildBandpassCard,
  stft: buildStftCard,
  logmel: buildLogMelCard,
  raw_data: buildRawDataCard,
};

const ANALYTICS_BUILDERS = {
  'analytics:cohort': buildCohortView,
  'analytics:psd': buildPsdClassView,
  'analytics:logmel_compare': buildLogMelCompareView,
  'analytics:tsne': buildTsneView,
};

let callbacks = {
  onClassChange: () => {},
  onLoadMore: () => {},
  onViewModeChange: () => {},
};

export function closeViewDropdown() {
  viewDropdownMenu.classList.add('hidden');
  viewDropdownBtn.setAttribute('aria-expanded', 'false');
  viewDropdownChevron.style.transform = 'rotate(0deg)';
}

function toggleViewDropdown() {
  const isOpen = !viewDropdownMenu.classList.contains('hidden');
  if (isOpen) {
    closeViewDropdown();
  } else {
    viewDropdownMenu.classList.remove('hidden');
    viewDropdownBtn.setAttribute('aria-expanded', 'true');
    viewDropdownChevron.style.transform = 'rotate(180deg)';
  }
}

function syncViewDropdownUI(viewMode) {
  const meta = VIEW_META[viewMode] || VIEW_META.waveform;
  viewDropdownLabel.textContent = meta.label;
  viewDropdownIcon.innerHTML = meta.icon;

  viewDropdownMenu.querySelectorAll('.dropdown-item').forEach((btn) => {
    const selected = btn.dataset.view === viewMode;
    btn.classList.toggle('is-selected', selected);
    btn.setAttribute('aria-selected', String(selected));
    const check = btn.querySelector('.check-icon');
    if (check) check.classList.toggle('opacity-0', !selected);
  });
}

export function initWorkspace(cbs) {
  callbacks = { ...callbacks, ...cbs };

  loadMoreBtn.addEventListener('click', () => {
    const tab = getActiveTab();
    if (tab && tab.hasMore) callbacks.onLoadMore(tab);
  });

  searchFilterInput.addEventListener('input', () => {
    const tab = getActiveTab();
    if (!tab || tab.kind === 'analytics') return;
    tab.filterText = searchFilterInput.value.trim().toLowerCase();
    renderActiveWorkspace();
  });

  viewDropdownBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    toggleViewDropdown();
  });

  viewDropdownMenu.querySelectorAll('.dropdown-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = getActiveTab();
      const mode = btn.dataset.view;
      closeViewDropdown();
      if (!tab || tab.kind === 'analytics' || !Object.hasOwn(CARD_BUILDERS, mode)) return;
      if (tab.viewMode === mode) return;
      tab.viewMode = mode;
      callbacks.onViewModeChange();
    });
  });

  document.addEventListener('click', (e) => {
    if (!viewDropdownMenu.classList.contains('hidden') && !viewDropdownRoot.contains(e.target)) {
      closeViewDropdown();
    }
  });
}

function renderToolbarClassFilterBar(tab) {
  toolbarClassFilterBar.innerHTML = '';
  const counts = tab.classCounts || {};

  for (const opt of CLASS_OPTIONS) {
    const count = counts[opt.id] ?? 0;
    const active = (tab.classFilter || 'all') === opt.id;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.disabled = count === 0;
    btn.setAttribute('aria-pressed', String(active));
    btn.className = `h-7 inline-flex items-center gap-1.5 px-2.5 rounded-md border text-[11px] font-medium disabled:opacity-35 disabled:cursor-not-allowed ${
      active ? 'accent-active' : 'inset-well text-secondary hover:text-primary'
    }`;
    btn.innerHTML = `<span class="w-1.5 h-1.5 rounded-full ${opt.dot}"></span><span>${opt.label}</span><span class="font-mono text-[10px] opacity-70">${count.toLocaleString()}</span>`;
    btn.addEventListener('click', () => {
      if (tab.classFilter === opt.id) return;
      callbacks.onClassChange(tab, opt.id);
    });
    toolbarClassFilterBar.appendChild(btn);
  }
}

function renderDistribution(tab) {
  const key = JSON.stringify(tab.classCounts || {}) + tab.id;
  if (classDistBar.dataset.key === key) return;
  classDistBar.dataset.key = key;
  classDistBar.replaceChildren(...buildDistributionBar(tab.classCounts || {}).childNodes);
}

function buildSkeletonCard(i) {
  const el = document.createElement('div');
  el.className = 'surface-card p-5 anim-enter';
  el.style.setProperty('--i', i);
  el.setAttribute('aria-hidden', 'true');
  el.innerHTML = `
    <div class="flex items-center gap-2 pb-3.5 mb-3.5 border-b" style="border-color: var(--border-subtle)">
      <div class="skeleton h-5 w-9"></div>
      <div class="skeleton h-5 w-48"></div>
      <div class="skeleton h-5 w-20 !rounded-full"></div>
      <div class="skeleton h-5 w-24"></div>
    </div>
    <div class="flex items-center gap-3.5">
      <div class="skeleton w-10 h-10 !rounded-full shrink-0"></div>
      <div class="skeleton flex-1 h-28 !rounded-lg"></div>
      <div class="skeleton w-20 h-8 shrink-0"></div>
    </div>`;
  return el;
}

function syncProgressBar() {
  const busy = state.tabs.some((t) => t.loading);
  topProgress.classList.toggle('is-active', busy);
  topProgress.setAttribute('aria-hidden', String(!busy));
}

export function renderActiveWorkspace() {
  syncProgressBar();

  const tab = getActiveTab();
  if (!tab) {
    closeViewDropdown();
    activeToolbar.classList.add('hidden');
    waveformContainer.classList.add('hidden');
    loadMoreWrap.classList.add('hidden');
    emptyState.classList.remove('hidden');
    return;
  }

  emptyState.classList.add('hidden');
  waveformContainer.classList.remove('hidden');

  // Dedicated Whole-Dataset Analytics / Cohort Audit Tab
  if (tab.kind === 'analytics') {
    closeViewDropdown();
    activeToolbar.classList.add('hidden');
    loadMoreWrap.classList.add('hidden');
    waveformContainer.innerHTML = '';

    if (!tab._mountedNode) {
      const builder = ANALYTICS_BUILDERS[tab.id];
      tab._mountedNode = builder ? builder() : document.createElement('div');
    }
    waveformContainer.appendChild(tab._mountedNode);
    requestAnimationFrame(() => {
      tab._mountedNode.querySelectorAll('canvas').forEach((c) => {
        if (typeof c._customRedraw === 'function') c._customRedraw();
      });
    });
    return;
  }

  // Raw Dataset Per-Clip Tab
  activeToolbar.classList.remove('hidden');

  const clsObj = CLASS_OPTIONS.find((o) => o.id === (tab.classFilter || 'all'));
  const clsTag =
    tab.classFilter && tab.classFilter !== 'all'
      ? ` · ${clsObj ? clsObj.label : tab.classFilter}`
      : '';
  const viewMode = Object.hasOwn(CARD_BUILDERS, tab.viewMode) ? tab.viewMode : 'waveform';

  if (document.activeElement !== searchFilterInput) searchFilterInput.value = tab.filterText || '';
  syncViewDropdownUI(viewMode);

  activeTabTitle.textContent = `${tab.name}${clsTag} — ${VIEW_META[viewMode].title}`;
  activeTabStats.textContent = `${tab.items.length} / ${tab.targetTotal} loaded · ${tab.totalFiles.toLocaleString()} total`;

  const showLegend = tab.id === 'icbhi' && viewMode === 'waveform';
  icbhiLegend.classList.toggle('hidden', !showLegend);
  icbhiLegend.classList.toggle('sm:flex', showLegend);

  renderToolbarClassFilterBar(tab);
  renderDistribution(tab);

  waveformContainer.setAttribute('aria-busy', String(Boolean(tab.loading)));
  waveformContainer.innerHTML = '';

  if (tab.loading && tab.items.length === 0) {
    tab._renderedCount = 0;
    for (let i = 0; i < 3; i++) waveformContainer.appendChild(buildSkeletonCard(i));
    loadMoreWrap.classList.add('hidden');
    return;
  }

  const renderKey = `${viewMode}|${tab.classFilter}|${tab.requestedLimit}`;
  if (tab._renderKey !== renderKey) {
    tab._renderKey = renderKey;
    tab._renderedCount = 0;
  }
  const isFiltering = Boolean(tab.filterText);
  const alreadyShown = tab._renderedCount || 0;

  const filtered = filterTabItems(tab);

  if (filtered.length === 0) {
    waveformContainer.innerHTML = `<div class="p-10 text-center text-sm text-secondary surface-card">No loaded recordings match "<span class="text-primary font-mono"></span>".</div>`;
    waveformContainer.querySelector('span').textContent = tab.filterText || '';
  } else {
    const build = CARD_BUILDERS[viewMode];
    filtered.forEach((item, idx) => {
      const el = build(item);
      if (!isFiltering && idx >= alreadyShown) {
        el.classList.add('anim-enter');
        el.style.setProperty('--i', idx - alreadyShown);
      }
      waveformContainer.appendChild(el);
    });
    if (!isFiltering) tab._renderedCount = tab.items.length;
  }

  if (tab.hasMore) {
    loadMoreWrap.classList.remove('hidden');
    const remaining = tab.targetTotal - tab.items.length;
    loadMoreBtn.textContent = tab.loading
      ? 'Loading next batch…'
      : `Load next ${Math.min(20, remaining)} files (${remaining} remaining)`;
    loadMoreBtn.disabled = tab.loading;
  } else {
    loadMoreWrap.classList.add('hidden');
  }
}
