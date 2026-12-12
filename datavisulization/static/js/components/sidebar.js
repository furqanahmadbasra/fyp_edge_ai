import { state } from '../state.js';
import { buildDistributionBar } from '../utils/format.js';

const sidebar = document.getElementById('sidebar');
const sidebarCollapseBtn = document.getElementById('sidebarCollapseBtn');
const sidebarExpandBtn = document.getElementById('sidebarExpandBtn');
const rawWavToggleBtn = document.getElementById('rawWavToggleBtn');
const rawWavChevron = document.getElementById('rawWavChevron');
const datasetFolderList = document.getElementById('datasetFolderList');
const sidebarRailList = document.getElementById('sidebarRailList');
const totalDatasetsLabel = document.getElementById('totalDatasetsLabel');

const COLLAPSE_KEY = 'pulmoscope.sidebarCollapsed';

const SHORT_CODES = {
  icbhi: 'IC',
  kauh: 'KA',
  bracets: 'BR',
};

let callbacks = {
  onSelectFolder: () => {},
  onOpenPopover: () => {},
  onToggleCollapse: () => {},
};

export function setSidebarCollapsed(collapsed, persist = true) {
  state.sidebarCollapsed = Boolean(collapsed);
  sidebar.classList.toggle('is-collapsed', state.sidebarCollapsed);
  if (persist) localStorage.setItem(COLLAPSE_KEY, state.sidebarCollapsed ? '1' : '0');
  callbacks.onToggleCollapse(state.sidebarCollapsed);
}

export function toggleSidebarCollapsed() {
  setSidebarCollapsed(!state.sidebarCollapsed);
}

export function initSidebar(cbs) {
  callbacks = { ...callbacks, ...cbs };

  const saved = localStorage.getItem(COLLAPSE_KEY);
  const startCollapsed = saved === '1' || (saved === null && window.innerWidth < 960);
  setSidebarCollapsed(startCollapsed, false);

  sidebarCollapseBtn.addEventListener('click', () => setSidebarCollapsed(true));
  sidebarExpandBtn.addEventListener('click', () => setSidebarCollapsed(false));

  rawWavToggleBtn.addEventListener('click', () => {
    state.sidebarExpanded = !state.sidebarExpanded;
    datasetFolderList.classList.toggle('hidden', !state.sidebarExpanded);
    rawWavChevron.classList.toggle('rotate-90', state.sidebarExpanded);
    rawWavToggleBtn.setAttribute('aria-expanded', String(state.sidebarExpanded));
  });
}

export function setSidebarError(message) {
  datasetFolderList.innerHTML = `<div class="p-2 text-xs text-secondary">Failed to load datasets: ${message}</div>`;
}

export function renderSidebarFolders() {
  totalDatasetsLabel.textContent = `${state.datasets.length} Hospital Datasets`;
  datasetFolderList.innerHTML = '';
  sidebarRailList.innerHTML = '';

  state.datasets.forEach((ds) => {
    const isQueued = state.tabs.some((t) => t.id === ds.id);
    const isActive = state.activeTabId === ds.id;

    // 1. Expanded sidebar row
    const row = document.createElement('div');
    row.setAttribute('role', 'button');
    row.tabIndex = 0;
    row.className = `nav-row ${isActive ? 'is-active' : ''} flex flex-col gap-2 px-2.5 py-2 rounded-lg border cursor-pointer ${
      isActive
        ? 'accent-active'
        : isQueued
        ? 'control-surface text-primary'
        : 'border-transparent hover:bg-white/[0.04] text-secondary hover:text-primary'
    }`;

    row.innerHTML = `
      <div class="flex items-center justify-between gap-2">
        <div class="flex items-center gap-2.5 min-w-0 flex-1">
          <svg class="w-4 h-4 shrink-0 ${isActive ? '' : 'text-muted'}" fill="currentColor" viewBox="0 0 20 20" aria-hidden="true">
            <path d="M2 6a2 2 0 012-2h5l2 2h5a2 2 0 012 2v6a2 2 0 01-2 2H4a2 2 0 01-2-2V6z" />
          </svg>
          <div class="min-w-0 leading-tight">
            <div class="text-xs font-semibold truncate">${ds.name}</div>
            <div class="text-[10px] text-muted font-mono mt-0.5">${ds.total_files.toLocaleString()} .wav</div>
          </div>
        </div>
        <button
          type="button"
          class="dots-btn w-6 h-6 rounded-md text-muted hover:text-primary hover:bg-white/[0.08] flex items-center justify-center shrink-0"
          aria-label="Options for ${ds.name}"
          title="Visualization options"
        >
          <svg class="w-3.5 h-3.5" fill="currentColor" viewBox="0 0 20 20" aria-hidden="true">
            <path d="M10 6a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm0 5.5a1.5 1.5 0 110-3 1.5 1.5 0 010 3zm0 5.5a1.5 1.5 0 110-3 1.5 1.5 0 010 3z" />
          </svg>
        </button>
      </div>
      <div class="mini-dist"></div>
    `;

    row.querySelector('.mini-dist').appendChild(buildDistributionBar(ds.class_counts || {}, true));

    const select = () => {
      const pref = state.datasetPrefs[ds.id] || { count: 10, selectAll: false, classFilter: 'all' };
      callbacks.onSelectFolder(ds.id, pref.selectAll ? null : pref.count, pref.classFilter || 'all');
    };

    row.addEventListener('click', select);
    row.addEventListener('keydown', (e) => {
      if (e.target !== row) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        select();
      }
    });

    const dotsBtn = row.querySelector('.dots-btn');
    dotsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      callbacks.onOpenPopover(ds, dotsBtn);
    });

    datasetFolderList.appendChild(row);

    // 2. Collapsed compact rail button (stays visible when sidebar is collapsed)
    const railBtn = document.createElement('button');
    railBtn.type = 'button';
    railBtn.className = `rail-btn ${isActive ? 'is-active' : ''}`;
    railBtn.title = `${ds.name} (${ds.total_files.toLocaleString()} .wav) · Right-click for options`;
    railBtn.setAttribute('aria-label', `Open ${ds.name}`);
    railBtn.innerHTML = `
      <span class="text-[11px] font-mono font-semibold leading-none">${SHORT_CODES[ds.id] || ds.name.slice(0, 2).toUpperCase()}</span>
      <span class="text-[8px] font-mono text-muted leading-none">${ds.total_files > 999 ? (ds.total_files / 1000).toFixed(1) + 'k' : ds.total_files}</span>
    `;
    railBtn.addEventListener('click', select);
    railBtn.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      callbacks.onOpenPopover(ds, railBtn);
    });
    sidebarRailList.appendChild(railBtn);
  });
}
