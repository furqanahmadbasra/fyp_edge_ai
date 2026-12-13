import { CLASS_OPTIONS, getClassTotal, state } from '../state.js';
import { fetchWaveformsBatch } from '../api.js';
import { stopAudio } from '../audioPlayer.js';

const topQueueTabs = document.getElementById('topQueueTabs');

let onStateChange = () => {};

const VIEW_BADGE_LABELS = {
  waveform: 'Waveform',
  dft: 'DFT',
  bandpass: 'Bandpass',
  stft: 'STFT',
  logmel: 'Log-Mel',
  raw_data: 'Raw Data',
};

export function initTabQueue({ onChange }) {
  onStateChange = onChange;
}

export async function fetchNextBatch(tab) {
  if (tab.loading || tab.kind === 'analytics') return;
  tab.loading = true;
  onStateChange();

  const batchSize = Math.min(20, Math.max(1, tab.targetTotal - tab.items.length));
  try {
    const data = await fetchWaveformsBatch({
      datasetId: tab.id,
      offset: tab.items.length,
      limit: batchSize,
      maxItems: tab.targetTotal,
      classFilter: tab.classFilter || 'all',
    });
    tab.items.push(...(data.items || []));
    tab.hasMore = Boolean(data.has_more);
    if (data.class_counts) tab.classCounts = data.class_counts;
    if (typeof data.total_files === 'number') tab.totalFiles = data.total_files;
  } catch (err) {
    console.error('Failed loading waveforms:', err);
  } finally {
    tab.loading = false;
    onStateChange();
  }
}

export async function openDatasetTab(
  datasetId,
  maxItems,
  forceReload = false,
  classFilter = null,
  viewMode = null
) {
  const ds = state.datasets.find((d) => d.id === datasetId);
  if (!ds) return;

  let tab = state.tabs.find((t) => t.id === datasetId);
  const effectiveClass = classFilter || (tab ? tab.classFilter : 'all');
  const classTotal = getClassTotal(ds, effectiveClass);
  const targetTotal = maxItems === null ? classTotal : Math.min(maxItems, classTotal);

  if (!tab) {
    tab = {
      id: datasetId,
      kind: 'dataset',
      name: ds.name,
      viewMode: viewMode || 'waveform',
      classFilter: effectiveClass,
      requestedLimit: maxItems,
      targetTotal,
      totalFiles: classTotal,
      totalDatasetFiles: ds.total_files,
      classCounts: ds.class_counts || {},
      items: [],
      hasMore: false,
      loading: false,
      filterText: '',
    };
    state.tabs.push(tab);
    forceReload = true;
  } else {
    if (viewMode) tab.viewMode = viewMode;
    if (
      tab.targetTotal !== targetTotal ||
      tab.classFilter !== effectiveClass ||
      tab.requestedLimit !== maxItems
    ) {
      tab.classFilter = effectiveClass;
      tab.requestedLimit = maxItems;
      tab.totalFiles = classTotal;
      tab.targetTotal = targetTotal;
      tab.items = [];
      forceReload = true;
    }
  }

  state.activeTabId = datasetId;
  onStateChange();

  if (forceReload || tab.items.length === 0) {
    await fetchNextBatch(tab);
  }
}

export function openAnalyticsTab(item) {
  let tab = state.tabs.find((t) => t.id === item.id);
  if (!tab) {
    tab = {
      id: item.id,
      kind: 'analytics',
      name: item.name,
      subtitle: item.subtitle,
      items: [],
      hasMore: false,
      loading: false,
      _mountedNode: null,
    };
    state.tabs.push(tab);
  }
  state.activeTabId = tab.id;
  onStateChange();
}

export function removeTab(tabId) {
  const idx = state.tabs.findIndex((t) => t.id === tabId);
  if (idx === -1) return;

  if (state.playingKey && state.playingKey.startsWith(`${tabId}:`)) {
    stopAudio();
  }

  state.tabs.splice(idx, 1);

  if (state.activeTabId === tabId) {
    if (state.tabs.length > 0) {
      const nextTab = state.tabs[Math.min(idx, state.tabs.length - 1)];
      state.activeTabId = nextTab.id;
    } else {
      state.activeTabId = null;
    }
  }

  onStateChange();
}

export function renderTopTabs() {
  topQueueTabs.innerHTML = '';
  if (state.tabs.length === 0) {
    topQueueTabs.innerHTML = `<div class="text-xs text-muted">No datasets queued yet — pick a dataset or audit view from the left sidebar.</div>`;
    return;
  }

  for (const tab of state.tabs) {
    const isActive = tab.id === state.activeTabId;
    const tabEl = document.createElement('div');
    tabEl.setAttribute('role', 'tab');
    tabEl.setAttribute('aria-selected', String(isActive));
    tabEl.tabIndex = 0;
    tabEl.className = `queue-tab ${isActive ? 'is-active' : ''} ${tab._shown ? '' : 'tab-enter'} group relative flex items-center gap-2 pl-3 pr-1.5 rounded-lg border text-xs cursor-pointer shrink-0 ${
      isActive ? 'accent-active' : 'control-surface text-secondary hover:text-primary'
    }`;
    tab._shown = true;

    let badgeText;
    if (tab.kind === 'analytics') {
      badgeText = 'Cohort Audit';
    } else {
      const countLabel = tab.targetTotal === tab.totalFiles ? `All (${tab.totalFiles})` : `${tab.targetTotal}`;
      const clsLabel =
        tab.classFilter && tab.classFilter !== 'all'
          ? ` · ${(CLASS_OPTIONS.find((o) => o.id === tab.classFilter) || {}).label || tab.classFilter}`
          : '';
      const modeLabel = VIEW_BADGE_LABELS[tab.viewMode] || 'Waveform';
      badgeText = `${modeLabel}${clsLabel} · ${countLabel}`;
    }

    tabEl.innerHTML = `
      <span class="w-1.5 h-1.5 rounded-full shrink-0" style="background: ${isActive ? 'var(--accent)' : 'var(--text-muted)'}"></span>
      <span class="font-semibold">${tab.name}</span>
      <span class="text-[10px] font-mono px-1.5 py-0.5 rounded inset-well text-secondary">${badgeText}</span>
      <button
        type="button"
        class="tab-close-btn w-5 h-5 rounded flex items-center justify-center text-muted hover:text-primary hover:bg-white/10"
        aria-label="Remove ${tab.name} from queue"
        title="Remove ${tab.name} from queue"
      >
        <svg class="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.2">
          <path stroke-linecap="round" stroke-linejoin="round" d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
    `;

    tabEl.addEventListener('click', () => {
      state.activeTabId = tab.id;
      onStateChange();
    });
    tabEl.addEventListener('keydown', (e) => {
      if (e.target !== tabEl) return;
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        state.activeTabId = tab.id;
        onStateChange();
      }
    });

    tabEl.querySelector('.tab-close-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      removeTab(tab.id);
    });

    topQueueTabs.appendChild(tabEl);
    if (isActive) {
      requestAnimationFrame(() =>
        tabEl.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' })
      );
    }
  }
}
