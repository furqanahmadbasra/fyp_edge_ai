import { state } from './state.js';
import { fetchDatasets } from './api.js';
import { initAudioPlayer } from './audioPlayer.js';
import { redrawVisibleCanvases } from './components/waveformCanvas.js';
import { redrawVisibleDftCanvases } from './components/dftCard.js';
import { initSidebar, renderSidebarFolders, setSidebarError, toggleSidebarCollapsed } from './components/sidebar.js';
import { closePopover, initPopover, openFolderPopover } from './components/popover.js';
import { fetchNextBatch, initTabQueue, openAnalyticsTab, openDatasetTab, renderTopTabs } from './components/tabQueue.js';
import { closeViewDropdown, initWorkspace, renderActiveWorkspace } from './components/workspace.js';
import { renderEmptyQuickStart } from './components/emptyState.js';

const searchFilterInput = document.getElementById('searchFilterInput');

function renderAll() {
  renderTopTabs();
  renderSidebarFolders();
  renderActiveWorkspace();
}

function redrawAllCanvases() {
  redrawVisibleCanvases();
  redrawVisibleDftCanvases();
  document.querySelectorAll('canvas').forEach((canvas) => {
    if (typeof canvas._customRedraw === 'function') {
      canvas._customRedraw();
    }
  });
}

function isTyping(target) {
  return (
    target instanceof HTMLElement &&
    (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')
  );
}

function initKeyboardShortcuts() {
  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    if (e.key === 'Escape') {
      closePopover();
      closeViewDropdown();
      if (document.activeElement === searchFilterInput) searchFilterInput.blur();
      return;
    }
    if (isTyping(e.target)) return;

    if (e.key === '/') {
      e.preventDefault();
      searchFilterInput.focus();
      searchFilterInput.select();
    } else if (e.key === '[') {
      e.preventDefault();
      toggleSidebarCollapsed();
    }
  });
}

async function bootstrap() {
  initAudioPlayer();
  initTabQueue({ onChange: renderAll });

  const openFromSidebar = (datasetId, maxItems, classFilter) =>
    openDatasetTab(datasetId, maxItems, false, classFilter);

  initSidebar({
    onSelectFolder: openFromSidebar,
    onOpenPopover: (ds, anchorEl) => openFolderPopover(ds, anchorEl),
    onSelectAnalytics: (item) => openAnalyticsTab(item),
    onToggleCollapse: () => setTimeout(redrawAllCanvases, 270),
  });

  initPopover({
    onLaunch: (datasetId, maxItems, classFilter, viewMode) =>
      openDatasetTab(datasetId, maxItems, true, classFilter, viewMode),
  });

  initWorkspace({
    onClassChange: (tab, classFilter) =>
      openDatasetTab(tab.id, tab.requestedLimit, true, classFilter),
    onLoadMore: (tab) => fetchNextBatch(tab),
    onViewModeChange: renderAll,
  });

  initKeyboardShortcuts();
  window.addEventListener('resize', redrawAllCanvases);

  try {
    const data = await fetchDatasets();
    state.datasets = data.datasets || [];
    for (const ds of state.datasets) {
      state.datasetPrefs[ds.id] = { count: 10, selectAll: false, classFilter: 'all' };
    }
    renderSidebarFolders();
    renderEmptyQuickStart(openFromSidebar);
  } catch (err) {
    setSidebarError(err.message);
  }
}

bootstrap();
