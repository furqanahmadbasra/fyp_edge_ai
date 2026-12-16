export const CLASS_OPTIONS = [
  { id: 'all', label: 'All', dot: 'dot-all' },
  { id: 'normal', label: 'Normal', dot: 'dot-normal' },
  { id: 'copd', label: 'COPD', dot: 'dot-copd' },
  { id: 'pneumonia', label: 'Pneumonia', dot: 'dot-pneumonia' },
  { id: 'other', label: 'Other', dot: 'dot-other' },
];

export const state = {
  datasets: [],
  datasetPrefs: {},
  tabs: [],
  activeTabId: null,
  popoverDatasetId: null,
  sidebarExpanded: true,
  sidebarCollapsed: false,
  audio: new Audio(),
  playingKey: null,
  playingCardCtx: null,
  rafId: null,
  theme: 'dark',
};

export function getActiveTab() {
  return state.tabs.find((t) => t.id === state.activeTabId) || null;
}

export function getClassTotal(ds, classFilter = 'all') {
  if (!ds) return 0;
  const counts = ds.class_counts || {};
  return counts[classFilter] ?? ds.total_files;
}

export function filterTabItems(tab) {
  if (!tab) return [];
  const q = (tab.filterText || '').toLowerCase();
  if (!q) return tab.items;
  return tab.items.filter(
    (item) =>
      item.filename.toLowerCase().includes(q) ||
      item.patient_id.toLowerCase().includes(q) ||
      item.diagnosis.toLowerCase().includes(q) ||
      item.device_or_mode.toLowerCase().includes(q)
  );
}

export function prefersReducedMotion() {
  return window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}
