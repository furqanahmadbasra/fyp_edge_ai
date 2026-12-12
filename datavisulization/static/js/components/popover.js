import { CLASS_OPTIONS, getClassTotal, state } from '../state.js';

const folderPopover = document.getElementById('folderPopover');
const popoverTitle = document.getElementById('popoverTitle');
const popoverSubtitle = document.getElementById('popoverSubtitle');
const popoverCloseBtn = document.getElementById('popoverCloseBtn');
const popoverSelectAll = document.getElementById('popoverSelectAll');
const popoverCountInput = document.getElementById('popoverCountInput');
const popoverDecBtn = document.getElementById('popoverDecBtn');
const popoverIncBtn = document.getElementById('popoverIncBtn');
const popoverWaveformAllBtn = document.getElementById('popoverWaveformAllBtn');
const popoverDftAllBtn = document.getElementById('popoverDftAllBtn');
const popoverClassPills = document.getElementById('popoverClassPills');

let onLaunchView = () => {};

function syncPopoverDisabled() {
  const all = popoverSelectAll.checked;
  popoverCountInput.disabled = all;
  popoverDecBtn.disabled = all;
  popoverIncBtn.disabled = all;
}

function renderPopoverClassPills(ds) {
  const pref = state.datasetPrefs[ds.id] || { count: 10, selectAll: false, classFilter: 'all' };
  popoverClassPills.innerHTML = '';

  for (const opt of CLASS_OPTIONS) {
    const count = getClassTotal(ds, opt.id);
    const active = pref.classFilter === opt.id;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.disabled = count === 0;
    btn.className = `h-7 inline-flex items-center gap-1.5 px-2.5 rounded-md border text-[11px] font-medium disabled:opacity-35 disabled:cursor-not-allowed ${
      active ? 'accent-active' : 'inset-well text-secondary hover:text-primary'
    }`;
    btn.innerHTML = `<span class="w-1.5 h-1.5 rounded-full ${opt.dot}"></span><span>${opt.label}</span><span class="font-mono text-[10px] opacity-70">${count}</span>`;
    btn.addEventListener('click', () => {
      pref.classFilter = opt.id;
      const maxForClass = Math.max(1, count);
      if (pref.count > maxForClass) {
        pref.count = maxForClass;
        popoverCountInput.value = maxForClass;
      }
      popoverCountInput.max = maxForClass;
      renderPopoverClassPills(ds);
    });
    popoverClassPills.appendChild(btn);
  }
}

function updatePopoverCount(newVal) {
  if (!state.popoverDatasetId) return;
  const ds = state.datasets.find((d) => d.id === state.popoverDatasetId);
  const pref = state.datasetPrefs[state.popoverDatasetId];
  const maxVal = ds ? getClassTotal(ds, pref.classFilter || 'all') : 99999;
  const clamped = Math.max(1, Math.min(maxVal, parseInt(newVal, 10) || 1));
  popoverCountInput.value = clamped;
  pref.count = clamped;
}

export function openFolderPopover(ds, anchorEl) {
  state.popoverDatasetId = ds.id;
  const pref = state.datasetPrefs[ds.id] || { count: 10, selectAll: false, classFilter: 'all' };

  popoverTitle.textContent = ds.name;
  popoverSubtitle.textContent = `${ds.total_files.toLocaleString()} raw .wav · ${ds.subtitle}`;
  renderPopoverClassPills(ds);
  popoverSelectAll.checked = pref.selectAll;
  popoverCountInput.value = pref.count;
  popoverCountInput.max = Math.max(1, getClassTotal(ds, pref.classFilter || 'all'));
  syncPopoverDisabled();

  const rect = anchorEl.getBoundingClientRect();
  const top = Math.min(rect.top - 12, window.innerHeight - 380);
  folderPopover.style.top = `${Math.max(12, top)}px`;
  folderPopover.style.left = `${rect.right + 12}px`;
  folderPopover.classList.remove('hidden');
}

export function closePopover() {
  folderPopover.classList.add('hidden');
  state.popoverDatasetId = null;
}

export function initPopover({ onLaunch }) {
  onLaunchView = onLaunch;

  popoverCloseBtn.addEventListener('click', closePopover);
  popoverSelectAll.addEventListener('change', () => {
    if (!state.popoverDatasetId) return;
    state.datasetPrefs[state.popoverDatasetId].selectAll = popoverSelectAll.checked;
    syncPopoverDisabled();
  });

  popoverDecBtn.addEventListener('click', () => updatePopoverCount(parseInt(popoverCountInput.value, 10) - 1));
  popoverIncBtn.addEventListener('click', () => updatePopoverCount(parseInt(popoverCountInput.value, 10) + 1));
  popoverCountInput.addEventListener('change', () => updatePopoverCount(popoverCountInput.value));

  const launch = (mode) => {
    if (!state.popoverDatasetId) return;
    const dsId = state.popoverDatasetId;
    const pref = state.datasetPrefs[dsId];
    const maxItems = pref.selectAll ? null : pref.count;
    const classFilter = pref.classFilter || 'all';
    closePopover();
    onLaunchView(dsId, maxItems, classFilter, mode);
  };

  popoverWaveformAllBtn.addEventListener('click', () => launch('waveform'));
  popoverDftAllBtn.addEventListener('click', () => launch('dft'));

  document.addEventListener('click', (e) => {
    if (!folderPopover.classList.contains('hidden')) {
      if (!folderPopover.contains(e.target) && !e.target.closest('.dots-btn') && !e.target.closest('.rail-btn')) {
        closePopover();
      }
    }
  });
}
