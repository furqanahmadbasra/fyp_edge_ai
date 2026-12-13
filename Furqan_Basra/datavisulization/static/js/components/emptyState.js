import { state } from '../state.js';
import { buildDistributionBar } from '../utils/format.js';

const emptyQuickStart = document.getElementById('emptyQuickStart');

export function renderEmptyQuickStart(onOpen) {
  emptyQuickStart.innerHTML = '';

  state.datasets.forEach((ds, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'surface-card anim-enter p-4 text-left group flex flex-col justify-between';
    btn.style.setProperty('--i', idx + 3);
    btn.innerHTML = `
      <div>
        <div class="flex items-center justify-between gap-2">
          <span class="text-[13px] font-semibold text-primary">${ds.name}</span>
          <span class="text-[11px] font-mono group-hover:translate-x-0.5 transition-transform" style="color: var(--accent-text)">Open →</span>
        </div>
        <div class="text-[11px] text-secondary mt-1 leading-snug">${ds.subtitle}</div>
      </div>
      <div class="mt-4">
        <div class="mini-dist"></div>
        <div class="mt-2 text-[10px] font-mono text-muted">${ds.total_files.toLocaleString()} recordings</div>
      </div>
    `;
    btn.querySelector('.mini-dist').appendChild(buildDistributionBar(ds.class_counts || {}, true));
    btn.addEventListener('click', () => {
      const pref = state.datasetPrefs[ds.id] || { count: 10, selectAll: false, classFilter: 'all' };
      onOpen(ds.id, pref.selectAll ? null : pref.count, pref.classFilter || 'all');
    });
    emptyQuickStart.appendChild(btn);
  });
}
