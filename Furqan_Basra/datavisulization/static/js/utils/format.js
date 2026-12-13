export function formatTime(sec) {
  if (!Number.isFinite(sec) || sec < 0) sec = 0;
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, '0');
  return `${String(m).padStart(2, '0')}:${s}`;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function clinicalDotClass(item) {
  const cls = item.clinical_class || 'other';
  return `dot-${['normal', 'copd', 'pneumonia'].includes(cls) ? cls : 'other'}`;
}

export function diagnosisBadgeHtml(item) {
  const label = diagnosisBadgeLabel(item);
  return `<span class="clinical-pill"><span class="w-1.5 h-1.5 rounded-full ${clinicalDotClass(item)}"></span><span>${label}</span></span>`;
}

export function diagnosisBadgeLabel(item) {
  if (
    item.dataset_id === 'bracets' &&
    item.clinical_class === 'pneumonia' &&
    item.diagnosis.toLowerCase() === 'infection'
  ) {
    return 'Infection (Pneumonia)';
  }
  return item.diagnosis;
}

export function buildDistributionBar(counts = {}, mini = false) {
  const order = ['normal', 'copd', 'pneumonia', 'other'];
  const total = order.reduce((s, k) => s + (counts[k] || 0), 0) || 1;
  const labels = { normal: 'Normal', copd: 'COPD', pneumonia: 'Pneumonia', other: 'Other' };
  const bar = document.createElement('div');
  bar.className = `dist-bar${mini ? ' dist-bar--mini' : ''}`;
  order.forEach((k, i) => {
    const n = counts[k] || 0;
    if (!n) return;
    const seg = document.createElement('span');
    seg.className = `dot-${k}`;
    seg.style.flex = `${n} 1 0`;
    seg.style.animationDelay = `${i * 45}ms`;
    seg.title = `${labels[k]}: ${n.toLocaleString()} (${((n / total) * 100).toFixed(1)}%)`;
    bar.appendChild(seg);
  });
  return bar;
}
