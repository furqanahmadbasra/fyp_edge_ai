export async function fetchDatasets() {
  const res = await fetch('/api/datasets');
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchWaveformsBatch({ datasetId, offset, limit, maxItems, classFilter }) {
  const params = new URLSearchParams({
    offset: String(offset),
    limit: String(limit),
    max_items: String(maxItems),
    class_filter: classFilter || 'all',
  });
  const res = await fetch(`/api/datasets/${encodeURIComponent(datasetId)}/waveforms?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchRawSamplesSlice({ datasetId, index, offset = 0, limit = 100 }) {
  const params = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  const res = await fetch(`/api/audio/${encodeURIComponent(datasetId)}/${index}/samples?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchRawDft({ datasetId, index, bins = 360 }) {
  const params = new URLSearchParams({ bins: String(bins) });
  const res = await fetch(`/api/audio/${encodeURIComponent(datasetId)}/${index}/dft?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
