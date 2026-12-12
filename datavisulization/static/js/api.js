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

export async function fetchBandpassComparison({ datasetId, index }) {
  const res = await fetch(`/api/audio/${encodeURIComponent(datasetId)}/${index}/bandpass`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchStftSpectrogram({ datasetId, index }) {
  const res = await fetch(`/api/audio/${encodeURIComponent(datasetId)}/${index}/stft`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchSlaneyLogMel({ datasetId, index, hopLength = 128 }) {
  const params = new URLSearchParams({ hop_length: String(hopLength) });
  const res = await fetch(`/api/audio/${encodeURIComponent(datasetId)}/${index}/logmel?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchCohortOverview() {
  const res = await fetch('/api/analytics/cohort');
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchPsdByClass() {
  const res = await fetch('/api/analytics/psd-by-class');
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchLogMelComparison({ sampleIdx = 0, hopLength = 128 }) {
  const params = new URLSearchParams({ sample_idx: String(sampleIdx), hop_length: String(hopLength) });
  const res = await fetch(`/api/analytics/logmel-comparison?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchTsneEmbedding({ perplexity = 25 }) {
  const params = new URLSearchParams({ perplexity: String(perplexity) });
  const res = await fetch(`/api/analytics/tsne?${params}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
