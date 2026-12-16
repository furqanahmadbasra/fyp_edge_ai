import { state } from '../state.js';
import { fetchRawSamplesSlice } from '../api.js';
import { diagnosisBadgeHtml, formatBytes } from '../utils/format.js';
import { toggleRawAudioPlay } from '../audioPlayer.js';

export function buildRawDataCard(item) {
  const cardKey = `${item.dataset_id}:${item.index}`;
  const isThisPlaying = state.playingKey === cardKey && !state.audio.paused;

  const card = document.createElement('article');
  card.className = 'surface-card p-5 space-y-4';

  card.innerHTML = `
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b" style="border-color: var(--border-subtle)">
      <div class="flex flex-wrap items-center gap-2 min-w-0">
        <span class="meta-chip font-mono">#${item.index + 1}</span>
        <span class="text-[13px] font-semibold text-primary font-mono truncate max-w-[320px]" title="${item.rel_path}">${item.filename}</span>
        ${diagnosisBadgeHtml(item)}
        <span class="meta-chip font-mono">${item.patient_id}</span>
        <span class="meta-chip">${item.device_or_mode}</span>
      </div>

      <button type="button" class="raw-play-btn h-8 px-3 rounded-lg accent-btn text-xs font-medium inline-flex items-center gap-1.5">
        <span>${isThisPlaying ? 'Pause' : 'Play'}</span>
      </button>
    </div>

    <div class="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2 text-[11px]">
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">File Size</div>
        <div class="font-mono text-primary mt-0.5">${formatBytes(item.file_size_bytes)}</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">Encoding</div>
        <div class="font-mono text-primary mt-0.5">${item.subtype} (${item.channels}ch)</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">Sample Rate</div>
        <div class="font-mono mt-0.5" style="color: var(--accent-text)">${item.sample_rate.toLocaleString()} Hz</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">Samples</div>
        <div class="font-mono text-primary mt-0.5">${item.num_samples.toLocaleString()}</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">Duration</div>
        <div class="font-mono text-primary mt-0.5">${item.duration_sec.toFixed(3)}s</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">Float Range</div>
        <div class="font-mono text-primary mt-0.5 truncate" title="[${item.min_val}, ${item.max_val}]">[${(item.min_val ?? 0).toFixed(3)}, ${(item.max_val ?? 0).toFixed(3)}]</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">RMS</div>
        <div class="font-mono text-primary mt-0.5">${item.rms.toFixed(5)}</div>
      </div>
      <div class="px-3 py-2 rounded-lg inset-well">
        <div class="text-muted">DC Offset</div>
        <div class="font-mono text-primary mt-0.5">${item.dc_offset >= 0 ? '+' : ''}${item.dc_offset.toFixed(6)}</div>
      </div>
    </div>

    <div class="rounded-lg inset-well overflow-hidden">
      <div class="px-3.5 py-2 border-b flex flex-wrap items-center justify-between gap-2 text-[11px]" style="border-color: var(--border-subtle)">
        <div class="flex items-center gap-2 text-secondary">
          <span class="font-semibold text-primary">Raw Sample Array</span>
          <span class="sample-range-label font-mono text-secondary">Loading…</span>
          <span class="native-range-label font-mono text-muted hidden md:inline"></span>
        </div>

        <div class="flex items-center gap-1.5">
          <button type="button" class="prev-slice-btn h-7 px-2.5 rounded-md control-surface text-secondary hover:text-primary disabled:opacity-35">← Prev 100</button>
          <input type="number" min="0" max="${Math.max(0, item.num_samples - 1)}" value="0" class="jump-sample-input h-7 w-24 px-2 rounded-md control-surface font-mono text-center text-primary" title="Jump to sample index" />
          <button type="button" class="jump-slice-btn h-7 px-2.5 rounded-md control-surface text-primary">Go</button>
          <button type="button" class="next-slice-btn h-7 px-2.5 rounded-md control-surface text-secondary hover:text-primary disabled:opacity-35">Next 100 →</button>
          <button type="button" class="copy-slice-btn h-7 ml-1 px-2.5 rounded-md accent-btn font-medium">Copy JSON</button>
        </div>
      </div>

      <div class="max-h-56 overflow-y-auto">
        <table class="w-full text-left font-mono text-[11px]">
          <thead class="sticky top-0 control-surface text-muted border-b" style="border-color: var(--border-subtle)">
            <tr>
              <th class="py-2 px-3.5 font-medium">Sample [i]</th>
              <th class="py-2 px-3.5 font-medium">Time (s)</th>
              <th class="py-2 px-3.5 font-medium">Raw Native Value</th>
              <th class="py-2 px-3.5 font-medium">Normalized Float32</th>
            </tr>
          </thead>
          <tbody class="sample-tbody divide-y divide-white/[0.05] text-primary">
            <tr><td colspan="4" class="py-6 text-center text-muted">Reading raw .wav samples…</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  `;

  const playBtn = card.querySelector('.raw-play-btn');
  const rangeLabel = card.querySelector('.sample-range-label');
  const nativeRangeLabel = card.querySelector('.native-range-label');
  const tbody = card.querySelector('.sample-tbody');
  const prevBtn = card.querySelector('.prev-slice-btn');
  const nextBtn = card.querySelector('.next-slice-btn');
  const jumpInput = card.querySelector('.jump-sample-input');
  const jumpBtn = card.querySelector('.jump-slice-btn');
  const copyBtn = card.querySelector('.copy-slice-btn');

  let currentOffset = 0;
  let latestPayload = null;

  if (isThisPlaying) {
    state.playingCardCtx = { item, rawBtnEl: playBtn };
  }

  playBtn.addEventListener('click', () => toggleRawAudioPlay(item, playBtn));

  async function loadSlice(offset) {
    currentOffset = Math.max(0, Math.min(Math.max(0, item.num_samples - 1), offset));
    jumpInput.value = currentOffset;
    prevBtn.disabled = currentOffset === 0;
    nextBtn.disabled = currentOffset + 100 >= item.num_samples;

    const cacheKey = `${currentOffset}:100`;
    item._rawSlices = item._rawSlices || {};
    if (!item._rawSlices[cacheKey]) {
      tbody.innerHTML = `<tr><td colspan="4" class="py-6 text-center text-muted animate-pulse">Reading samples [${currentOffset}..${Math.min(item.num_samples - 1, currentOffset + 99)}]…</td></tr>`;
      item._rawSlices[cacheKey] = await fetchRawSamplesSlice({
        datasetId: item.dataset_id,
        index: item.index,
        offset: currentOffset,
        limit: 100,
      });
    }

    const data = item._rawSlices[cacheKey];
    latestPayload = data;
    const rows = data.rows || [];
    const endIdx = rows.length > 0 ? rows[rows.length - 1].sample_idx : currentOffset;
    rangeLabel.textContent = `[${currentOffset.toLocaleString()} .. ${endIdx.toLocaleString()}] of ${data.num_samples.toLocaleString()}`;
    if (data.stats) {
      nativeRangeLabel.textContent = `· ${data.native_dtype} [${data.stats.native_min} .. ${data.stats.native_max}] · ZCR ${data.stats.zero_crossings.toLocaleString()}`;
    }

    if (rows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="py-5 text-center text-muted">No samples available.</td></tr>`;
      return;
    }

    tbody.innerHTML = rows
      .map(
        (r) => `
          <tr class="hover:bg-white/[0.03]">
            <td class="py-1.5 px-3.5 text-muted">${r.sample_idx.toLocaleString()}</td>
            <td class="py-1.5 px-3.5 text-secondary">${r.time_sec.toFixed(6)}</td>
            <td class="py-1.5 px-3.5 text-primary">${Array.isArray(r.raw_native) ? r.raw_native.join(', ') : r.raw_native}</td>
            <td class="py-1.5 px-3.5" style="color: var(--accent-text)">${Array.isArray(r.float32) ? r.float32.join(', ') : r.float32}</td>
          </tr>
        `
      )
      .join('');
  }

  prevBtn.addEventListener('click', () => loadSlice(currentOffset - 100));
  nextBtn.addEventListener('click', () => loadSlice(currentOffset + 100));
  jumpBtn.addEventListener('click', () => loadSlice(parseInt(jumpInput.value, 10) || 0));
  jumpInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') loadSlice(parseInt(jumpInput.value, 10) || 0);
  });
  copyBtn.addEventListener('click', async () => {
    if (!latestPayload) return;
    await navigator.clipboard.writeText(JSON.stringify(latestPayload.rows, null, 2));
    copyBtn.textContent = 'Copied';
    setTimeout(() => {
      copyBtn.textContent = 'Copy JSON';
    }, 1200);
  });

  loadSlice(0);
  return card;
}
