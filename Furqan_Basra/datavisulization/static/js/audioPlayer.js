import { state } from './state.js';
import { formatTime } from './utils/format.js';
import { drawWaveform, getAudioProgress } from './components/waveformCanvas.js';

const globalAudioBadge = document.getElementById('globalAudioBadge');
const globalPlayingName = document.getElementById('globalPlayingName');
const globalStopBtn = document.getElementById('globalStopBtn');

export function setPlayIcon(btnEl, playing) {
  if (!btnEl) return;
  btnEl.innerHTML = playing
    ? `<svg class="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><path d="M5 4h3v12H5V4zm7 0h3v12h-3V4z"/></svg>`
    : `<svg class="w-4 h-4 translate-x-0.5" fill="currentColor" viewBox="0 0 20 20"><path d="M6.3 3.8A1 1 0 005 4.6v10.8a1 1 0 001.3.8l9.5-5.4a1 1 0 000-1.7L6.3 3.8z"/></svg>`;
}

function resetPreviousCardUi() {
  if (!state.playingCardCtx) return;
  const { item, canvas, timeEl, btnEl, rawBtnEl } = state.playingCardCtx;
  if (btnEl) setPlayIcon(btnEl, false);
  if (timeEl) timeEl.textContent = '00:00.0';
  if (canvas) drawWaveform(canvas, item, 0);
  if (rawBtnEl) {
    const span = rawBtnEl.querySelector('span');
    if (span) span.textContent = 'Play';
  }
}

export function stopAudio() {
  state.audio.pause();
  state.audio.currentTime = 0;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  resetPreviousCardUi();
  state.playingKey = null;
  state.playingCardCtx = null;
  globalAudioBadge.classList.add('hidden');
  globalAudioBadge.classList.remove('flex');
}

function showGlobalPlaying(filename) {
  globalPlayingName.textContent = filename;
  globalAudioBadge.classList.remove('hidden');
  globalAudioBadge.classList.add('flex');
}

export function startPlayheadLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);
  const tick = () => {
    if (!state.playingCardCtx || state.audio.paused) return;
    const { item, canvas, timeEl } = state.playingCardCtx;
    if (timeEl) timeEl.textContent = formatTime(state.audio.currentTime);
    if (canvas) drawWaveform(canvas, item, getAudioProgress(item));
    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

export function toggleWaveformPlay(item, canvas, timeEl, btnEl) {
  const key = `${item.dataset_id}:${item.index}`;
  if (state.playingKey === key) {
    if (state.audio.paused) {
      state.audio.play();
      setPlayIcon(btnEl, true);
      startPlayheadLoop();
    } else {
      state.audio.pause();
      setPlayIcon(btnEl, false);
      if (state.rafId) cancelAnimationFrame(state.rafId);
    }
    return;
  }
  seekAndPlayWaveform(item, canvas, timeEl, btnEl, 0);
}

export function seekAndPlayWaveform(item, canvas, timeEl, btnEl, ratio) {
  const key = `${item.dataset_id}:${item.index}`;
  if (state.playingKey !== key) {
    resetPreviousCardUi();
    state.playingKey = key;
    state.playingCardCtx = { item, canvas, timeEl, btnEl };
    state.audio.src = item.audio_url;
    state.audio.onloadedmetadata = () => {
      if (ratio > 0) state.audio.currentTime = ratio * (state.audio.duration || item.duration_sec);
      state.audio.play();
    };
  } else {
    state.audio.currentTime = ratio * (state.audio.duration || item.duration_sec);
    state.audio.play();
  }
  setPlayIcon(btnEl, true);
  showGlobalPlaying(item.filename);
  startPlayheadLoop();
}

export function toggleRawAudioPlay(item, rawBtnEl) {
  const key = `${item.dataset_id}:${item.index}`;
  if (state.playingKey === key && !state.audio.paused) {
    stopAudio();
    return;
  }
  if (state.playingKey && state.playingKey !== key) {
    stopAudio();
  }
  state.playingKey = key;
  state.playingCardCtx = { item, rawBtnEl };
  state.audio.src = item.audio_url;
  state.audio.play();
  const span = rawBtnEl.querySelector('span');
  if (span) span.textContent = 'Pause';
  showGlobalPlaying(item.filename);
}

export function initAudioPlayer() {
  state.audio.addEventListener('ended', stopAudio);
  globalStopBtn.addEventListener('click', stopAudio);
}
