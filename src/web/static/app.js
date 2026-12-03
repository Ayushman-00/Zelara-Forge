const BUILTIN_PRESETS = ['hormozi', 'pillbox', 'minimal', 'neon'];

const STAGE_ORDER = ['ingest', 'groq_whisper', 'virality_ai', 'ready'];

const state = {
  jobs: [],
  activeJobId: null,
  job: null,
  activeClipId: null,
  trimMode: 'end',
  showFullTranscript: false,
  safeZoneVisible: false,
  selectedFile: null,
  brandKits: [],
  eventSource: null,
  eventSourceJobId: null,
  videoCacheBusters: new Map(),
  isAnalyzing: false,
  pollTimer: null,
};

const els = {};

function $(id) {
  return document.getElementById(id);
}

function cacheElements() {
  const ids = [
    'jobSelect',
    'openBrandKitBtn',
    'analyzeForm',
    'sourceUrlInput',
    'dropZone',
    'dropZoneLabel',
    'clearFileBtn',
    'fileInput',
    'customPromptInput',
    'analyzeBtn',
    'analyzeSpinner',
    'analyzeBtnLabel',
    'stageStepper',
    'jobStatusMessage',
    'jobProgressPct',
    'jobProgressBar',
    'jobErrorAlert',
    'jobErrorText',
    'emptyStatePanel',
    'studioWorkspace',
    'clipCountBadge',
    'selectAllClipsBtn',
    'clearSelectedClipsBtn',
    'renderSelectedBtn',
    'selectedCountBadge',
    'clipList',
    'inspectorRankBadge',
    'inspectorScoreBadge',
    'inspectorDurationBadge',
    'inspectorTimeRange',
    'inspectorJobTitle',
    'inspectorSaveState',
    'trimStartPill',
    'trimEndPill',
    'toggleFullTranscriptBtn',
    'wordBoundsReadout',
    'transcriptWords',
    'clipTitleInput',
    'clipHookBannerInput',
    'clipHashtagsInput',
    'clipDescriptionInput',
    'clipPresetSelect',
    'customizePresetLinkBtn',
    'layoutModeGroup',
    'toggleJumpCuts',
    'toggleBroll',
    'toggleCaptions',
    'brollCuesSection',
    'brollCuesList',
    'stageRenderMeta',
    'safeZoneToggleBtn',
    'phoneStage',
    'clipVideo',
    'videoPlaceholder',
    'placeholderTitle',
    'placeholderSubtitle',
    'placeholderProgressWrap',
    'placeholderProgressLabel',
    'placeholderProgressPct',
    'placeholderProgressBar',
    'stageRenderBtn',
    'safeZoneOverlay',
    'safeZoneHookPreview',
    'safeZoneTitlePreview',
    'renderOneBtn',
    'downloadMp4Btn',
    'openUploadModalBtn',
    'uploadStatusBanner',
    'brandKitModal',
    'closeBrandKitModalBtn',
    'cancelBrandKitBtn',
    'brandKitForm',
    'bkName',
    'bkFontName',
    'bkFontSize',
    'bkMarginV',
    'bkPrimaryColor',
    'bkPrimaryAss',
    'bkHighlightColor',
    'bkHighlightAss',
    'bkOutlineWidth',
    'bkBorderStyle',
    'bkMusicVolume',
    'bkWatermarkText',
    'bkUppercase',
    'bkHookEnabled',
    'saveBrandKitBtn',
    'previewPrimaryWord',
    'previewHighlightWord',
    'previewPrimaryWord2',
    'brandKitPreviewText',
    'uploadModal',
    'closeUploadModalBtn',
    'cancelUploadBtn',
    'uploadForm',
    'uploadTitleInput',
    'uploadDescInput',
    'uploadTagsInput',
    'uploadPrivacySelect',
    'uploadPublishAtInput',
    'uploadModalAlert',
    'submitUploadBtn',
    'toastStack',
  ];
  for (const id of ids) {
    els[id] = $(id);
  }
}

/* ---------- Formatting & Color Helpers ---------- */

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function formatTime(sec) {
  const numeric = Number(sec);
  if (!Number.isFinite(numeric) || numeric < 0) return '00:00.0';
  const totalTenths = Math.round(numeric * 10);
  const tenths = totalTenths % 10;
  const totalSecs = Math.floor(totalTenths / 10);
  const s = totalSecs % 60;
  const m = Math.floor(totalSecs / 60) % 60;
  const h = Math.floor(totalSecs / 3600);
  const mm = String(m).padStart(2, '0');
  const ss = String(s).padStart(2, '0');
  if (h > 0) {
    return `${h}:${mm}:${ss}.${tenths}`;
  }
  return `${mm}:${ss}.${tenths}`;
}

function formatDuration(sec) {
  const numeric = Number(sec);
  if (!Number.isFinite(numeric) || numeric < 0) return '0.0s';
  return `${numeric.toFixed(1)}s`;
}

function formatBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return '';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

function hexToAssColor(hex) {
  const clean = String(hex || '#ffffff').replace('#', '').trim();
  if (!/^[0-9a-fA-F]{6}$/.test(clean)) return '&H00FFFFFF';
  const rr = clean.slice(0, 2).toUpperCase();
  const gg = clean.slice(2, 4).toUpperCase();
  const bb = clean.slice(4, 6).toUpperCase();
  return `&H00${bb}${gg}${rr}`;
}

function assColorToHex(ass) {
  const clean = String(ass || '').trim();
  const m8 = /^&H([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})&?$/.exec(clean);
  if (m8) {
    return `#${m8[4]}${m8[3]}${m8[2]}`.toLowerCase();
  }
  const m6 = /^&H([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})&?$/.exec(clean);
  if (m6) {
    return `#${m6[3]}${m6[2]}${m6[1]}`.toLowerCase();
  }
  if (/^#[0-9a-fA-F]{6}$/.test(clean)) return clean.toLowerCase();
  return '#ffffff';
}

function parseHashtagsInput(raw) {
  const tokens = String(raw || '')
    .split(/[\s,]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  const seen = new Set();
  const out = [];
  for (const tok of tokens) {
    const tag = tok.startsWith('#') ? tok : `#${tok}`;
    const key = tag.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(tag);
    }
  }
  return out;
}

function showToast(message, variant = 'info') {
  if (!els.toastStack || !message) return;
  const toast = document.createElement('div');
  toast.className = `studio-toast ${
    variant === 'success' ? 'toast-success' : variant === 'error' ? 'toast-error' : ''
  }`;
  toast.textContent = message;
  els.toastStack.appendChild(toast);
  window.setTimeout(() => {
    if (toast.parentNode) toast.parentNode.removeChild(toast);
  }, 3800);
}

function setSaveState(label, tone = 'muted') {
  if (!els.inspectorSaveState) return;
  els.inspectorSaveState.textContent = label;
  els.inspectorSaveState.className = 'text-[11px] font-medium px-2.5 py-1 rounded-full ';
  if (tone === 'saving') {
    els.inspectorSaveState.className += 'bg-indigo-500/20 text-indigo-300 border border-indigo-500/30';
  } else if (tone === 'saved') {
    els.inspectorSaveState.className += 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30';
  } else if (tone === 'error') {
    els.inspectorSaveState.className += 'bg-rose-500/15 text-rose-300 border border-rose-500/30';
  } else {
    els.inspectorSaveState.className += 'bg-slate-800/80 text-slate-400';
  }
}

/* ---------- API Layer ---------- */

async function apiJson(url, options = {}) {
  const response = await fetch(url, options);
  let data = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    data = await response.json().catch(() => null);
  } else {
    const text = await response.text().catch(() => '');
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = text ? { detail: text } : null;
    }
  }
  if (!response.ok) {
    const errMsg =
      (data && (data.detail || data.error || data.message)) ||
      `Request failed (${response.status})`;
    const err = new Error(typeof errMsg === 'string' ? errMsg : JSON.stringify(errMsg));
    err.status = response.status;
    err.payload = data;
    throw err;
  }
  return data;
}

async function fetchJobs() {
  const data = await apiJson('/api/jobs');
  state.jobs = Array.isArray(data?.jobs) ? data.jobs : [];
  renderJobSelector();
  return state.jobs;
}

async function fetchBrandKits() {
  try {
    const data = await apiJson('/api/brand-kits');
    const kits = Array.isArray(data?.brand_kits) ? data.brand_kits : [];
    state.brandKits = kits;
  } catch {
    state.brandKits = [];
  }
  renderPresetOptions();
}

async function fetchJob(jobId) {
  if (!jobId) return null;
  const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
  applyLoadedJob(job);
  return job;
}

/* ---------- Domain Helpers ---------- */

function getSortedClips() {
  const clips = Array.isArray(state.job?.clips) ? state.job.clips : [];
  return [...clips].sort((a, b) => {
    const scoreDiff = Number(b?.virality_score ?? 0) - Number(a?.virality_score ?? 0);
    if (scoreDiff !== 0) return scoreDiff;
    return Number(a?.start ?? 0) - Number(b?.start ?? 0);
  });
}

function getActiveClip() {
  const sorted = getSortedClips();
  if (!sorted.length) {
    state.activeClipId = null;
    return null;
  }
  const match = sorted.find((c) => c.clip_id === state.activeClipId);
  if (match) return match;
  state.activeClipId = sorted[0].clip_id;
  return sorted[0];
}

function mergeClipIntoJob(updatedClip) {
  if (!updatedClip || !updatedClip.clip_id || !state.job) return;
  const clips = Array.isArray(state.job.clips) ? [...state.job.clips] : [];
  const idx = clips.findIndex((c) => c.clip_id === updatedClip.clip_id);
  if (idx >= 0) {
    clips[idx] = { ...clips[idx], ...updatedClip };
  } else {
    clips.push(updatedClip);
  }
  state.job.clips = clips;
}

function getClipDuration(clip) {
  if (!clip) return 0;
  if (Number.isFinite(Number(clip.duration)) && Number(clip.duration) >= 0) {
    return Number(clip.duration);
  }
  const s = Number(clip.start ?? 0);
  const e = Number(clip.end ?? 0);
  return Math.max(0, e - s);
}

function getFourSubScores(breakdown) {
  const b = breakdown && typeof breakdown === 'object' ? breakdown : {};
  const hook = Number(b.hook ?? 0) || 0;
  const flow = Number(b.flow ?? 0) || 0;
  const emotion = Number(b.emotion ?? b.engagement ?? 0) || 0;
  const shareability = Number(b.shareability ?? b.value ?? 0) || 0;
  const maxVal = Math.max(hook, flow, emotion, shareability);
  const scaleMax = maxVal <= 25 ? 25 : 100;

  return [
    { label: 'Hook', value: hook, pct: clamp((hook / scaleMax) * 100, 0, 100), scaleMax },
    { label: 'Flow', value: flow, pct: clamp((flow / scaleMax) * 100, 0, 100), scaleMax },
    { label: 'Emotion', value: emotion, pct: clamp((emotion / scaleMax) * 100, 0, 100), scaleMax },
    { label: 'Shareability', value: shareability, pct: clamp((shareability / scaleMax) * 100, 0, 100), scaleMax },
  ];
}

function resolveWordBounds(clip, transcriptWords) {
  if (!clip || !Array.isArray(transcriptWords) || transcriptWords.length === 0) {
    return { startIdx: null, endIdx: null };
  }
  const maxIdx = transcriptWords.length - 1;
  if (Number.isInteger(clip.start_word_idx) && Number.isInteger(clip.end_word_idx)) {
    const startIdx = clamp(clip.start_word_idx, 0, maxIdx);
    const endIdx = clamp(clip.end_word_idx, startIdx, maxIdx);
    return { startIdx, endIdx };
  }

  const clipStart = Number(clip.start ?? 0);
  const clipEnd = Number(clip.end ?? 0);
  let startIdx = transcriptWords.findIndex((w) => Number(w.end) > clipStart);
  if (startIdx < 0) startIdx = 0;

  let endIdx = startIdx;
  for (let i = startIdx; i < transcriptWords.length; i += 1) {
    if (Number(transcriptWords[i].start) < clipEnd) {
      endIdx = i;
    } else {
      break;
    }
  }
  return { startIdx, endIdx: Math.max(startIdx, endIdx) };
}

function normalizeStageKey(stage, status) {
  const rawStage = String(stage || '').toLowerCase().trim();
  const rawStatus = String(status || '').toLowerCase().trim();

  if (rawStatus === 'failed' || rawStage === 'error' || rawStage === 'failed') {
    return 'failed';
  }
  if (
    rawStage === 'ready' ||
    rawStage === 'completed' ||
    rawStage === 'done' ||
    rawStage === 'rendered' ||
    rawStatus === 'ready' ||
    rawStatus === 'completed'
  ) {
    return 'ready';
  }
  if (rawStage.includes('viral') || rawStage.includes('curat') || rawStage.includes('llm') || rawStage.includes('score')) {
    return 'virality_ai';
  }
  if (rawStage.includes('whisper') || rawStage.includes('transcrib') || rawStage.includes('groq')) {
    return 'groq_whisper';
  }
  if (rawStage.includes('ingest') || rawStage.includes('download') || rawStage.includes('audio') || rawStatus === 'queued' || rawStatus === 'running') {
    return 'ingest';
  }
  return '';
}

function updateQueryParamJobId(jobId) {
  if (!jobId) return;
  try {
    const url = new URL(window.location.href);
    url.searchParams.set('job_id', jobId);
    window.history.replaceState({}, '', url.toString());
  } catch {
    // Ignore history restrictions if any
  }
}

/* ---------- SSE Connection ---------- */

function closeJobEvents() {
  if (state.pollTimer) {
    window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
    state.eventSourceJobId = null;
  }
}

function parseSseEventData(event) {
  if (!event || typeof event.data !== 'string') return null;
  const trimmed = event.data.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    return null;
  }
}

function connectJobEvents(jobId) {
  if (!jobId) return;
  if (state.eventSource && state.eventSourceJobId === jobId && state.eventSource.readyState !== EventSource.CLOSED) {
    return;
  }
  closeJobEvents();

  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  state.eventSource = es;
  state.eventSourceJobId = jobId;

  es.addEventListener('snapshot', (event) => {
    const payload = parseSseEventData(event);
    if (!payload) return;
    const jobObj = payload.job || payload;
    if (jobObj && jobObj.job_id) {
      applyLoadedJob(jobObj, { keepSse: true });
    }
  });

  es.addEventListener('stage', async (event) => {
    const payload = parseSseEventData(event);
    if (!payload || !state.job) return;
    if (payload.stage !== undefined) state.job.stage = payload.stage;
    if (payload.status !== undefined) state.job.status = payload.status;
    if (payload.progress !== undefined) state.job.progress = payload.progress;
    if (payload.message !== undefined) state.job.message = payload.message;
    if (payload.error !== undefined) state.job.error = payload.error;

    renderPipelineStatus();
    renderJobSelector();

    const normalized = normalizeStageKey(state.job.stage, state.job.status);
    if (normalized === 'ready' || normalized === 'failed') {
      setAnalyzeBusy(false);
      try {
        await Promise.all([fetchJob(jobId), fetchJobs()]);
      } catch {
        // Ignore transient sync error
      }
    }
  });

  es.addEventListener('clip_updated', (event) => {
    const payload = parseSseEventData(event);
    if (!payload || !state.job) return;
    const clip = payload.clip || payload;
    if (payload.transcript && Array.isArray(payload.transcript.words)) {
      state.job.transcript = payload.transcript;
    }
    if (clip && clip.clip_id) {
      mergeClipIntoJob(clip);
      renderWorkspace();
    }
  });

  es.addEventListener('clip_progress', (event) => {
    const payload = parseSseEventData(event);
    if (!payload || !state.job) return;
    const clipId = payload.clip_id || payload.clip?.clip_id;
    if (!clipId) return;

    const existing = (state.job.clips || []).find((c) => c.clip_id === clipId) || { clip_id: clipId };
    const nextClip = {
      ...existing,
      ...(payload.clip || {}),
      clip_id: clipId,
    };
    if (payload.render_status !== undefined) nextClip.render_status = payload.render_status;
    if (payload.render_progress !== undefined) nextClip.render_progress = payload.render_progress;
    if (payload.render_error !== undefined) nextClip.render_error = payload.render_error;
    if (payload.render_result !== undefined) nextClip.render_result = payload.render_result;

    if (nextClip.render_status === 'rendered') {
      state.videoCacheBusters.set(clipId, Date.now());
    }

    mergeClipIntoJob(nextClip);
    renderClipList();
    if (state.activeClipId === clipId) {
      renderStage();
      renderInspectorHeader(getActiveClip());
    }
  });

  es.addEventListener('render_complete', async (event) => {
    const payload = parseSseEventData(event);
    if (payload?.clip_id) {
      state.videoCacheBusters.set(payload.clip_id, Date.now());
    }
    try {
      await fetchJob(jobId);
      await fetchJobs();
      showToast('Render pipeline finished', 'success');
    } catch {
      // Ignore refresh failure
    }
  });

  es.addEventListener('error', (event) => {
    const payload = parseSseEventData(event);
    if (payload && (payload.error || payload.message)) {
      if (state.job) {
        state.job.error = payload.error || payload.message;
        state.job.status = 'failed';
      }
      setAnalyzeBusy(false);
      renderPipelineStatus();
      showToast(payload.error || payload.message, 'error');
      return;
    }
    // Native EventSource disconnect/close without JSON data
    if (es.readyState === EventSource.CLOSED) {
      state.eventSource = null;
      state.eventSourceJobId = null;
      if (state.isAnalyzing && state.activeJobId === jobId) {
        state.pollTimer = window.setTimeout(async () => {
          state.pollTimer = null;
          try {
            await fetchJob(jobId);
          } catch {
            // Ignore transient poll error
          }
        }, 2000);
      }
    }
  });
}

/* ---------- Rendering ---------- */

function applyLoadedJob(job, options = {}) {
  if (!job || !job.job_id) return;
  const jobChanged = state.activeJobId !== job.job_id;
  state.activeJobId = job.job_id;
  state.job = job;
  if (jobChanged) {
    state.activeClipId = null;
    state.showFullTranscript = false;
  }

  updateQueryParamJobId(job.job_id);
  const stageKey = normalizeStageKey(job.stage, job.status);
  setAnalyzeBusy(stageKey === 'ingest' || stageKey === 'groq_whisper' || stageKey === 'virality_ai');

  renderJobSelector();
  renderPipelineStatus();
  renderWorkspace();

  if (!options.keepSse) {
    connectJobEvents(job.job_id);
  }
}

function renderJobSelector() {
  if (!els.jobSelect) return;
  els.jobSelect.innerHTML = '';

  const jobs = [...state.jobs];
  if (state.job && state.job.job_id && !jobs.some((j) => j.job_id === state.job.job_id)) {
    jobs.unshift({
      job_id: state.job.job_id,
      title: state.job.title,
      status: state.job.status,
      stage: state.job.stage,
      clips_count: Array.isArray(state.job.clips) ? state.job.clips.length : 0,
    });
  }

  if (jobs.length === 0) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = 'No jobs yet';
    opt.className = 'bg-[#131822] text-slate-300';
    els.jobSelect.appendChild(opt);
    return;
  }

  for (const job of jobs) {
    const opt = document.createElement('option');
    opt.value = job.job_id;
    opt.className = 'bg-[#131822] text-slate-100';
    const count = job.clips_count ?? (Array.isArray(job.clips) ? job.clips.length : 0);
    const labelTitle = job.title ? job.title : job.job_id;
    opt.textContent = `${labelTitle} (${count} clips • ${job.stage || job.status || 'ready'})`;
    if (job.job_id === state.activeJobId) {
      opt.selected = true;
    }
    els.jobSelect.appendChild(opt);
  }
}

function renderPresetOptions() {
  if (!els.clipPresetSelect) return;
  const names = [];
  const seen = new Set();

  for (const builtin of BUILTIN_PRESETS) {
    seen.add(builtin);
    names.push(builtin);
  }
  for (const kit of state.brandKits) {
    const name = typeof kit === 'string' ? kit : kit?.name;
    if (name && !seen.has(name)) {
      seen.add(name);
      names.push(name);
    }
  }

  const activeClip = getActiveClip();
  const currentPreset = activeClip?.preset || 'hormozi';
  if (currentPreset && !seen.has(currentPreset)) {
    names.push(currentPreset);
  }

  els.clipPresetSelect.innerHTML = '';
  for (const name of names) {
    const opt = document.createElement('option');
    opt.value = name;
    opt.textContent = name.charAt(0).toUpperCase() + name.slice(1);
    if (name === currentPreset) opt.selected = true;
    els.clipPresetSelect.appendChild(opt);
  }
}

function renderPipelineStatus() {
  const job = state.job;
  const steps = els.stageStepper ? Array.from(els.stageStepper.querySelectorAll('.stage-step')) : [];

  if (!job) {
    for (const stepEl of steps) {
      stepEl.classList.remove('is-active', 'is-done', 'is-error');
    }
    if (els.jobStatusMessage) {
      els.jobStatusMessage.textContent = 'Paste a YouTube link or upload a video to begin';
    }
    if (els.jobProgressPct) els.jobProgressPct.textContent = '0%';
    if (els.jobProgressBar) els.jobProgressBar.style.width = '0%';
    if (els.jobErrorAlert) els.jobErrorAlert.classList.add('hidden');
    return;
  }

  const normalized = normalizeStageKey(job.stage, job.status);
  const activeIdx = STAGE_ORDER.indexOf(normalized);
  const progress = clamp(Number(job.progress ?? (normalized === 'ready' ? 100 : 0)), 0, 100);

  for (const stepEl of steps) {
    const key = stepEl.dataset.step;
    const idx = STAGE_ORDER.indexOf(key);
    stepEl.classList.remove('is-active', 'is-done', 'is-error');

    if (normalized === 'failed') {
      if (idx === 0) stepEl.classList.add('is-error');
    } else if (normalized === 'ready') {
      stepEl.classList.add('is-done');
    } else if (activeIdx >= 0) {
      if (idx < activeIdx) stepEl.classList.add('is-done');
      else if (idx === activeIdx) stepEl.classList.add('is-active');
    }
  }

  if (els.jobStatusMessage) {
    els.jobStatusMessage.textContent =
      job.message ||
      (normalized === 'ready'
        ? `Loaded "${job.title || job.job_id}"`
        : normalized === 'failed'
        ? 'Analysis failed'
        : `Stage: ${job.stage || job.status || 'processing'}`);
  }
  if (els.jobProgressPct) els.jobProgressPct.textContent = `${Math.round(progress)}%`;
  if (els.jobProgressBar) els.jobProgressBar.style.width = `${progress}%`;

  if (job.error) {
    if (els.jobErrorText) els.jobErrorText.textContent = job.error;
    if (els.jobErrorAlert) els.jobErrorAlert.classList.remove('hidden');
  } else if (els.jobErrorAlert) {
    els.jobErrorAlert.classList.add('hidden');
  }
}

function renderWorkspace() {
  const clips = getSortedClips();
  const hasClips = Boolean(state.job && clips.length > 0);

  if (!hasClips) {
    if (els.emptyStatePanel) els.emptyStatePanel.classList.remove('hidden');
    if (els.studioWorkspace) els.studioWorkspace.classList.add('hidden');
    return;
  }

  if (els.emptyStatePanel) els.emptyStatePanel.classList.add('hidden');
  if (els.studioWorkspace) els.studioWorkspace.classList.remove('hidden');

  const activeClip = getActiveClip();
  renderClipList();
  renderInspector(activeClip);
  renderStage();
}

function getRenderBadgeInfo(clip) {
  const status = String(clip?.render_status || 'idle').toLowerCase();
  const pct = clamp(Number(clip?.render_progress ?? 0), 0, 100);
  if (status === 'rendered') {
    return { text: 'Rendered', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35' };
  }
  if (status === 'rendering') {
    return { text: `Rendering ${Math.round(pct)}%`, cls: 'bg-indigo-500/20 text-indigo-300 border-indigo-500/40' };
  }
  if (status === 'queued') {
    return { text: 'Queued', cls: 'bg-amber-500/15 text-amber-300 border-amber-500/35' };
  }
  if (status === 'failed') {
    return { text: 'Failed', cls: 'bg-rose-500/15 text-rose-300 border-rose-500/35' };
  }
  return { text: 'Unrendered', cls: 'bg-slate-800 text-slate-400 border-slate-700' };
}

function renderClipList() {
  if (!els.clipList) return;
  const sorted = getSortedClips();
  els.clipList.innerHTML = '';

  const selectedClips = sorted.filter((c) => Boolean(c.selected));
  if (els.clipCountBadge) els.clipCountBadge.textContent = String(sorted.length);
  if (els.selectedCountBadge) els.selectedCountBadge.textContent = String(selectedClips.length);
  if (els.renderSelectedBtn) {
    els.renderSelectedBtn.disabled = selectedClips.length === 0 || !state.activeJobId;
  }

  sorted.forEach((clip, idx) => {
    const isActive = clip.clip_id === state.activeClipId;
    const score = Math.round(clamp(Number(clip.virality_score ?? 0), 0, 99));
    const tierClass = score >= 85 ? 'tier-high' : score >= 70 ? 'tier-mid' : 'tier-low';
    const subScores = getFourSubScores(clip.breakdown);
    const badgeInfo = getRenderBadgeInfo(clip);
    const rationale =
      clip.breakdown?.rationale ||
      clip.hook_line ||
      clip.description ||
      'Strong story arc with clear hook and payoff';

    const card = document.createElement('article');
    card.className = `clip-card ${isActive ? 'is-selected-clip' : ''}`;
    card.dataset.clipId = clip.clip_id;
    card.tabIndex = 0;

    // Header row: checkbox + rank/score + title + duration
    const topRow = document.createElement('div');
    topRow.className = 'flex items-start gap-2.5';

    const checkLabel = document.createElement('label');
    checkLabel.className = 'pt-0.5 flex items-center cursor-pointer';
    checkLabel.title = 'Select clip for batch render';
    checkLabel.addEventListener('click', (e) => e.stopPropagation());

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = Boolean(clip.selected);
    checkbox.className = 'clip-select-checkbox w-4 h-4 rounded border-slate-600 bg-[#0B0E14] text-indigo-500 cursor-pointer';
    checkbox.setAttribute('aria-label', `Select clip ${clip.title || clip.clip_id} for render`);
    checkbox.addEventListener('change', async (e) => {
      e.stopPropagation();
      const nextSelected = checkbox.checked;
      clip.selected = nextSelected;
      updateBatchRenderControls();
      await patchClip(clip.clip_id, { selected: nextSelected }, { silentSync: true });
    });
    checkLabel.appendChild(checkbox);

    const scoreBadge = document.createElement('div');
    scoreBadge.className = `virality-badge ${tierClass} shrink-0`;
    const scoreNum = document.createElement('span');
    scoreNum.className = 'text-sm font-extrabold';
    scoreNum.textContent = String(score);
    const scoreLabel = document.createElement('span');
    scoreLabel.className = 'text-[8px] uppercase tracking-wider opacity-80 mt-0.5';
    scoreLabel.textContent = 'Score';
    scoreBadge.append(scoreNum, scoreLabel);

    const metaCol = document.createElement('div');
    metaCol.className = 'min-w-0 flex-1';

    const titleLine = document.createElement('div');
    titleLine.className = 'flex items-center justify-between gap-1.5';

    const rankTitle = document.createElement('h3');
    rankTitle.className = 'text-xs font-bold text-slate-100 truncate';
    rankTitle.textContent = `#${idx + 1} ${clip.title || clip.clip_id}`;
    rankTitle.title = clip.title || clip.clip_id;

    const durBadge = document.createElement('span');
    durBadge.className = 'px-1.5 py-0.5 rounded bg-slate-800/90 text-[10px] font-mono text-slate-300 shrink-0 tabular-nums';
    durBadge.textContent = formatDuration(getClipDuration(clip));

    titleLine.append(rankTitle, durBadge);

    const statusLine = document.createElement('div');
    statusLine.className = 'flex items-center justify-between gap-1.5 mt-1';

    const timeText = document.createElement('span');
    timeText.className = 'text-[10px] font-mono text-slate-400 tabular-nums';
    timeText.textContent = `${formatTime(clip.start)} – ${formatTime(clip.end)}`;

    const renderBadge = document.createElement('span');
    renderBadge.className = `px-1.5 py-0.5 rounded-md text-[10px] font-semibold border ${badgeInfo.cls}`;
    renderBadge.textContent = badgeInfo.text;

    statusLine.append(timeText, renderBadge);
    metaCol.append(titleLine, statusLine);
    topRow.append(checkLabel, scoreBadge, metaCol);

    // 1-line rationale
    const rationaleEl = document.createElement('p');
    rationaleEl.className = 'text-[11px] text-slate-400 mt-2 truncate';
    rationaleEl.textContent = rationale;
    rationaleEl.title = rationale;

    // 4 mini progress bars
    const barsGrid = document.createElement('div');
    barsGrid.className = 'grid grid-cols-2 gap-x-3 gap-y-1.5 mt-2.5';

    for (const metric of subScores) {
      const item = document.createElement('div');
      item.className = 'space-y-0.5';

      const row = document.createElement('div');
      row.className = 'flex items-center justify-between text-[10px]';
      const lbl = document.createElement('span');
      lbl.className = 'text-slate-400 font-medium';
      lbl.textContent = metric.label;
      const val = document.createElement('span');
      val.className = 'font-mono text-slate-300 tabular-nums';
      val.textContent = metric.scaleMax === 25 ? `${metric.value}/25` : `${metric.value}`;
      row.append(lbl, val);

      const track = document.createElement('div');
      track.className = 'h-1 w-full rounded-full bg-slate-800 overflow-hidden';
      const fill = document.createElement('div');
      fill.className = 'h-full rounded-full bg-gradient-to-r from-indigo-500 to-violet-400';
      fill.style.width = `${metric.pct.toFixed(1)}%`;
      track.appendChild(fill);

      item.append(row, track);
      barsGrid.appendChild(item);
    }

    card.append(topRow, rationaleEl, barsGrid);

    card.addEventListener('click', () => {
      if (state.activeClipId !== clip.clip_id) {
        state.activeClipId = clip.clip_id;
        state.showFullTranscript = false;
        renderClipList();
        renderInspector(clip);
        renderStage();
      }
    });

    card.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        card.click();
      }
    });

    els.clipList.appendChild(card);
  });
}

function updateBatchRenderControls() {
  const sorted = getSortedClips();
  const selectedCount = sorted.filter((c) => Boolean(c.selected)).length;
  if (els.selectedCountBadge) els.selectedCountBadge.textContent = String(selectedCount);
  if (els.renderSelectedBtn) {
    els.renderSelectedBtn.disabled = selectedCount === 0 || !state.activeJobId;
  }
}

function renderInspectorHeader(clip) {
  if (!clip) return;
  const sorted = getSortedClips();
  const rank = sorted.findIndex((c) => c.clip_id === clip.clip_id) + 1;

  if (els.inspectorRankBadge) els.inspectorRankBadge.textContent = `#${Math.max(1, rank)}`;
  if (els.inspectorScoreBadge) {
    els.inspectorScoreBadge.textContent = `Score ${Math.round(Number(clip.virality_score ?? 0))}`;
  }
  if (els.inspectorDurationBadge) {
    els.inspectorDurationBadge.textContent = formatDuration(getClipDuration(clip));
  }
  if (els.inspectorTimeRange) {
    els.inspectorTimeRange.textContent = `${formatTime(clip.start)} – ${formatTime(clip.end)}`;
  }
  if (els.inspectorJobTitle) {
    els.inspectorJobTitle.textContent = state.job?.title || state.job?.source_url || state.job?.job_id || '';
  }
}

function renderInspector(clip) {
  if (!clip) return;
  renderInspectorHeader(clip);
  renderTranscript(clip);

  if (els.clipTitleInput) {
    els.clipTitleInput.value = clip.title || '';
    els.clipTitleInput.dataset.clipId = clip.clip_id;
  }
  if (els.clipHookBannerInput) {
    els.clipHookBannerInput.value = clip.hook_banner || '';
    els.clipHookBannerInput.dataset.clipId = clip.clip_id;
  }
  if (els.clipHashtagsInput) {
    els.clipHashtagsInput.value = Array.isArray(clip.hashtags) ? clip.hashtags.join(' ') : '';
    els.clipHashtagsInput.dataset.clipId = clip.clip_id;
  }
  if (els.clipDescriptionInput) {
    els.clipDescriptionInput.value = clip.description || '';
    els.clipDescriptionInput.dataset.clipId = clip.clip_id;
  }

  renderPresetOptions();
  if (els.clipPresetSelect) {
    els.clipPresetSelect.value = clip.preset || 'hormozi';
  }

  const activeLayout = clip.layout_mode || 'auto';
  if (els.layoutModeGroup) {
    const pills = els.layoutModeGroup.querySelectorAll('.layout-pill');
    for (const pill of pills) {
      pill.classList.toggle('active', pill.dataset.layout === activeLayout);
    }
  }

  if (els.toggleJumpCuts) els.toggleJumpCuts.checked = clip.jump_cuts_enabled !== false;
  if (els.toggleBroll) els.toggleBroll.checked = clip.broll_enabled !== false;
  if (els.toggleCaptions) els.toggleCaptions.checked = clip.captions_enabled !== false;

  if (els.brollCuesSection && els.brollCuesList) {
    const cues = Array.isArray(clip.broll_cues) ? clip.broll_cues : [];
    if (cues.length > 0) {
      els.brollCuesSection.classList.remove('hidden');
      els.brollCuesList.innerHTML = '';
      for (const cue of cues) {
        const chip = document.createElement('span');
        chip.className = 'px-2.5 py-1 rounded-lg bg-[#0B0E14] border border-slate-800 text-[11px] text-slate-300';
        chip.textContent = `${cue.query || 'B-roll'} (${formatTime(cue.start)})`;
        els.brollCuesList.appendChild(chip);
      }
    } else {
      els.brollCuesSection.classList.add('hidden');
      els.brollCuesList.innerHTML = '';
    }
  }

  updateTrimPillsUI();
}

function updateTrimPillsUI() {
  if (els.trimStartPill) {
    els.trimStartPill.classList.toggle('active', state.trimMode === 'start');
  }
  if (els.trimEndPill) {
    els.trimEndPill.classList.toggle('active', state.trimMode === 'end');
  }
}

function renderTranscript(clip) {
  if (!els.transcriptWords || !clip) return;
  const transcriptWords = Array.isArray(state.job?.transcript?.words)
    ? state.job.transcript.words
    : [];
  const fallbackClipWords = Array.isArray(clip.words) ? clip.words : [];

  els.transcriptWords.innerHTML = '';

  if (transcriptWords.length === 0 && fallbackClipWords.length === 0) {
    const emptyMsg = document.createElement('p');
    emptyMsg.className = 'text-xs text-slate-400 italic';
    emptyMsg.textContent = clip.transcript_text || 'No word-level timestamps available for this clip.';
    els.transcriptWords.appendChild(emptyMsg);
    if (els.wordBoundsReadout) els.wordBoundsReadout.textContent = '0 words';
    if (els.toggleFullTranscriptBtn) els.toggleFullTranscriptBtn.classList.add('hidden');
    return;
  }

  const words = transcriptWords.length > 0 ? transcriptWords : fallbackClipWords;
  const isGlobalWords = transcriptWords.length > 0;
  const { startIdx, endIdx } = isGlobalWords
    ? resolveWordBounds(clip, words)
    : { startIdx: 0, endIdx: words.length - 1 };

  const emphasisSet = new Set(
    (Array.isArray(clip.emphasis_words) ? clip.emphasis_words : []).map((w) =>
      String(w).toLowerCase().replace(/[^a-z0-9]/g, '')
    )
  );

  let windowStart = 0;
  let windowEnd = words.length - 1;
  const shouldWindow = words.length > 260 && !state.showFullTranscript && startIdx !== null;
  if (shouldWindow) {
    windowStart = Math.max(0, startIdx - 45);
    windowEnd = Math.min(words.length - 1, endIdx + 45);
  }

  if (els.toggleFullTranscriptBtn) {
    if (words.length > 260) {
      els.toggleFullTranscriptBtn.classList.remove('hidden');
      els.toggleFullTranscriptBtn.textContent = state.showFullTranscript
        ? 'Focus around clip'
        : `Show all (${words.length} words)`;
    } else {
      els.toggleFullTranscriptBtn.classList.add('hidden');
    }
  }

  if (els.wordBoundsReadout) {
    if (startIdx !== null && endIdx !== null) {
      els.wordBoundsReadout.textContent = `Start #${startIdx} – End #${endIdx} (${endIdx - startIdx + 1} words)`;
    } else {
      els.wordBoundsReadout.textContent = `${words.length} words`;
    }
  }

  let clickTimer = null;

  for (let idx = windowStart; idx <= windowEnd; idx += 1) {
    const token = words[idx];
    const inRange = startIdx !== null && endIdx !== null && idx >= startIdx && idx <= endIdx;
    const isStart = startIdx !== null && idx === startIdx;
    const isEnd = endIdx !== null && idx === endIdx;
    const normWord = String(token.word || '')
      .toLowerCase()
      .replace(/[^a-z0-9]/g, '');
    const isEmphasis = inRange && normWord && emphasisSet.has(normWord);

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.wordIdx = String(idx);
    btn.title = `${formatTime(token.start)} – ${formatTime(token.end)} • Click to trim, double-click to edit`;
    btn.className = [
      'word-token',
      inRange ? 'word-in-range' : '',
      isStart ? 'word-start' : '',
      isEnd ? 'word-end' : '',
      isEmphasis ? 'word-emphasis' : '',
    ]
      .filter(Boolean)
      .join(' ');

    if (isStart) {
      const startTag = document.createElement('span');
      startTag.className = 'word-boundary-tag tag-start';
      startTag.textContent = 'Start';
      btn.appendChild(startTag);
    }

    const textSpan = document.createElement('span');
    textSpan.className = 'word-text';
    textSpan.textContent = token.word || '';
    btn.appendChild(textSpan);

    if (isEnd) {
      const endTag = document.createElement('span');
      endTag.className = 'word-boundary-tag tag-end';
      endTag.textContent = 'End';
      btn.appendChild(endTag);
    }

    btn.addEventListener('click', (e) => {
      if (btn.querySelector('.word-inline-input')) return;
      if (e.detail >= 2) {
        if (clickTimer) {
          window.clearTimeout(clickTimer);
          clickTimer = null;
        }
        return;
      }
      if (clickTimer) window.clearTimeout(clickTimer);
      clickTimer = window.setTimeout(() => {
        clickTimer = null;
        handleWordTrimClick(clip, idx, startIdx, endIdx, isGlobalWords);
      }, 210);
    });

    btn.addEventListener('dblclick', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (clickTimer) {
        window.clearTimeout(clickTimer);
        clickTimer = null;
      }
      openInlineWordEditor(btn, clip, idx, words);
    });

    els.transcriptWords.appendChild(btn);
  }
}

async function handleWordTrimClick(clip, clickedIdx, currentStart, currentEnd, isGlobalWords) {
  if (!isGlobalWords || currentStart === null || currentEnd === null) {
    showToast('Word-level trim requires full job transcript indices', 'error');
    return;
  }

  let nextStart = currentStart;
  let nextEnd = currentEnd;

  if (state.trimMode === 'start') {
    if (clickedIdx <= currentEnd) {
      nextStart = clickedIdx;
    } else {
      nextEnd = clickedIdx;
    }
  } else {
    if (clickedIdx >= currentStart) {
      nextEnd = clickedIdx;
    } else {
      nextStart = clickedIdx;
    }
  }

  if (nextStart === currentStart && nextEnd === currentEnd) {
    return;
  }

  await patchClip(clip.clip_id, {
    start_word_idx: nextStart,
    end_word_idx: nextEnd,
  });
}

function openInlineWordEditor(btn, clip, wordIdx, words) {
  if (!btn || btn.querySelector('.word-inline-input')) return;
  const originalText = String(words[wordIdx]?.word || '');

  const input = document.createElement('input');
  input.type = 'text';
  input.value = originalText;
  input.className = 'word-inline-input';
  input.setAttribute('aria-label', `Edit word ${originalText}`);

  btn.innerHTML = '';
  btn.appendChild(input);
  input.focus();
  input.select();

  let finished = false;

  const commit = async (saveChanges) => {
    if (finished) return;
    finished = true;

    const nextText = input.value.trim();
    if (saveChanges && nextText && nextText !== originalText) {
      if (state.job?.transcript?.words?.[wordIdx]) {
        state.job.transcript.words[wordIdx] = {
          ...state.job.transcript.words[wordIdx],
          word: nextText,
        };
      }
      const patched = await patchClip(clip.clip_id, {
        word_index: wordIdx,
        word_text: nextText,
      });
      if (!patched && state.job?.transcript?.words?.[wordIdx]) {
        state.job.transcript.words[wordIdx] = {
          ...state.job.transcript.words[wordIdx],
          word: originalText,
        };
        renderTranscript(getActiveClip() || clip);
      }
    } else {
      renderTranscript(getActiveClip() || clip);
    }
  };

  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      commit(true);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      commit(false);
    }
  });

  input.addEventListener('blur', () => {
    commit(true);
  });
}

/* ---------- 9:16 Stage & Safe-Zone Overlay ---------- */

function renderStage() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId) return;

  const renderStatus = String(clip.render_status || 'idle').toLowerCase();
  const isRendered = renderStatus === 'rendered' || Boolean(clip.render_result?.output_path && renderStatus !== 'rendering' && renderStatus !== 'queued');
  const isWorking = renderStatus === 'queued' || renderStatus === 'rendering';

  if (els.safeZoneHookPreview) {
    els.safeZoneHookPreview.textContent = clip.hook_banner || clip.title || 'HOOK BANNER PREVIEW';
  }
  if (els.safeZoneTitlePreview) {
    const tags = Array.isArray(clip.hashtags) ? clip.hashtags.join(' ') : '';
    els.safeZoneTitlePreview.textContent = `${clip.title || 'Short Title'} ${tags}`.trim();
  }
  if (els.safeZoneOverlay) {
    els.safeZoneOverlay.classList.toggle('hidden', !state.safeZoneVisible);
  }
  if (els.safeZoneToggleBtn) {
    els.safeZoneToggleBtn.setAttribute('aria-pressed', state.safeZoneVisible ? 'true' : 'false');
    els.safeZoneToggleBtn.classList.toggle('border-indigo-500', state.safeZoneVisible);
    els.safeZoneToggleBtn.classList.toggle('bg-indigo-500/15', state.safeZoneVisible);
    els.safeZoneToggleBtn.classList.toggle('text-indigo-200', state.safeZoneVisible);
  }

  const videoUrlBase =
    clip.render_result?.video_url ||
    `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/video`;

  if (isRendered && els.clipVideo) {
    const buster = state.videoCacheBusters.get(clip.clip_id);
    const sep = videoUrlBase.includes('?') ? '&' : '?';
    const targetSrc = buster ? `${videoUrlBase}${sep}v=${buster}` : videoUrlBase;
    const loadedKey = `${state.activeJobId}:${clip.clip_id}:${buster || '0'}`;

    if (els.clipVideo.dataset.loadedKey !== loadedKey) {
      els.clipVideo.dataset.loadedKey = loadedKey;
      els.clipVideo.src = targetSrc;
      els.clipVideo.load();
    }

    els.clipVideo.classList.remove('hidden');
    if (els.videoPlaceholder) els.videoPlaceholder.classList.add('hidden');

    const metaParts = ['1080×1920'];
    if (clip.render_result?.encoder_used) metaParts.push(clip.render_result.encoder_used);
    if (clip.render_result?.file_size_bytes) metaParts.push(formatBytes(clip.render_result.file_size_bytes));
    if (els.stageRenderMeta) els.stageRenderMeta.textContent = metaParts.join(' • ');
  } else {
    if (els.clipVideo) {
      if (els.clipVideo.dataset.loadedKey) {
        els.clipVideo.pause();
        els.clipVideo.removeAttribute('src');
        els.clipVideo.removeAttribute('data-loaded-key');
        els.clipVideo.load();
      }
      els.clipVideo.classList.add('hidden');
    }
    if (els.videoPlaceholder) els.videoPlaceholder.classList.remove('hidden');

    if (els.placeholderTitle) {
      els.placeholderTitle.textContent = isWorking
        ? renderStatus === 'queued'
          ? 'Queued for single-pass render...'
          : 'Rendering 9:16 Short...'
        : renderStatus === 'failed'
        ? 'Render failed'
        : clip.title || 'Clip not rendered yet';
    }
    if (els.placeholderSubtitle) {
      els.placeholderSubtitle.textContent =
        renderStatus === 'failed'
          ? clip.render_error || 'Check server logs and retry render.'
          : 'Render this Short to preview dynamic crop, B-roll, and word-pop captions.';
    }
    if (els.placeholderProgressWrap) {
      els.placeholderProgressWrap.classList.toggle('hidden', !isWorking);
    }
    if (isWorking) {
      const pct = clamp(Number(clip.render_progress ?? 0), 0, 100);
      if (els.placeholderProgressLabel) {
        els.placeholderProgressLabel.textContent = renderStatus === 'queued' ? 'Waiting in worker queue' : 'Encoding FFmpeg pass';
      }
      if (els.placeholderProgressPct) els.placeholderProgressPct.textContent = `${Math.round(pct)}%`;
      if (els.placeholderProgressBar) els.placeholderProgressBar.style.width = `${pct}%`;
    }
    if (els.stageRenderBtn) {
      els.stageRenderBtn.disabled = isWorking;
      els.stageRenderBtn.textContent = isWorking ? 'Rendering...' : 'Render This Clip';
    }
    if (els.stageRenderMeta) {
      els.stageRenderMeta.textContent = `1080×1920 • ${clip.preset || 'hormozi'} preset`;
    }
  }

  // Action footer buttons
  if (els.renderOneBtn) {
    els.renderOneBtn.disabled = isWorking;
    els.renderOneBtn.textContent = isWorking ? 'Rendering...' : isRendered ? 'Re-render Clip' : 'Render Clip';
  }
  if (els.downloadMp4Btn) {
    if (isRendered) {
      els.downloadMp4Btn.href = `${videoUrlBase}?download=1`;
      els.downloadMp4Btn.setAttribute('aria-disabled', 'false');
      els.downloadMp4Btn.classList.remove('pointer-events-none', 'opacity-45');
    } else {
      els.downloadMp4Btn.href = '#';
      els.downloadMp4Btn.setAttribute('aria-disabled', 'true');
      els.downloadMp4Btn.classList.add('pointer-events-none', 'opacity-45');
    }
  }
  if (els.openUploadModalBtn) {
    els.openUploadModalBtn.disabled = !isRendered;
  }

  // Upload status banner
  if (els.uploadStatusBanner) {
    if (clip.upload_status === 'uploaded' && clip.upload_result) {
      const vid = clip.upload_result.id || clip.upload_result.video_id || '';
      const url = clip.upload_result.url || (vid ? `https://youtube.com/shorts/${vid}` : '');
      els.uploadStatusBanner.className =
        'rounded-xl px-3 py-2 text-xs border bg-emerald-500/10 border-emerald-500/35 text-emerald-300';
      els.uploadStatusBanner.textContent = url
        ? `Uploaded to YouTube: ${url}`
        : 'Uploaded to YouTube successfully.';
      els.uploadStatusBanner.classList.remove('hidden');
    } else if (clip.upload_status === 'failed' && clip.upload_result?.error) {
      els.uploadStatusBanner.className =
        'rounded-xl px-3 py-2 text-xs border bg-rose-500/10 border-rose-500/35 text-rose-300';
      els.uploadStatusBanner.textContent = `Upload failed: ${clip.upload_result.error}`;
      els.uploadStatusBanner.classList.remove('hidden');
    } else {
      els.uploadStatusBanner.classList.add('hidden');
    }
  }
}

/* ---------- Mutations ---------- */

function setAnalyzeBusy(busy) {
  state.isAnalyzing = Boolean(busy);
  if (els.analyzeBtn) els.analyzeBtn.disabled = state.isAnalyzing;
  if (els.analyzeSpinner) els.analyzeSpinner.classList.toggle('hidden', !state.isAnalyzing);
  if (els.analyzeBtnLabel) {
    els.analyzeBtnLabel.textContent = state.isAnalyzing ? 'Analyzing...' : 'Analyze';
  }
}

async function patchClip(clipId, payload, options = {}) {
  if (!state.activeJobId || !clipId) return null;
  if (!options.silentSync) setSaveState('Saving...', 'saving');
  try {
    const updated = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clipId)}`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    );
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
      renderClipList();
      if (state.activeClipId === clipId) {
        renderInspector(updated);
        renderStage();
      }
    }
    if (!options.silentSync) setSaveState('Saved', 'saved');
    return updated;
  } catch (err) {
    setSaveState('Error', 'error');
    showToast(err.message || 'Failed to update clip', 'error');
    return null;
  }
}

async function triggerRender(clipIds) {
  if (!state.activeJobId || !Array.isArray(clipIds) || clipIds.length === 0) return;
  try {
    // Optimistically mark queued in UI
    for (const cid of clipIds) {
      const clip = (state.job?.clips || []).find((c) => c.clip_id === cid);
      if (clip) {
        clip.render_status = 'queued';
        clip.render_progress = 0;
      }
    }
    renderClipList();
    renderStage();

    await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clip_ids: clipIds }),
    });
    connectJobEvents(state.activeJobId);
    showToast(`Queued ${clipIds.length} clip${clipIds.length > 1 ? 's' : ''} for rendering`, 'info');
  } catch (err) {
    showToast(err.message || 'Failed to start render', 'error');
    await fetchJob(state.activeJobId).catch(() => {});
  }
}

/* ---------- Intake & Dropzone ---------- */

function setSelectedFile(file) {
  state.selectedFile = file || null;
  if (!els.dropZone || !els.dropZoneLabel || !els.clearFileBtn) return;
  if (state.selectedFile) {
    els.dropZone.classList.add('has-file');
    els.dropZoneLabel.textContent = `${state.selectedFile.name} (${formatBytes(state.selectedFile.size)})`;
    els.clearFileBtn.classList.remove('hidden');
  } else {
    els.dropZone.classList.remove('has-file');
    els.dropZoneLabel.textContent = 'Drop local video or click to browse';
    els.clearFileBtn.classList.add('hidden');
    if (els.fileInput) els.fileInput.value = '';
  }
}

async function handleAnalyzeSubmit(e) {
  e.preventDefault();
  const sourceUrl = (els.sourceUrlInput?.value || '').trim();
  const customPrompt = (els.customPromptInput?.value || '').trim();
  const file = state.selectedFile;

  if (!sourceUrl && !file) {
    showToast('Enter a YouTube URL or attach a local video file first.', 'error');
    return;
  }

  const formData = new FormData();
  if (sourceUrl) formData.append('source_url', sourceUrl);
  if (customPrompt) formData.append('custom_prompt', customPrompt);
  if (file) formData.append('file', file);

  setAnalyzeBusy(true);
  try {
    const res = await apiJson('/api/analyze', {
      method: 'POST',
      body: formData,
    });
    const job = res?.job || {
      job_id: res?.job_id,
      status: res?.status || 'queued',
      stage: res?.stage || 'ingest',
      progress: res?.progress ?? 0,
      clips: [],
    };
    if (job.job_id) {
      applyLoadedJob(job);
      await fetchJobs().catch(() => {});
      showToast('Analysis started — streaming progress live', 'success');
    }
  } catch (err) {
    setAnalyzeBusy(false);
    showToast(err.message || 'Analyze request failed', 'error');
  }
}

/* ---------- Modals: Brand Kit & YouTube Upload ---------- */

function updateBrandKitPreview() {
  if (!els.bkPrimaryColor || !els.bkHighlightColor) return;
  const primaryHex = els.bkPrimaryColor.value || '#ffffff';
  const highlightHex = els.bkHighlightColor.value || '#ffff00';

  if (els.bkPrimaryAss) els.bkPrimaryAss.textContent = hexToAssColor(primaryHex);
  if (els.bkHighlightAss) els.bkHighlightAss.textContent = hexToAssColor(highlightHex);

  const upper = els.bkUppercase ? els.bkUppercase.checked : true;
  const words = upper ? ['THIS', 'CHANGES', 'EVERYTHING'] : ['This', 'Changes', 'Everything'];
  const pillbox = els.bkBorderStyle && els.bkBorderStyle.value === '3';

  if (els.previewPrimaryWord) {
    els.previewPrimaryWord.textContent = words[0];
    els.previewPrimaryWord.style.color = primaryHex;
  }
  if (els.previewHighlightWord) {
    els.previewHighlightWord.textContent = words[1];
    els.previewHighlightWord.style.color = highlightHex;
  }
  if (els.previewPrimaryWord2) {
    els.previewPrimaryWord2.textContent = words[2];
    els.previewPrimaryWord2.style.color = primaryHex;
  }
  if (els.brandKitPreviewText) {
    els.brandKitPreviewText.style.backgroundColor = pillbox ? 'rgba(0,0,0,0.75)' : 'transparent';
    els.brandKitPreviewText.style.padding = pillbox ? '0.25rem 0.6rem' : '0';
    els.brandKitPreviewText.style.borderRadius = pillbox ? '0.5rem' : '0';
  }
}

function openBrandKitModal() {
  if (!els.brandKitModal) return;
  const activeClip = getActiveClip();
  const activePresetName = activeClip?.preset || 'hormozi';
  const existing = state.brandKits.find((k) => k?.name === activePresetName);

  if (existing) {
    if (els.bkName) els.bkName.value = `${existing.name}-custom`;
    if (els.bkFontName) els.bkFontName.value = existing.font_name || 'Montserrat-Black';
    if (els.bkFontSize) els.bkFontSize.value = String(existing.font_size ?? 76);
    if (els.bkMarginV) els.bkMarginV.value = String(existing.margin_v ?? 420);
    if (els.bkPrimaryColor) els.bkPrimaryColor.value = assColorToHex(existing.primary_color);
    if (els.bkHighlightColor) els.bkHighlightColor.value = assColorToHex(existing.highlight_color);
    if (els.bkOutlineWidth) els.bkOutlineWidth.value = String(existing.outline_width ?? 6);
    if (els.bkBorderStyle) els.bkBorderStyle.value = String(existing.border_style ?? 1);
    if (els.bkMusicVolume) els.bkMusicVolume.value = String(existing.music_volume ?? 0.22);
    if (els.bkWatermarkText) els.bkWatermarkText.value = existing.watermark_text || '';
    if (els.bkUppercase) els.bkUppercase.checked = existing.uppercase !== false;
    if (els.bkHookEnabled) els.bkHookEnabled.checked = existing.hook_banner_enabled !== false;
  } else {
    if (els.bkName) els.bkName.value = 'creator-kit';
    if (els.bkFontName) els.bkFontName.value = 'Montserrat-Black';
    if (els.bkFontSize) els.bkFontSize.value = '76';
    if (els.bkMarginV) els.bkMarginV.value = '420';
    if (els.bkPrimaryColor) els.bkPrimaryColor.value = '#ffffff';
    if (els.bkHighlightColor) els.bkHighlightColor.value = '#ffff00';
    if (els.bkOutlineWidth) els.bkOutlineWidth.value = '6';
    if (els.bkBorderStyle) els.bkBorderStyle.value = '1';
    if (els.bkMusicVolume) els.bkMusicVolume.value = '0.22';
    if (els.bkWatermarkText) els.bkWatermarkText.value = '';
    if (els.bkUppercase) els.bkUppercase.checked = true;
    if (els.bkHookEnabled) els.bkHookEnabled.checked = true;
  }

  updateBrandKitPreview();
  els.brandKitModal.classList.remove('hidden');
}

function closeBrandKitModal() {
  if (els.brandKitModal) els.brandKitModal.classList.add('hidden');
}

async function handleBrandKitSubmit(e) {
  e.preventDefault();
  const name = (els.bkName?.value || '').trim();
  if (!name) {
    showToast('Brand Kit name is required', 'error');
    return;
  }

  const payload = {
    name,
    font_name: els.bkFontName?.value || 'Montserrat-Black',
    font_dir: 'assets/fonts',
    font_size: Number(els.bkFontSize?.value || 76),
    primary_color: hexToAssColor(els.bkPrimaryColor?.value || '#ffffff'),
    highlight_color: hexToAssColor(els.bkHighlightColor?.value || '#ffff00'),
    outline_color: '&H00000000',
    back_color: '&H80000000',
    outline_width: Number(els.bkOutlineWidth?.value ?? 6),
    shadow: 2,
    border_style: Number(els.bkBorderStyle?.value || 1),
    bold: true,
    uppercase: Boolean(els.bkUppercase?.checked),
    margin_v: Number(els.bkMarginV?.value ?? 420),
    margin_l: 60,
    margin_r: 60,
    captions_enabled: true,
    hook_banner_enabled: Boolean(els.bkHookEnabled?.checked),
    hook_font_size: 64,
    hook_margin_v: 220,
    hook_duration_sec: 2.5,
    hook_border_style: 3,
    hook_back_color: '&H80000000',
    music_volume: clamp(Number(els.bkMusicVolume?.value ?? 0.22), 0, 1),
    watermark_text: (els.bkWatermarkText?.value || '').trim() || null,
  };

  if (els.saveBrandKitBtn) els.saveBrandKitBtn.disabled = true;
  try {
    const res = await apiJson('/api/brand-kits', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const savedName = res?.brand_kit?.name || res?.name || name;
    await fetchBrandKits();

    const activeClip = getActiveClip();
    if (activeClip) {
      await patchClip(activeClip.clip_id, { preset: savedName });
    }
    closeBrandKitModal();
    showToast(`Saved Brand Kit "${savedName}"`, 'success');
  } catch (err) {
    showToast(err.message || 'Failed to save Brand Kit', 'error');
  } finally {
    if (els.saveBrandKitBtn) els.saveBrandKitBtn.disabled = false;
  }
}

function openUploadModal() {
  const clip = getActiveClip();
  if (!clip || !els.uploadModal) return;

  if (els.uploadTitleInput) els.uploadTitleInput.value = clip.title || 'My Short #Shorts';
  if (els.uploadDescInput) els.uploadDescInput.value = clip.description || '#Shorts';
  if (els.uploadTagsInput) {
    const tags = Array.isArray(clip.hashtags)
      ? clip.hashtags.map((h) => String(h).replace(/^#/, '')).filter(Boolean)
      : ['shorts'];
    els.uploadTagsInput.value = tags.join(', ');
  }
  if (els.uploadPrivacySelect) els.uploadPrivacySelect.value = 'private';
  if (els.uploadPublishAtInput) els.uploadPublishAtInput.value = '';
  if (els.uploadModalAlert) els.uploadModalAlert.classList.add('hidden');

  els.uploadModal.classList.remove('hidden');
}

function closeUploadModal() {
  if (els.uploadModal) els.uploadModal.classList.add('hidden');
}

async function handleUploadSubmit(e) {
  e.preventDefault();
  const clip = getActiveClip();
  if (!clip || !state.activeJobId) return;

  const title = (els.uploadTitleInput?.value || '').trim();
  const description = (els.uploadDescInput?.value || '').trim();
  const tags = String(els.uploadTagsInput?.value || '')
    .split(',')
    .map((t) => t.trim().replace(/^#/, ''))
    .filter(Boolean);
  let privacyStatus = els.uploadPrivacySelect?.value || 'private';
  const rawPublishAt = (els.uploadPublishAtInput?.value || '').trim();
  let publishAt = null;

  if (rawPublishAt) {
    const parsedDate = new Date(rawPublishAt);
    if (!Number.isNaN(parsedDate.getTime())) {
      publishAt = parsedDate.toISOString();
      if (privacyStatus !== 'private') {
        privacyStatus = 'private';
        if (els.uploadPrivacySelect) els.uploadPrivacySelect.value = 'private';
      }
    }
  }

  if (els.uploadModalAlert) els.uploadModalAlert.classList.add('hidden');
  if (els.submitUploadBtn) {
    els.submitUploadBtn.disabled = true;
    els.submitUploadBtn.textContent = 'Uploading...';
  }

  try {
    const result = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/upload`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          title,
          description,
          tags,
          privacy_status: privacyStatus,
          publish_at: publishAt,
        }),
      }
    );

    clip.upload_status = 'uploaded';
    clip.upload_result = result?.upload_result || result;
    renderStage();
    closeUploadModal();
    showToast('Short uploaded / scheduled to YouTube!', 'success');
  } catch (err) {
    if (els.uploadModalAlert) {
      els.uploadModalAlert.textContent = err.message || 'YouTube upload failed';
      els.uploadModalAlert.classList.remove('hidden');
    }
  } finally {
    if (els.submitUploadBtn) {
      els.submitUploadBtn.disabled = false;
      els.submitUploadBtn.textContent = 'Upload Short';
    }
  }
}

/* ---------- Event Wiring ---------- */

function bindEvents() {
  // Job selector
  els.jobSelect?.addEventListener('change', async () => {
    const nextId = els.jobSelect.value;
    if (!nextId) return;
    try {
      await fetchJob(nextId);
    } catch (err) {
      showToast(err.message || 'Could not load job', 'error');
    }
  });

  // Dropzone & File Picker
  els.dropZone?.addEventListener('click', (e) => {
    if (e.target === els.clearFileBtn) return;
    els.fileInput?.click();
  });

  els.dropZone?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      els.fileInput?.click();
    }
  });

  els.fileInput?.addEventListener('change', () => {
    const file = els.fileInput.files?.[0] || null;
    setSelectedFile(file);
  });

  els.clearFileBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    setSelectedFile(null);
  });

  els.dropZone?.addEventListener('dragover', (e) => {
    e.preventDefault();
    els.dropZone.classList.add('drag-over');
  });

  els.dropZone?.addEventListener('dragleave', () => {
    els.dropZone.classList.remove('drag-over');
  });

  els.dropZone?.addEventListener('drop', (e) => {
    e.preventDefault();
    els.dropZone.classList.remove('drag-over');
    const file = e.dataTransfer?.files?.[0] || null;
    if (file) setSelectedFile(file);
  });

  // Analyze submit
  els.analyzeForm?.addEventListener('submit', handleAnalyzeSubmit);

  // Batch select & render
  els.selectAllClipsBtn?.addEventListener('click', async () => {
    const clips = getSortedClips();
    for (const clip of clips) {
      if (!clip.selected) {
        clip.selected = true;
        await patchClip(clip.clip_id, { selected: true }, { silentSync: true });
      }
    }
    renderClipList();
  });

  els.clearSelectedClipsBtn?.addEventListener('click', async () => {
    const clips = getSortedClips();
    for (const clip of clips) {
      if (clip.selected) {
        clip.selected = false;
        await patchClip(clip.clip_id, { selected: false }, { silentSync: true });
      }
    }
    renderClipList();
  });

  els.renderSelectedBtn?.addEventListener('click', async () => {
    const selectedIds = getSortedClips()
      .filter((c) => Boolean(c.selected))
      .map((c) => c.clip_id);
    await triggerRender(selectedIds);
  });

  // Trim target toggle pills
  els.trimStartPill?.addEventListener('click', () => {
    state.trimMode = 'start';
    updateTrimPillsUI();
  });

  els.trimEndPill?.addEventListener('click', () => {
    state.trimMode = 'end';
    updateTrimPillsUI();
  });

  els.toggleFullTranscriptBtn?.addEventListener('click', () => {
    state.showFullTranscript = !state.showFullTranscript;
    renderTranscript(getActiveClip());
  });

  // Inspector text fields (persist on change)
  els.clipTitleInput?.addEventListener('change', async () => {
    const clipId = els.clipTitleInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    await patchClip(clipId, { title: els.clipTitleInput.value.trim() });
  });

  els.clipHookBannerInput?.addEventListener('input', () => {
    if (els.safeZoneHookPreview) {
      els.safeZoneHookPreview.textContent = els.clipHookBannerInput.value.trim() || 'HOOK BANNER PREVIEW';
    }
  });

  els.clipHookBannerInput?.addEventListener('change', async () => {
    const clipId = els.clipHookBannerInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    await patchClip(clipId, { hook_banner: els.clipHookBannerInput.value.trim() });
  });

  els.clipHashtagsInput?.addEventListener('change', async () => {
    const clipId = els.clipHashtagsInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    const tags = parseHashtagsInput(els.clipHashtagsInput.value);
    els.clipHashtagsInput.value = tags.join(' ');
    await patchClip(clipId, { hashtags: tags });
  });

  els.clipDescriptionInput?.addEventListener('change', async () => {
    const clipId = els.clipDescriptionInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    await patchClip(clipId, { description: els.clipDescriptionInput.value.trim() });
  });

  // Guarded video playback error handler
  els.clipVideo?.addEventListener('error', () => {
    if (!els.clipVideo?.getAttribute('src')) return;
    showToast('Unable to stream clip MP4 preview', 'error');
  });

  // Preset select
  els.clipPresetSelect?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { preset: els.clipPresetSelect.value });
  });

  // Layout mode pills
  els.layoutModeGroup?.addEventListener('click', async (e) => {
    const pill = e.target.closest('.layout-pill');
    if (!pill) return;
    const clip = getActiveClip();
    if (!clip) return;
    const mode = pill.dataset.layout;
    if (!mode || clip.layout_mode === mode) return;
    await patchClip(clip.clip_id, { layout_mode: mode });
  });

  // Pipeline toggles
  els.toggleJumpCuts?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { jump_cuts_enabled: els.toggleJumpCuts.checked });
  });

  els.toggleBroll?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { broll_enabled: els.toggleBroll.checked });
  });

  els.toggleCaptions?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { captions_enabled: els.toggleCaptions.checked });
  });

  // Safe-Zone Overlay toggle
  els.safeZoneToggleBtn?.addEventListener('click', () => {
    state.safeZoneVisible = !state.safeZoneVisible;
    renderStage();
  });

  // Single-clip render buttons
  const renderCurrentClip = async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await triggerRender([clip.clip_id]);
  };
  els.stageRenderBtn?.addEventListener('click', renderCurrentClip);
  els.renderOneBtn?.addEventListener('click', renderCurrentClip);

  // Brand Kit Modal
  els.openBrandKitBtn?.addEventListener('click', openBrandKitModal);
  els.customizePresetLinkBtn?.addEventListener('click', openBrandKitModal);
  els.closeBrandKitModalBtn?.addEventListener('click', closeBrandKitModal);
  els.cancelBrandKitBtn?.addEventListener('click', closeBrandKitModal);
  els.brandKitModal?.addEventListener('click', (e) => {
    if (e.target === els.brandKitModal) closeBrandKitModal();
  });
  els.brandKitForm?.addEventListener('submit', handleBrandKitSubmit);
  els.bkPrimaryColor?.addEventListener('input', updateBrandKitPreview);
  els.bkHighlightColor?.addEventListener('input', updateBrandKitPreview);
  els.bkUppercase?.addEventListener('change', updateBrandKitPreview);
  els.bkBorderStyle?.addEventListener('change', updateBrandKitPreview);

  // Upload Modal
  els.openUploadModalBtn?.addEventListener('click', openUploadModal);
  els.closeUploadModalBtn?.addEventListener('click', closeUploadModal);
  els.cancelUploadBtn?.addEventListener('click', closeUploadModal);
  els.uploadModal?.addEventListener('click', (e) => {
    if (e.target === els.uploadModal) closeUploadModal();
  });
  els.uploadForm?.addEventListener('submit', handleUploadSubmit);

  // Escape closes modals
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      closeBrandKitModal();
      closeUploadModal();
    }
  });

  window.addEventListener('beforeunload', () => {
    closeJobEvents();
  });
}

/* ---------- Bootstrap ---------- */

async function bootstrap() {
  cacheElements();
  bindEvents();

  await fetchBrandKits();

  try {
    const jobs = await fetchJobs();
    const params = new URLSearchParams(window.location.search);
    const requestedJobId = params.get('job_id');
    const targetJobId = requestedJobId || (jobs.length > 0 ? jobs[0].job_id : null);

    if (targetJobId) {
      await fetchJob(targetJobId);
    } else {
      renderPipelineStatus();
      renderWorkspace();
    }
  } catch (err) {
    renderPipelineStatus();
    renderWorkspace();
    showToast(err.message || 'Failed to initialize studio', 'error');
  }
}

document.addEventListener('DOMContentLoaded', bootstrap);
