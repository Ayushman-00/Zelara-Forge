const BUILTIN_PRESETS = ['spotlight', 'pillbox', 'minimal', 'neon'];
const STAGE_ORDER = ['ingest', 'groq_whisper', 'virality_ai', 'ready'];
const PLAYBACK_RATES = [1, 1.5, 2];
const API_MODE_STORAGE_KEY = 'zelara_forge_api_mode';
const VALID_API_MODES = ['groq', 'gemini', 'both'];
const VALID_VIEWS = [
  'create',
  'pipeline',
  'templates',
  'clips',
  'transcript',
  'editor',
  'export',
  'publish',
];
const SUPPORTED_LANGUAGES_DEFAULT = [
  'English',
  'Hinglish',
  'Hindi',
  'Spanish',
  'French',
  'German',
  'Portuguese',
  'Japanese',
  'Korean',
  'Arabic',
];
const ASPECT_SPECS = {
  '9:16': { width: 1080, height: 1920, marginV: 420, hookMarginV: 220 },
  '1:1': { width: 1080, height: 1080, marginV: 120, hookMarginV: 80 },
  '4:5': { width: 1080, height: 1350, marginV: 180, hookMarginV: 110 },
  '16:9': { width: 1920, height: 1080, marginV: 70, hookMarginV: 90 },
};

const DEFAULT_BRAND_KIT_MAP = {
  spotlight: {
    name: 'spotlight',
    font_name: 'Montserrat-Black',
    font_size: 76,
    primary_color: '&H00FFFFFF',
    highlight_color: '&H0000FFFF',
    outline_color: '&H00000000',
    back_color: '&H80000000',
    outline_width: 6,
    shadow: 3,
    border_style: 1,
    bold: true,
    uppercase: true,
    margin_v: 420,
    captions_enabled: true,
    hook_banner_enabled: true,
    hook_duration_sec: 2.5,
    hook_back_color: '&H80000000',
    music_volume: 0.22,
    watermark_text: null,
  },
  pillbox: {
    name: 'pillbox',
    font_name: 'Montserrat-Black',
    font_size: 72,
    primary_color: '&H00FFFFFF',
    highlight_color: '&H0000FFFF',
    outline_color: '&H00000000',
    back_color: '&H00000000',
    outline_width: 12,
    shadow: 0,
    border_style: 3,
    bold: true,
    uppercase: true,
    margin_v: 420,
    captions_enabled: true,
    hook_banner_enabled: true,
    hook_duration_sec: 2.5,
    hook_back_color: '&H80000000',
    music_volume: 0.22,
    watermark_text: null,
  },
  minimal: {
    name: 'minimal',
    font_name: 'Montserrat-ExtraBold',
    font_size: 66,
    primary_color: '&H00FFFFFF',
    highlight_color: '&H00FFE699',
    outline_color: '&H00000000',
    back_color: '&H80000000',
    outline_width: 3,
    shadow: 1,
    border_style: 1,
    bold: true,
    uppercase: false,
    margin_v: 420,
    captions_enabled: true,
    hook_banner_enabled: true,
    hook_duration_sec: 2.5,
    hook_back_color: '&H80000000',
    music_volume: 0.22,
    watermark_text: null,
  },
  neon: {
    name: 'neon',
    font_name: 'Anton-Regular',
    font_size: 78,
    primary_color: '&H00FFFFFF',
    highlight_color: '&H00FFFF00',
    outline_color: '&H00000000',
    back_color: '&H80000000',
    outline_width: 5,
    shadow: 4,
    border_style: 1,
    bold: true,
    uppercase: true,
    margin_v: 420,
    captions_enabled: true,
    hook_banner_enabled: true,
    hook_duration_sec: 2.5,
    hook_back_color: '&H80000000',
    music_volume: 0.22,
    watermark_text: null,
  },
};

const state = {
  jobs: [],
  activeJobId: null,
  job: null,
  activeClipId: null,
  activeTab: 'transcript',
  activeView: 'create',
  apiMode: 'both',
  config: null,
  createFormat: '9:16',
  selectionRange: null,
  lastAnchorWordIdx: null,
  isCreatingManualClip: false,
  isSuggestingImprovements: false,
  storageSelectedClipIds: new Set(),
  transcriptMode: 'seek',
  showFullTranscript: false,
  safeZoneVisible: false,
  stagePreviewMode: 'live',
  stagePreviewManual: false,
  selectedFile: null,
  selectedAudioFile: null,
  selectedMaxClips: '',
  brandKits: [],
  musicTracks: [],
  backgrounds: [],
  eventSource: null,
  eventSourceJobId: null,
  videoCacheBusters: new Map(),
  coverCacheBusters: new Map(),
  audioCacheBusters: new Map(),
  pendingRenderClipIds: new Set(),
  clipTrackBounds: new Map(),
  isAnalyzing: false,
  isTranslating: false,
  isExtractingCover: false,
  isGeneratingHooks: false,
  isImportingClipAudio: false,
  pollTimer: null,
  saveStateTimer: null,
  musicVolumeTimer: null,
  customAudioVolumeTimer: null,
  copyFeedbackTimer: null,
  isPlaying: false,
  playbackRate: 1,
  isMuted: false,
  playheadOutTime: 0,
  playheadSourceTime: 0,
  rafId: null,
  lastTickTs: null,
  activeSpokenWordIdx: null,
  activeSpokenWordEl: null,
  transcriptWordEls: [],
  lastOverlaySig: '',
  rawVideoUnavailableKeys: new Set(),
  wordActionCtx: null,
  uiSchema: null,
  storage: null,
  activeCollection: 'default',
  intakeMode: 'speech',
  selectedVisionMode: 'auto',
  storageConfirmAction: null,
  debouncedPatchTimers: new Map(),
};

const els = {};

function $(id) {
  return document.getElementById(id);
}

function cacheElements() {
  const ids = [
    'topBar',
    'jobSelect',
    'newVideoBtn',
    'parallelRenderBadge',
    'parallelRenderLabel',
    'downloadAllZipBtn',
    'openBrandKitBtn',
    'openShortcutsBtn',
    'renderSelectedBtn',
    'selectedCountBadge',
    'pipelineBanner',
    'stageStepper',
    'jobStatusMessage',
    'jobProgressPct',
    'jobProgressBar',
    'jobErrorAlert',
    'jobErrorText',
    'emptyStatePanel',
    'emptyHeroCardSlot',
    'analyzeCard',
    'analyzeForm',
    'sourceUrlInput',
    'dropZone',
    'dropZoneLabel',
    'clearFileBtn',
    'fileInput',
    'customPromptInput',
    'intakeAdvancedDetails',
    'maxClipsGroup',
    'analyzeStartInput',
    'analyzeEndInput',
    'customVocabularyInput',
    'cookiesFromBrowserSelect',
    'cancelIntakeBtn',
    'analyzeBtn',
    'analyzeSpinner',
    'analyzeBtnLabel',
    'studioWorkspace',
    'clipCountBadge',
    'selectAllClipsBtn',
    'clearSelectedClipsBtn',
    'clipList',
    'inspectorRankBadge',
    'clipTitleInput',
    'inspectorRenderState',
    'inspectorRenderDot',
    'inspectorRenderLabel',
    'inspectorSaveState',
    'inspectorScoreBreakdown',
    'inspectorTimeRange',
    'inspectorJobTitle',
    'centerTabs',
    'tabBtnTranscript',
    'tabBtnStyle',
    'tabBtnPublish',
    'tabPanelTranscript',
    'tabPanelStyle',
    'tabPanelPublish',
    'transcriptModeGroup',
    'translateLangSelect',
    'revertTranslationBtn',
    'toggleFullTranscriptBtn',
    'wordBoundsReadout',
    'transcriptWords',
    'brandKitGrid',
    'customizePresetLinkBtn',
    'aspectRatioGroup',
    'exportQualityGroup',
    'layoutModeGroup',
    'retentionBgPanel',
    'retentionBgSelect',
    'uploadBackgroundBtn',
    'backgroundFileInput',
    'clipHookBannerInput',
    'toggleJumpCuts',
    'toggleBroll',
    'toggleCaptions',
    'togglePunchZoom',
    'toggleProfanityBleep',
    'toggleMicroSfx',
    'toggleColorPolish',
    'toggleProgressBar',
    'toggleSeamlessLoop',
    'uploadMusicBtn',
    'musicFileInput',
    'clipMusicSelect',
    'clipMusicVolumeInput',
    'clipMusicVolumeReadout',
    'brollCuesSection',
    'brollCuesList',
    'generateHooksBtn',
    'hookVariantsGrid',
    'publishTitleInput',
    'clipDescriptionInput',
    'clipHashtagsInput',
    'copyCaptionTagsBtn',
    'downloadSrtBtn',
    'downloadAssBtn',
    'exportFcpxmlBtn',
    'extractCoverBtn',
    'coverPreviewCard',
    'coverPreviewImg',
    'coverPreviewPath',
    'downloadCoverBtn',
    'publishRenderGuard',
    'uploadForm',
    'uploadPrivacySelect',
    'uploadPublishAtInput',
    'uploadModalAlert',
    'submitUploadBtn',
    'uploadStatusBanner',
    'miniTimelineStrip',
    'timelineSilenceInfo',
    'timelineCursorTime',
    'miniTimelineTrack',
    'miniTimelineWaveform',
    'miniTimelineTailLeft',
    'miniTimelineActive',
    'miniTimelineTailRight',
    'miniTimelineGaps',
    'miniTimelineBroll',
    'miniTimelineBoundStart',
    'miniTimelineBoundEnd',
    'miniTimelinePlayhead',
    'wordActionBar',
    'stageRenderMeta',
    'safeZoneToggleBtn',
    'stageModeSwitch',
    'stageModeLiveBtn',
    'stageModeRenderedBtn',
    'phoneStage',
    'clipVideo',
    'liveStageBackdrop',
    'liveRawNotice',
    'liveLayoutBadge',
    'liveBrollBadge',
    'liveSilenceBadge',
    'liveBackdropCenter',
    'placeholderTitle',
    'placeholderSubtitle',
    'placeholderProgressWrap',
    'placeholderProgressLabel',
    'placeholderProgressPct',
    'placeholderProgressBar',
    'liveOverlayLayer',
    'liveWatermark',
    'liveHookBanner',
    'liveCaptionBox',
    'safeZoneOverlay',
    'safeZoneTitlePreview',
    'stageScrubTrack',
    'stageScrubFill',
    'playPauseBtn',
    'playIconSvg',
    'pauseIconSvg',
    'seekBack5Btn',
    'seekFwd5Btn',
    'playbackSpeedBtn',
    'muteBtn',
    'volOnSvg',
    'volOffSvg',
    'stageTimecode',
    'renderOneBtn',
    'downloadMp4Btn',
    'goToScheduleBtn',
    'intakeModal',
    'intakeModalSlot',
    'closeIntakeModalBtn',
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
    'bkIntroClip',
    'bkOutroClip',
    'bkUppercase',
    'bkHookEnabled',
    'saveBrandKitBtn',
    'previewPrimaryWord',
    'previewHighlightWord',
    'previewPrimaryWord2',
    'brandKitPreviewText',
    'shortcutsModal',
    'closeShortcutsModalBtn',
    'toastStack',
    'analyzeAudioInput',
    'analyzeAudioPickBtn',
    'analyzeAudioLabel',
    'clearAnalyzeAudioBtn',
    'inspectorSourceTag',
    'importClipAudioBtn',
    'removeClipAudioBtn',
    'clipAudioFileInput',
    'clipAudioSubtitle',
    'clipAudioStatusRow',
    'clipAudioFilename',
    'clipAudioDuration',
    'clipAudioControls',
    'customAudioModeGroup',
    'customAudioVolume',
    'customAudioVolumeReadout',
    'livePreviewAudio',
    'storagePopoverBtn',
    'storageBadgeMb',
    'storagePopover',
    'storageTotalMb',
    'storageRawMb',
    'storageDownloadsJobsMb',
    'storageDownloadsBrollMb',
    'storageRamCount',
    'storageCollectionSelect',
    'storageDeleteCollectionBtn',
    'storageCreateCollectionForm',
    'storageNewCollectionInput',
    'storageCreateCollectionBtn',
    'storageCollectionsList',
    'storageClearRawBtn',
    'storagePurgeAllBtn',
    'storageConfirmBox',
    'storageConfirmText',
    'storageConfirmCancelBtn',
    'storageConfirmProceedBtn',
    'intakeModeTabs',
    'intakeCustomAudioGroup',
    'visionModeGroup',
    'visionModeHint',
    'inspectorWarningBadge',
    'inspectorSignalsRow',
    'inspectorSignalsChips',
    'inspectorSignalEvidence',
    'recipeBarSection',
    'recipeBar',
    'captionStyleSection',
    'captionSwatchesConflictPill',
    'drawerFinishingFx',
    'drawerFinishingCount',
    'drawerFinishingHint',
    'drawerAudioMusic',
    'drawerAudioCount',
    'drawerAudioHint',
    'drawerExportSpecs',
    'drawerExportCount',
    'drawerExportHint',
    'audioSourceModeGroup',
    'audioDurationDeltaBadge',
    'exportIntroOutroSummary',
    'brandHomeBtn',
    'workspaceNav',
    'navCreateBtn',
    'navPipelineBtn',
    'navTemplatesBtn',
    'navClipsBtn',
    'navTranscriptBtn',
    'navEditorBtn',
    'navExportBtn',
    'navPublishBtn',
    'apiModeGroup',
    'apiModeGroqBtn',
    'apiModeGeminiBtn',
    'apiModeBothBtn',
    'groqApiStatusDot',
    'geminiApiStatusDot',
    'bothApiStatusDot',
    'storageDeleteClipsSection',
    'storageDeleteSelectedClipsBtn',
    'storageClipsDeleteList',
    'createConfigCard',
    'clipLengthSelect',
    'createFormatGroup',
    'createCaptionStyleSelect',
    'createLanguageSelect',
    'createGenreSelect',
    'createActiveJobBar',
    'createActiveJobTitle',
    'createReturnToJobBtn',
    'viewPipeline',
    'pipelineDetailCard',
    'pipelineJobTitle',
    'pipelineJobMeta',
    'pipelineJobApiBadge',
    'pipelineDetailSteps',
    'pipelineDetailMessage',
    'pipelineDetailPct',
    'pipelineDetailFill',
    'pipelineJobsCount',
    'pipelineJobsList',
    'viewTemplates',
    'clipHeaderBar',
    'inspectorManualBadge',
    'noClipsWorkspaceState',
    'emptyGoTranscriptBtn',
    'emptyGoCreateBtn',
    'workspaceTabBody',
    'clipsOverviewPanel',
    'clipsMetricBars',
    'clipsOverviewRationale',
    'clipsOverviewSpecs',
    'clipsOverviewHook',
    'clipsOverviewExcerpt',
    'selectionClipBar',
    'selectionClipRange',
    'selectionClipCount',
    'selectionClipTitleInput',
    'createClipFromSelectionBtn',
    'clearSelectionClipBtn',
    'transcriptZeroClipsNote',
    'exportViewPanel',
    'exportSelectAllBtn',
    'exportClearSelectBtn',
    'exportClipsList',
    'quickChecksSummary',
    'suggestImprovementsBtn',
    'clipQuickChecks',
    'improvementReportWrap',
    'improvementAssessment',
    'improvementScoreLift',
    'improvementSuggestionsList',
  ];
  for (const id of ids) {
    els[id] = $(id);
  }
}

/* ---------- Formatting & Color Helpers ---------- */

function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function parseTimecodeToSeconds(raw, label = 'Time') {
  const cleaned = String(raw || '').trim();
  if (!cleaned) return null;
  if (/^\d+(?:\.\d+)?$/.test(cleaned)) {
    const num = Number(cleaned);
    if (!Number.isFinite(num) || num < 0) {
      throw new Error(`${label} must be a non-negative number of seconds.`);
    }
    return num;
  }
  const parts = cleaned.split(':').map((p) => p.trim());
  if (parts.length < 2 || parts.length > 3 || parts.some((p) => !/^\d+(?:\.\d+)?$/.test(p))) {
    throw new Error(`${label} must be seconds or MM:SS (e.g. 90 or 1:30).`);
  }
  let total = 0;
  for (const part of parts) {
    total = total * 60 + Number(part);
  }
  if (!Number.isFinite(total) || total < 0) {
    throw new Error(`${label} must be a non-negative time.`);
  }
  return total;
}

function formatHookStyleLabel(style) {
  const raw = String(style || '').trim();
  const lower = raw.toLowerCase();
  if (lower.includes('contrarian')) return 'Contrarian';
  if (lower.includes('curiosity')) return 'Curiosity';
  if (lower.includes('outcome')) return 'Outcome';
  return raw || 'Hook';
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
  if (h > 0) return `${h}:${mm}:${ss}.${tenths}`;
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
  if (m8) return `#${m8[4]}${m8[3]}${m8[2]}`.toLowerCase();
  const m6 = /^&H([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})&?$/.exec(clean);
  if (m6) return `#${m6[3]}${m6[2]}${m6[1]}`.toLowerCase();
  if (/^#[0-9a-fA-F]{6}$/.test(clean)) return clean.toLowerCase();
  return '#ffffff';
}

function assColorToCssRgba(ass, fallback = 'rgba(0, 0, 0, 0.5)') {
  const clean = String(ass || '').trim();
  const m8 = /^&H([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})&?$/.exec(clean);
  if (m8) {
    const alpha = 1 - parseInt(m8[1], 16) / 255;
    const r = parseInt(m8[4], 16);
    const g = parseInt(m8[3], 16);
    const b = parseInt(m8[2], 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
  }
  const m6 = /^&H([0-9a-fA-F]{2})([0-9a-fA-F]{2})([0-9a-fA-F]{2})&?$/.exec(clean);
  if (m6) {
    const r = parseInt(m6[3], 16);
    const g = parseInt(m6[2], 16);
    const b = parseInt(m6[1], 16);
    return `rgb(${r}, ${g}, ${b})`;
  }
  if (/^#[0-9a-fA-F]{6}$/.test(clean)) return clean;
  return fallback;
}

function containsDevanagari(text) {
  return /[\u0900-\u097F]/.test(String(text || ''));
}

function getAspectSpec(aspectRatio) {
  return ASPECT_SPECS[aspectRatio] || ASPECT_SPECS['9:16'];
}

function resolveCssFontSpec(fontName, sampleText = '') {
  const raw = String(fontName || 'Montserrat-Black').trim();
  const key = raw.toLowerCase();
  const devanagariPrefix = containsDevanagari(sampleText)
    ? "'Noto Sans Devanagari', 'Nirmala UI', "
    : '';
  if (key.includes('anton')) {
    return { family: `${devanagariPrefix}'Anton', 'Impact', 'Arial Black', sans-serif`, weight: 400 };
  }
  if (key.includes('extrabold')) {
    return { family: `${devanagariPrefix}'Montserrat', 'Plus Jakarta Sans', sans-serif`, weight: 800 };
  }
  if (key.includes('arial')) {
    return { family: `${devanagariPrefix}'Arial Black', 'Impact', sans-serif`, weight: 900 };
  }
  return {
    family: `${devanagariPrefix}'Montserrat', 'Arial Black', 'Plus Jakarta Sans', sans-serif`,
    weight: 900,
  };
}

function normalizeTokenKey(word) {
  return String(word || '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]/gu, '');
}

function buildEmphasisSet(emphasisWords) {
  const set = new Set();
  for (const item of Array.isArray(emphasisWords) ? emphasisWords : []) {
    for (const part of String(item || '').split(/\s+/)) {
      const key = normalizeTokenKey(part);
      if (key) set.add(key);
    }
  }
  return set;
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
  }, 3600);
}

function setSaveState(label, tone = 'muted') {
  if (!els.inspectorSaveState) return;
  if (state.saveStateTimer) {
    window.clearTimeout(state.saveStateTimer);
    state.saveStateTimer = null;
  }
  if (!label) {
    els.inspectorSaveState.textContent = '';
    els.inspectorSaveState.classList.remove('is-visible', 'is-error');
    return;
  }
  els.inspectorSaveState.textContent = label;
  els.inspectorSaveState.classList.toggle('is-error', tone === 'error');
  els.inspectorSaveState.classList.add('is-visible');
  if (tone === 'saved') {
    state.saveStateTimer = window.setTimeout(() => {
      state.saveStateTimer = null;
      if (!els.inspectorSaveState) return;
      els.inspectorSaveState.classList.remove('is-visible', 'is-error');
    }, 1800);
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
    state.brandKits = Array.isArray(data?.brand_kits) ? data.brand_kits : [];
  } catch {
    state.brandKits = [];
  }
  renderBrandKitGrid();
}

async function fetchMusicTracks() {
  try {
    const data = await apiJson('/api/music');
    state.musicTracks = Array.isArray(data?.tracks) ? data.tracks : [];
  } catch {
    state.musicTracks = [];
  }
  renderMusicControls(getActiveClip());
}

async function fetchBackgrounds() {
  try {
    const data = await apiJson('/api/backgrounds');
    state.backgrounds = Array.isArray(data?.backgrounds) ? data.backgrounds : [];
  } catch {
    state.backgrounds = [];
  }
  renderRetentionBackgroundControls(getActiveClip());
}

async function fetchJob(jobId) {
  if (!jobId) return null;
  try {
    const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    applyLoadedJob(job);
    return job;
  } catch (err) {
    if (err && err.status === 404) {
      closeJobEvents();
      state.job = null;
      state.activeJobId = null;
      state.activeClipId = null;
      updateQueryParamJobId(null);
      try {
        await fetchJobs();
      } catch {
        state.jobs = [];
      }
      renderJobSelector();
      renderPipelineStatus();
      renderWorkspace();
    }
    throw err;
  }
}

async function fetchConfig() {
  try {
    const cfg = await apiJson('/config');
    state.config = cfg && typeof cfg === 'object' ? cfg : null;
  } catch {
    state.config = null;
  }
  renderApiModeControls();
  populateCreateDropdowns();
  return state.config;
}

function loadSavedApiMode() {
  try {
    const saved = String(window.localStorage.getItem(API_MODE_STORAGE_KEY) || '').trim().toLowerCase();
    if (VALID_API_MODES.includes(saved)) {
      state.apiMode = saved;
      return;
    }
  } catch {
    // Ignore storage access restrictions
  }
  state.apiMode = 'both';
}

function setApiMode(modeRaw) {
  const mode = String(modeRaw || '').trim().toLowerCase();
  if (!VALID_API_MODES.includes(mode)) return;
  state.apiMode = mode;
  try {
    window.localStorage.setItem(API_MODE_STORAGE_KEY, mode);
  } catch {
    // Ignore storage access restrictions
  }
  renderApiModeControls();
}

function getApiKeyStatus() {
  const cfg = state.config || {};
  const caps = state.uiSchema?.capabilities || {};
  const hasGroq = Boolean(cfg.groq_configured ?? cfg.has_groq_key ?? caps.has_groq_key);
  const hasGemini = Boolean(cfg.gemini_configured ?? cfg.has_gemini_key ?? caps.has_gemini_key);
  return { hasGroq, hasGemini };
}

function renderApiModeControls() {
  const { hasGroq, hasGemini } = getApiKeyStatus();
  const modeMap = {
    groq: { btn: els.apiModeGroqBtn, dot: els.groqApiStatusDot, ready: hasGroq, readyTip: 'GROQ_API_KEY configured', missingTip: 'GROQ_API_KEY missing' },
    gemini: { btn: els.apiModeGeminiBtn, dot: els.geminiApiStatusDot, ready: hasGemini, readyTip: 'GEMINI_API_KEY configured', missingTip: 'GEMINI_API_KEY missing' },
    both: { btn: els.apiModeBothBtn, dot: els.bothApiStatusDot, ready: hasGroq && hasGemini, readyTip: 'Groq + Gemini configured', missingTip: 'Requires both GROQ_API_KEY and GEMINI_API_KEY' },
  };
  for (const [mode, entry] of Object.entries(modeMap)) {
    const active = state.apiMode === mode;
    if (entry.btn) {
      entry.btn.classList.toggle('is-active', active);
      entry.btn.setAttribute('aria-checked', active ? 'true' : 'false');
    }
    if (entry.dot) {
      entry.dot.classList.remove('dot-draft', 'dot-rendered', 'dot-failed', 'is-ready', 'is-missing');
      entry.dot.classList.add(entry.ready ? 'is-ready' : 'is-missing');
      entry.dot.title = entry.ready ? entry.readyTip : entry.missingTip;
    }
  }
}

function populateCreateCaptionStyleSelect() {
  if (!els.createCaptionStyleSelect) return;
  const current = els.createCaptionStyleSelect.value || 'spotlight';
  const kits = getAllBrandKits();
  els.createCaptionStyleSelect.innerHTML = '';
  for (const kit of kits) {
    const opt = document.createElement('option');
    opt.value = kit.name;
    opt.textContent = kit.name.charAt(0).toUpperCase() + kit.name.slice(1);
    els.createCaptionStyleSelect.appendChild(opt);
  }
  const noneOpt = document.createElement('option');
  noneOpt.value = 'none';
  noneOpt.textContent = 'None (No caption to be added)';
  els.createCaptionStyleSelect.appendChild(noneOpt);
  if (current === 'none') {
    els.createCaptionStyleSelect.value = 'none';
  } else if (kits.some((k) => k.name === current)) {
    els.createCaptionStyleSelect.value = current;
  } else if (kits.length > 0) {
    els.createCaptionStyleSelect.value = kits[0].name;
  } else {
    els.createCaptionStyleSelect.value = 'none';
  }
}

function populateCreateDropdowns() {
  const langsRaw =
    Array.isArray(state.config?.supported_languages) && state.config.supported_languages.length
      ? state.config.supported_languages
      : Array.isArray(state.uiSchema?.supported_languages) && state.uiSchema.supported_languages.length
      ? state.uiSchema.supported_languages
      : SUPPORTED_LANGUAGES_DEFAULT;
  const langs = [];
  for (const l of langsRaw) {
    const name = String(l || '').trim();
    if (name && !langs.includes(name)) langs.push(name);
  }

  if (els.createLanguageSelect) {
    const prev = els.createLanguageSelect.value || '';
    els.createLanguageSelect.innerHTML = '';
    const autoOpt = document.createElement('option');
    autoOpt.value = '';
    autoOpt.textContent = 'Auto';
    els.createLanguageSelect.appendChild(autoOpt);
    for (const lang of langs) {
      const opt = document.createElement('option');
      opt.value = lang;
      opt.textContent = lang;
      els.createLanguageSelect.appendChild(opt);
    }
    if (prev && langs.includes(prev)) els.createLanguageSelect.value = prev;
  }

  if (els.translateLangSelect) {
    const prev = els.translateLangSelect.value || '';
    els.translateLangSelect.innerHTML = '';
    const placeholder = document.createElement('option');
    placeholder.value = '';
    placeholder.textContent = 'Translate \u25BE';
    els.translateLangSelect.appendChild(placeholder);
    for (const lang of langs) {
      const opt = document.createElement('option');
      opt.value = lang;
      opt.textContent = lang;
      els.translateLangSelect.appendChild(opt);
    }
    if (prev && langs.includes(prev)) els.translateLangSelect.value = prev;
  }

  populateCreateCaptionStyleSelect();
}

function updateCreateFormatGroupUI() {
  if (!els.createFormatGroup) return;
  const btns = els.createFormatGroup.querySelectorAll('[data-create-format]');
  for (const btn of btns) {
    const active = btn.dataset.createFormat === state.createFormat;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
}

async function fetchUiSchema() {
  try {
    const schema = await apiJson('/api/ui-schema');
    state.uiSchema = schema && typeof schema === 'object' ? schema : null;
  } catch {
    state.uiSchema = null;
  }
  renderApiModeControls();
  populateCreateDropdowns();
  renderSchemaDrawerMeta();
  const clip = getActiveClip();
  renderRecipeBar(clip);
  applySchemaConflicts(clip);
  return state.uiSchema;
}

async function fetchStorage() {
  try {
    const data = await apiJson('/api/storage');
    state.storage = data && typeof data === 'object' ? data : null;
  } catch {
    state.storage = null;
  }
  renderStoragePopover();
  return state.storage;
}

async function detachMediaElements() {
  pauseStage();
  closeJobEvents();
  if (els.clipVideo) {
    try {
      els.clipVideo.pause();
    } catch {
      // ignore
    }
    els.clipVideo.removeAttribute('src');
    els.clipVideo.removeAttribute('data-active-src');
    els.clipVideo.removeAttribute('data-source-kind');
    els.clipVideo.dataset.loadedKey = '';
    els.clipVideo.classList.add('hidden');
    try {
      els.clipVideo.load();
    } catch {
      // ignore
    }
  }
  if (els.livePreviewAudio) {
    try {
      els.livePreviewAudio.pause();
    } catch {
      // ignore
    }
    els.livePreviewAudio.removeAttribute('src');
    els.livePreviewAudio.dataset.loadedKey = '';
    try {
      els.livePreviewAudio.load();
    } catch {
      // ignore
    }
  }
  if (els.liveStageBackdrop) {
    els.liveStageBackdrop.classList.remove('has-video');
  }
  if (els.liveBackdropCenter) {
    els.liveBackdropCenter.classList.remove('hidden');
  }
  await new Promise((r) => setTimeout(r, 250));
}

async function clearRawStorage() {
  await detachMediaElements();
  try {
    const res = await apiJson('/api/storage/clear-raw', { method: 'POST' });
    state.videoCacheBusters.clear();
    state.coverCacheBusters.clear();
    state.audioCacheBusters.clear();
    const freed = Number(res?.freed_mb ?? 0).toFixed(1);
    const sweptCount = Number(res?.orphan_job_dirs_deleted ?? 0);
    const sweptNote = res?.orphan_sweep_skipped
      ? '; orphan upload sweep skipped'
      : sweptCount > 0
        ? `, swept ${sweptCount} orphan upload${sweptCount > 1 ? 's' : ''}`
        : '';
    showToast(`Cleared raw cache (${freed} MB freed${sweptNote})`, 'success');
    await fetchStorage();
    if (state.activeJobId) {
      await fetchJob(state.activeJobId).catch(() => {});
    }
  } catch (err) {
    const lockedCount = Array.isArray(err.payload?.locked_files) ? err.payload.locked_files.length : 0;
    const msg = lockedCount
      ? `${err.message} (${lockedCount} file${lockedCount > 1 ? 's' : ''} locked)`
      : err.message || 'Failed to clear raw cache';
    showToast(msg, 'error');
  }
}

async function purgeAllStorage() {
  await detachMediaElements();
  try {
    const res = await apiJson('/api/storage/purge-all', { method: 'POST' });
    state.videoCacheBusters.clear();
    state.coverCacheBusters.clear();
    state.audioCacheBusters.clear();
    state.rawVideoUnavailableKeys.clear();
    state.storageConfirmAction = null;
    const freed = Number(res?.freed_mb ?? 0).toFixed(1);
    const deletedUploads = Number(res?.downloads_jobs_deleted ?? 0);
    const uploadsNote = deletedUploads > 0
      ? `, ${deletedUploads} upload dir${deletedUploads > 1 ? 's' : ''}`
      : '';
    showToast(`Purged all jobs${uploadsNote} & cache (${freed} MB freed)`, 'success');
  } catch (err) {
    const lockedCount = Array.isArray(err.payload?.locked_files) ? err.payload.locked_files.length : 0;
    const msg = lockedCount
      ? `${err.message} (${lockedCount} file${lockedCount > 1 ? 's' : ''} locked)`
      : err.message || 'Failed to purge storage';
    showToast(msg, 'error');
  } finally {
    state.job = null;
    state.activeJobId = null;
    state.activeClipId = null;
    updateQueryParamJobId(null);
    await fetchJobs().catch(() => {
      state.jobs = [];
    });
    renderStorageConfirmBox();
    renderJobSelector();
    renderPipelineStatus();
    renderWorkspace();
    await fetchStorage();
  }
}

async function createCollection(slugRaw) {
  const slug = String(slugRaw || '').trim();
  if (!slug) return;
  try {
    const res = await apiJson('/api/collections', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ slug }),
    });
    const createdSlug = res?.slug || slug;
    state.activeCollection = createdSlug;
    if (els.storageNewCollectionInput) els.storageNewCollectionInput.value = '';
    showToast(`Created collection "${createdSlug}"`, 'success');
    await fetchStorage();
  } catch (err) {
    showToast(err.message || 'Could not create collection', 'error');
  }
}

async function deleteCollection(slugRaw) {
  const slug = String(slugRaw || '').trim();
  if (!slug || slug === 'default') {
    showToast('Default collection cannot be deleted', 'error');
    return;
  }
  await detachMediaElements();
  try {
    const res = await apiJson(`/api/collections/${encodeURIComponent(slug)}`, {
      method: 'DELETE',
    });
    if (state.activeCollection === slug) {
      state.activeCollection = 'default';
    }
    const freed = Number(res?.freed_mb ?? 0).toFixed(1);
    showToast(`Deleted "${slug}" (${freed} MB freed)`, 'success');
    await fetchStorage();
    if (state.activeJobId) {
      await fetchJob(state.activeJobId).catch(() => {});
    }
  } catch (err) {
    showToast(err.message || `Could not delete "${slug}"`, 'error');
  }
}

function formatStorageMb(mbVal) {
  const n = Number(mbVal);
  if (!Number.isFinite(n) || n <= 0) return '0.0 MB';
  if (n >= 100) return `${Math.round(n)} MB`;
  return `${n.toFixed(1)} MB`;
}

function renderStorageConfirmBox() {
  if (!els.storageConfirmBox) return;
  const open = state.storageConfirmAction === 'purge_all';
  els.storageConfirmBox.classList.toggle('hidden', !open);
}

function renderStoragePopover() {
  const s = state.storage;
  const totalMb = Number(s?.total_mb ?? 0);
  const rawMb = Number(s?.raw_mb ?? 0);
  const downloadsJobsMb = Number(s?.downloads_jobs_mb ?? 0);
  const downloadsBrollMb = Number(s?.downloads_broll_mb ?? 0);
  const ramCount = Number(s?.ram_cache_count ?? 0);
  const ramLimit = Number(s?.ram_cache_limit ?? 10);
  const collections = Array.isArray(s?.collections) ? s.collections : [];

  if (els.storageBadgeMb) {
    els.storageBadgeMb.textContent = totalMb >= 10 ? `${Math.round(totalMb)} MB` : `${totalMb.toFixed(1)} MB`;
  }
  if (els.storageTotalMb) els.storageTotalMb.textContent = formatStorageMb(totalMb);
  if (els.storageRawMb) els.storageRawMb.textContent = formatStorageMb(rawMb);
  if (els.storageDownloadsJobsMb) {
    els.storageDownloadsJobsMb.textContent = formatStorageMb(downloadsJobsMb);
  }
  if (els.storageDownloadsBrollMb) {
    els.storageDownloadsBrollMb.textContent = formatStorageMb(downloadsBrollMb);
  }
  if (els.storageRamCount) els.storageRamCount.textContent = `${ramCount} / ${ramLimit}`;

  if (els.storageCollectionSelect) {
    els.storageCollectionSelect.innerHTML = '';
    const items = collections.length
      ? collections
      : [{ slug: 'default', size_mb: 0, file_count: 0, is_default: true }];
    let foundActive = false;
    for (const col of items) {
      const opt = document.createElement('option');
      opt.value = col.slug;
      opt.textContent = `${col.slug} (${formatStorageMb(col.size_mb)})`;
      if (col.slug === state.activeCollection) foundActive = true;
      els.storageCollectionSelect.appendChild(opt);
    }
    if (!foundActive) {
      state.activeCollection = items[0].slug;
    }
    els.storageCollectionSelect.value = state.activeCollection;
  }

  if (els.storageDeleteCollectionBtn) {
    els.storageDeleteCollectionBtn.disabled = state.activeCollection === 'default';
  }

  if (els.storageCollectionsList) {
    els.storageCollectionsList.innerHTML = '';
    for (const col of collections) {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = `storage-collection-item ${col.slug === state.activeCollection ? 'is-active' : ''}`.trim();
      const slugSpan = document.createElement('span');
      slugSpan.className = 'storage-collection-slug mono';
      slugSpan.textContent = col.slug;
      const sizeSpan = document.createElement('span');
      sizeSpan.className = 'storage-collection-size mono';
      sizeSpan.textContent = `${formatStorageMb(col.size_mb)} · ${Number(col.file_count ?? 0)}`;
      item.append(slugSpan, sizeSpan);
      item.addEventListener('click', () => {
        state.activeCollection = col.slug;
        renderStoragePopover();
      });
      els.storageCollectionsList.appendChild(item);
    }
  }

  renderStorageDeleteClips();
}

function renderStorageDeleteClips() {
  if (!els.storageClipsDeleteList) return;
  const clips = getSortedClips();
  const validIds = new Set(clips.map((c) => c.clip_id));
  for (const cid of Array.from(state.storageSelectedClipIds)) {
    if (!validIds.has(cid)) state.storageSelectedClipIds.delete(cid);
  }

  els.storageClipsDeleteList.innerHTML = '';
  if (!state.activeJobId || clips.length === 0) {
    const empty = document.createElement('p');
    empty.className = 'storage-clips-empty';
    empty.textContent = 'No clips in active project.';
    els.storageClipsDeleteList.appendChild(empty);
    if (els.storageDeleteSelectedClipsBtn) {
      els.storageDeleteSelectedClipsBtn.disabled = true;
      els.storageDeleteSelectedClipsBtn.textContent = 'Delete Selected';
    }
    return;
  }

  for (const clip of clips) {
    const working = isClipWorking(clip);
    const row = document.createElement('div');
    row.className = 'storage-clip-row';

    const check = document.createElement('input');
    check.type = 'checkbox';
    check.className = 'storage-clip-check';
    check.disabled = working;
    check.checked = state.storageSelectedClipIds.has(clip.clip_id);
    check.setAttribute('aria-label', `Select ${clip.title || clip.clip_id} for deletion`);
    check.addEventListener('change', () => {
      if (check.checked) state.storageSelectedClipIds.add(clip.clip_id);
      else state.storageSelectedClipIds.delete(clip.clip_id);
      if (els.storageDeleteSelectedClipsBtn) {
        const n = state.storageSelectedClipIds.size;
        els.storageDeleteSelectedClipsBtn.disabled = n === 0;
        els.storageDeleteSelectedClipsBtn.textContent = n > 0 ? `Delete Selected (${n})` : 'Delete Selected';
      }
    });

    const meta = document.createElement('div');
    meta.className = 'storage-clip-meta';
    const titleEl = document.createElement('span');
    titleEl.className = 'storage-clip-title';
    titleEl.textContent = clip.title || clip.hook_banner || clip.clip_id;
    const subEl = document.createElement('span');
    subEl.className = 'storage-clip-sub mono';
    subEl.textContent = `${formatDuration(getUnifiedOutputDuration(clip))}${clip.is_manual ? ' · Manual' : ''}`;
    meta.append(titleEl, subEl);

    const delBtn = document.createElement('button');
    delBtn.type = 'button';
    delBtn.className = 'storage-clip-del-btn';
    delBtn.disabled = working;
    delBtn.textContent = working ? 'Busy' : 'Delete';
    delBtn.addEventListener('click', async () => {
      await deleteClipById(clip.clip_id);
    });

    row.append(check, meta, delBtn);
    els.storageClipsDeleteList.appendChild(row);
  }

  if (els.storageDeleteSelectedClipsBtn) {
    const n = state.storageSelectedClipIds.size;
    els.storageDeleteSelectedClipsBtn.disabled = n === 0;
    els.storageDeleteSelectedClipsBtn.textContent = n > 0 ? `Delete Selected (${n})` : 'Delete Selected';
  }
}

async function deleteClipById(clipId) {
  if (!state.activeJobId || !clipId) return false;
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clipId)}`,
      { method: 'DELETE' }
    );
    state.storageSelectedClipIds.delete(clipId);
    if (res?.job && res.job.job_id) {
      applyLoadedJob(res.job, { keepSse: true, keepView: true });
    } else if (state.job && Array.isArray(state.job.clips)) {
      state.job.clips = state.job.clips.filter((c) => c.clip_id !== clipId);
      if (state.activeClipId === clipId) state.activeClipId = null;
      renderWorkspace();
    }
    await fetchStorage().catch(() => {});
    await fetchJobs().catch(() => {});
    showToast('Deleted clip', 'success');
    return true;
  } catch (err) {
    showToast(err.message || 'Failed to delete clip', 'error');
    return false;
  }
}

async function deleteSelectedClipsFromPopover() {
  const ids = Array.from(state.storageSelectedClipIds);
  if (!state.activeJobId || ids.length === 0) return;
  let removed = 0;
  for (const cid of ids) {
    const ok = await deleteClipById(cid);
    if (ok) removed += 1;
  }
  if (removed > 0) {
    showToast(`Deleted ${removed} clip${removed > 1 ? 's' : ''}`, 'success');
  }
}

/* ---------- Declarative Schema, Recipes & Conflict Guards ---------- */

function formatResolvedCurationLabel(mode) {
  const key = String(mode || '').trim().toLowerCase();
  if (key === 'speech_groq') return 'Speech · Groq';
  if (key === 'offline_motion') return 'Offline Motion';
  if (key === 'gemini_vision') return 'Gemini Vision';
  if (key === 'multimodal_vision' || key === 'visual_motion') return 'Visual AI';
  return '';
}

function getClipWarnings(clip) {
  const top = Array.isArray(clip?.quality_warnings) ? clip.quality_warnings : [];
  const inner = Array.isArray(clip?.render_result?.quality_warnings)
    ? clip.render_result.quality_warnings
    : [];
  const merged = [];
  const seen = new Set();
  for (const w of [...top, ...inner]) {
    const text = String(w || '').trim();
    if (text && !seen.has(text)) {
      seen.add(text);
      merged.push(text);
    }
  }
  return merged;
}

function renderSchemaDrawerMeta() {
  const schema = state.uiSchema;
  if (!schema || !Array.isArray(schema.groups)) return;
  const options = Array.isArray(schema.options) ? schema.options : [];
  const byGroup = new Map();
  for (const opt of options) {
    if (!opt?.group) continue;
    byGroup.set(opt.group, (byGroup.get(opt.group) || 0) + 1);
  }
  for (const group of schema.groups) {
    const count = byGroup.get(group.id);
    if (group.id === 'finishing_fx') {
      if (els.drawerFinishingCount && count !== undefined) {
        els.drawerFinishingCount.textContent = String(count);
      }
      if (els.drawerFinishingHint && group.hint) {
        els.drawerFinishingHint.textContent = group.hint;
      }
    } else if (group.id === 'audio') {
      if (els.drawerAudioCount && count !== undefined) {
        els.drawerAudioCount.textContent = String(count);
      }
      if (els.drawerAudioHint && group.hint) {
        els.drawerAudioHint.textContent = group.hint;
      }
    } else if (group.id === 'export') {
      if (els.drawerExportCount && count !== undefined) {
        els.drawerExportCount.textContent = String(count);
      }
      if (els.drawerExportHint && group.hint) {
        els.drawerExportHint.textContent = group.hint;
      }
    }
  }
}

function doesRecipeMatchClip(recipe, clip) {
  if (!recipe?.values || !clip) return false;
  const entries = Object.entries(recipe.values);
  if (!entries.length) return false;
  for (const [k, v] of entries) {
    if (typeof v === 'boolean') {
      if (Boolean(clip[k]) !== v) return false;
    } else if (v !== null && v !== undefined && String(clip[k] ?? '') !== String(v)) {
      return false;
    }
  }
  return true;
}

function renderRecipeBar(clip) {
  if (!els.recipeBar || !els.recipeBarSection) return;
  const recipes = Array.isArray(state.uiSchema?.recipes) ? state.uiSchema.recipes : [];
  if (!recipes.length) {
    els.recipeBarSection.classList.add('hidden');
    return;
  }
  els.recipeBarSection.classList.remove('hidden');
  els.recipeBar.innerHTML = '';

  for (const recipe of recipes) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `recipe-btn ${doesRecipeMatchClip(recipe, clip) ? 'is-active' : ''}`.trim();
    btn.dataset.recipeId = recipe.id || '';

    const lbl = document.createElement('span');
    lbl.className = 'recipe-btn-label';
    lbl.textContent = recipe.label || recipe.id || 'Recipe';

    const hint = document.createElement('span');
    hint.className = 'recipe-btn-hint';
    hint.textContent = recipe.hint || '';

    btn.append(lbl, hint);
    btn.addEventListener('click', async () => {
      const current = getActiveClip();
      if (!current || !recipe.values || typeof recipe.values !== 'object') return;
      await patchClip(current.clip_id, { ...recipe.values });
      showToast(`Applied "${recipe.label || recipe.id}" recipe`, 'success');
    });
    els.recipeBar.appendChild(btn);
  }
}

function evaluateConflictWhen(whenExpr, clip, capabilities) {
  const expr = String(whenExpr || '').trim();
  if (!expr) return false;
  const caps = capabilities || {};
  const hasCustomAudio = Boolean(clip?.custom_audio_path);
  const audioMode = String(clip?.custom_audio_mode || 'replace');
  const captionsEnabled = clip?.captions_enabled !== false;

  const env = {
    has_pixabay_key: caps.has_pixabay_key !== false,
    has_gemini_key: caps.has_gemini_key !== false,
    has_groq_key: caps.has_groq_key !== false,
    has_custom_audio: hasCustomAudio,
    custom_audio_mode: audioMode,
    captions_enabled: captionsEnabled,
    captions_disabled: !captionsEnabled,
    custom_audio_replace: hasCustomAudio && audioMode === 'replace',
    missing_pixabay_key: caps.has_pixabay_key === false,
    missing_gemini_key: caps.has_gemini_key === false,
  };

  const parts = expr.split(/\s+and\s+|\s*&&\s*/i);
  for (const rawPart of parts) {
    const part = rawPart.trim();
    if (!part) continue;

    // Negation: !flag or not flag
    const negMatch = part.match(/^(?:!\s*|not\s+)([a-zA-Z_][a-zA-Z0-9_]*)$/i);
    if (negMatch) {
      const key = negMatch[1];
      if (!(key in env) || Boolean(env[key])) return false;
      continue;
    }

    // Comparison: lhs == 'rhs' / "rhs" / true / false  (or !=)
    const cmpMatch = part.match(
      /^([a-zA-Z_][a-zA-Z0-9_]*)\s*(==|!=)\s*(?:'([^']*)'|"([^"]*)"|(true|false)|([a-zA-Z0-9_-]+))$/i
    );
    if (cmpMatch) {
      const lhsKey = cmpMatch[1];
      const op = cmpMatch[2];
      if (!(lhsKey in env)) return false;
      const lhsVal = env[lhsKey];
      let rhsVal;
      if (cmpMatch[3] !== undefined) rhsVal = cmpMatch[3];
      else if (cmpMatch[4] !== undefined) rhsVal = cmpMatch[4];
      else if (cmpMatch[5] !== undefined) rhsVal = cmpMatch[5].toLowerCase() === 'true';
      else rhsVal = cmpMatch[6];

      const matches = op === '==' ? lhsVal === rhsVal : lhsVal !== rhsVal;
      if (!matches) return false;
      continue;
    }

    // Bare boolean flag
    if (part in env) {
      if (!Boolean(env[part])) return false;
      continue;
    }

    // Unknown condition: do not spuriously lock
    return false;
  }
  return parts.length > 0;
}

function applySchemaConflicts(clip) {
  const schema = state.uiSchema;
  const options = Array.isArray(schema?.options) ? schema.options : [];
  const caps = schema?.capabilities || {};

  // Reset all conflict pills, disabled rows & disabled choice buttons
  document.querySelectorAll('.conflict-pill[data-conflict-for]').forEach((el) => {
    el.textContent = '';
    el.classList.add('hidden');
  });
  document.querySelectorAll('.switch-row[data-control-key]').forEach((row) => {
    row.classList.remove('is-conflict-disabled');
    const input = row.querySelector('input');
    if (input) input.disabled = false;
  });
  document.querySelectorAll('[data-control-key] [data-choice]').forEach((btn) => {
    btn.disabled = false;
    btn.classList.remove('is-conflict-disabled');
    btn.removeAttribute('aria-disabled');
    btn.removeAttribute('title');
  });
  if (els.brandKitGrid) els.brandKitGrid.classList.remove('is-dimmed');
  if (els.captionSwatchesConflictPill) {
    els.captionSwatchesConflictPill.textContent = '';
    els.captionSwatchesConflictPill.classList.add('hidden');
  }

  for (const opt of options) {
    const conflicts = Array.isArray(opt?.conflicts) ? opt.conflicts : [];
    for (const rule of conflicts) {
      if (!evaluateConflictWhen(rule?.when, clip, caps)) continue;
      const reason = String(rule?.reason || 'Unavailable').trim();
      const effect = String(rule?.effect || 'disable').trim();

      if (opt.key === 'preset' && effect === 'dim') {
        if (els.brandKitGrid) els.brandKitGrid.classList.add('is-dimmed');
        if (els.captionSwatchesConflictPill) {
          els.captionSwatchesConflictPill.textContent = reason;
          els.captionSwatchesConflictPill.classList.remove('hidden');
        }
        continue;
      }

      if (effect === 'disable_choice' && rule?.choice) {
        const choiceVal = String(rule.choice).trim();
        const choiceBtn = document.querySelector(
          `[data-control-key="${opt.key}"] [data-choice="${choiceVal}"]`
        );
        if (choiceBtn) {
          choiceBtn.disabled = true;
          choiceBtn.classList.add('is-conflict-disabled');
          choiceBtn.setAttribute('aria-disabled', 'true');
          choiceBtn.title = reason;
        }
        const pill = document.querySelector(`.conflict-pill[data-conflict-for="${opt.key}"]`);
        if (pill) {
          pill.textContent = reason;
          pill.classList.remove('hidden');
        }
        if (
          opt.key === 'vision_curation_mode' &&
          state.selectedVisionMode === choiceVal
        ) {
          state.selectedVisionMode = 'auto';
          updateVisionModeUI();
        }
        continue;
      }

      const row = document.querySelector(`.switch-row[data-control-key="${opt.key}"]`);
      const pill = document.querySelector(`.conflict-pill[data-conflict-for="${opt.key}"]`);
      if (row) {
        row.classList.add('is-conflict-disabled');
        const input = row.querySelector('input');
        if (input) {
          if (effect === 'lock_false') input.checked = false;
          input.disabled = true;
        }
      }
      if (pill) {
        pill.textContent = reason;
        pill.classList.remove('hidden');
      }
    }
  }
}

function renderAudioRouteBar(clip) {
  if (els.audioSourceModeGroup) {
    let activeRoute = 'original';
    if (clip?.custom_audio_path) {
      activeRoute = (clip.custom_audio_mode || 'replace') === 'mix' ? 'mix' : 'replace';
    } else if (clip?.music_file) {
      activeRoute = 'music';
    }
    const btns = els.audioSourceModeGroup.querySelectorAll('[data-audio-route]');
    for (const btn of btns) {
      const isAct = btn.dataset.audioRoute === activeRoute;
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-checked', isAct ? 'true' : 'false');
    }
  }
  if (els.audioDurationDeltaBadge) {
    const delta = clip?.render_result?.av_duration_delta_sec;
    if (typeof delta === 'number' && Number.isFinite(delta) && Math.abs(delta) >= 0.05) {
      const sign = delta > 0 ? '+' : '';
      els.audioDurationDeltaBadge.textContent = `A/V Δ ${sign}${delta.toFixed(1)}s`;
      els.audioDurationDeltaBadge.classList.toggle('is-warn', Math.abs(delta) > 1.5);
      els.audioDurationDeltaBadge.classList.remove('hidden');
    } else {
      els.audioDurationDeltaBadge.textContent = '';
      els.audioDurationDeltaBadge.classList.add('hidden');
    }
  }
}

/* ---------- Domain, Dirty State & Timeline Helpers ---------- */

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

function isClipDirty(clip) {
  return Boolean(clip?.needs_rerender ?? clip?.dirty ?? false);
}

function isClipWorking(clip) {
  const status = String(clip?.render_status || 'idle').toLowerCase();
  return status === 'queued' || status === 'rendering';
}

function hasExistingVideo(clip) {
  return Boolean(clip?.render_result?.video_url || clip?.render_result?.output_path);
}

function isVideoElementVisible() {
  return Boolean(
    els.clipVideo &&
      !els.clipVideo.classList.contains('hidden') &&
      els.clipVideo.dataset.loadedKey &&
      !els.clipVideo.error
  );
}

function isLivePreviewAudioActive(clip) {
  return Boolean(
    clip &&
      state.stagePreviewMode === 'live' &&
      clip.custom_audio_url &&
      els.livePreviewAudio
  );
}

function shouldMuteDraftVideoForCustomAudio(clip) {
  return Boolean(
    state.stagePreviewMode === 'live' &&
      clip?.custom_audio_url &&
      (clip?.custom_audio_mode || 'replace') === 'replace'
  );
}

function syncLivePreviewAudioSettings(clip) {
  if (!els.livePreviewAudio) return;
  els.livePreviewAudio.playbackRate = clamp(Number(state.playbackRate || 1), 0.25, 4);
  els.livePreviewAudio.muted = Boolean(state.isMuted);
  const rawVol = Number(clip?.custom_audio_volume ?? 1.0);
  els.livePreviewAudio.volume = clamp(Number.isFinite(rawVol) ? rawVol : 1.0, 0, 1);
}

function getClipSourceTagLabel(clip) {
  if (!clip) return '';
  const parts = [];
  const resolved = formatResolvedCurationLabel(clip.resolved_curation_mode || clip.curation_mode);
  if (resolved) {
    parts.push(resolved);
  }
  if (clip.custom_audio_path) {
    parts.push('Audio');
  }
  return parts.join(' · ');
}

function hasPlayableMp4(clip) {
  const status = String(clip?.render_status || 'idle').toLowerCase();
  if (status === 'queued' || status === 'rendering') return false;
  return status === 'rendered' || hasExistingVideo(clip);
}

function getUnifiedOutputDuration(clip) {
  if (!clip) return 0;
  const fromField = Number(clip.output_duration_sec);
  if (Number.isFinite(fromField) && fromField > 0) return fromField;
  const map = buildTimelineMap(getEffectiveKeeps(clip));
  if (map.outputDuration > 0) return map.outputDuration;
  return getClipDuration(clip);
}

function getRenderedVideoVersion(clip) {
  const rr = clip?.render_result;
  if (rr?.rendered_at) return String(rr.rendered_at);
  if (rr?.mtime_ms !== undefined && rr?.mtime_ms !== null && rr?.mtime_ms !== '') {
    return String(rr.mtime_ms);
  }
  return '';
}

function getRawVideoUrl(clip) {
  if (!clip || !state.activeJobId) return null;
  return (
    clip.raw_video_url ||
    `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/raw-video`
  );
}

function isUsingRawLiveVideo() {
  return Boolean(
    state.stagePreviewMode === 'live' &&
      els.clipVideo &&
      els.clipVideo.dataset.sourceKind === 'raw' &&
      !els.clipVideo.classList.contains('hidden') &&
      !els.clipVideo.error
  );
}

function getClipRenderInfo(clip) {
  const status = String(clip?.render_status || 'idle').toLowerCase();
  const pct = clamp(Number(clip?.render_progress ?? 0), 0, 100);
  if (status === 'rendering') {
    return {
      text: `Rendering ${Math.round(pct)}%`,
      dotClass: 'dot-rendering',
      pillClass: '',
    };
  }
  if (status === 'queued') {
    return { text: 'Queued', dotClass: 'dot-queued', pillClass: '' };
  }
  if (status === 'failed') {
    return { text: 'Render failed', dotClass: 'dot-failed', pillClass: 'is-failed' };
  }
  if (isClipDirty(clip)) {
    return {
      text: 'Needs re-render',
      dotClass: 'dot-dirty',
      pillClass: 'is-dirty',
    };
  }
  if (status === 'rendered') {
    return { text: 'Ready', dotClass: 'dot-rendered', pillClass: '' };
  }
  return { text: 'Draft', dotClass: 'dot-draft', pillClass: '' };
}

function getAllBrandKits() {
  const map = new Map();
  for (const name of BUILTIN_PRESETS) {
    map.set(name, { ...DEFAULT_BRAND_KIT_MAP[name] });
  }
  for (const kit of state.brandKits) {
    if (kit && kit.name) {
      map.set(kit.name, { ...(DEFAULT_BRAND_KIT_MAP[kit.name] || {}), ...kit });
    }
  }
  return Array.from(map.values());
}

function resolveKitByName(name) {
  const target = String(name || 'spotlight').trim();
  const kits = getAllBrandKits();
  return kits.find((k) => k.name === target) || DEFAULT_BRAND_KIT_MAP.spotlight;
}

function mergeClipIntoJob(updatedClip) {
  if (!updatedClip || !updatedClip.clip_id || !state.job) return;
  const clips = Array.isArray(state.job.clips) ? [...state.job.clips] : [];
  const idx = clips.findIndex((c) => c.clip_id === updatedClip.clip_id);
  if (idx >= 0) {
    const prevDirty = isClipDirty(clips[idx]);
    const nextDirty = isClipDirty(updatedClip);
    clips[idx] = { ...clips[idx], ...updatedClip };
    if (!prevDirty && nextDirty && updatedClip.clip_id === state.activeClipId) {
      state.stagePreviewManual = false;
      state.stagePreviewMode = 'live';
    }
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
  return Math.max(0, Number(clip.end ?? 0) - Number(clip.start ?? 0));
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
    { label: 'Hook', short: 'Hook', value: hook, pct: clamp((hook / scaleMax) * 100, 0, 100), scaleMax },
    { label: 'Flow', short: 'Flow', value: flow, pct: clamp((flow / scaleMax) * 100, 0, 100), scaleMax },
    { label: 'Emotion', short: 'Emo', value: emotion, pct: clamp((emotion / scaleMax) * 100, 0, 100), scaleMax },
    {
      label: 'Shareability',
      short: 'Share',
      value: shareability,
      pct: clamp((shareability / scaleMax) * 100, 0, 100),
      scaleMax,
    },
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
    if (Number(transcriptWords[i].start) < clipEnd) endIdx = i;
    else break;
  }
  return { startIdx, endIdx: Math.max(startIdx, endIdx) };
}

function getClipWordList(clip) {
  if (clip?.custom_audio_path) {
    return Array.isArray(clip?.words) ? clip.words : [];
  }
  if (clip?.translated_language && Array.isArray(clip?.words) && clip.words.length > 0) {
    return clip.words;
  }
  const transcriptWords = Array.isArray(state.job?.transcript?.words)
    ? state.job.transcript.words
    : [];
  if (
    transcriptWords.length > 0 &&
    Number.isInteger(clip?.start_word_idx) &&
    Number.isInteger(clip?.end_word_idx)
  ) {
    const startIdx = clamp(clip.start_word_idx, 0, transcriptWords.length - 1);
    const endIdx = clamp(clip.end_word_idx, startIdx, transcriptWords.length - 1);
    return transcriptWords.slice(startIdx, endIdx + 1);
  }
  return Array.isArray(clip?.words) ? clip.words : [];
}

function getEffectiveKeeps(clip) {
  if (!clip) return [];
  const s = Number(clip.start ?? 0);
  const e = Number(clip.end ?? 0);
  if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) return [];
  if (clip.jump_cuts_enabled === false) {
    return [{ start: s, end: e }];
  }
  const raw = Array.isArray(clip.keep_intervals) ? clip.keep_intervals : [];
  const valid = [];
  for (const seg of raw) {
    const ks = Math.max(s, Number(seg?.start ?? 0));
    const ke = Math.min(e, Number(seg?.end ?? 0));
    if (Number.isFinite(ks) && Number.isFinite(ke) && ke - ks > 0.001) {
      valid.push({ start: ks, end: ke });
    }
  }
  if (!valid.length) return [{ start: s, end: e }];
  valid.sort((a, b) => a.start - b.start);
  const merged = [];
  for (const item of valid) {
    if (!merged.length || item.start > merged[merged.length - 1].end + 1e-6) {
      merged.push({ ...item });
    } else {
      merged[merged.length - 1].end = Math.max(merged[merged.length - 1].end, item.end);
    }
  }
  return merged;
}

function getEffectiveSilenceGaps(clip) {
  if (!clip) return [];
  if (Array.isArray(clip.silence_gaps)) {
    return clip.silence_gaps
      .map((g) => ({ start: Number(g.start), end: Number(g.end) }))
      .filter((g) => Number.isFinite(g.start) && Number.isFinite(g.end) && g.end - g.start > 0.001);
  }
  const s = Number(clip.start ?? 0);
  const e = Number(clip.end ?? 0);
  if (e <= s) return [];
  const keeps = getEffectiveKeeps({ ...clip, jump_cuts_enabled: true });
  if (!keeps.length) return [];
  const gaps = [];
  if (keeps[0].start - s > 0.001) {
    gaps.push({ start: s, end: keeps[0].start });
  }
  for (let i = 0; i < keeps.length - 1; i += 1) {
    if (keeps[i + 1].start - keeps[i].end > 0.001) {
      gaps.push({ start: keeps[i].end, end: keeps[i + 1].start });
    }
  }
  if (e - keeps[keeps.length - 1].end > 0.001) {
    gaps.push({ start: keeps[keeps.length - 1].end, end: e });
  }
  return gaps;
}

function buildTimelineMap(keeps) {
  let cursor = 0;
  const segments = keeps.map((k) => {
    const dur = Math.max(0, k.end - k.start);
    const seg = { start: k.start, end: k.end, outStart: cursor, outEnd: cursor + dur, duration: dur };
    cursor += dur;
    return seg;
  });
  return { segments, outputDuration: cursor };
}

function clampSourceToOutput(sourceTime, map) {
  if (!map || !map.segments.length || !Number.isFinite(sourceTime)) return 0;
  const t = Number(sourceTime);
  for (let i = 0; i < map.segments.length; i += 1) {
    const seg = map.segments[i];
    if (t < seg.start) return i === 0 ? 0 : map.segments[i - 1].outEnd;
    if (t <= seg.end) return seg.outStart + (t - seg.start);
  }
  return map.outputDuration;
}

function unmapOutputToSource(outTime, map) {
  if (!map || !map.segments.length || !Number.isFinite(outTime)) return 0;
  const clamped = clamp(Number(outTime), 0, map.outputDuration);
  for (let i = 0; i < map.segments.length; i += 1) {
    const seg = map.segments[i];
    if (clamped <= seg.outEnd + 1e-6 || i === map.segments.length - 1) {
      return clamp(seg.start + (clamped - seg.outStart), seg.start, seg.end);
    }
  }
  return map.segments[map.segments.length - 1].end;
}

function mapIntervalToOutput(start, end, map) {
  if (!map || !map.segments.length || end <= start) return null;
  let minOut = null;
  let maxOut = null;
  for (const seg of map.segments) {
    const ovStart = Math.max(start, seg.start);
    const ovEnd = Math.min(end, seg.end);
    if (ovEnd - ovStart > 1e-6) {
      const oS = seg.outStart + (ovStart - seg.start);
      const oE = seg.outStart + (ovEnd - seg.start);
      minOut = minOut === null ? oS : Math.min(minOut, oS);
      maxOut = maxOut === null ? oE : Math.max(maxOut, oE);
    }
  }
  if (minOut === null || maxOut === null || maxOut <= minOut) return null;
  return [minOut, maxOut];
}

function mapWordsToOutput(words, map) {
  const mapped = [];
  for (const token of words) {
    const res = mapIntervalToOutput(Number(token.start), Number(token.end), map);
    if (!res) continue;
    mapped.push({
      word: String(token.word || ''),
      start: res[0],
      end: res[1],
    });
  }
  return mapped;
}

function chunkWordsForStage(mappedWords, uppercase) {
  const MIN_WORDS = 2;
  const MAX_WORDS = 4;
  const MAX_CHARS = 18;
  const MAX_PAUSE = 0.35;
  const MICRO_GAP = 0.12;

  const cleaned = [];
  for (const w of mappedWords) {
    if (w.end - w.start <= 1e-6) continue;
    const text = String(w.word || '').trim();
    if (!text) continue;
    cleaned.push({
      word: uppercase ? text.toUpperCase() : text,
      start: w.start,
      end: w.end,
    });
  }
  if (!cleaned.length) return [];
  cleaned.sort((a, b) => a.start - b.start || a.end - b.end);

  const endsSentence = (t) => /[.?!]["'”’)\]}]*$/.test(t);
  const runs = [];
  let run = [];
  for (const tok of cleaned) {
    if (tok.word.length > MAX_CHARS) {
      if (run.length) {
        runs.push(run);
        run = [];
      }
      runs.push([tok]);
      continue;
    }
    if (run.length) {
      const prev = run[run.length - 1];
      if (tok.start - prev.end > MAX_PAUSE || endsSentence(prev.word)) {
        runs.push(run);
        run = [tok];
        continue;
      }
    }
    run.push(tok);
    if (endsSentence(tok.word)) {
      runs.push(run);
      run = [];
    }
  }
  if (run.length) runs.push(run);

  const chunks = [];
  for (const r of runs) {
    let groups = [];
    if (r.length === 1 && r[0].word.length > MAX_CHARS) {
      groups = [r];
    } else {
      let cur = [];
      let curChars = 0;
      for (const tok of r) {
        if (!cur.length) {
          cur = [tok];
          curChars = tok.word.length;
        } else if (cur.length >= MAX_WORDS || curChars + 1 + tok.word.length > MAX_CHARS) {
          groups.push(cur);
          cur = [tok];
          curChars = tok.word.length;
        } else {
          cur.push(tok);
          curChars += 1 + tok.word.length;
        }
      }
      if (cur.length) groups.push(cur);
      if (groups.length >= 2) {
        const last = groups[groups.length - 1];
        const prev = groups[groups.length - 2];
        if (last.length < MIN_WORDS && prev.length > MIN_WORDS) {
          const borrowed = prev[prev.length - 1];
          const combinedLen = [borrowed, ...last].map((t) => t.word).join(' ').length;
          if (combinedLen <= MAX_CHARS) {
            groups[groups.length - 2] = prev.slice(0, -1);
            groups[groups.length - 1] = [borrowed, ...last];
          }
        }
      }
    }

    for (const grp of groups) {
      const closed = grp.map((t) => ({ ...t }));
      for (let i = 0; i < closed.length - 1; i += 1) {
        const gap = closed[i + 1].start - closed[i].end;
        if (gap < 0) {
          if (closed[i + 1].start > closed[i].start) {
            closed[i].end = closed[i + 1].start;
          }
        } else if (gap < MICRO_GAP) {
          closed[i].end = closed[i + 1].start;
        }
      }
      chunks.push({
        words: closed,
        start: closed[0].start,
        end: closed[closed.length - 1].end,
      });
    }
  }
  return chunks;
}

function getMiniTimelineBounds(clip) {
  if (!clip) return { start: 0, end: 1 };
  const s = Number(clip.start ?? 0);
  const e = Number(clip.end ?? 0);
  const prev = state.clipTrackBounds.get(clip.clip_id);

  let trackStart = prev ? Math.min(prev.start, s) : s;
  let trackEnd = prev ? Math.max(prev.end, e) : e;

  const tWords = Array.isArray(state.job?.transcript?.words) ? state.job.transcript.words : [];
  if (!prev && tWords.length > 0) {
    const minWorld = Number(tWords[0].start ?? 0);
    const maxWorld = Number(tWords[tWords.length - 1].end ?? e);
    const pad = Math.min(2.0, Math.max(0.8, (e - s) * 0.15));
    if (s - minWorld > 0.05) trackStart = Math.max(minWorld, s - pad);
    if (maxWorld - e > 0.05) trackEnd = Math.min(maxWorld, e + pad);
  }
  if (trackEnd <= trackStart) trackEnd = trackStart + 1;
  state.clipTrackBounds.set(clip.clip_id, { start: trackStart, end: trackEnd });
  return { start: trackStart, end: trackEnd };
}

function normalizeStageKey(stage, status) {
  const rawStage = String(stage || '').toLowerCase().trim();
  const rawStatus = String(status || '').toLowerCase().trim();
  if (rawStatus === 'failed' || rawStage === 'error' || rawStage === 'failed') return 'failed';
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
  if (
    rawStage.includes('viral') ||
    rawStage.includes('curat') ||
    rawStage.includes('llm') ||
    rawStage.includes('score')
  ) {
    return 'virality_ai';
  }
  if (rawStage.includes('whisper') || rawStage.includes('transcrib') || rawStage.includes('groq')) {
    return 'groq_whisper';
  }
  if (
    rawStage.includes('ingest') ||
    rawStage.includes('download') ||
    rawStage.includes('audio') ||
    rawStatus === 'queued' ||
    rawStatus === 'running'
  ) {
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
    // Ignore restricted history APIs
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
  if (
    state.eventSource &&
    state.eventSourceJobId === jobId &&
    state.eventSource.readyState !== EventSource.CLOSED
  ) {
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

  // Handle stage event refreshing Pipeline view too
  es.addEventListener('stage', async (event) => {
    const payload = parseSseEventData(event);
    if (!payload || !state.job) return;
    if (payload.stage !== undefined) state.job.stage = payload.stage;
    if (payload.status !== undefined) state.job.status = payload.status;
    if (payload.progress !== undefined) state.job.progress = payload.progress;
    if (payload.message !== undefined) state.job.message = payload.message;
    if (payload.error !== undefined) state.job.error = payload.error;

    renderPipelineStatus();
    if (state.activeView === 'pipeline') renderPipelineView();
    renderJobSelector();

    const normalized = normalizeStageKey(state.job.stage, state.job.status);
    if (normalized === 'ready' || normalized === 'failed') {
      setAnalyzeBusy(false);
      try {
        await Promise.all([fetchJob(jobId), fetchJobs()]);
        if (state.activeView === 'pipeline') renderPipelineView();
      } catch {
        // Ignore transient fetch sync issue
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

  const handleClipRenderEvent = (event) => {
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
      const ver = getRenderedVideoVersion(nextClip);
      if (ver) {
        state.videoCacheBusters.set(clipId, ver);
      } else {
        state.videoCacheBusters.delete(clipId);
      }
      if (clipId === state.activeClipId) {
        state.stagePreviewManual = false;
        state.stagePreviewMode = 'rendered';
      }
    }

    mergeClipIntoJob(nextClip);
    renderClipList();
    if (state.activeView === 'export') {
      renderExportView();
    }
    if (state.activeClipId === clipId) {
      const active = getActiveClip();
      renderInspectorHeader(active);
      renderPublishGuard(active);
      if (state.activeView === 'editor') renderStage();
    }
  };

  es.addEventListener('clip_progress', handleClipRenderEvent);
  es.addEventListener('clip_render_progress', handleClipRenderEvent);
  es.addEventListener('clip_rendered', handleClipRenderEvent);
  es.addEventListener('clip_render_failed', handleClipRenderEvent);

  es.addEventListener('render_complete', async (event) => {
    const payload = parseSseEventData(event);
    if (Array.isArray(payload?.job?.clips)) {
      for (const c of payload.job.clips) {
        const ver = getRenderedVideoVersion(c);
        if (ver) state.videoCacheBusters.set(c.clip_id, ver);
      }
    }
    state.stagePreviewManual = false;
    try {
      await fetchJob(jobId);
      await fetchJobs();
      showToast('Render finished', 'success');
    } catch {
      // Ignore refresh issue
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

/* ---------- Workspace & Top-Level Rendering ---------- */

function syncAnalyzeCardPlacement(_hasWorkspace) {
  if (!els.analyzeCard || !els.emptyHeroCardSlot) return;
  if (els.analyzeCard.parentElement !== els.emptyHeroCardSlot) {
    els.emptyHeroCardSlot.appendChild(els.analyzeCard);
  }
  if (els.cancelIntakeBtn) els.cancelIntakeBtn.classList.add('hidden');
  closeIntakeModal();
}

function renderNavState() {
  const navMap = {
    create: els.navCreateBtn,
    pipeline: els.navPipelineBtn,
    templates: els.navTemplatesBtn,
    clips: els.navClipsBtn,
    transcript: els.navTranscriptBtn,
    editor: els.navEditorBtn,
    export: els.navExportBtn,
    publish: els.navPublishBtn,
  };
  for (const [viewKey, btn] of Object.entries(navMap)) {
    if (btn) btn.classList.toggle('is-active', state.activeView === viewKey);
  }
  const clips = getSortedClips();
  const hasSelected = clips.some((c) => Boolean(c.selected));
  const isWorking = clips.some((c) => isClipWorking(c));
  if (els.navExportBtn) {
    els.navExportBtn.classList.toggle('has-badge', hasSelected || isWorking);
  }
}

function setActiveView(viewName) {
  const nextView = VALID_VIEWS.includes(viewName) ? viewName : 'create';
  state.activeView = nextView;
  if (nextView === 'transcript' || nextView === 'publish') {
    state.activeTab = nextView;
  } else if (nextView === 'editor') {
    state.activeTab = 'style';
  }
  if (nextView !== 'editor') {
    pauseStage();
  }
  if (nextView !== 'transcript') {
    hideWordActionBar();
  }
  renderNavState();
  renderWorkspace();
}

function renderCreateActiveJobBar() {
  if (!els.createActiveJobBar) return;
  const hasJob = Boolean(state.job && state.job.job_id);
  els.createActiveJobBar.classList.toggle('hidden', !hasJob);
  if (hasJob && els.createActiveJobTitle) {
    const count = getSortedClips().length;
    els.createActiveJobTitle.textContent = `${state.job.title || state.job.job_id} (${count} clips)`;
  }
}

function renderPipelineView() {
  if (!els.viewPipeline) return;
  const job = state.job;
  const normalized = job ? normalizeStageKey(job.stage, job.status) : '';
  const progress = job ? clamp(Number(job.progress ?? (normalized === 'ready' ? 100 : 0)), 0, 100) : 0;

  if (els.pipelineDetailCard) {
    els.pipelineDetailCard.classList.toggle('is-failed', normalized === 'failed');
  }
  if (els.pipelineJobTitle) {
    els.pipelineJobTitle.textContent = job ? job.title || job.job_id : 'No active job';
  }
  if (els.pipelineJobMeta) {
    if (job) {
      const clipsCount = Array.isArray(job.clips) ? job.clips.length : 0;
      const parts = [job.job_id, `${clipsCount} clips`];
      if (job.duration_sec) parts.push(formatDuration(job.duration_sec));
      if (job.language) parts.push(job.language);
      if (job.genre) parts.push(job.genre);
      els.pipelineJobMeta.textContent = parts.join(' · ');
    } else {
      els.pipelineJobMeta.textContent = 'Select a project or start a new analysis in Create.';
    }
  }
  if (els.pipelineJobApiBadge) {
    const apiLabel = String(job?.api_mode || state.apiMode || 'both').toUpperCase();
    els.pipelineJobApiBadge.textContent = apiLabel;
  }
  if (els.pipelineDetailSteps) {
    const activeIdx = STAGE_ORDER.indexOf(normalized);
    const stepEls = els.pipelineDetailSteps.querySelectorAll('[data-detail-step]');
    for (const el of stepEls) {
      const key = el.dataset.detailStep;
      const idx = STAGE_ORDER.indexOf(key);
      el.classList.remove('is-active', 'is-done', 'is-error');
      if (!job) continue;
      if (normalized === 'failed') {
        if (idx === 0) el.classList.add('is-error');
      } else if (normalized === 'ready') {
        el.classList.add('is-done');
      } else if (activeIdx >= 0) {
        if (idx < activeIdx) el.classList.add('is-done');
        else if (idx === activeIdx) el.classList.add('is-active');
      }
    }
  }
  if (els.pipelineDetailMessage) {
    els.pipelineDetailMessage.textContent = job
      ? job.error || job.message || (normalized === 'ready' ? 'Ready for editing' : `Stage: ${normalized || 'queued'}`)
      : 'Idle';
  }
  if (els.pipelineDetailPct) els.pipelineDetailPct.textContent = `${Math.round(progress)}%`;
  if (els.pipelineDetailFill) els.pipelineDetailFill.style.width = `${progress}%`;

  if (els.pipelineJobsList) {
    const jobs = Array.isArray(state.jobs) ? state.jobs : [];
    if (els.pipelineJobsCount) els.pipelineJobsCount.textContent = String(jobs.length);
    els.pipelineJobsList.innerHTML = '';
    if (jobs.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'empty-inline-msg';
      empty.textContent = 'No projects yet. Head to Create to analyze your first video.';
      els.pipelineJobsList.appendChild(empty);
    } else {
      for (const item of jobs) {
        const row = document.createElement('button');
        row.type = 'button';
        row.className = `pipeline-job-row ${item.job_id === state.activeJobId ? 'is-active' : ''}`.trim();

        const main = document.createElement('div');
        main.className = 'pipeline-job-main';
        const t = document.createElement('span');
        t.className = 'pipeline-job-title';
        t.textContent = item.title || item.job_id;
        const sub = document.createElement('span');
        sub.className = 'pipeline-job-sub mono';
        const count = item.clips_count ?? (Array.isArray(item.clips) ? item.clips.length : 0);
        sub.textContent = `${item.job_id} · ${count} clips · ${item.stage || item.status || 'ready'}`;
        main.append(t, sub);

        const right = document.createElement('div');
        right.className = 'pipeline-job-right';
        if (item.api_mode) {
          const badge = document.createElement('span');
          badge.className = 'count-pill mono';
          badge.textContent = String(item.api_mode).toUpperCase();
          right.appendChild(badge);
        }
        const dot = document.createElement('span');
        const st = normalizeStageKey(item.stage, item.status);
        dot.className = `status-dot ${st === 'ready' ? 'dot-rendered' : st === 'failed' ? 'dot-failed' : 'dot-rendering'}`;
        right.appendChild(dot);

        row.append(main, right);
        row.addEventListener('click', async () => {
          try {
            await fetchJob(item.job_id);
            const hasClips = getSortedClips().length > 0;
            setActiveView(hasClips ? 'clips' : 'transcript');
          } catch (err) {
            showToast(err.message || 'Could not load job', 'error');
          }
        });
        els.pipelineJobsList.appendChild(row);
      }
    }
  }
}

function renderClipsOverview(clip) {
  if (!els.clipsOverviewPanel || !clip) return;
  if (els.clipsMetricBars) {
    els.clipsMetricBars.innerHTML = '';
    const metrics = getFourSubScores(clip.breakdown);
    for (const m of metrics) {
      const card = document.createElement('div');
      card.className = 'overview-metric-card';
      const head = document.createElement('div');
      head.className = 'overview-metric-head';
      const lbl = document.createElement('span');
      lbl.textContent = m.label;
      const val = document.createElement('span');
      val.className = 'overview-metric-val mono';
      val.textContent = `${m.value}/${m.max}`;
      head.append(lbl, val);
      const track = document.createElement('div');
      track.className = 'overview-metric-track';
      const fill = document.createElement('div');
      fill.className = 'overview-metric-fill';
      fill.style.width = `${clamp((m.value / Math.max(1, m.max)) * 100, 0, 100)}%`;
      track.appendChild(fill);
      card.append(head, track);
      els.clipsMetricBars.appendChild(card);
    }
  }
  if (els.clipsOverviewRationale) {
    els.clipsOverviewRationale.textContent =
      clip.breakdown?.rationale ||
      (clip.is_manual
        ? 'Manually created clip from transcript selection.'
        : 'Strong hook and payoff identified by virality scoring.');
  }
  if (els.clipsOverviewSpecs) {
    els.clipsOverviewSpecs.textContent = `${clip.aspect_ratio || '9:16'} · ${clip.preset || 'spotlight'} · ${formatDuration(getUnifiedOutputDuration(clip))}`;
  }
  if (els.clipsOverviewHook) {
    els.clipsOverviewHook.textContent = clip.hook_banner || clip.hook_line || clip.title || 'No hook banner set';
  }
  if (els.clipsOverviewExcerpt) {
    els.clipsOverviewExcerpt.textContent =
      clip.transcript_text ||
      (Array.isArray(clip.words) ? clip.words.map((w) => w.word).join(' ') : '') ||
      'No transcript excerpt available.';
  }
}

function renderExportView() {
  if (!els.exportClipsList) return;
  const sorted = getSortedClips();
  els.exportClipsList.innerHTML = '';
  updateBatchRenderControls();
  if (!state.activeJobId || sorted.length === 0) return;

  sorted.forEach((clip, idx) => {
    const renderInfo = getClipRenderInfo(clip);
    const playable = hasPlayableMp4(clip);
    const working = isClipWorking(clip);
    const clipBaseUrl = `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}`;

    const row = document.createElement('div');
    row.className = 'export-clip-row';

    const check = document.createElement('input');
    check.type = 'checkbox';
    check.className = 'clip-select-checkbox';
    check.checked = Boolean(clip.selected);
    check.setAttribute('aria-label', `Select clip ${clip.title || clip.clip_id} for batch render`);
    check.addEventListener('change', async () => {
      clip.selected = check.checked;
      updateBatchRenderControls();
      renderNavState();
      await patchClip(clip.clip_id, { selected: clip.selected }, { silentSync: true });
    });

    const info = document.createElement('div');
    info.className = 'export-clip-info';
    const titleLine = document.createElement('div');
    titleLine.className = 'export-clip-title-line';
    const rank = document.createElement('span');
    rank.className = 'clip-rank mono';
    rank.textContent = `#${idx + 1}`;
    const title = document.createElement('span');
    title.className = 'export-clip-title';
    title.textContent = clip.title || clip.hook_banner || clip.clip_id;
    titleLine.append(rank, title);
    if (clip.is_manual) {
      const man = document.createElement('span');
      man.className = 'manual-badge';
      man.textContent = 'Manual';
      titleLine.appendChild(man);
    }
    const meta = document.createElement('div');
    meta.className = 'export-clip-meta mono';
    meta.textContent = `${clip.aspect_ratio || '9:16'} · ${clip.export_quality || '1080p30'} · ${formatDuration(getUnifiedOutputDuration(clip))} · ${clip.preset || 'spotlight'}`;
    info.append(titleLine, meta);

    const status = document.createElement('div');
    status.className = 'export-clip-status';
    const dot = document.createElement('span');
    dot.className = `status-dot ${renderInfo.dotClass}`;
    const stTxt = document.createElement('span');
    stTxt.textContent = working
      ? `Rendering ${Math.round(Number(clip.render_progress ?? 0))}%`
      : renderInfo.text;
    status.append(dot, stTxt);

    const actions = document.createElement('div');
    actions.className = 'export-clip-actions';

    const rBtn = document.createElement('button');
    rBtn.type = 'button';
    rBtn.className = `btn ${playable && !isClipDirty(clip) ? 'btn-secondary' : 'btn-primary'} btn-xs`;
    rBtn.disabled = working || state.pendingRenderClipIds.has(clip.clip_id);
    rBtn.textContent = working ? 'Rendering…' : playable ? 'Re-render' : 'Render';
    rBtn.addEventListener('click', async () => {
      await triggerRender([clip.clip_id]);
    });
    actions.appendChild(rBtn);

    if (playable) {
      const mp4 = document.createElement('a');
      mp4.className = 'btn btn-secondary btn-xs';
      mp4.href = `${clip.render_result?.video_url || `${clipBaseUrl}/video`}?download=1`;
      mp4.setAttribute('download', '');
      mp4.textContent = 'MP4';
      actions.appendChild(mp4);
    }

    for (const [label, href] of [
      ['.SRT', `${clipBaseUrl}/subtitles?format=srt`],
      ['.ASS', `${clipBaseUrl}/subtitles?format=ass`],
      ['.FCPXML', `${clipBaseUrl}/fcpxml`],
    ]) {
      const a = document.createElement('a');
      a.className = 'btn btn-secondary btn-xs';
      a.href = href;
      a.setAttribute('download', '');
      a.textContent = label;
      actions.appendChild(a);
    }

    const covBtn = document.createElement('button');
    covBtn.type = 'button';
    covBtn.className = 'btn btn-secondary btn-xs';
    covBtn.textContent = clip.cover_image_path ? 'Cover JPG' : 'Extract Cover';
    covBtn.addEventListener('click', async () => {
      state.activeClipId = clip.clip_id;
      await handleExtractCover();
      renderExportView();
    });
    actions.appendChild(covBtn);

    row.append(check, info, status, actions);
    els.exportClipsList.appendChild(row);
  });
}

function applyLoadedJob(job, options = {}) {
  if (!job || !job.job_id) return;
  const jobChanged = state.activeJobId !== job.job_id;
  state.activeJobId = job.job_id;
  state.job = job;
  if (jobChanged) {
    state.activeClipId = null;
    state.showFullTranscript = false;
    state.stagePreviewManual = false;
    if (state.musicVolumeTimer) {
      window.clearTimeout(state.musicVolumeTimer);
      state.musicVolumeTimer = null;
    }
    if (state.customAudioVolumeTimer) {
      window.clearTimeout(state.customAudioVolumeTimer);
      state.customAudioVolumeTimer = null;
    }
    setSaveState('', 'muted');
    pauseStage();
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
    opt.textContent = 'No projects yet';
    els.jobSelect.appendChild(opt);
    return;
  }

  for (const job of jobs) {
    const opt = document.createElement('option');
    opt.value = job.job_id;
    const count = job.clips_count ?? (Array.isArray(job.clips) ? job.clips.length : 0);
    const labelTitle = job.title ? job.title : job.job_id;
    opt.textContent = `${labelTitle} (${count} clips · ${job.stage || job.status || 'ready'})`;
    if (job.job_id === state.activeJobId) opt.selected = true;
    els.jobSelect.appendChild(opt);
  }
}

function renderPipelineStatus() {
  if (!els.pipelineBanner) return;
  const job = state.job;
  const hasClips = Boolean(job && Array.isArray(job.clips) && job.clips.length > 0);
  const normalized = job ? normalizeStageKey(job.stage, job.status) : '';

  const shouldShow =
    Boolean(job) &&
    (normalized === 'ingest' ||
      normalized === 'groq_whisper' ||
      normalized === 'virality_ai' ||
      normalized === 'failed' ||
      (!hasClips && normalized !== 'ready'));

  els.pipelineBanner.classList.toggle('hidden', !shouldShow);
  els.pipelineBanner.classList.toggle('is-failed', normalized === 'failed');

  if (!job || !shouldShow) return;

  const steps = els.stageStepper ? Array.from(els.stageStepper.querySelectorAll('.stage-step')) : [];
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
      (normalized === 'failed'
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
  const hasJob = Boolean(state.job && state.job.job_id);
  const hasClips = Boolean(hasJob && clips.length > 0);
  syncAnalyzeCardPlacement(hasClips);
  renderNavState();
  renderCreateActiveJobBar();
  renderStorageDeleteClips();

  const view = state.activeView || 'create';
  const showCreate = view === 'create';
  const showPipeline = view === 'pipeline';
  const showTemplates = view === 'templates';
  const showWorkspace = ['clips', 'transcript', 'editor', 'export', 'publish'].includes(view);

  if (els.emptyStatePanel) els.emptyStatePanel.classList.toggle('hidden', !showCreate);
  if (els.viewPipeline) els.viewPipeline.classList.toggle('hidden', !showPipeline);
  if (els.viewTemplates) els.viewTemplates.classList.toggle('hidden', !showTemplates);
  if (els.studioWorkspace) {
    els.studioWorkspace.classList.toggle('hidden', !showWorkspace);
    els.studioWorkspace.dataset.activeView = view;
    els.studioWorkspace.classList.toggle('is-zero-clips', !hasClips);
  }

  renderPipelineStatus();
  if (showPipeline) {
    renderPipelineView();
    return;
  }
  if (showTemplates) {
    const activeClip = getActiveClip();
    renderRecipeBar(activeClip);
    renderBrandKitGrid();
    if (activeClip) {
      renderAspectRatioControls(activeClip);
      renderLayoutCards(activeClip);
      renderRetentionBackgroundControls(activeClip);
      if (els.toggleJumpCuts) els.toggleJumpCuts.checked = activeClip.jump_cuts_enabled !== false;
      if (els.toggleCaptions) els.toggleCaptions.checked = activeClip.captions_enabled !== false;
    }
    return;
  }
  if (showCreate) {
    populateCreateCaptionStyleSelect();
    updateCreateFormatGroupUI();
    updateBatchRenderControls();
    return;
  }

  // Workspace view handling (Clips | Transcript | Editor | Export | Publish)
  const canShowTranscriptWithoutClips = view === 'transcript' && hasJob;
  const showNoClipsNotice = !hasClips && !canShowTranscriptWithoutClips;

  if (els.noClipsWorkspaceState) {
    els.noClipsWorkspaceState.classList.toggle('hidden', !showNoClipsNotice);
  }
  if (els.workspaceTabBody) {
    els.workspaceTabBody.classList.toggle('hidden', showNoClipsNotice);
  }
  if (els.clipHeaderBar) {
    els.clipHeaderBar.classList.toggle('hidden', showNoClipsNotice || view === 'export' || (!hasClips && view === 'transcript'));
  }

  if (els.clipsOverviewPanel) els.clipsOverviewPanel.classList.toggle('hidden', view !== 'clips' || !hasClips);
  if (els.tabPanelTranscript) els.tabPanelTranscript.classList.toggle('hidden', view !== 'transcript' || !hasJob);
  if (els.tabPanelStyle) els.tabPanelStyle.classList.toggle('hidden', view !== 'editor' || !hasClips);
  if (els.exportViewPanel) els.exportViewPanel.classList.toggle('hidden', view !== 'export' || !hasClips);
  if (els.tabPanelPublish) els.tabPanelPublish.classList.toggle('hidden', view !== 'publish' || !hasClips);

  if (!hasClips) {
    updateBatchRenderControls();
    if (canShowTranscriptWithoutClips) {
      renderTranslationControls(null);
      renderTranscript(null);
    }
    return;
  }

  const prevActiveId = state.activeClipId;
  const activeClip = getActiveClip();
  if (activeClip && activeClip.clip_id !== prevActiveId) {
    initPlayheadForClip(activeClip);
  }

  renderClipList();
  renderInspector(activeClip);
  renderClipsOverview(activeClip);
  if (view === 'export') {
    renderExportView();
  }
  if (view === 'editor') {
    renderMiniTimeline(activeClip);
    renderStage();
  } else {
    renderMiniTimeline(activeClip);
  }
}

/* ---------- Left Rail: Compact Clips List ---------- */

function updateBatchRenderControls() {
  const sorted = getSortedClips();
  const selectedCount = sorted.filter((c) => Boolean(c.selected)).length;
  const renderableSelectedCount = sorted.filter(
    (c) =>
      Boolean(c.selected) &&
      !isClipWorking(c) &&
      !state.pendingRenderClipIds.has(c.clip_id)
  ).length;
  const renderingCount = sorted.filter((c) => c.render_status === 'rendering').length;
  const queuedCount = sorted.filter((c) => c.render_status === 'queued').length;
  const renderedCount = sorted.filter((c) => c.render_status === 'rendered').length;
  const selectedRenderedCount = sorted.filter(
    (c) => Boolean(c.selected) && c.render_status === 'rendered'
  ).length;

  if (els.selectedCountBadge) els.selectedCountBadge.textContent = String(selectedCount);
  if (els.renderSelectedBtn) {
    els.renderSelectedBtn.disabled = renderableSelectedCount === 0 || !state.activeJobId;
    els.renderSelectedBtn.classList.remove('hidden');
  }

  if (els.parallelRenderBadge && els.parallelRenderLabel) {
    if (renderingCount >= 2) {
      els.parallelRenderLabel.textContent = `Rendering ${renderingCount} clips simultaneously…`;
      els.parallelRenderBadge.classList.remove('hidden');
    } else if (renderingCount === 1) {
      els.parallelRenderLabel.textContent =
        queuedCount > 0 ? `Rendering 1 clip (${queuedCount} queued)…` : 'Rendering 1 clip…';
      els.parallelRenderBadge.classList.remove('hidden');
    } else if (queuedCount > 0) {
      els.parallelRenderLabel.textContent = `Queued ${queuedCount} clip${queuedCount > 1 ? 's' : ''}…`;
      els.parallelRenderBadge.classList.remove('hidden');
    } else {
      els.parallelRenderBadge.classList.add('hidden');
    }
  }

  if (els.downloadAllZipBtn) {
    const showZip = Boolean(state.activeJobId && renderedCount >= 2);
    els.downloadAllZipBtn.classList.toggle('hidden', !showZip);
    if (showZip && selectedRenderedCount >= 1) {
      els.downloadAllZipBtn.href = `/api/jobs/${encodeURIComponent(state.activeJobId)}/export-zip`;
      els.downloadAllZipBtn.setAttribute('aria-disabled', 'false');
      els.downloadAllZipBtn.classList.remove('is-disabled');
      els.downloadAllZipBtn.title = `Download ${selectedRenderedCount} selected rendered clip(s) + SRT + covers (.zip)`;
    } else {
      els.downloadAllZipBtn.href = '#';
      els.downloadAllZipBtn.setAttribute('aria-disabled', 'true');
      els.downloadAllZipBtn.classList.add('is-disabled');
      els.downloadAllZipBtn.title = showZip
        ? 'Select at least one rendered clip to export ZIP'
        : '';
    }
  }
}

function renderClipList() {
  if (!els.clipList) return;
  const sorted = getSortedClips();
  els.clipList.innerHTML = '';

  if (els.clipCountBadge) els.clipCountBadge.textContent = String(sorted.length);
  updateBatchRenderControls();

  sorted.forEach((clip, idx) => {
    const isActive = clip.clip_id === state.activeClipId;
    const score = Math.round(clamp(Number(clip.virality_score ?? 0), 0, 99));
    const renderInfo = getClipRenderInfo(clip);
    const status = String(clip.render_status || 'idle').toLowerCase();
    const pct = clamp(Number(clip.render_progress ?? 0), 0, 100);

    const row = document.createElement('article');
    row.className = `clip-row ${isActive ? 'is-active' : ''}`;
    row.dataset.clipId = clip.clip_id;
    row.tabIndex = 0;

    const main = document.createElement('div');
    main.className = 'clip-row-main';

    const checkWrap = document.createElement('label');
    checkWrap.className = 'clip-check-wrap';
    checkWrap.title = 'Select clip for batch render';
    checkWrap.addEventListener('click', (e) => e.stopPropagation());

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = Boolean(clip.selected);
    checkbox.className = 'clip-select-checkbox';
    checkbox.setAttribute('aria-label', `Select clip ${clip.title || clip.clip_id}`);
    checkbox.addEventListener('change', async (e) => {
      e.stopPropagation();
      const nextSelected = checkbox.checked;
      clip.selected = nextSelected;
      updateBatchRenderControls();
      await patchClip(clip.clip_id, { selected: nextSelected }, { silentSync: true });
    });
    checkWrap.appendChild(checkbox);

    const content = document.createElement('div');
    content.className = 'clip-row-content';

    const top = document.createElement('div');
    top.className = 'clip-row-top';

    const badges = document.createElement('div');
    badges.className = 'clip-row-badges';

    const rankEl = document.createElement('span');
    rankEl.className = 'clip-rank mono';
    rankEl.textContent = `#${idx + 1}`;

    const scoreEl = document.createElement('span');
    scoreEl.className = 'score-pill mono';
    scoreEl.textContent = String(score);

    badges.append(rankEl, scoreEl);
    if (clip.is_manual) {
      const manualEl = document.createElement('span');
      manualEl.className = 'manual-badge';
      manualEl.textContent = 'Manual';
      badges.appendChild(manualEl);
    }
    const sourceTagText = getClipSourceTagLabel(clip);
    if (sourceTagText) {
      const sourceTagEl = document.createElement('span');
      sourceTagEl.className = 'source-mode-tag';
      sourceTagEl.textContent = sourceTagText;
      badges.appendChild(sourceTagEl);
    }
    const warnings = getClipWarnings(clip);
    if (warnings.length > 0) {
      const warnEl = document.createElement('span');
      warnEl.className = 'quality-warning-badge';
      warnEl.textContent = `! ${warnings.length}`;
      warnEl.title = warnings.join(' · ');
      badges.appendChild(warnEl);
    }

    const rightMeta = document.createElement('div');
    rightMeta.className = 'clip-row-right';

    const durEl = document.createElement('span');
    durEl.className = 'clip-dur mono';
    const outDur = getUnifiedOutputDuration(clip);
    const rawDur = getClipDuration(clip);
    durEl.textContent = formatDuration(outDur);
    if (clip.jump_cuts_enabled !== false && rawDur - outDur > 0.2) {
      durEl.title = `Output ${outDur.toFixed(1)}s · raw ${rawDur.toFixed(1)}s`;
    }

    const dotEl = document.createElement('span');
    dotEl.className = `status-dot ${renderInfo.dotClass}`;
    dotEl.title = renderInfo.text;

    rightMeta.append(durEl, dotEl);
    top.append(badges, rightMeta);

    const titleEl = document.createElement('h3');
    titleEl.className = 'clip-row-title';
    titleEl.textContent = clip.title || clip.hook_banner || clip.clip_id;

    const thumbWrap = document.createElement('div');
    thumbWrap.className = 'clip-thumb-wrap';
    const thumbPlaceholder = document.createElement('div');
    thumbPlaceholder.className = 'clip-thumb-placeholder';
    thumbPlaceholder.textContent = String(idx + 1).padStart(2, '0');
    const thumbUrl =
      clip.thumbnail_url ||
      (state.activeJobId
        ? `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/thumbnail`
        : '');
    if (thumbUrl) {
      const thumbImg = document.createElement('img');
      thumbImg.className = 'clip-thumb';
      thumbImg.loading = 'lazy';
      thumbImg.alt = '';
      thumbImg.src = thumbUrl;
      thumbPlaceholder.classList.add('hidden');
      thumbImg.addEventListener('error', () => {
        thumbImg.classList.add('hidden');
        thumbPlaceholder.classList.remove('hidden');
      });
      thumbWrap.append(thumbImg, thumbPlaceholder);
    } else {
      thumbWrap.appendChild(thumbPlaceholder);
    }

    content.append(top, titleEl);
    main.append(checkWrap, thumbWrap, content);
    row.appendChild(main);

    if (isActive) {
      const details = document.createElement('div');
      details.className = 'clip-active-details';

      const rationaleEl = document.createElement('p');
      rationaleEl.className = 'clip-rationale';
      const rationale =
        clip.breakdown?.rationale ||
        clip.hook_line ||
        clip.description ||
        'Story-arc hook and payoff';
      rationaleEl.textContent = rationale;
      rationaleEl.title = rationale;

      details.appendChild(rationaleEl);

      const signals = Array.isArray(clip.signals_used) ? clip.signals_used : [];
      const evidence = String(clip.signal_evidence || '').trim();
      if (signals.length > 0 || evidence) {
        const sigWrap = document.createElement('div');
        sigWrap.className = 'clip-signals-wrap';
        if (signals.length > 0) {
          const chipsRow = document.createElement('div');
          chipsRow.className = 'signal-chips';
          for (const sig of signals.slice(0, 4)) {
            const chip = document.createElement('span');
            chip.className = 'signal-chip';
            chip.textContent = String(sig).replace(/_/g, ' ');
            chipsRow.appendChild(chip);
          }
          sigWrap.appendChild(chipsRow);
        }
        if (evidence) {
          const evEl = document.createElement('p');
          evEl.className = 'clip-signal-evidence';
          evEl.textContent = evidence;
          evEl.title = evidence;
          sigWrap.appendChild(evEl);
        }
        details.appendChild(sigWrap);
      }

      row.appendChild(details);
    }

    if (status === 'rendering') {
      const progTrack = document.createElement('div');
      progTrack.className = 'clip-row-progress';
      const progFill = document.createElement('div');
      progFill.className = 'clip-row-progress-fill';
      progFill.style.width = `${pct}%`;
      progTrack.appendChild(progFill);
      row.appendChild(progTrack);
    }

    row.addEventListener('click', () => {
      if (state.activeClipId !== clip.clip_id) {
        selectActiveClip(clip);
      }
    });

    row.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        row.click();
      }
    });

    els.clipList.appendChild(row);
  });
}

function selectActiveClip(clip) {
  if (!clip) return;
  pauseStage();
  if (state.musicVolumeTimer) {
    window.clearTimeout(state.musicVolumeTimer);
    state.musicVolumeTimer = null;
  }
  setSaveState('', 'muted');
  state.activeClipId = clip.clip_id;
  state.showFullTranscript = false;
  state.stagePreviewManual = false;
  hideWordActionBar();
  initPlayheadForClip(clip);
  renderClipList();
  renderInspector(clip);
  renderMiniTimeline(clip);
  if (state.activeView === 'editor') {
    renderStage();
  }
}

/* ---------- Center Header & Tabs ---------- */

function renderInspectorHeader(clip) {
  if (!clip) return;
  const sorted = getSortedClips();
  const rank = sorted.findIndex((c) => c.clip_id === clip.clip_id) + 1;
  const sub = getFourSubScores(clip.breakdown);
  const wordsCount = getClipWordList(clip).length;
  const renderInfo = getClipRenderInfo(clip);

  if (els.inspectorRankBadge) els.inspectorRankBadge.textContent = `#${Math.max(1, rank)}`;
  if (els.clipTitleInput) {
    if (document.activeElement !== els.clipTitleInput) {
      els.clipTitleInput.value = clip.title || '';
    }
    els.clipTitleInput.dataset.clipId = clip.clip_id;
  }
  if (els.inspectorManualBadge) {
    els.inspectorManualBadge.classList.toggle('hidden', !clip.is_manual);
  }

  if (els.inspectorRenderState && els.inspectorRenderDot && els.inspectorRenderLabel) {
    els.inspectorRenderState.className = `render-state-pill ${renderInfo.pillClass}`.trim();
    els.inspectorRenderDot.className = `status-dot ${renderInfo.dotClass}`;
    els.inspectorRenderLabel.textContent = renderInfo.text;
  }

  if (els.inspectorScoreBreakdown) {
    const score = Math.round(Number(clip.virality_score ?? 0));
    els.inspectorScoreBreakdown.textContent =
      `${score} · Hook ${sub[0].value} · Flow ${sub[1].value} · Emo ${sub[2].value} · Share ${sub[3].value}`;
  }

  if (els.inspectorTimeRange) {
    const outDur = getUnifiedOutputDuration(clip);
    const rawDur = getClipDuration(clip);
    const durSuffix =
      clip.jump_cuts_enabled !== false && rawDur - outDur > 0.2
        ? `${outDur.toFixed(1)}s (raw ${rawDur.toFixed(1)}s)`
        : `${outDur.toFixed(1)}s`;
    els.inspectorTimeRange.textContent = `${durSuffix} · ${wordsCount} words`;
  }

  if (els.inspectorJobTitle) {
    els.inspectorJobTitle.textContent = state.job?.title || state.job?.source_url || state.job?.job_id || '';
  }

  if (els.inspectorSourceTag) {
    const sourceTagText = getClipSourceTagLabel(clip);
    if (sourceTagText) {
      els.inspectorSourceTag.textContent = sourceTagText;
      els.inspectorSourceTag.classList.remove('hidden');
    } else {
      els.inspectorSourceTag.textContent = '';
      els.inspectorSourceTag.classList.add('hidden');
    }
  }

  if (els.inspectorWarningBadge) {
    const warnings = getClipWarnings(clip);
    if (warnings.length > 0) {
      els.inspectorWarningBadge.textContent = `! ${warnings.length} warning${warnings.length > 1 ? 's' : ''}`;
      els.inspectorWarningBadge.title = warnings.join(' · ');
      els.inspectorWarningBadge.classList.remove('hidden');
    } else {
      els.inspectorWarningBadge.textContent = '';
      els.inspectorWarningBadge.title = '';
      els.inspectorWarningBadge.classList.add('hidden');
    }
  }

  if (els.inspectorSignalsRow && els.inspectorSignalsChips && els.inspectorSignalEvidence) {
    const signals = Array.isArray(clip.signals_used) ? clip.signals_used : [];
    const evidence = String(clip.signal_evidence || '').trim();
    els.inspectorSignalsChips.innerHTML = '';
    if (signals.length > 0 || evidence) {
      for (const sig of signals.slice(0, 5)) {
        const chip = document.createElement('span');
        chip.className = 'signal-chip';
        chip.textContent = String(sig).replace(/_/g, ' ');
        els.inspectorSignalsChips.appendChild(chip);
      }
      els.inspectorSignalEvidence.textContent = evidence;
      els.inspectorSignalEvidence.title = evidence;
      els.inspectorSignalsRow.classList.remove('hidden');
    } else {
      els.inspectorSignalEvidence.textContent = '';
      els.inspectorSignalsRow.classList.add('hidden');
    }
  }
}

function setActiveTab(tabName) {
  if (tabName === 'transcript') {
    setActiveView('transcript');
  } else if (tabName === 'style' || tabName === 'editor') {
    setActiveView('editor');
  } else if (tabName === 'publish') {
    setActiveView('publish');
  }
}

function renderMusicControls(clip) {
  if (els.clipMusicSelect) {
    const selectedTrack = String(clip?.music_file || '').trim();
    els.clipMusicSelect.innerHTML = '';

    const noneOpt = document.createElement('option');
    noneOpt.value = '';
    noneOpt.textContent = 'None';
    els.clipMusicSelect.appendChild(noneOpt);

    const seen = new Set();
    for (const track of state.musicTracks) {
      const fname = String(track?.filename || '').trim();
      if (!fname || seen.has(fname)) continue;
      seen.add(fname);
      const opt = document.createElement('option');
      opt.value = fname;
      const details = [];
      if (Number.isFinite(Number(track.duration_sec)) && Number(track.duration_sec) > 0) {
        details.push(formatDuration(Number(track.duration_sec)));
      }
      if (Number.isFinite(Number(track.size_bytes)) && Number(track.size_bytes) > 0) {
        details.push(formatBytes(Number(track.size_bytes)));
      }
      opt.textContent = details.length ? `${fname} (${details.join(' · ')})` : fname;
      els.clipMusicSelect.appendChild(opt);
    }

    if (selectedTrack && !seen.has(selectedTrack)) {
      const fallbackOpt = document.createElement('option');
      fallbackOpt.value = selectedTrack;
      fallbackOpt.textContent = selectedTrack;
      els.clipMusicSelect.appendChild(fallbackOpt);
    }

    els.clipMusicSelect.value = selectedTrack;
    els.clipMusicSelect.disabled = !clip;
  }

  if (els.clipMusicVolumeInput && els.clipMusicVolumeReadout) {
    if (document.activeElement !== els.clipMusicVolumeInput) {
      const rawVol = Number(clip?.music_volume ?? 0.22);
      const pct = Math.round(clamp(Number.isFinite(rawVol) ? rawVol : 0.22, 0, 0.5) * 100);
      els.clipMusicVolumeInput.value = String(pct);
      els.clipMusicVolumeReadout.textContent = `${pct}%`;
    }
    els.clipMusicVolumeInput.disabled = !clip;
  }
}

function renderRetentionBackgroundControls(clip) {
  const isRetentionSplit = (clip?.layout_mode || 'auto') === 'retention_split';
  if (els.retentionBgPanel) {
    els.retentionBgPanel.classList.toggle('hidden', !isRetentionSplit);
  }
  if (!els.retentionBgSelect) return;

  const selectedBg = String(clip?.retention_background || '').trim();
  els.retentionBgSelect.innerHTML = '';

  const noneOpt = document.createElement('option');
  noneOpt.value = '';
  noneOpt.textContent = 'None (choose from backgrounds/)';
  els.retentionBgSelect.appendChild(noneOpt);

  const seen = new Set();
  for (const bg of state.backgrounds) {
    const fname = String(bg?.filename || '').trim();
    if (!fname || seen.has(fname)) continue;
    seen.add(fname);
    const opt = document.createElement('option');
    opt.value = fname;
    const details = [];
    if (Number.isFinite(Number(bg.duration_sec)) && Number(bg.duration_sec) > 0) {
      details.push(formatDuration(Number(bg.duration_sec)));
    }
    if (Number.isFinite(Number(bg.size_bytes)) && Number(bg.size_bytes) > 0) {
      details.push(formatBytes(Number(bg.size_bytes)));
    }
    opt.textContent = details.length ? `${fname} (${details.join(' · ')})` : fname;
    els.retentionBgSelect.appendChild(opt);
  }

  if (selectedBg && !seen.has(selectedBg)) {
    const fallbackOpt = document.createElement('option');
    fallbackOpt.value = selectedBg;
    fallbackOpt.textContent = selectedBg;
    els.retentionBgSelect.appendChild(fallbackOpt);
  }

  els.retentionBgSelect.value = selectedBg;
  els.retentionBgSelect.disabled = !clip || !isRetentionSplit;
}

function renderSubtitleLinks(clip) {
  const hasTarget = Boolean(state.activeJobId && clip?.clip_id);
  const clipBaseUrl = hasTarget
    ? `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}`
    : '';
  const subBaseUrl = hasTarget ? `${clipBaseUrl}/subtitles` : '';

  const pairs = [
    [els.downloadSrtBtn, 'srt'],
    [els.downloadAssBtn, 'ass'],
  ];
  for (const [el, fmt] of pairs) {
    if (!el) continue;
    if (hasTarget) {
      el.href = `${subBaseUrl}?format=${fmt}`;
      el.setAttribute('aria-disabled', 'false');
      el.classList.remove('is-disabled');
    } else {
      el.href = '#';
      el.setAttribute('aria-disabled', 'true');
      el.classList.add('is-disabled');
    }
  }

  if (els.exportFcpxmlBtn) {
    if (hasTarget) {
      els.exportFcpxmlBtn.href = `${clipBaseUrl}/fcpxml`;
      els.exportFcpxmlBtn.setAttribute('aria-disabled', 'false');
      els.exportFcpxmlBtn.classList.remove('is-disabled');
    } else {
      els.exportFcpxmlBtn.href = '#';
      els.exportFcpxmlBtn.setAttribute('aria-disabled', 'true');
      els.exportFcpxmlBtn.classList.add('is-disabled');
    }
  }

  if (els.extractCoverBtn) {
    els.extractCoverBtn.disabled = !hasTarget || state.isExtractingCover;
  }

  const hasCover = hasTarget && Boolean(clip?.cover_image_path);
  if (els.coverPreviewCard) {
    els.coverPreviewCard.classList.toggle('hidden', !hasCover);
  }
  if (hasCover) {
    const coverBaseUrl = `${clipBaseUrl}/cover`;
    const buster = state.coverCacheBusters.get(clip.clip_id);
    if (els.coverPreviewImg) {
      els.coverPreviewImg.src = buster ? `${coverBaseUrl}?v=${buster}` : coverBaseUrl;
    }
    if (els.downloadCoverBtn) {
      els.downloadCoverBtn.href = `${coverBaseUrl}?download=1`;
    }
    if (els.coverPreviewPath) {
      const name = String(clip.cover_image_path || '').split(/[\\/]/).pop() || 'cover.jpg';
      els.coverPreviewPath.textContent = name;
    }
  } else if (els.coverPreviewImg) {
    els.coverPreviewImg.removeAttribute('src');
  }
}

function renderTranslationControls(clip) {
  const translatedLang = String(clip?.translated_language || '').trim();
  const isTranslated = Boolean(translatedLang);
  if (els.translateLangSelect) {
    if (translatedLang) {
      const hasOpt = Array.from(els.translateLangSelect.options).some(
        (opt) => opt.value === translatedLang
      );
      if (!hasOpt) {
        const opt = document.createElement('option');
        opt.value = translatedLang;
        opt.textContent = translatedLang;
        els.translateLangSelect.appendChild(opt);
      }
      els.translateLangSelect.value = translatedLang;
    } else {
      els.translateLangSelect.value = '';
    }
    els.translateLangSelect.disabled = !clip || state.isTranslating;
  }
  if (els.revertTranslationBtn) {
    els.revertTranslationBtn.classList.toggle('hidden', !isTranslated);
    els.revertTranslationBtn.disabled = !clip || state.isTranslating;
  }
  if (els.transcriptModeGroup) {
    const trimBtns = els.transcriptModeGroup.querySelectorAll(
      '[data-click-mode="start"], [data-click-mode="end"]'
    );
    for (const btn of trimBtns) {
      btn.disabled = isTranslated;
      btn.title = isTranslated
        ? 'Revert translation before trimming source word boundaries'
        : '';
    }
    if (isTranslated && (state.transcriptMode === 'start' || state.transcriptMode === 'end')) {
      state.transcriptMode = 'seek';
    }
  }
}

function renderClipAudioControls(clip) {
  const hasAudio = Boolean(clip?.custom_audio_path);
  const busy = Boolean(state.isImportingClipAudio);

  if (els.importClipAudioBtn) {
    els.importClipAudioBtn.disabled = !clip || busy;
    els.importClipAudioBtn.textContent = busy ? 'Transcribing audio...' : 'Import Audio';
  }
  if (els.removeClipAudioBtn) {
    els.removeClipAudioBtn.classList.toggle('hidden', !hasAudio);
    els.removeClipAudioBtn.disabled = !clip || !hasAudio || busy;
  }
  if (els.clipAudioSubtitle) {
    els.clipAudioSubtitle.textContent = busy
      ? 'Transcribing audio...'
      : hasAudio
      ? 'Imported audio active · captions synced from track'
      : 'Replace or mix custom voiceover & auto-sync captions';
  }
  if (els.clipAudioControls) {
    els.clipAudioControls.classList.toggle('hidden', !hasAudio);
  }
  if (!hasAudio) return;

  if (els.clipAudioFilename) {
    const fallbackName = String(clip.custom_audio_path || '').split(/[\\/]/).pop() || 'Imported audio';
    els.clipAudioFilename.textContent = clip.custom_audio_name || fallbackName;
  }
  if (els.clipAudioDuration) {
    const dur = Number(clip.custom_audio_duration_sec);
    els.clipAudioDuration.textContent =
      Number.isFinite(dur) && dur > 0 ? formatDuration(dur) : 'Synced';
  }
  if (els.customAudioModeGroup) {
    const currentMode = clip.custom_audio_mode === 'mix' ? 'mix' : 'replace';
    const btns = els.customAudioModeGroup.querySelectorAll('[data-custom-audio-mode]');
    for (const btn of btns) {
      const active = btn.dataset.customAudioMode === currentMode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-checked', active ? 'true' : 'false');
      btn.disabled = busy;
    }
  }
  if (els.customAudioVolume && els.customAudioVolumeReadout) {
    if (document.activeElement !== els.customAudioVolume) {
      const rawVol = Number(clip.custom_audio_volume ?? 1.0);
      const pct = Math.round(clamp(Number.isFinite(rawVol) ? rawVol : 1.0, 0, 2) * 100);
      els.customAudioVolume.value = String(pct);
      els.customAudioVolumeReadout.textContent = `${pct}%`;
    }
    els.customAudioVolume.disabled = busy;
  }
}

function renderInspector(clip) {
  if (!clip) return;
  renderInspectorHeader(clip);
  renderRecipeBar(clip);
  renderTranslationControls(clip);
  renderTranscript(clip);
  renderBrandKitGrid();
  renderAspectRatioControls(clip);
  renderExportQualityControls(clip);
  renderLayoutCards(clip);
  renderRetentionBackgroundControls(clip);
  renderAudioRouteBar(clip);
  renderMusicControls(clip);
  renderClipAudioControls(clip);
  renderHookVariants(clip);
  renderQuickChecks(clip);
  renderImprovementReport(clip);
  renderSubtitleLinks(clip);
  renderPublishGuard(clip);
  renderClipsOverview(clip);

  if (els.clipHookBannerInput) {
    if (document.activeElement !== els.clipHookBannerInput) {
      els.clipHookBannerInput.value = clip.hook_banner || '';
    }
    els.clipHookBannerInput.dataset.clipId = clip.clip_id;
  }
  if (els.publishTitleInput) {
    if (document.activeElement !== els.publishTitleInput) {
      els.publishTitleInput.value = clip.title || '';
    }
    els.publishTitleInput.dataset.clipId = clip.clip_id;
  }
  if (els.clipDescriptionInput) {
    if (document.activeElement !== els.clipDescriptionInput) {
      els.clipDescriptionInput.value = clip.description || '';
    }
    els.clipDescriptionInput.dataset.clipId = clip.clip_id;
  }
  if (els.clipHashtagsInput) {
    if (document.activeElement !== els.clipHashtagsInput) {
      els.clipHashtagsInput.value = Array.isArray(clip.hashtags) ? clip.hashtags.join(' ') : '';
    }
    els.clipHashtagsInput.dataset.clipId = clip.clip_id;
  }

  if (els.toggleJumpCuts) els.toggleJumpCuts.checked = clip.jump_cuts_enabled !== false;
  if (els.toggleBroll) els.toggleBroll.checked = clip.broll_enabled !== false;
  if (els.toggleCaptions) els.toggleCaptions.checked = clip.captions_enabled !== false;
  if (els.togglePunchZoom) els.togglePunchZoom.checked = Boolean(clip.punch_zoom_enabled);
  if (els.toggleProfanityBleep) {
    els.toggleProfanityBleep.checked = Boolean(clip.profanity_bleep_enabled);
  }
  if (els.toggleMicroSfx) els.toggleMicroSfx.checked = Boolean(clip.micro_sfx_enabled);
  if (els.toggleColorPolish) els.toggleColorPolish.checked = Boolean(clip.color_polish_enabled);
  if (els.toggleProgressBar) els.toggleProgressBar.checked = Boolean(clip.progress_bar_enabled);
  if (els.toggleSeamlessLoop) els.toggleSeamlessLoop.checked = Boolean(clip.seamless_loop_enabled);

  if (els.brollCuesSection && els.brollCuesList) {
    const cues = Array.isArray(clip.broll_cues) ? clip.broll_cues : [];
    els.brollCuesList.innerHTML = '';
    if (cues.length > 0) {
      els.brollCuesSection.classList.remove('hidden');
      for (const cue of cues) {
        const rowBtn = document.createElement('button');
        rowBtn.type = 'button';
        rowBtn.className = 'broll-cue-row';
        const q = document.createElement('span');
        q.textContent = cue.query || 'B-roll cue';
        const t = document.createElement('span');
        t.className = 'broll-cue-time mono';
        t.textContent = `${formatTime(cue.start)} – ${formatTime(cue.end)}`;
        rowBtn.append(q, t);
        rowBtn.addEventListener('click', () => {
          seekToSourceTime(Number(cue.start ?? clip.start ?? 0));
        });
        els.brollCuesList.appendChild(rowBtn);
      }
    } else {
      els.brollCuesSection.classList.add('hidden');
    }
  }

  applySchemaConflicts(clip);
  updateTranscriptModeUI();
}

function renderPublishGuard(clip) {
  if (!clip) return;
  const canUpload = hasPlayableMp4(clip);
  const dirty = isClipDirty(clip);
  if (els.submitUploadBtn) {
    els.submitUploadBtn.disabled = !canUpload;
  }
  if (els.publishRenderGuard) {
    if (!canUpload) {
      els.publishRenderGuard.className = 'inline-notice';
      els.publishRenderGuard.textContent = 'Render this clip first to enable YouTube upload.';
      els.publishRenderGuard.classList.remove('hidden');
    } else if (dirty) {
      els.publishRenderGuard.className = 'inline-notice is-amber';
      els.publishRenderGuard.textContent =
        'Clip modified since last render. Re-render recommended before uploading.';
      els.publishRenderGuard.classList.remove('hidden');
    } else {
      els.publishRenderGuard.classList.add('hidden');
    }
  }

  if (els.uploadStatusBanner) {
    if (clip.upload_status === 'uploaded' && clip.upload_result) {
      const vid = clip.upload_result.id || clip.upload_result.video_id || '';
      const url = clip.upload_result.url || (vid ? `https://youtube.com/shorts/${vid}` : '');
      els.uploadStatusBanner.className = 'inline-notice is-success';
      els.uploadStatusBanner.textContent = url
        ? `Uploaded to YouTube: ${url}`
        : 'Uploaded to YouTube successfully.';
      els.uploadStatusBanner.classList.remove('hidden');
    } else if (clip.upload_status === 'failed' && clip.upload_result?.error) {
      els.uploadStatusBanner.className = 'inline-error';
      els.uploadStatusBanner.textContent = `Upload failed: ${clip.upload_result.error}`;
      els.uploadStatusBanner.classList.remove('hidden');
    } else {
      els.uploadStatusBanner.classList.add('hidden');
    }
  }
}

/* ---------- Publish & SEO Row 02: Quick Checks & AI Clip Coach ---------- */

function evaluateClipQuickChecks(clip) {
  if (!clip) return [];
  const checks = [];
  const dur = getUnifiedOutputDuration(clip);
  const hookWords = String(clip.hook_banner || '').trim().split(/\s+/).filter(Boolean);
  const tags = Array.isArray(clip.hashtags) ? clip.hashtags.filter(Boolean) : [];
  const titleLen = String(clip.title || '').trim().length;
  const descLen = String(clip.description || '').trim().length;
  const hasCaptions = clip.captions_enabled !== false;
  const hasJumpCuts = clip.jump_cuts_enabled !== false;
  const emphCount = Array.isArray(clip.emphasis_words) ? clip.emphasis_words.length : 0;

  if (hookWords.length >= 2 && hookWords.length <= 7) {
    checks.push({ status: 'pass', title: 'Hook banner', detail: `${hookWords.length} punchy words` });
  } else if (hookWords.length === 0) {
    checks.push({ status: 'warn', title: 'Hook banner missing', detail: 'Add 3–6 words for the opening 2.5s' });
  } else {
    checks.push({ status: 'tip', title: 'Hook banner length', detail: `${hookWords.length} words (aim for 2–7)` });
  }

  if (dur >= 15 && dur <= 60) {
    checks.push({ status: 'pass', title: 'Duration sweet spot', detail: `${dur.toFixed(1)}s fits Shorts/Reels` });
  } else if (dur < 10) {
    checks.push({ status: 'warn', title: 'Clip very short', detail: `${dur.toFixed(1)}s — consider adding payoff` });
  } else if (dur > 90) {
    checks.push({ status: 'tip', title: 'Long clip', detail: `${dur.toFixed(1)}s — tighten to under 60s` });
  } else {
    checks.push({ status: 'tip', title: 'Duration check', detail: `${dur.toFixed(1)}s (15–60s ideal)` });
  }

  if (tags.length >= 3 && tags.length <= 6) {
    checks.push({ status: 'pass', title: 'Hashtags', detail: `${tags.length} tags set` });
  } else if (tags.length === 0) {
    checks.push({ status: 'warn', title: 'Hashtags missing', detail: 'Add 3–6 niche hashtags' });
  } else {
    checks.push({ status: 'tip', title: 'Hashtag count', detail: `${tags.length} tags (aim for 3–6)` });
  }

  if (titleLen >= 10 && titleLen <= 70) {
    checks.push({ status: 'pass', title: 'Title length', detail: `${titleLen} chars (clean display)` });
  } else if (titleLen === 0) {
    checks.push({ status: 'warn', title: 'Title missing', detail: 'Write a concise hook title' });
  } else {
    checks.push({ status: 'tip', title: 'Title length', detail: `${titleLen} chars (aim for 10–70)` });
  }

  checks.push(
    hasCaptions
      ? { status: 'pass', title: 'Captions on', detail: 'Word-pop subtitles enabled' }
      : { status: 'warn', title: 'Captions off', detail: 'Most viewers watch muted' }
  );

  checks.push(
    hasJumpCuts
      ? { status: 'pass', title: 'Jump-cuts on', detail: 'Dead air trimmed automatically' }
      : { status: 'tip', title: 'Jump-cuts off', detail: 'Enable to tighten pacing' }
  );

  checks.push(
    descLen >= 25
      ? { status: 'pass', title: 'Description set', detail: `${descLen} chars for SEO context` }
      : { status: 'tip', title: 'Short description', detail: 'Add 1–2 sentences with keywords' }
  );

  checks.push(
    emphCount >= 1
      ? { status: 'pass', title: 'Emphasis words', detail: `${emphCount} word${emphCount > 1 ? 's' : ''} highlighted` }
      : { status: 'tip', title: 'No emphasis words', detail: 'Highlight key words in Transcript' }
  );

  return checks;
}

function renderQuickChecks(clip) {
  if (!els.clipQuickChecks) return;
  els.clipQuickChecks.innerHTML = '';
  const checks = evaluateClipQuickChecks(clip);
  const passed = checks.filter((c) => c.status === 'pass').length;
  if (els.quickChecksSummary) {
    els.quickChecksSummary.textContent = `${passed} / ${checks.length} passed`;
  }
  for (const chk of checks) {
    const chip = document.createElement('div');
    chip.className = 'quick-check-chip';
    const dot = document.createElement('span');
    dot.className = `quick-check-dot is-${chk.status}`;
    const body = document.createElement('div');
    body.className = 'quick-check-body';
    const title = document.createElement('span');
    title.className = 'quick-check-title';
    title.textContent = chk.title;
    const detail = document.createElement('span');
    detail.className = 'quick-check-detail';
    detail.textContent = chk.detail;
    body.append(title, detail);
    chip.append(dot, body);
    els.clipQuickChecks.appendChild(chip);
  }
}

const IMPROVEMENT_ACTION_LABELS = {
  enable_jump_cuts: 'Enable Jump-Cuts',
  enable_punch_zoom: 'Enable Punch Zoom',
  enable_progress_bar: 'Enable Progress Bar',
  enable_seamless_loop: 'Enable Seamless Loop',
  enable_micro_sfx: 'Enable Micro-SFX',
  enable_broll: 'Enable B-Roll',
  enable_captions: 'Enable Captions',
  apply_hook_banner: 'Apply Hook Banner',
  apply_title: 'Apply Title',
  apply_hashtags: 'Apply Hashtags',
};

async function applyImprovementAction(clip, item) {
  if (!clip || !item) return;
  const action = String(item.quick_action || 'none');
  const val = String(item.suggested_value || '').trim();
  const payload = {};
  if (action === 'enable_jump_cuts') payload.jump_cuts_enabled = true;
  else if (action === 'enable_punch_zoom') payload.punch_zoom_enabled = true;
  else if (action === 'enable_progress_bar') payload.progress_bar_enabled = true;
  else if (action === 'enable_seamless_loop') payload.seamless_loop_enabled = true;
  else if (action === 'enable_micro_sfx') payload.micro_sfx_enabled = true;
  else if (action === 'enable_broll') payload.broll_enabled = true;
  else if (action === 'enable_captions') payload.captions_enabled = true;
  else if (action === 'apply_hook_banner' && val) payload.hook_banner = val;
  else if (action === 'apply_title' && val) payload.title = val;
  else if (action === 'apply_hashtags' && val) payload.hashtags = parseHashtagsInput(val);
  else return;

  await patchClip(clip.clip_id, payload);
  showToast(`Applied: ${IMPROVEMENT_ACTION_LABELS[action] || 'suggestion'}`, 'success');
}

function renderImprovementReport(clip) {
  if (els.suggestImprovementsBtn) {
    els.suggestImprovementsBtn.disabled = !clip || state.isSuggestingImprovements;
    els.suggestImprovementsBtn.textContent = state.isSuggestingImprovements
      ? 'Analyzing…'
      : 'Suggest Improvements';
  }
  if (!els.improvementReportWrap || !els.improvementSuggestionsList) return;
  const report = clip?.improvement_report;
  if (!report || !Array.isArray(report.suggestions)) {
    els.improvementReportWrap.classList.add('hidden');
    return;
  }
  els.improvementReportWrap.classList.remove('hidden');
  if (els.improvementAssessment) {
    els.improvementAssessment.textContent = report.overall_assessment || '';
  }
  if (els.improvementScoreLift) {
    const lift = Number(report.estimated_score_lift ?? 0);
    els.improvementScoreLift.textContent = `+${lift} pts`;
  }
  els.improvementSuggestionsList.innerHTML = '';
  for (const item of report.suggestions) {
    const card = document.createElement('div');
    card.className = 'suggestion-card';

    const body = document.createElement('div');
    body.className = 'suggestion-body';

    const meta = document.createElement('div');
    meta.className = 'suggestion-meta';
    const imp = String(item.impact || 'medium').toLowerCase();
    const impBadge = document.createElement('span');
    impBadge.className = `suggestion-badge ${imp === 'high' ? 'is-high' : imp === 'medium' ? 'is-medium' : ''}`.trim();
    impBadge.textContent = imp;
    const catBadge = document.createElement('span');
    catBadge.className = 'suggestion-badge';
    catBadge.textContent = String(item.category || 'pacing');
    meta.append(impBadge, catBadge);

    const title = document.createElement('h4');
    title.className = 'suggestion-title';
    title.textContent = item.title || 'Improvement';

    const text = document.createElement('p');
    text.className = 'suggestion-text';
    text.textContent = item.suggestion || '';

    body.append(meta, title, text);

    if (item.suggested_value) {
      const valEl = document.createElement('span');
      valEl.className = 'suggestion-value mono';
      valEl.textContent = String(item.suggested_value);
      body.appendChild(valEl);
    }

    card.appendChild(body);

    const actionKey = String(item.quick_action || 'none');
    if (actionKey !== 'none' && IMPROVEMENT_ACTION_LABELS[actionKey]) {
      const applyBtn = document.createElement('button');
      applyBtn.type = 'button';
      applyBtn.className = 'btn btn-secondary btn-xs';
      applyBtn.textContent = 'Apply';
      applyBtn.title = IMPROVEMENT_ACTION_LABELS[actionKey];
      applyBtn.addEventListener('click', async () => {
        await applyImprovementAction(getActiveClip() || clip, item);
      });
      card.appendChild(applyBtn);
    }

    els.improvementSuggestionsList.appendChild(card);
  }
}

async function handleSuggestImprovements() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || state.isSuggestingImprovements) return;
  state.isSuggestingImprovements = true;
  renderImprovementReport(clip);
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/suggestions`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_mode: state.apiMode }),
      }
    );
    const updated = res?.clip;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
    } else if (res?.improvement_report) {
      clip.improvement_report = res.improvement_report;
    }
    showToast('AI suggestions ready', 'success');
  } catch (err) {
    showToast(err.message || 'Failed to generate suggestions', 'error');
  } finally {
    state.isSuggestingImprovements = false;
    renderImprovementReport(getActiveClip());
  }
}

/* ---------- Style & Layout: Visual Brand Kits & SVG Reframe Cards ---------- */

function renderBrandKitGrid() {
  if (!els.brandKitGrid) return;
  const activeClip = getActiveClip();
  const activePreset = activeClip?.preset || 'spotlight';
  const kits = getAllBrandKits();
  els.brandKitGrid.innerHTML = '';

  for (const kit of kits) {
    const isActive = kit.name === activePreset;
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `kit-card ${isActive ? 'is-active' : ''}`;
    card.dataset.presetName = kit.name;
    card.setAttribute('role', 'radio');
    card.setAttribute('aria-checked', isActive ? 'true' : 'false');

    const swatch = document.createElement('div');
    swatch.className = 'kit-swatch';

    const line = document.createElement('div');
    line.className = 'kit-swatch-line';
    const fontSpec = resolveCssFontSpec(kit.font_name);
    line.style.fontFamily = fontSpec.family;
    line.style.fontWeight = String(fontSpec.weight);

    const primaryHex = assColorToHex(kit.primary_color || '&H00FFFFFF');
    const highlightHex = assColorToHex(kit.highlight_color || '&H0000FFFF');
    const outlineCss = assColorToCssRgba(kit.outline_color || '&H00000000', '#000000');
    const isPillbox = Number(kit.border_style) === 3;
    const sampleWords = kit.uppercase !== false ? ['THIS', 'CHANGES', 'NOW'] : ['This', 'Changes', 'Now'];

    if (isPillbox) {
      line.style.backgroundColor = assColorToCssRgba(kit.back_color || '&H80000000', 'rgba(0,0,0,0.85)');
      line.style.padding = '4px 9px';
      line.style.borderRadius = '5px';
    } else {
      const shadowColor = assColorToCssRgba(kit.back_color || '&H80000000', 'rgba(0,0,0,0.6)');
      line.style.textShadow = `0 1px 2px ${outlineCss}, 0 0 6px ${shadowColor}`;
    }

    const w1 = document.createElement('span');
    w1.textContent = sampleWords[0];
    w1.style.color = primaryHex;

    const w2 = document.createElement('span');
    w2.textContent = sampleWords[1];
    w2.style.color = highlightHex;

    const w3 = document.createElement('span');
    w3.textContent = sampleWords[2];
    w3.style.color = primaryHex;

    line.append(w1, w2, w3);
    swatch.appendChild(line);

    const meta = document.createElement('div');
    meta.className = 'kit-card-meta';

    const nameEl = document.createElement('span');
    nameEl.className = 'kit-card-name';
    nameEl.textContent = kit.name.charAt(0).toUpperCase() + kit.name.slice(1);

    const specEl = document.createElement('span');
    specEl.className = 'kit-card-spec mono';
    specEl.textContent = isPillbox ? 'Pillbox' : String(kit.font_name || 'Montserrat').split('-')[0];

    meta.append(nameEl, specEl);
    card.append(swatch, meta);

    card.addEventListener('click', async () => {
      const clip = getActiveClip();
      if (!clip) {
        if (els.createCaptionStyleSelect) els.createCaptionStyleSelect.value = kit.name;
        showToast(`Default caption style set to ${kit.name}`, 'info');
        renderBrandKitGrid();
        return;
      }
      if (clip.preset === kit.name) return;
      await patchClip(clip.clip_id, { preset: kit.name });
    });

    els.brandKitGrid.appendChild(card);
  }
  populateCreateCaptionStyleSelect();
}

function renderAspectRatioControls(clip) {
  if (!els.aspectRatioGroup || !clip) return;
  const activeRatio = clip.aspect_ratio || '9:16';
  const buttons = els.aspectRatioGroup.querySelectorAll('[data-aspect-ratio]');
  for (const btn of buttons) {
    const active = btn.dataset.aspectRatio === activeRatio;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
}

function renderExportQualityControls(clip) {
  if (!els.exportQualityGroup || !clip) return;
  const activeQuality = clip.export_quality || '1080p30';
  const buttons = els.exportQualityGroup.querySelectorAll('[data-export-quality]');
  for (const btn of buttons) {
    const active = btn.dataset.exportQuality === activeQuality;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
}

function renderHookVariants(clip) {
  if (els.generateHooksBtn) {
    els.generateHooksBtn.disabled = !clip || !state.activeJobId || state.isGeneratingHooks;
    els.generateHooksBtn.textContent = state.isGeneratingHooks
      ? 'Generating...'
      : 'Generate 3 A/B Hooks';
  }
  if (!els.hookVariantsGrid) return;
  const variants = Array.isArray(clip?.hook_variants) ? clip.hook_variants : [];
  els.hookVariantsGrid.innerHTML = '';
  if (!variants.length) {
    els.hookVariantsGrid.classList.add('hidden');
    return;
  }
  els.hookVariantsGrid.classList.remove('hidden');

  for (const variant of variants) {
    const hookBanner = String(variant?.hook_banner || '').trim();
    const title = String(variant?.title || '').trim();
    const style = String(variant?.style || '').trim();
    const isApplied =
      Boolean(clip) &&
      (clip.hook_banner || '').trim() === hookBanner &&
      (clip.title || '').trim() === title;

    const card = document.createElement('button');
    card.type = 'button';
    card.className = `hook-variant-card ${isApplied ? 'is-active' : ''}`.trim();
    card.setAttribute('role', 'listitem');
    card.title = `${style || 'Hook variant'} — Click to apply hook banner & title`;

    const styleEl = document.createElement('span');
    styleEl.className = 'hook-variant-style';
    styleEl.textContent = formatHookStyleLabel(style);

    const bannerEl = document.createElement('span');
    bannerEl.className = 'hook-variant-banner';
    bannerEl.textContent = hookBanner || 'Hook Banner';

    const titleEl = document.createElement('span');
    titleEl.className = 'hook-variant-title';
    titleEl.textContent = title || 'Short Title';

    card.append(styleEl, bannerEl, titleEl);
    card.addEventListener('click', async () => {
      const current = getActiveClip();
      if (!current) return;
      const updated = await patchClip(current.clip_id, {
        hook_banner: hookBanner,
        title,
      });
      if (updated) {
        showToast(`Applied ${formatHookStyleLabel(style)} hook`, 'success');
      }
    });

    els.hookVariantsGrid.appendChild(card);
  }
}

function renderLayoutCards(clip) {
  if (!els.layoutModeGroup || !clip) return;
  const activeLayout = clip.layout_mode || 'auto';
  const cards = els.layoutModeGroup.querySelectorAll('.layout-card');
  for (const card of cards) {
    const active = card.dataset.layout === activeLayout;
    card.classList.toggle('is-active', active);
    card.setAttribute('aria-checked', active ? 'true' : 'false');
  }
}

/* ---------- Tab 1: Flow-Prose Word-Level Transcript ---------- */

function updateTranscriptModeUI() {
  if (!els.transcriptModeGroup) return;
  const btns = els.transcriptModeGroup.querySelectorAll('[data-click-mode]');
  for (const btn of btns) {
    btn.classList.toggle('is-active', btn.dataset.clickMode === state.transcriptMode);
  }
}

function clearTranscriptSelection() {
  state.selectionRange = null;
  state.lastAnchorWordIdx = null;
  if (els.selectionClipBar) els.selectionClipBar.classList.add('hidden');
  if (els.selectionClipTitleInput) els.selectionClipTitleInput.value = '';
  for (const el of state.transcriptWordEls || []) {
    el.classList.remove('is-selected');
  }
}

function applyTranscriptSelectionRange(startIdx, endIdx, words) {
  if (!Array.isArray(words) || words.length === 0) return;
  const lo = clamp(Math.min(startIdx, endIdx), 0, words.length - 1);
  const hi = clamp(Math.max(startIdx, endIdx), 0, words.length - 1);
  state.selectionRange = { startIdx: lo, endIdx: hi };
  for (const el of state.transcriptWordEls || []) {
    const idx = Number(el.dataset.wordIdx);
    el.classList.toggle('is-selected', Number.isFinite(idx) && idx >= lo && idx <= hi);
  }
  if (els.selectionClipBar) {
    els.selectionClipBar.classList.remove('hidden');
  }
  if (els.selectionClipRange) {
    els.selectionClipRange.textContent = `${formatTime(words[lo]?.start ?? 0)} – ${formatTime(words[hi]?.end ?? 0)}`;
  }
  if (els.selectionClipCount) {
    const count = hi - lo + 1;
    els.selectionClipCount.textContent = `${count} word${count > 1 ? 's' : ''}`;
  }
}

async function handleCreateManualClip() {
  if (!state.activeJobId || !state.selectionRange || state.isCreatingManualClip) return;
  const { startIdx, endIdx } = state.selectionRange;
  const title = (els.selectionClipTitleInput?.value || '').trim();
  state.isCreatingManualClip = true;
  if (els.createClipFromSelectionBtn) {
    els.createClipFromSelectionBtn.disabled = true;
    els.createClipFromSelectionBtn.textContent = 'Creating…';
  }
  try {
    const body = {
      start_word_idx: startIdx,
      end_word_idx: endIdx,
    };
    if (title) body.title = title;
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }
    );
    clearTranscriptSelection();
    if (res?.job && res.job.job_id) {
      applyLoadedJob(res.job, { keepSse: true, keepView: true });
    } else if (res?.clip && res.clip.clip_id) {
      mergeClipIntoJob(res.clip);
    }
    if (res?.clip?.clip_id) {
      state.activeClipId = res.clip.clip_id;
    }
    await fetchJobs().catch(() => {});
    renderWorkspace();
    showToast('Created manual clip', 'success');
  } catch (err) {
    showToast(err.message || 'Failed to create manual clip', 'error');
  } finally {
    state.isCreatingManualClip = false;
    if (els.createClipFromSelectionBtn) {
      els.createClipFromSelectionBtn.disabled = false;
      els.createClipFromSelectionBtn.textContent = '+ Create Clip';
    }
  }
}

function renderTranscript(clip) {
  if (!els.transcriptWords) return;
  const hasClips = getSortedClips().length > 0;
  if (els.transcriptZeroClipsNote) {
    els.transcriptZeroClipsNote.classList.toggle('hidden', hasClips);
  }
  const isTranslated = Boolean(clip?.translated_language);
  const isCustomAudio = Boolean(clip?.custom_audio_path);
  const useClipLocalWords = Boolean(clip && (isTranslated || isCustomAudio));
  const transcriptWords = Array.isArray(state.job?.transcript?.words)
    ? state.job.transcript.words
    : [];
  const fallbackClipWords = Array.isArray(clip?.words) ? clip.words : [];

  els.transcriptWords.innerHTML = '';

  if (
    (useClipLocalWords && fallbackClipWords.length === 0) ||
    (!useClipLocalWords && transcriptWords.length === 0 && fallbackClipWords.length === 0)
  ) {
    const emptyMsg = document.createElement('p');
    emptyMsg.className = 'transcript-empty';
    emptyMsg.textContent = isCustomAudio
      ? clip?.transcript_text || 'Instrumental audio track — no spoken words detected.'
      : clip?.transcript_text || 'No word-level timestamps available for this project yet.';
    els.transcriptWords.appendChild(emptyMsg);
    if (els.wordBoundsReadout) els.wordBoundsReadout.textContent = '0 words';
    if (els.toggleFullTranscriptBtn) els.toggleFullTranscriptBtn.classList.add('hidden');
    clearTranscriptSelection();
    return;
  }

  const isGlobalWords = !useClipLocalWords && transcriptWords.length > 0;
  const words = isGlobalWords ? transcriptWords : fallbackClipWords;
  const { startIdx, endIdx } = clip
    ? isGlobalWords
      ? resolveWordBounds(clip, words)
      : { startIdx: 0, endIdx: words.length - 1 }
    : { startIdx: null, endIdx: null };

  const emphasisSet = buildEmphasisSet(clip?.emphasis_words);

  let windowStart = 0;
  let windowEnd = words.length - 1;
  if (clip && words.length > 260 && !state.showFullTranscript && startIdx !== null) {
    windowStart = Math.max(0, startIdx - 45);
    windowEnd = Math.min(words.length - 1, endIdx + 45);
  }

  if (els.toggleFullTranscriptBtn) {
    if (clip && words.length > 260) {
      els.toggleFullTranscriptBtn.classList.remove('hidden');
      els.toggleFullTranscriptBtn.textContent = state.showFullTranscript
        ? 'Focus around clip'
        : `Show all (${words.length} words)`;
    } else {
      els.toggleFullTranscriptBtn.classList.add('hidden');
    }
  }

  if (els.wordBoundsReadout) {
    if (clip) {
      const outDur = getUnifiedOutputDuration(clip);
      const count = startIdx !== null && endIdx !== null ? endIdx - startIdx + 1 : words.length;
      els.wordBoundsReadout.textContent = `${outDur.toFixed(1)}s · ${count} words`;
    } else {
      els.wordBoundsReadout.textContent = `${words.length} words`;
    }
  }

  let clickTimer = null;

  for (let idx = windowStart; idx <= windowEnd; idx += 1) {
    const token = words[idx];
    const inRange = !clip || (startIdx !== null && endIdx !== null && idx >= startIdx && idx <= endIdx);
    const isStart = clip && startIdx !== null && idx === startIdx;
    const isEnd = clip && endIdx !== null && idx === endIdx;
    const normWord = normalizeTokenKey(token.word);
    const isEmphasis = Boolean(clip) && inRange && Boolean(normWord) && emphasisSet.has(normWord);
    const isSelected = Boolean(
      state.selectionRange && idx >= state.selectionRange.startIdx && idx <= state.selectionRange.endIdx
    );

    if (isStart) {
      const startHandle = document.createElement('span');
      startHandle.className = 'trim-handle trim-handle-start';
      startHandle.setAttribute('aria-hidden', 'true');
      startHandle.textContent = '[';
      els.transcriptWords.appendChild(startHandle);
    }

    const wordSpan = document.createElement('span');
    wordSpan.className = [
      't-word',
      inRange ? '' : 'is-dimmed',
      isEmphasis ? 'is-emphasis' : '',
      isSelected ? 'is-selected' : '',
    ]
      .filter(Boolean)
      .join(' ');
    wordSpan.dataset.wordIdx = String(idx);
    wordSpan.dataset.start = String(token.start ?? 0);
    wordSpan.dataset.end = String(token.end ?? 0);
    wordSpan.tabIndex = 0;
    wordSpan.title = `${formatTime(token.start)} – ${formatTime(token.end)}`;
    wordSpan.textContent = String(token.word || '');

    wordSpan.addEventListener('click', (e) => {
      if (wordSpan.querySelector('.word-inline-input')) return;
      if (e.shiftKey && isGlobalWords) {
        e.preventDefault();
        hideWordActionBar();
        const anchor = state.lastAnchorWordIdx !== null ? state.lastAnchorWordIdx : idx;
        applyTranscriptSelectionRange(anchor, idx, words);
        return;
      }
      if (isGlobalWords) {
        state.lastAnchorWordIdx = idx;
      }
      if (e.detail >= 2) {
        if (clickTimer) {
          window.clearTimeout(clickTimer);
          clickTimer = null;
        }
        return;
      }
      if (!clip) {
        if (isGlobalWords) {
          applyTranscriptSelectionRange(idx, idx, words);
        }
        return;
      }
      if (clickTimer) window.clearTimeout(clickTimer);
      clickTimer = window.setTimeout(() => {
        clickTimer = null;
        const sel = window.getSelection();
        if (sel && !sel.isCollapsed && isGlobalWords) return;
        handleTranscriptWordClick(wordSpan, clip, idx, token, startIdx, endIdx, isGlobalWords, words);
      }, 190);
    });

    wordSpan.addEventListener('dblclick', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (clickTimer) {
        window.clearTimeout(clickTimer);
        clickTimer = null;
      }
      if (clip) openInlineWordEditor(wordSpan, clip, idx, words);
    });

    wordSpan.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !wordSpan.querySelector('.word-inline-input') && clip) {
        e.preventDefault();
        handleTranscriptWordClick(wordSpan, clip, idx, token, startIdx, endIdx, isGlobalWords, words);
      }
    });

    els.transcriptWords.appendChild(wordSpan);

    if (isEnd) {
      const endHandle = document.createElement('span');
      endHandle.className = 'trim-handle trim-handle-end';
      endHandle.setAttribute('aria-hidden', 'true');
      endHandle.textContent = ']';
      els.transcriptWords.appendChild(endHandle);
    }

    if (idx < windowEnd) {
      els.transcriptWords.appendChild(document.createTextNode(' '));
    }
  }

  state.transcriptWordEls = Array.from(els.transcriptWords.querySelectorAll('.t-word'));
  state.activeSpokenWordIdx = null;
  state.activeSpokenWordEl = null;
  updateTranscriptSpokenHighlight();
}

function hideWordActionBar() {
  state.wordActionCtx = null;
  if (els.wordActionBar) els.wordActionBar.classList.add('hidden');
}

function showWordActionBar(wordSpan, ctx) {
  if (!els.wordActionBar || !wordSpan) return;
  state.wordActionCtx = ctx;
  const rect = wordSpan.getBoundingClientRect();
  const containerRect = (els.transcriptWords || document.body).getBoundingClientRect();
  const halfBar = 135;
  const minX = Math.max(halfBar + 8, containerRect.left + halfBar);
  const maxX = Math.max(minX, Math.min(window.innerWidth - halfBar - 8, containerRect.right - halfBar));
  const clampedX = clamp(rect.left + rect.width / 2, minX, maxX);
  const topY = Math.max(58, rect.top - 8);
  els.wordActionBar.style.left = `${clampedX}px`;
  els.wordActionBar.style.top = `${topY}px`;
  const emphBtn = els.wordActionBar.querySelector('[data-word-action="emphasis"]');
  if (emphBtn) {
    const key = normalizeTokenKey(ctx.token?.word);
    const active = buildEmphasisSet(ctx.clip?.emphasis_words).has(key);
    emphBtn.classList.toggle('is-active', active);
    emphBtn.textContent = active ? 'Unemphasize' : 'Emphasize';
  }
  const canTrim = (ctx.isGlobalWords || ctx.clip?.custom_audio_path) && ctx.currentStart !== null && ctx.currentEnd !== null;
  for (const act of ['start', 'end']) {
    const btn = els.wordActionBar.querySelector(`[data-word-action="${act}"]`);
    if (btn) btn.disabled = !canTrim;
  }
  els.wordActionBar.classList.remove('hidden');
}

async function applyWordAction(action) {
  const ctx = state.wordActionCtx;
  if (!ctx) return;
  const { wordSpan, clip, wordIdx, token, currentStart, currentEnd, isGlobalWords, words } = ctx;
  hideWordActionBar();
  if (action === 'edit') {
    openInlineWordEditor(wordSpan, clip, wordIdx, words);
    return;
  }
  if (action === 'emphasis') {
    const key = normalizeTokenKey(token.word);
    if (!key) return;
    const expanded = [];
    for (const item of Array.isArray(clip.emphasis_words) ? clip.emphasis_words : []) {
      for (const part of String(item || '').split(/\s+/)) {
        const k = normalizeTokenKey(part);
        if (k && !expanded.includes(k)) expanded.push(k);
      }
    }
    const nextEmphasis = expanded.includes(key)
      ? expanded.filter((w) => w !== key)
      : [...expanded, key];
    await patchClip(clip.clip_id, { emphasis_words: nextEmphasis });
    return;
  }
  if ((!isGlobalWords && !clip.custom_audio_path) || currentStart === null || currentEnd === null) {
    showToast('Word-level trim requires full job transcript indices', 'error');
    return;
  }
  let nextStart = currentStart;
  let nextEnd = currentEnd;
  if (action === 'start') {
    if (wordIdx <= currentEnd) nextStart = wordIdx;
    else nextEnd = wordIdx;
  } else if (action === 'end') {
    if (wordIdx >= currentStart) nextEnd = wordIdx;
    else nextStart = wordIdx;
  }
  if (nextStart === currentStart && nextEnd === currentEnd) return;
  await patchClip(clip.clip_id, { start_word_idx: nextStart, end_word_idx: nextEnd });
}

async function handleTranscriptWordClick(
  wordSpan,
  clip,
  clickedIdx,
  token,
  currentStart,
  currentEnd,
  isGlobalWords,
  words
) {
  seekToSourceTime(Number(token.start ?? clip.start ?? 0));
  showWordActionBar(wordSpan, {
    wordSpan,
    clip,
    wordIdx: clickedIdx,
    token,
    currentStart,
    currentEnd,
    isGlobalWords,
    words,
  });
}

function openInlineWordEditor(wordSpan, clip, wordIdx, words) {
  if (!wordSpan || wordSpan.querySelector('.word-inline-input')) return;
  const originalText = String(words[wordIdx]?.word || '');

  const input = document.createElement('input');
  input.type = 'text';
  input.value = originalText;
  input.className = 'word-inline-input';
  input.setAttribute('aria-label', `Edit word ${originalText}`);

  wordSpan.textContent = '';
  wordSpan.appendChild(input);
  input.focus();
  input.select();

  let finished = false;
  const commit = async (saveChanges) => {
    if (finished) return;
    finished = true;
    const nextText = input.value.trim();
    const isClipLocalWords = Boolean(clip.translated_language || clip.custom_audio_path);
    if (saveChanges && nextText && nextText !== originalText) {
      if (!isClipLocalWords && state.job?.transcript?.words?.[wordIdx]) {
        state.job.transcript.words[wordIdx] = {
          ...state.job.transcript.words[wordIdx],
          word: nextText,
        };
      }
      const patched = await patchClip(clip.clip_id, {
        word_index: wordIdx,
        word_text: nextText,
      });
      if (!patched && !isClipLocalWords && state.job?.transcript?.words?.[wordIdx]) {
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
  input.addEventListener('blur', () => commit(true));
}

function findActiveIntervalIndex(time, count, getStart, getEnd, preTol = 0, postTol = 0.04) {
  let exactIdx = -1;
  for (let i = 0; i < count; i += 1) {
    const s = getStart(i);
    const e = getEnd(i);
    if (time >= s - 1e-6 && time <= e + 1e-6) {
      exactIdx = i;
    }
  }
  if (exactIdx >= 0) return exactIdx;

  let tolIdx = -1;
  for (let i = 0; i < count; i += 1) {
    const s = getStart(i);
    const e = getEnd(i);
    if (time >= s - preTol && time <= e + postTol) {
      tolIdx = i;
    }
  }
  return tolIdx;
}

function findActiveWordBinary(words, time, preTol = 0.01, postTol = 0.04) {
  let lo = 0;
  let hi = words.length - 1;
  let candidate = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const s = Number(words[mid].dataset.start);
    if (s <= time + preTol) {
      candidate = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (candidate >= 0) {
    const e = Number(words[candidate].dataset.end);
    if (time <= e + postTol) return candidate;
    if (candidate + 1 < words.length) {
      const nextS = Number(words[candidate + 1].dataset.start);
      const nextE = Number(words[candidate + 1].dataset.end);
      if (time >= nextS - preTol && time <= nextE + postTol) return candidate + 1;
    }
  }
  return -1;
}

function updateTranscriptSpokenHighlight() {
  const words = state.transcriptWordEls;
  if (!words || !words.length) return;

  const idx = findActiveWordBinary(words, state.playheadSourceTime, 0.01, 0.04);
  const nextEl = idx >= 0 ? words[idx] : null;
  const matchedIdx = nextEl ? nextEl.dataset.wordIdx : null;
  if (matchedIdx === state.activeSpokenWordIdx && nextEl === state.activeSpokenWordEl) return;

  if (state.activeSpokenWordEl) {
    state.activeSpokenWordEl.classList.remove('is-spoken');
  }
  if (nextEl) {
    nextEl.classList.add('is-spoken');
  }
  state.activeSpokenWordIdx = matchedIdx;
  state.activeSpokenWordEl = nextEl;
}

/* ---------- Anchored 56px Bottom Mini Timeline Strip ---------- */

function renderMiniTimeline(clip) {
  if (!els.miniTimelineTrack || !clip) return;
  const bounds = getMiniTimelineBounds(clip);
  const span = Math.max(0.1, bounds.end - bounds.start);
  const clipStart = clamp(Number(clip.start ?? bounds.start), bounds.start, bounds.end);
  const clipEnd = clamp(Number(clip.end ?? bounds.end), clipStart, bounds.end);

  const leftPct = ((clipStart - bounds.start) / span) * 100;
  const rightPct = ((bounds.end - clipEnd) / span) * 100;
  const activePct = Math.max(0, 100 - leftPct - rightPct);

  if (els.miniTimelineTailLeft) {
    els.miniTimelineTailLeft.style.left = '0%';
    els.miniTimelineTailLeft.style.width = `${leftPct.toFixed(3)}%`;
  }
  if (els.miniTimelineActive) {
    els.miniTimelineActive.style.left = `${leftPct.toFixed(3)}%`;
    els.miniTimelineActive.style.width = `${activePct.toFixed(3)}%`;
  }
  if (els.miniTimelineTailRight) {
    els.miniTimelineTailRight.style.right = '0%';
    els.miniTimelineTailRight.style.width = `${rightPct.toFixed(3)}%`;
  }
  if (els.miniTimelineBoundStart) {
    els.miniTimelineBoundStart.style.left = `${leftPct.toFixed(3)}%`;
  }
  if (els.miniTimelineBoundEnd) {
    els.miniTimelineBoundEnd.style.left = `${(leftPct + activePct).toFixed(3)}%`;
  }

  const gaps = getEffectiveSilenceGaps(clip);
  if (els.miniTimelineGaps) {
    els.miniTimelineGaps.innerHTML = '';
    for (const gap of gaps) {
      const gs = clamp(gap.start, bounds.start, bounds.end);
      const ge = clamp(gap.end, gs, bounds.end);
      if (ge <= gs) continue;
      const band = document.createElement('div');
      band.className = `timeline-gap-band ${clip.jump_cuts_enabled === false ? 'is-disabled' : ''}`;
      band.style.left = `${(((gs - bounds.start) / span) * 100).toFixed(3)}%`;
      band.style.width = `${Math.max(0.5, ((ge - gs) / span) * 100).toFixed(3)}%`;
      band.title = `Silence ${formatTime(gap.start)} – ${formatTime(gap.end)}`;
      els.miniTimelineGaps.appendChild(band);
    }
  }

  if (els.timelineSilenceInfo) {
    const totalCut = gaps.reduce((acc, g) => acc + Math.max(0, g.end - g.start), 0);
    if (gaps.length > 0 && clip.jump_cuts_enabled !== false) {
      els.timelineSilenceInfo.textContent = `${gaps.length} silence cut${gaps.length > 1 ? 's' : ''} · ${totalCut.toFixed(1)}s saved`;
    } else if (gaps.length > 0) {
      els.timelineSilenceInfo.textContent = `${gaps.length} silence gap${gaps.length > 1 ? 's' : ''} (jump-cuts off)`;
    } else {
      els.timelineSilenceInfo.textContent = 'Continuous speech';
    }
  }

  if (els.miniTimelineBroll) {
    els.miniTimelineBroll.innerHTML = '';
    if (clip.broll_enabled !== false) {
      const cues = Array.isArray(clip.broll_cues) ? clip.broll_cues : [];
      for (const cue of cues) {
        const cs = clamp(Number(cue.start ?? 0), bounds.start, bounds.end);
        const ce = clamp(Number(cue.end ?? cs), cs, bounds.end);
        if (ce <= cs) continue;
        const mark = document.createElement('div');
        mark.className = 'timeline-broll-marker';
        mark.style.left = `${(((cs - bounds.start) / span) * 100).toFixed(3)}%`;
        mark.style.width = `${Math.max(1.0, ((ce - cs) / span) * 100).toFixed(3)}%`;
        mark.title = `B-Roll: ${cue.query || 'cue'} (${formatTime(cue.start)})`;
        els.miniTimelineBroll.appendChild(mark);
      }
    }
  }

  drawMiniTimelineWaveform(clip, bounds);
  updateTimelinePlayheadUI();
}

function drawMiniTimelineWaveform(clip, bounds) {
  const canvas = els.miniTimelineWaveform;
  if (!canvas || !clip) return;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(rect.width || 600));
  const height = Math.max(1, Math.round(rect.height || 44));
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  let bars = Array.isArray(clip.waveform_peaks) ? clip.waveform_peaks : [];
  if (!bars.length) {
    const words = getClipWordList(clip);
    const clipStart = Number(clip.start ?? 0);
    const clipSpan = Math.max(0.1, Number(clip.end ?? clipStart + 1) - clipStart);
    bars = new Array(64).fill(0.08);
    for (const w of words) {
      const i0 = clamp(Math.floor(((Number(w.start ?? clipStart) - clipStart) / clipSpan) * 64), 0, 63);
      const i1 = clamp(Math.floor(((Number(w.end ?? clipStart) - clipStart) / clipSpan) * 64), i0, 63);
      for (let i = i0; i <= i1; i += 1) bars[i] = Math.max(bars[i], 0.62);
    }
  }
  const clipStart = Number(clip.start ?? 0);
  const clipEnd = Number(clip.end ?? clipStart + 1);
  const span = Math.max(0.1, bounds.end - bounds.start);
  const leftPx = ((clipStart - bounds.start) / span) * width;
  const activePx = Math.max(2, ((clipEnd - clipStart) / span) * width);
  const step = activePx / Math.max(1, bars.length);
  const barW = Math.max(1, step - 1.5);
  const midY = height / 2;

  ctx.fillStyle = 'rgba(250, 250, 250, 0.36)';
  for (let i = 0; i < bars.length; i += 1) {
    const energy = clamp(Number(bars[i] || 0), 0.06, 1);
    const h = Math.max(3, energy * (height - 8));
    const x = leftPx + i * step;
    ctx.fillRect(x, midY - h / 2, barW, h);
  }
}

function updateTimelinePlayheadUI() {
  const clip = getActiveClip();
  if (!clip) return;
  const bounds = getMiniTimelineBounds(clip);
  const span = Math.max(0.1, bounds.end - bounds.start);
  const pct = clamp(((state.playheadSourceTime - bounds.start) / span) * 100, 0, 100);

  if (els.miniTimelinePlayhead) {
    els.miniTimelinePlayhead.style.left = `${pct.toFixed(3)}%`;
  }
  if (els.miniTimelineTrack) {
    els.miniTimelineTrack.setAttribute('aria-valuenow', String(Math.round(pct)));
  }
  if (els.timelineCursorTime) {
    const outDur = Math.max(0.1, getUnifiedOutputDuration(clip));
    els.timelineCursorTime.textContent = formatTime(clamp(state.playheadOutTime, 0, outDur));
  }
}

/* ---------- Right Darkroom Stage, Transport & Live HTML Caption Layer ---------- */

function initPlayheadForClip(clip) {
  const keeps = getEffectiveKeeps(clip);
  const map = buildTimelineMap(keeps);
  state.playheadOutTime = 0;
  state.playheadSourceTime = map.segments.length ? map.segments[0].start : Number(clip?.start ?? 0);
  state.lastOverlaySig = '';
}

function getStageDuration(clip) {
  const videoDur =
    isVideoElementVisible() &&
    Number.isFinite(els.clipVideo.duration) &&
    els.clipVideo.duration > 0
      ? els.clipVideo.duration
      : 0;
  if (state.stagePreviewMode === 'rendered' && videoDur > 0) {
    return videoDur;
  }
  const map = buildTimelineMap(getEffectiveKeeps(clip));
  if (map.outputDuration > 0) return map.outputDuration;
  if (videoDur > 0) return videoDur;
  return Math.max(0.1, getClipDuration(clip));
}

function updateTransportButtonsUI() {
  if (els.playIconSvg && els.pauseIconSvg) {
    els.playIconSvg.classList.toggle('hidden', state.isPlaying);
    els.pauseIconSvg.classList.toggle('hidden', !state.isPlaying);
  }
  if (els.playbackSpeedBtn) {
    els.playbackSpeedBtn.textContent = `${state.playbackRate}x`;
  }
  if (els.volOnSvg && els.volOffSvg) {
    els.volOnSvg.classList.toggle('hidden', state.isMuted);
    els.volOffSvg.classList.toggle('hidden', !state.isMuted);
  }
}

function updateTransportProgressUI() {
  const clip = getActiveClip();
  if (!clip) return;
  const dur = Math.max(0.1, getUnifiedOutputDuration(clip));
  const rawDur = getClipDuration(clip);
  const cur = clamp(state.playheadOutTime, 0, dur);
  const pct = clamp((cur / dur) * 100, 0, 100);

  if (els.stageScrubFill) {
    els.stageScrubFill.style.width = `${pct.toFixed(2)}%`;
  }
  if (els.stageScrubTrack) {
    els.stageScrubTrack.setAttribute('aria-valuenow', String(Math.round(pct)));
  }
  if (els.stageTimecode) {
    els.stageTimecode.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
    if (clip.jump_cuts_enabled !== false && rawDur - dur > 0.2) {
      els.stageTimecode.title = `Output duration · raw ${rawDur.toFixed(1)}s`;
    } else {
      els.stageTimecode.removeAttribute('title');
    }
  }
}

function renderLiveCaptionOverlay() {
  const clip = getActiveClip();
  if (!clip || !els.liveOverlayLayer) return;

  const rawKey = `${state.activeJobId}:${clip.clip_id}`;
  const rawFailed = state.rawVideoUnavailableKeys.has(rawKey);
  const isLiveMode = state.stagePreviewMode === 'live' && !rawFailed;
  els.liveOverlayLayer.classList.toggle('hidden', !isLiveMode);
  if (!isLiveMode) return;

  const kit = resolveKitByName(clip.preset || 'spotlight');
  const keeps = getEffectiveKeeps(clip);
  const map = buildTimelineMap(keeps);
  const outTime = clamp(state.playheadOutTime, 0, Math.max(0.1, map.outputDuration || getClipDuration(clip)));

  // Layout badge + active B-Roll / silence indicators
  if (els.liveLayoutBadge) {
    const modeNames = {
      auto: 'AUTO',
      fit_blur_bg: 'FIT · BLUR BG',
      single: 'SINGLE',
      split: '2-UP SPLIT',
      screenshare: 'SCREEN + CAM',
      retention_split: 'RETENTION SPLIT',
    };
    els.liveLayoutBadge.textContent = modeNames[clip.layout_mode || 'auto'] || 'AUTO';
  }
  if (els.liveBrollBadge) {
    const cues = clip.broll_enabled !== false && Array.isArray(clip.broll_cues) ? clip.broll_cues : [];
    const activeCue = cues.find((c) => state.playheadSourceTime >= c.start && state.playheadSourceTime <= c.end);
    els.liveBrollBadge.classList.toggle('hidden', !activeCue);
    if (activeCue) els.liveBrollBadge.textContent = `B-ROLL: ${activeCue.query || 'clip'}`;
  }
  if (els.liveSilenceBadge) {
    const gaps = getEffectiveSilenceGaps(clip);
    const inGap = gaps.some((g) => state.playheadSourceTime > g.start && state.playheadSourceTime < g.end);
    els.liveSilenceBadge.classList.toggle('hidden', !inGap);
  }

  // Watermark
  if (els.liveWatermark) {
    const wm = String(kit.watermark_text || '').trim();
    els.liveWatermark.classList.toggle('hidden', !wm);
    if (wm) els.liveWatermark.textContent = wm;
  }

  const aspectRatio = clip.aspect_ratio || '9:16';
  const aspectSpec = getAspectSpec(aspectRatio);

  // 2.5s Hook Banner
  const hookRaw =
    document.activeElement === els.clipHookBannerInput
      ? els.clipHookBannerInput.value
      : clip.hook_banner || '';
  const hookText = String(hookRaw || '').trim();
  const hookDur = Number(kit.hook_duration_sec ?? 2.5);
  const showHook = Boolean(hookText) && kit.hook_banner_enabled !== false && outTime <= hookDur + 0.001;

  if (els.liveHookBanner) {
    els.liveHookBanner.classList.toggle('hidden', !showHook);
    if (showHook) {
      const displayHook = kit.uppercase !== false ? hookText.toUpperCase() : hookText;
      els.liveHookBanner.textContent = displayHook;
      els.liveHookBanner.style.top = `${((aspectSpec.hookMarginV / aspectSpec.height) * 100).toFixed(2)}%`;
      els.liveHookBanner.style.backgroundColor = assColorToCssRgba(
        kit.hook_back_color || '&H80000000',
        'rgba(0,0,0,0.72)'
      );
      const fontSpec = resolveCssFontSpec(kit.font_name, displayHook);
      els.liveHookBanner.style.fontFamily = fontSpec.family;
    }
  }

  // Word-Pop Captions
  if (!els.liveCaptionBox) return;
  if (clip.captions_enabled === false) {
    els.liveCaptionBox.classList.add('hidden');
    state.lastOverlaySig = 'captions-off';
    return;
  }

  const clipWords = getClipWordList(clip);
  const mappedWords = mapWordsToOutput(clipWords, map);
  const chunks = chunkWordsForStage(mappedWords, kit.uppercase !== false);

  const activeChunkIdx = findActiveIntervalIndex(
    outTime,
    chunks.length,
    (i) => chunks[i].start,
    (i) => chunks[i].end,
    0.02,
    0.06
  );
  const activeChunk = activeChunkIdx >= 0 ? chunks[activeChunkIdx] : null;

  if (!activeChunk) {
    els.liveCaptionBox.classList.add('hidden');
    state.lastOverlaySig = 'no-chunk';
    return;
  }

  let activeWordIdx = findActiveIntervalIndex(
    outTime,
    activeChunk.words.length,
    (i) => activeChunk.words[i].start,
    (i) => activeChunk.words[i].end,
    0.02,
    0.05
  );
  if (activeWordIdx < 0) {
    for (let i = activeChunk.words.length - 1; i >= 0; i -= 1) {
      if (outTime >= activeChunk.words[i].start) {
        activeWordIdx = i;
        break;
      }
    }
  }

  const sig = `${clip.clip_id}:${aspectRatio}:${clip.translated_language || ''}:${kit.name}:${activeChunkIdx}:${activeWordIdx}:${activeChunk.words.map((w) => w.word).join('|')}:${(clip.emphasis_words || []).join(',')}`;
  if (sig === state.lastOverlaySig) {
    els.liveCaptionBox.classList.remove('hidden');
    return;
  }
  state.lastOverlaySig = sig;

  const isPillbox = Number(kit.border_style) === 3;
  const chunkSample = activeChunk.words.map((w) => w.word).join(' ');
  const fontSpec = resolveCssFontSpec(kit.font_name, chunkSample);
  const primaryHex = assColorToHex(kit.primary_color || '&H00FFFFFF');
  const highlightHex = assColorToHex(kit.highlight_color || '&H0000FFFF');
  const outlineCss = assColorToCssRgba(kit.outline_color || '&H00000000', '#000000');
  const defaultMarginV = aspectRatio === '9:16' ? Number(kit.margin_v ?? 420) : aspectSpec.marginV;
  const marginVPct = clamp((defaultMarginV / aspectSpec.height) * 100, 5, 55);
  const emphasisSet = buildEmphasisSet(clip.emphasis_words);

  els.liveCaptionBox.className = `live-caption-box ${isPillbox ? 'is-pillbox' : ''}`.trim();
  els.liveCaptionBox.style.bottom = `${marginVPct.toFixed(3)}%`;
  els.liveCaptionBox.style.fontFamily = fontSpec.family;
  els.liveCaptionBox.style.fontWeight = String(fontSpec.weight);
  els.liveCaptionBox.style.backgroundColor = isPillbox
    ? assColorToCssRgba(kit.back_color || '&H80000000', 'rgba(0,0,0,0.85)')
    : 'transparent';
  els.liveCaptionBox.innerHTML = '';

  activeChunk.words.forEach((tok, idx) => {
    const span = document.createElement('span');
    const isActiveWord = idx === activeWordIdx;
    const isEmph = emphasisSet.has(normalizeTokenKey(tok.word));
    span.className = `live-cap-word ${isActiveWord ? 'is-active' : ''}`.trim();
    span.textContent = tok.word;
    span.style.color = isActiveWord || isEmph ? highlightHex : primaryHex;
    if (!isPillbox) {
      span.style.textShadow = `0 1px 2px ${outlineCss}, 0 0 4px ${outlineCss}`;
    }
    els.liveCaptionBox.appendChild(span);
  });
}

function renderStage() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId) return;

  const playable = hasPlayableMp4(clip);
  const hasVideo = hasExistingVideo(clip);
  const working = isClipWorking(clip);
  const dirty = isClipDirty(clip);
  const renderStatus = String(clip.render_status || 'idle').toLowerCase();
  const aspectRatio = clip.aspect_ratio || '9:16';
  const exportQuality = clip.export_quality || '1080p30';
  const aspectSpec = getAspectSpec(aspectRatio);
  const resScale = exportQuality === '4k30' ? 2 : 1;
  const dimText = `${aspectSpec.width * resScale}×${aspectSpec.height * resScale}`;
  const qualityTag = exportQuality === '1080p60' ? '60fps' : exportQuality === '4k30' ? '4K' : '';

  if (els.phoneStage) {
    els.phoneStage.dataset.aspectRatio = aspectRatio;
  }

  if (!playable) {
    state.stagePreviewMode = 'live';
    state.stagePreviewManual = false;
  } else if (!state.stagePreviewManual) {
    state.stagePreviewMode = dirty ? 'live' : 'rendered';
  }

  // Stage top micro-bar controls
  if (els.stageModeLiveBtn) {
    els.stageModeLiveBtn.classList.toggle('is-active', state.stagePreviewMode === 'live');
  }
  if (els.stageModeRenderedBtn) {
    els.stageModeRenderedBtn.disabled = !playable;
    els.stageModeRenderedBtn.classList.toggle('is-active', state.stagePreviewMode === 'rendered');
  }

  if (els.safeZoneOverlay) {
    els.safeZoneOverlay.classList.toggle('hidden', !state.safeZoneVisible);
  }
  if (els.safeZoneToggleBtn) {
    els.safeZoneToggleBtn.setAttribute('aria-pressed', state.safeZoneVisible ? 'true' : 'false');
    els.safeZoneToggleBtn.classList.toggle('is-active', state.safeZoneVisible);
  }
  if (els.safeZoneTitlePreview) {
    const tags = Array.isArray(clip.hashtags) ? clip.hashtags.join(' ') : '';
    els.safeZoneTitlePreview.textContent = `${clip.title || 'Short Title'} ${tags}`.trim();
  }

  const renderedVideoUrlBase =
    clip.render_result?.video_url ||
    `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/video`;
  const rawVideoUrl = getRawVideoUrl(clip);
  const rawKey = `${state.activeJobId}:${clip.clip_id}`;
  const rawUnavailable = state.rawVideoUnavailableKeys.has(rawKey);
  const showLiveBackdrop = state.stagePreviewMode === 'live';
  const targetIsRaw = showLiveBackdrop;
  const showVideo = showLiveBackdrop ? Boolean(rawVideoUrl && !rawUnavailable) : hasVideo;

  if (showVideo && els.clipVideo) {
    const version = targetIsRaw
      ? ''
      : getRenderedVideoVersion(clip) || state.videoCacheBusters.get(clip.clip_id) || '';
    const baseUrl = targetIsRaw ? rawVideoUrl : renderedVideoUrlBase;
    const sep = baseUrl.includes('?') ? '&' : '?';
    const nextSrc = version ? `${baseUrl}${sep}v=${encodeURIComponent(version)}` : baseUrl;
    const loadedKey = `${state.activeJobId}:${clip.clip_id}:${targetIsRaw ? 'raw' : 'ren'}:${version || '0'}`;

    if (els.clipVideo.dataset.activeSrc !== nextSrc) {
      els.clipVideo.dataset.activeSrc = nextSrc;
      els.clipVideo.dataset.loadedKey = loadedKey;
      els.clipVideo.dataset.sourceKind = targetIsRaw ? 'raw' : 'rendered';
      els.clipVideo.src = nextSrc;
      els.clipVideo.load();
    } else if (
      !state.isPlaying &&
      els.clipVideo.readyState >= 1 &&
      Number.isFinite(els.clipVideo.duration) &&
      els.clipVideo.duration > 0
    ) {
      const desiredTime = targetIsRaw
        ? Math.max(0, state.playheadSourceTime - Number(clip.start ?? 0))
        : state.playheadOutTime;
      if (Math.abs((els.clipVideo.currentTime || 0) - desiredTime) > 0.08) {
        els.clipVideo.currentTime = clamp(desiredTime, 0, els.clipVideo.duration);
      }
    }
    els.clipVideo.playbackRate = state.playbackRate;
    els.clipVideo.muted = Boolean(state.isMuted || shouldMuteDraftVideoForCustomAudio(clip));
    els.clipVideo.classList.remove('hidden');
  } else if (els.clipVideo) {
    if (els.clipVideo.dataset.loadedKey || els.clipVideo.dataset.activeSrc) {
      els.clipVideo.pause();
      els.clipVideo.removeAttribute('src');
      els.clipVideo.removeAttribute('data-active-src');
      els.clipVideo.removeAttribute('data-loaded-key');
      els.clipVideo.removeAttribute('data-source-kind');
      els.clipVideo.load();
    }
    els.clipVideo.classList.add('hidden');
  }

  if (els.livePreviewAudio) {
    if (isLivePreviewAudioActive(clip)) {
      const audioBaseUrl = clip.custom_audio_url;
      const audioBuster = state.audioCacheBusters.get(clip.clip_id);
      const sep = audioBaseUrl.includes('?') ? '&' : '?';
      const targetAudioSrc = audioBuster ? `${audioBaseUrl}${sep}v=${audioBuster}` : audioBaseUrl;
      const loadedAudioKey = `${state.activeJobId}:${clip.clip_id}:${clip.custom_audio_path || ''}:${audioBuster || '0'}`;

      if (els.livePreviewAudio.dataset.loadedKey !== loadedAudioKey) {
        els.livePreviewAudio.dataset.loadedKey = loadedAudioKey;
        els.livePreviewAudio.src = targetAudioSrc;
        els.livePreviewAudio.load();
      } else if (
        !state.isPlaying &&
        els.livePreviewAudio.readyState >= 1 &&
        Number.isFinite(els.livePreviewAudio.duration) &&
        els.livePreviewAudio.duration > 0 &&
        Math.abs((els.livePreviewAudio.currentTime || 0) - state.playheadOutTime) > 0.08
      ) {
        els.livePreviewAudio.currentTime = clamp(
          state.playheadOutTime,
          0,
          els.livePreviewAudio.duration
        );
      }
      syncLivePreviewAudioSettings(clip);
    } else {
      if (!els.livePreviewAudio.paused) {
        els.livePreviewAudio.pause();
      }
      if (!clip.custom_audio_url && els.livePreviewAudio.dataset.loadedKey) {
        els.livePreviewAudio.removeAttribute('src');
        els.livePreviewAudio.removeAttribute('data-loaded-key');
        els.livePreviewAudio.load();
      }
    }
  }

  if (els.liveStageBackdrop) {
    els.liveStageBackdrop.classList.toggle('hidden', !showLiveBackdrop);
    els.liveStageBackdrop.classList.toggle('has-video', showLiveBackdrop && showVideo);

    if (els.liveRawNotice) {
      els.liveRawNotice.classList.toggle('hidden', !(showLiveBackdrop && rawUnavailable));
    }
    if (els.liveBackdropCenter) {
      els.liveBackdropCenter.classList.toggle('hidden', showVideo);
    }

    if (showLiveBackdrop) {
      if (els.placeholderTitle) {
        els.placeholderTitle.textContent = working
          ? renderStatus === 'queued'
            ? 'Queued for render'
            : `Rendering ${aspectRatio} Short`
          : renderStatus === 'failed'
          ? 'Render failed'
          : clip.title || 'Live Preview';
      }
      if (els.placeholderSubtitle) {
        els.placeholderSubtitle.textContent =
          renderStatus === 'failed'
            ? clip.render_error || 'Check logs and retry render.'
            : 'Press Space to preview captions and hook timing';
      }
      if (els.placeholderProgressWrap) {
        els.placeholderProgressWrap.classList.toggle('hidden', !working);
      }
      if (working) {
        const pct = clamp(Number(clip.render_progress ?? 0), 0, 100);
        if (els.placeholderProgressLabel) {
          els.placeholderProgressLabel.textContent =
            renderStatus === 'queued' ? 'Waiting in worker queue' : 'Encoding FFmpeg pass';
        }
        if (els.placeholderProgressPct) els.placeholderProgressPct.textContent = `${Math.round(pct)}%`;
        if (els.placeholderProgressBar) els.placeholderProgressBar.style.width = `${pct}%`;
      }
    }
  }

  // Spec readout (clean specs only; status lives once in the center clip header)
  if (els.stageRenderMeta) {
    const parts = [dimText];
    if (qualityTag) parts.push(qualityTag);
    if (playable && clip.render_result?.encoder_used) parts.push(clip.render_result.encoder_used);
    if (playable && clip.render_result?.file_size_bytes) {
      parts.push(formatBytes(clip.render_result.file_size_bytes));
    } else if (!playable) {
      parts.push(aspectRatio);
    }
    els.stageRenderMeta.textContent = parts.join(' · ');
  }

  // Action Row: ONE solid white CTA (Re-render Clip when dirty, quiet Download when clean)
  const renderIsPrimary = working || dirty || renderStatus === 'failed' || !playable;
  if (els.renderOneBtn) {
    const busy = working || state.pendingRenderClipIds.has(clip.clip_id);
    els.renderOneBtn.disabled = busy;
    els.renderOneBtn.classList.toggle('btn-primary', renderIsPrimary);
    els.renderOneBtn.classList.toggle('btn-secondary', !renderIsPrimary);
    els.renderOneBtn.textContent = working
      ? `Rendering ${Math.round(Number(clip.render_progress ?? 0))}%`
      : state.pendingRenderClipIds.has(clip.clip_id)
      ? 'Queuing…'
      : dirty || renderStatus === 'failed'
      ? 'Re-render Clip'
      : 'Render Clip';
  }
  if (els.downloadMp4Btn) {
    if (playable) {
      els.downloadMp4Btn.href = `${renderedVideoUrlBase}?download=1`;
      els.downloadMp4Btn.setAttribute('aria-disabled', 'false');
      els.downloadMp4Btn.classList.remove('is-disabled');
      els.downloadMp4Btn.classList.toggle('is-outdated', dirty);
      if (dirty) els.downloadMp4Btn.title = 'Last render (outdated)';
      else els.downloadMp4Btn.removeAttribute('title');
    } else {
      els.downloadMp4Btn.href = '#';
      els.downloadMp4Btn.setAttribute('aria-disabled', 'true');
      els.downloadMp4Btn.classList.add('is-disabled');
      els.downloadMp4Btn.classList.remove('is-outdated');
      els.downloadMp4Btn.removeAttribute('title');
    }
  }
  if (els.goToScheduleBtn) {
    els.goToScheduleBtn.classList.toggle('is-outdated', Boolean(playable && dirty));
    if (playable && dirty) els.goToScheduleBtn.title = 'Last render (outdated)';
    else els.goToScheduleBtn.removeAttribute('title');
  }

  updateTransportButtonsUI();
  updateTransportProgressUI();
  renderLiveCaptionOverlay();
  updateTimelinePlayheadUI();
  updateTranscriptSpokenHighlight();
}

/* ---------- Playback Clock & Seeking ---------- */

function stopClockLoop() {
  if (state.rafId !== null) {
    window.cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  state.lastTickTs = null;
}

function tickClock(ts) {
  if (!state.isPlaying) {
    stopClockLoop();
    return;
  }
  const clip = getActiveClip();
  if (!clip) {
    pauseStage();
    return;
  }

  if (
    isVideoElementVisible() &&
    !els.clipVideo.paused &&
    !els.clipVideo.ended &&
    els.clipVideo.readyState >= 1
  ) {
    const map = buildTimelineMap(getEffectiveKeeps(clip));
    const mediaTime = Number(els.clipVideo.currentTime || 0);
    state.lastTickTs = ts;
    if (isUsingRawLiveVideo()) {
      const srcTime = Number(clip.start ?? 0) + mediaTime;
      const outTime = clampSourceToOutput(srcTime, map);
      state.playheadSourceTime = srcTime;
      state.playheadOutTime = outTime;
    } else {
      const dur = Math.max(0.1, getUnifiedOutputDuration(clip));
      state.playheadOutTime = clamp(mediaTime, 0, dur);
      state.playheadSourceTime = unmapOutputToSource(state.playheadOutTime, map);
    }
    if (
      isLivePreviewAudioActive(clip) &&
      !els.livePreviewAudio.paused &&
      els.livePreviewAudio.readyState >= 1 &&
      Number.isFinite(els.livePreviewAudio.duration) &&
      els.livePreviewAudio.duration > 0 &&
      state.playheadOutTime < els.livePreviewAudio.duration - 0.05 &&
      Math.abs((els.livePreviewAudio.currentTime || 0) - state.playheadOutTime) > 0.25
    ) {
      els.livePreviewAudio.currentTime = clamp(state.playheadOutTime, 0, els.livePreviewAudio.duration);
    }
  } else if (
    isLivePreviewAudioActive(clip) &&
    !els.livePreviewAudio.paused &&
    !els.livePreviewAudio.ended &&
    els.livePreviewAudio.readyState >= 1
  ) {
    const outTime = Number(els.livePreviewAudio.currentTime || 0);
    state.lastTickTs = ts;
    const dur = Math.max(0.1, getStageDuration(clip));
    if (outTime >= dur - 0.02) {
      els.livePreviewAudio.pause();
      els.livePreviewAudio.currentTime = 0;
      state.playheadOutTime = 0;
      state.isPlaying = false;
    } else {
      state.playheadOutTime = outTime;
    }
    const map = buildTimelineMap(getEffectiveKeeps(clip));
    state.playheadSourceTime = unmapOutputToSource(state.playheadOutTime, map);
  } else {
    const dt = state.lastTickTs === null ? 0 : Math.min(0.1, (ts - state.lastTickTs) / 1000);
    state.lastTickTs = ts;
    const dur = Math.max(0.1, getStageDuration(clip));
    let nextOut = state.playheadOutTime + dt * state.playbackRate;
    if (nextOut >= dur) {
      nextOut = 0;
      state.isPlaying = false;
      if (isVideoElementVisible()) {
        els.clipVideo.pause();
        els.clipVideo.currentTime = 0;
      }
      if (els.livePreviewAudio && !els.livePreviewAudio.paused) {
        els.livePreviewAudio.pause();
        els.livePreviewAudio.currentTime = 0;
      }
    }
    const map = buildTimelineMap(getEffectiveKeeps(clip));
    state.playheadOutTime = nextOut;
    state.playheadSourceTime = unmapOutputToSource(nextOut, map);
  }

  updateTransportButtonsUI();
  updateTransportProgressUI();
  updateTimelinePlayheadUI();
  updateTranscriptSpokenHighlight();
  renderLiveCaptionOverlay();

  if (state.isPlaying) {
    state.rafId = window.requestAnimationFrame(tickClock);
  } else {
    stopClockLoop();
  }
}

function syncMediaSeekPosition(clip, outTime) {
  if (isVideoElementVisible()) {
    const map = buildTimelineMap(getEffectiveKeeps(clip));
    const desired = isUsingRawLiveVideo()
      ? Math.max(0, unmapOutputToSource(outTime, map) - Number(clip.start ?? 0))
      : outTime;
    if (Number.isFinite(els.clipVideo.duration) && els.clipVideo.duration > 0) {
      els.clipVideo.currentTime = clamp(desired, 0, els.clipVideo.duration);
    } else {
      els.clipVideo.currentTime = desired;
    }
  }
  if (isLivePreviewAudioActive(clip)) {
    syncLivePreviewAudioSettings(clip);
    if (Number.isFinite(els.livePreviewAudio.duration) && els.livePreviewAudio.duration > 0) {
      els.livePreviewAudio.currentTime = clamp(outTime, 0, els.livePreviewAudio.duration);
    } else if (els.livePreviewAudio.readyState >= 1) {
      els.livePreviewAudio.currentTime = outTime;
    }
  }
}

function playStage() {
  const clip = getActiveClip();
  if (!clip) return;
  const dur = getStageDuration(clip);
  if (state.playheadOutTime >= dur - 0.05) {
    state.playheadOutTime = 0;
  }
  if (isVideoElementVisible()) {
    els.clipVideo.playbackRate = state.playbackRate;
    els.clipVideo.muted = Boolean(state.isMuted || shouldMuteDraftVideoForCustomAudio(clip));
    const videoDur =
      Number.isFinite(els.clipVideo.duration) && els.clipVideo.duration > 0
        ? els.clipVideo.duration
        : 0;
    if (videoDur <= 0 || state.playheadOutTime < videoDur - 0.05) {
      if (videoDur > 0 && Math.abs((els.clipVideo.currentTime || 0) - state.playheadOutTime) > 0.08) {
        els.clipVideo.currentTime = clamp(state.playheadOutTime, 0, videoDur);
      } else if (state.playheadOutTime === 0) {
        els.clipVideo.currentTime = 0;
      }
      els.clipVideo.play().catch(() => {});
    }
  }
  if (isLivePreviewAudioActive(clip)) {
    syncLivePreviewAudioSettings(clip);
    const audioDur =
      Number.isFinite(els.livePreviewAudio.duration) && els.livePreviewAudio.duration > 0
        ? els.livePreviewAudio.duration
        : 0;
    if (audioDur <= 0 || state.playheadOutTime < audioDur - 0.05) {
      if (audioDur > 0 && Math.abs((els.livePreviewAudio.currentTime || 0) - state.playheadOutTime) > 0.08) {
        els.livePreviewAudio.currentTime = clamp(state.playheadOutTime, 0, audioDur);
      } else if (state.playheadOutTime === 0 && els.livePreviewAudio.readyState >= 1) {
        els.livePreviewAudio.currentTime = 0;
      }
      els.livePreviewAudio.play().catch(() => {});
    }
  }
  state.isPlaying = true;
  state.lastTickTs = null;
  updateTransportButtonsUI();
  if (state.rafId === null) {
    state.rafId = window.requestAnimationFrame(tickClock);
  }
}

function pauseStage() {
  state.isPlaying = false;
  stopClockLoop();
  if (els.clipVideo && !els.clipVideo.paused) {
    els.clipVideo.pause();
  }
  if (els.livePreviewAudio && !els.livePreviewAudio.paused) {
    els.livePreviewAudio.pause();
  }
  updateTransportButtonsUI();
}

function togglePlayPause() {
  if (state.isPlaying) pauseStage();
  else playStage();
}

function seekToOutputTime(outTime) {
  const clip = getActiveClip();
  if (!clip) return;
  const dur = Math.max(0.1, getStageDuration(clip));
  const clampedOut = clamp(Number(outTime || 0), 0, dur);
  const map = buildTimelineMap(getEffectiveKeeps(clip));

  state.playheadOutTime = clampedOut;
  state.playheadSourceTime = unmapOutputToSource(clampedOut, map);
  syncMediaSeekPosition(clip, clampedOut);

  updateTransportProgressUI();
  updateTimelinePlayheadUI();
  updateTranscriptSpokenHighlight();
  renderLiveCaptionOverlay();
}

function seekToSourceTime(sourceTime) {
  const clip = getActiveClip();
  if (!clip) return;
  const map = buildTimelineMap(getEffectiveKeeps(clip));
  const outTime = clampSourceToOutput(sourceTime, map);
  state.playheadSourceTime = Number(sourceTime);
  state.playheadOutTime = outTime;
  syncMediaSeekPosition(clip, outTime);

  updateTransportProgressUI();
  updateTimelinePlayheadUI();
  updateTranscriptSpokenHighlight();
  renderLiveCaptionOverlay();
}

function seekByDelta(deltaSec) {
  const clip = getActiveClip();
  if (!clip) return;
  seekToOutputTime(state.playheadOutTime + deltaSec);
}

/* ---------- Mutations & API Actions ---------- */

function setAnalyzeBusy(busy) {
  state.isAnalyzing = Boolean(busy);
  if (els.analyzeBtn) els.analyzeBtn.disabled = state.isAnalyzing;
  if (els.analyzeSpinner) els.analyzeSpinner.classList.toggle('hidden', !state.isAnalyzing);
  if (els.analyzeBtnLabel) {
    els.analyzeBtnLabel.textContent = state.isAnalyzing ? 'Analyzing...' : 'Analyze';
  }
}

function debouncedPatchClip(clipId, payload, key = 'default', delayMs = 250) {
  if (!clipId || !payload) return;
  const timerKey = `${clipId}:${key}`;
  const prev = state.debouncedPatchTimers.get(timerKey);
  if (prev) window.clearTimeout(prev);
  const timerId = window.setTimeout(async () => {
    state.debouncedPatchTimers.delete(timerKey);
    await patchClip(clipId, payload);
  }, delayMs);
  state.debouncedPatchTimers.set(timerKey, timerId);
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
      if (
        (payload.word_index !== undefined || payload.word_edits !== undefined) &&
        Array.isArray(state.job?.clips) &&
        state.job.clips.length > 1
      ) {
        try {
          const fresh = await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}`);
          if (fresh && fresh.job_id === state.activeJobId) {
            state.job = fresh;
          }
        } catch {
          // Ignore secondary refresh issue
        }
      }
      renderClipList();
      if (state.activeClipId === clipId) {
        renderInspector(getActiveClip() || updated);
        renderMiniTimeline(getActiveClip() || updated);
        renderStage();
      }
    }
    if (!options.silentSync) setSaveState('Draft saved', 'saved');
    return updated;
  } catch (err) {
    setSaveState('Save failed', 'error');
    showToast(err.message || 'Failed to update clip', 'error');
    return null;
  }
}

async function triggerRender(clipIds) {
  if (!state.activeJobId || !Array.isArray(clipIds) || clipIds.length === 0) return;
  const runnableIds = [];
  const seen = new Set();
  for (const cid of clipIds) {
    if (!cid || seen.has(cid)) continue;
    seen.add(cid);
    const clip = (state.job?.clips || []).find((c) => c.clip_id === cid);
    if (isClipWorking(clip) || state.pendingRenderClipIds.has(cid)) {
      continue;
    }
    runnableIds.push(cid);
  }
  if (runnableIds.length === 0) return;

  for (const cid of runnableIds) {
    state.pendingRenderClipIds.add(cid);
    const clip = (state.job?.clips || []).find((c) => c.clip_id === cid);
    if (clip) {
      clip.render_status = 'queued';
      clip.render_progress = 0;
    }
  }
  renderClipList();
  renderInspectorHeader(getActiveClip());
  renderStage();

  try {
    await apiJson(`/api/jobs/${encodeURIComponent(state.activeJobId)}/render`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clip_ids: runnableIds }),
    });
    connectJobEvents(state.activeJobId);
    showToast(
      `Queued ${runnableIds.length} clip${runnableIds.length > 1 ? 's' : ''} for rendering`,
      'info'
    );
  } catch (err) {
    if (err && err.status === 409) {
      showToast(err.message || 'Clip is already rendering', 'info');
    } else {
      showToast(err.message || 'Failed to start render', 'error');
    }
    if (state.activeJobId) {
      await fetchJob(state.activeJobId).catch(() => {});
    }
  } finally {
    for (const cid of runnableIds) {
      state.pendingRenderClipIds.delete(cid);
    }
    renderClipList();
    renderInspectorHeader(getActiveClip());
    renderStage();
  }
}

/* ---------- Intake & Modals ---------- */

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

function setSelectedAudioFile(file) {
  if (file) {
    const lowerName = String(file.name || '').toLowerCase();
    if (!/\.(mp3|wav|m4a|aac|ogg|flac)$/.test(lowerName)) {
      showToast('Supported audio formats: .mp3, .wav, .m4a, .aac, .ogg, .flac', 'error');
      if (els.analyzeAudioInput) els.analyzeAudioInput.value = '';
      return;
    }
  }
  state.selectedAudioFile = file || null;
  if (!els.analyzeAudioLabel || !els.clearAnalyzeAudioBtn) return;
  if (state.selectedAudioFile) {
    els.analyzeAudioLabel.textContent = `${state.selectedAudioFile.name} (${formatBytes(state.selectedAudioFile.size)})`;
    els.clearAnalyzeAudioBtn.classList.remove('hidden');
  } else {
    els.analyzeAudioLabel.textContent = 'No imported track selected';
    els.clearAnalyzeAudioBtn.classList.add('hidden');
    if (els.analyzeAudioInput) els.analyzeAudioInput.value = '';
  }
}

function openIntakeModal() {
  setActiveView('create');
  els.sourceUrlInput?.focus();
}

function closeIntakeModal() {
  if (els.intakeModal) els.intakeModal.classList.add('hidden');
}

async function handleMusicUpload(file) {
  if (!file) return;
  const lowerName = String(file.name || '').toLowerCase();
  if (!/\.(mp3|wav|m4a|ogg)$/.test(lowerName)) {
    showToast('Supported audio formats: .mp3, .wav, .m4a, .ogg', 'error');
    if (els.musicFileInput) els.musicFileInput.value = '';
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  if (els.uploadMusicBtn) {
    els.uploadMusicBtn.disabled = true;
    els.uploadMusicBtn.textContent = 'Uploading...';
  }
  try {
    const res = await apiJson('/api/music', {
      method: 'POST',
      body: formData,
    });
    const uploadedName = res?.filename || res?.track?.filename || '';
    await fetchMusicTracks();
    const activeClip = getActiveClip();
    if (uploadedName && activeClip) {
      if (els.clipMusicSelect) els.clipMusicSelect.value = uploadedName;
      await patchClip(activeClip.clip_id, { music_file: uploadedName });
    }
    showToast(uploadedName ? `Uploaded "${uploadedName}"` : 'Track uploaded', 'success');
  } catch (err) {
    showToast(err.message || 'Failed to upload music track', 'error');
  } finally {
    if (els.uploadMusicBtn) {
      els.uploadMusicBtn.disabled = false;
      els.uploadMusicBtn.textContent = '+ Upload Track';
    }
    if (els.musicFileInput) els.musicFileInput.value = '';
  }
}

async function handleClipAudioUpload(file) {
  const clip = getActiveClip();
  if (!file || !clip || !state.activeJobId || state.isImportingClipAudio) return;

  const lowerName = String(file.name || '').toLowerCase();
  if (!/\.(mp3|wav|m4a|aac|ogg|flac)$/.test(lowerName)) {
    showToast('Supported audio formats: .mp3, .wav, .m4a, .aac, .ogg, .flac', 'error');
    if (els.clipAudioFileInput) els.clipAudioFileInput.value = '';
    return;
  }

  const targetJobId = state.activeJobId;
  const targetClipId = clip.clip_id;
  const formData = new FormData();
  formData.append('file', file);
  formData.append('audio_mode', clip.custom_audio_mode === 'mix' ? 'mix' : 'replace');
  formData.append('audio_volume', String(clip.custom_audio_volume ?? 1.0));

  pauseStage();
  state.isImportingClipAudio = true;
  renderClipAudioControls(clip);
  setSaveState('Transcribing audio...', 'saving');
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(targetJobId)}/clips/${encodeURIComponent(targetClipId)}/audio`,
      { method: 'POST', body: formData }
    );
    const updated = res?.clip;
    state.audioCacheBusters.set(targetClipId, Date.now());
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
    }
    const latest = getActiveClip() || updated;
    if (latest) {
      initPlayheadForClip(latest);
      renderClipList();
      renderInspector(latest);
      renderMiniTimeline(latest);
      renderStage();
    }
    setSaveState('Audio synced', 'saved');
    showToast('Imported audio & generated captions', 'success');
  } catch (err) {
    setSaveState('Import failed', 'error');
    showToast(err.message || 'Failed to import clip audio', 'error');
  } finally {
    state.isImportingClipAudio = false;
    renderClipAudioControls(getActiveClip());
    if (els.clipAudioFileInput) els.clipAudioFileInput.value = '';
  }
}

async function handleRemoveClipAudio() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || state.isImportingClipAudio || !clip.custom_audio_path) return;

  const targetJobId = state.activeJobId;
  const targetClipId = clip.clip_id;
  pauseStage();
  state.isImportingClipAudio = true;
  renderClipAudioControls(clip);
  setSaveState('Removing audio...', 'saving');
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(targetJobId)}/clips/${encodeURIComponent(targetClipId)}/audio`,
      { method: 'DELETE' }
    );
    state.audioCacheBusters.delete(targetClipId);
    const updated = res?.clip;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
    }
    const latest = getActiveClip() || updated;
    if (latest) {
      initPlayheadForClip(latest);
      renderClipList();
      renderInspector(latest);
      renderMiniTimeline(latest);
      renderStage();
    }
    setSaveState('Restored', 'saved');
    showToast('Removed imported audio & restored captions', 'info');
  } catch (err) {
    setSaveState('Remove failed', 'error');
    showToast(err.message || 'Failed to remove imported audio', 'error');
  } finally {
    state.isImportingClipAudio = false;
    renderClipAudioControls(getActiveClip());
  }
}

async function handleBackgroundUpload(file) {
  if (!file) return;
  const lowerName = String(file.name || '').toLowerCase();
  if (!/\.(mp4|mov|mkv|webm|m4v)$/.test(lowerName)) {
    showToast('Supported video formats: .mp4, .mov, .mkv, .webm, .m4v', 'error');
    if (els.backgroundFileInput) els.backgroundFileInput.value = '';
    return;
  }

  const formData = new FormData();
  formData.append('file', file);

  if (els.uploadBackgroundBtn) {
    els.uploadBackgroundBtn.disabled = true;
    els.uploadBackgroundBtn.textContent = 'Uploading...';
  }
  try {
    const res = await apiJson('/api/backgrounds', {
      method: 'POST',
      body: formData,
    });
    const uploadedName = res?.filename || res?.background?.filename || '';
    await fetchBackgrounds();
    const activeClip = getActiveClip();
    if (uploadedName && activeClip) {
      if (els.retentionBgSelect) els.retentionBgSelect.value = uploadedName;
      await patchClip(activeClip.clip_id, { retention_background: uploadedName });
    }
    showToast(uploadedName ? `Uploaded "${uploadedName}"` : 'Background clip uploaded', 'success');
  } catch (err) {
    showToast(err.message || 'Failed to upload background clip', 'error');
  } finally {
    if (els.uploadBackgroundBtn) {
      els.uploadBackgroundBtn.disabled = false;
      els.uploadBackgroundBtn.textContent = '+ Upload Clip';
    }
    if (els.backgroundFileInput) els.backgroundFileInput.value = '';
  }
}

async function handleTranslateClip(targetLanguage) {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || !targetLanguage) return;
  if (state.isTranslating) return;

  state.isTranslating = true;
  renderTranslationControls(clip);
  setSaveState('Translating...', 'saving');
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/translate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_language: targetLanguage, api_mode: state.apiMode }),
      }
    );
    const updated = res?.clip || res;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
      state.lastOverlaySig = '';
      renderClipList();
      renderInspector(getActiveClip() || updated);
      renderMiniTimeline(getActiveClip() || updated);
      renderStage();
    }
    setSaveState('Translated', 'saved');
    showToast(`Translated clip to ${targetLanguage}`, 'success');
  } catch (err) {
    setSaveState('Translate failed', 'error');
    renderTranslationControls(getActiveClip());
    showToast(err.message || 'Translation failed', 'error');
  } finally {
    state.isTranslating = false;
    renderTranslationControls(getActiveClip());
  }
}

async function handleRevertTranslation() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || state.isTranslating) return;

  state.isTranslating = true;
  renderTranslationControls(clip);
  setSaveState('Reverting...', 'saving');
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/translate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ revert: true }),
      }
    );
    const updated = res?.clip || res;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
      state.lastOverlaySig = '';
      renderClipList();
      renderInspector(getActiveClip() || updated);
      renderMiniTimeline(getActiveClip() || updated);
      renderStage();
    }
    setSaveState('Reverted', 'saved');
    showToast('Restored original clip text', 'success');
  } catch (err) {
    setSaveState('Revert failed', 'error');
    showToast(err.message || 'Failed to revert translation', 'error');
  } finally {
    state.isTranslating = false;
    renderTranslationControls(getActiveClip());
  }
}

async function handleExtractCover() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || state.isExtractingCover) return;

  state.isExtractingCover = true;
  if (els.extractCoverBtn) {
    els.extractCoverBtn.disabled = true;
    els.extractCoverBtn.textContent = 'Extracting...';
  }
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/cover`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      }
    );
    const updated = res?.clip;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
    } else if (res?.cover_image_path) {
      clip.cover_image_path = res.cover_image_path;
    }
    state.coverCacheBusters.set(clip.clip_id, Date.now());
    renderSubtitleLinks(getActiveClip() || clip);
    showToast('Extracted viral cover JPG', 'success');
  } catch (err) {
    showToast(err.message || 'Cover extraction failed', 'error');
  } finally {
    state.isExtractingCover = false;
    if (els.extractCoverBtn) {
      els.extractCoverBtn.textContent = 'Extract Cover JPG';
    }
    renderSubtitleLinks(getActiveClip());
  }
}

async function handleGenerateHookVariants() {
  const clip = getActiveClip();
  if (!clip || !state.activeJobId || state.isGeneratingHooks) return;

  state.isGeneratingHooks = true;
  renderHookVariants(clip);
  try {
    const res = await apiJson(
      `/api/jobs/${encodeURIComponent(state.activeJobId)}/clips/${encodeURIComponent(clip.clip_id)}/hook-variants`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_mode: state.apiMode }),
      }
    );
    const updated = res?.clip;
    if (updated && updated.clip_id) {
      mergeClipIntoJob(updated);
    } else if (Array.isArray(res?.hook_variants || res?.variants)) {
      clip.hook_variants = res.hook_variants || res.variants;
    }
    showToast('Generated 3 A/B hook variants', 'success');
  } catch (err) {
    showToast(err.message || 'Hook variant generation failed', 'error');
  } finally {
    state.isGeneratingHooks = false;
    renderHookVariants(getActiveClip());
  }
}

function updateIntakeModeUI() {
  if (els.intakeModeTabs) {
    const tabs = els.intakeModeTabs.querySelectorAll('[data-intake-mode]');
    for (const tab of tabs) {
      const active = tab.dataset.intakeMode === state.intakeMode;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }
  if (els.intakeCustomAudioGroup) {
    const showAudio = state.intakeMode === 'custom_audio' || Boolean(state.selectedAudioFile);
    els.intakeCustomAudioGroup.classList.toggle('hidden', !showAudio);
  }
}

function updateVisionModeUI() {
  if (els.visionModeGroup) {
    const btns = els.visionModeGroup.querySelectorAll('[data-vision-mode]');
    for (const btn of btns) {
      const active = btn.dataset.visionMode === state.selectedVisionMode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-checked', active ? 'true' : 'false');
    }
  }
  if (els.visionModeHint) {
    if (state.selectedVisionMode === 'gemini_vision') {
      els.visionModeHint.textContent =
        'Sends compact 4x4 contact sheets to BYOK Gemini Vision. Free-tier API may log prompts.';
    } else if (state.selectedVisionMode === 'offline_motion') {
      els.visionModeHint.textContent =
        '100% local offline motion & scene-cut scoring. Zero images leave your machine.';
    } else {
      els.visionModeHint.textContent =
        'Auto uses speech first, then offline motion unless Gemini Vision is selected. Free-tier API may log prompts.';
    }
  }
}

function updateMaxClipsGroupUI() {
  if (!els.maxClipsGroup) return;
  const btns = els.maxClipsGroup.querySelectorAll('[data-max-clips]');
  for (const btn of btns) {
    const active = (btn.dataset.maxClips || '') === state.selectedMaxClips;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  }
}

async function handleAnalyzeSubmit(e) {
  e.preventDefault();
  const sourceUrl = (els.sourceUrlInput?.value || '').trim();
  const customPrompt = (els.customPromptInput?.value || '').trim();
  const cookiesFromBrowser = (els.cookiesFromBrowserSelect?.value || '').trim();
  const customVocabulary = (els.customVocabularyInput?.value || '').trim();
  const rawMaxClips = (state.selectedMaxClips || '').trim();
  const maxClips = rawMaxClips ? Number.parseInt(rawMaxClips, 10) : null;
  const clipLengthPreset = (els.clipLengthSelect?.value || 'all').trim() || 'all';
  const defaultAspectRatio = state.createFormat || '9:16';
  const defaultPreset = (els.createCaptionStyleSelect?.value || 'spotlight').trim() || 'spotlight';
  const language = (els.createLanguageSelect?.value || '').trim();
  const genre = (els.createGenreSelect?.value || '').trim();
  const file = state.selectedFile;
  const audioFile = state.selectedAudioFile;

  if (!sourceUrl && !file) {
    showToast('Enter a YouTube URL or attach a local video file first.', 'error');
    return;
  }

  let startSec = null;
  let endSec = null;
  try {
    startSec = parseTimecodeToSeconds(els.analyzeStartInput?.value, 'Start Time');
    endSec = parseTimecodeToSeconds(els.analyzeEndInput?.value, 'End Time');
    if (endSec !== null && endSec <= 0) {
      throw new Error('End Time must be greater than 0.');
    }
    if (startSec !== null && endSec !== null && endSec <= startSec) {
      throw new Error('End Time must be greater than Start Time.');
    }
  } catch (err) {
    showToast(err.message || 'Invalid timeframe range.', 'error');
    return;
  }

  let fetchOptions;
  if (file || audioFile) {
    const formData = new FormData();
    if (sourceUrl) formData.append('source_url', sourceUrl);
    if (customPrompt) formData.append('custom_prompt', customPrompt);
    if (cookiesFromBrowser) formData.append('cookies_from_browser', cookiesFromBrowser);
    if (maxClips !== null && Number.isInteger(maxClips) && maxClips > 0) {
      formData.append('max_clips', String(maxClips));
    }
    if (startSec !== null) formData.append('analyze_start_sec', String(startSec));
    if (endSec !== null) formData.append('analyze_end_sec', String(endSec));
    if (customVocabulary) formData.append('custom_vocabulary', customVocabulary);
    formData.append('api_mode', state.apiMode || 'both');
    formData.append('clip_length_preset', clipLengthPreset);
    formData.append('default_aspect_ratio', defaultAspectRatio);
    formData.append('default_preset', defaultPreset);
    if (language) formData.append('language', language);
    if (genre) formData.append('genre', genre);
    formData.append('vision_curation_mode', state.selectedVisionMode || 'auto');
    formData.append('collection', state.activeCollection || 'default');
    if (file) formData.append('file', file);
    if (audioFile) formData.append('audio_file', audioFile);
    fetchOptions = { method: 'POST', body: formData };
  } else {
    const payload = {
      source_url: sourceUrl,
      api_mode: state.apiMode || 'both',
      clip_length_preset: clipLengthPreset,
      default_aspect_ratio: defaultAspectRatio,
      default_preset: defaultPreset,
      vision_curation_mode: state.selectedVisionMode || 'auto',
      collection: state.activeCollection || 'default',
    };
    if (language) payload.language = language;
    if (genre) payload.genre = genre;
    if (customPrompt) payload.custom_prompt = customPrompt;
    if (cookiesFromBrowser) payload.cookies_from_browser = cookiesFromBrowser;
    if (maxClips !== null && Number.isInteger(maxClips) && maxClips > 0) {
      payload.max_clips = maxClips;
    }
    if (startSec !== null) payload.analyze_start_sec = startSec;
    if (endSec !== null) payload.analyze_end_sec = endSec;
    if (customVocabulary) payload.custom_vocabulary = customVocabulary;
    fetchOptions = {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    };
  }

  setAnalyzeBusy(true);
  try {
    const res = await apiJson('/api/analyze', fetchOptions);
    const job = res?.job || {
      job_id: res?.job_id,
      status: res?.status || 'queued',
      stage: res?.stage || 'ingest',
      progress: res?.progress ?? 0,
      clips: [],
    };
    if (job.job_id) {
      closeIntakeModal();
      if (els.sourceUrlInput) els.sourceUrlInput.value = '';
      if (els.customPromptInput) els.customPromptInput.value = '';
      if (els.analyzeStartInput) els.analyzeStartInput.value = '';
      if (els.analyzeEndInput) els.analyzeEndInput.value = '';
      if (els.customVocabularyInput) els.customVocabularyInput.value = '';
      state.selectedMaxClips = '';
      updateMaxClipsGroupUI();
      setSelectedFile(null);
      setSelectedAudioFile(null);
      applyLoadedJob(job);
      setActiveView('pipeline');
      await fetchJobs().catch(() => {});
      showToast('Analysis started', 'success');
    }
  } catch (err) {
    setAnalyzeBusy(false);
    showToast(err.message || 'Analyze request failed', 'error');
  }
}

function updateBrandKitPreview() {
  if (!els.bkPrimaryColor || !els.bkHighlightColor) return;
  const primaryHex = els.bkPrimaryColor.value || '#ffffff';
  const highlightHex = els.bkHighlightColor.value || '#ffff00';

  if (els.bkPrimaryAss) els.bkPrimaryAss.textContent = hexToAssColor(primaryHex);
  if (els.bkHighlightAss) els.bkHighlightAss.textContent = hexToAssColor(highlightHex);

  const upper = els.bkUppercase ? els.bkUppercase.checked : true;
  const words = upper ? ['THIS', 'CHANGES', 'EVERYTHING'] : ['This', 'Changes', 'Everything'];
  const pillbox = els.bkBorderStyle && els.bkBorderStyle.value === '3';
  const fontSpec = resolveCssFontSpec(els.bkFontName?.value || 'Montserrat-Black');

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
    els.brandKitPreviewText.style.fontFamily = fontSpec.family;
    els.brandKitPreviewText.style.fontWeight = String(fontSpec.weight);
    els.brandKitPreviewText.style.backgroundColor = pillbox ? 'rgba(0,0,0,0.8)' : 'transparent';
    els.brandKitPreviewText.style.padding = pillbox ? '5px 12px' : '0';
    els.brandKitPreviewText.style.borderRadius = pillbox ? '6px' : '0';
  }
}

function openBrandKitModal() {
  if (!els.brandKitModal) return;
  const activeClip = getActiveClip();
  const existing = resolveKitByName(activeClip?.preset || 'spotlight');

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
  if (els.bkIntroClip) els.bkIntroClip.value = existing.intro_clip || '';
  if (els.bkOutroClip) els.bkOutroClip.value = existing.outro_clip || '';
  if (els.bkUppercase) els.bkUppercase.checked = existing.uppercase !== false;
  if (els.bkHookEnabled) els.bkHookEnabled.checked = existing.hook_banner_enabled !== false;

  updateBrandKitPreview();
  els.brandKitModal.classList.remove('hidden');
  els.bkName?.focus();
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
    intro_clip: (els.bkIntroClip?.value || '').trim() || null,
    outro_clip: (els.bkOutroClip?.value || '').trim() || null,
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

function openShortcutsModal() {
  if (els.shortcutsModal) els.shortcutsModal.classList.remove('hidden');
}

function closeShortcutsModal() {
  if (els.shortcutsModal) els.shortcutsModal.classList.add('hidden');
}

function closeAllModals() {
  closeIntakeModal();
  closeBrandKitModal();
  closeShortcutsModal();
}

function isAnyModalOpen() {
  return (
    (els.intakeModal && !els.intakeModal.classList.contains('hidden')) ||
    (els.brandKitModal && !els.brandKitModal.classList.contains('hidden')) ||
    (els.shortcutsModal && !els.shortcutsModal.classList.contains('hidden'))
  );
}

async function handleUploadSubmit(e) {
  e.preventDefault();
  const clip = getActiveClip();
  if (!clip || !state.activeJobId) return;

  const title = (els.publishTitleInput?.value || clip.title || 'My Short #Shorts').trim();
  const description = (els.clipDescriptionInput?.value || '').trim();
  const tags = parseHashtagsInput(els.clipHashtagsInput?.value || '').map((h) => h.replace(/^#/, ''));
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
    renderPublishGuard(clip);
    showToast('Short uploaded / scheduled to YouTube', 'success');
  } catch (err) {
    if (els.uploadModalAlert) {
      els.uploadModalAlert.textContent = err.message || 'YouTube upload failed';
      els.uploadModalAlert.classList.remove('hidden');
    }
  } finally {
    if (els.submitUploadBtn) {
      els.submitUploadBtn.disabled = !hasPlayableMp4(clip);
      els.submitUploadBtn.textContent = 'Upload / Schedule to YouTube';
    }
  }
}

/* ---------- Scrubbers & Keyboard Shortcuts ---------- */

function bindScrubberPointer(trackEl, onRatio) {
  if (!trackEl) return;
  let dragging = false;

  const emitFromEvent = (clientX) => {
    const rect = trackEl.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = clamp((clientX - rect.left) / rect.width, 0, 1);
    onRatio(ratio);
  };

  trackEl.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    dragging = true;
    trackEl.setPointerCapture?.(e.pointerId);
    emitFromEvent(e.clientX);
  });

  trackEl.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    emitFromEvent(e.clientX);
  });

  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    trackEl.releasePointerCapture?.(e.pointerId);
  };
  trackEl.addEventListener('pointerup', endDrag);
  trackEl.addEventListener('pointercancel', endDrag);
}

function findWordIndexAtSourceTime(sourceTime, words) {
  if (!Array.isArray(words) || !words.length) return null;
  for (let i = 0; i < words.length; i += 1) {
    if (sourceTime >= Number(words[i].start) && sourceTime <= Number(words[i].end)) {
      return i;
    }
  }
  let closestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < words.length; i += 1) {
    const mid = (Number(words[i].start) + Number(words[i].end)) / 2;
    const dist = Math.abs(mid - sourceTime);
    if (dist < bestDist) {
      bestDist = dist;
      closestIdx = i;
    }
  }
  return closestIdx;
}

function isEditableFocus(target) {
  if (!target) return false;
  if (target.isContentEditable) return true;
  const tag = String(target.tagName || '').toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
}

/* ---------- Event Wiring ---------- */

function bindEvents() {
  // Primary & workspace top-bar navigation (active job always stays loaded in memory)
  els.brandHomeBtn?.addEventListener('click', () => setActiveView('create'));
  els.navCreateBtn?.addEventListener('click', () => setActiveView('create'));
  els.navPipelineBtn?.addEventListener('click', () => setActiveView('pipeline'));
  els.navTemplatesBtn?.addEventListener('click', () => setActiveView('templates'));
  els.navClipsBtn?.addEventListener('click', () => setActiveView('clips'));
  els.navTranscriptBtn?.addEventListener('click', () => setActiveView('transcript'));
  els.navEditorBtn?.addEventListener('click', () => setActiveView('editor'));
  els.navExportBtn?.addEventListener('click', () => setActiveView('export'));
  els.navPublishBtn?.addEventListener('click', () => setActiveView('publish'));

  els.createReturnToJobBtn?.addEventListener('click', () => {
    setActiveView(getSortedClips().length > 0 ? 'clips' : 'transcript');
  });
  els.emptyGoTranscriptBtn?.addEventListener('click', () => setActiveView('transcript'));
  els.emptyGoCreateBtn?.addEventListener('click', () => setActiveView('create'));

  // 3-Way API Provider Mode selector
  els.apiModeGroup?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-api-mode]');
    if (!btn) return;
    setApiMode(btn.dataset.apiMode);
    const label = btn.querySelector('.api-mode-label')?.textContent || btn.dataset.apiMode;
    showToast(`API mode: ${label}`, 'info');
  });

  // Create screen Format selector (16:9 | 9:16 | 1:1)
  els.createFormatGroup?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-create-format]');
    if (!btn) return;
    state.createFormat = btn.dataset.createFormat || '9:16';
    updateCreateFormatGroupUI();
  });

  // Delete selected clips inside #storagePopover
  els.storageDeleteSelectedClipsBtn?.addEventListener('click', deleteSelectedClipsFromPopover);

  // Manual clip creation from transcript selection
  els.createClipFromSelectionBtn?.addEventListener('click', handleCreateManualClip);
  els.clearSelectionClipBtn?.addEventListener('click', clearTranscriptSelection);
  els.transcriptWords?.addEventListener('mouseup', () => {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || sel.rangeCount === 0) return;
    const isGlobal =
      !getActiveClip()?.translated_language &&
      !getActiveClip()?.custom_audio_path &&
      Array.isArray(state.job?.transcript?.words) &&
      state.job.transcript.words.length > 0;
    if (!isGlobal) return;
    const range = sel.getRangeAt(0);
    const selectedIndices = [];
    for (const wordEl of state.transcriptWordEls || []) {
      try {
        if (range.intersectsNode(wordEl)) {
          const idx = Number(wordEl.dataset.wordIdx);
          if (Number.isFinite(idx)) selectedIndices.push(idx);
        }
      } catch {
        // Ignore detached node errors
      }
    }
    if (selectedIndices.length > 0) {
      hideWordActionBar();
      const lo = Math.min(...selectedIndices);
      const hi = Math.max(...selectedIndices);
      applyTranscriptSelectionRange(lo, hi, state.job.transcript.words);
    }
  });

  // Export view Select All / None
  els.exportSelectAllBtn?.addEventListener('click', async () => {
    const clips = getSortedClips();
    for (const clip of clips) {
      if (!clip.selected) {
        clip.selected = true;
        await patchClip(clip.clip_id, { selected: true }, { silentSync: true });
      }
    }
    renderExportView();
    renderClipList();
  });
  els.exportClearSelectBtn?.addEventListener('click', async () => {
    const clips = getSortedClips();
    for (const clip of clips) {
      if (clip.selected) {
        clip.selected = false;
        await patchClip(clip.clip_id, { selected: false }, { silentSync: true });
      }
    }
    renderExportView();
    renderClipList();
  });

  // AI Clip Coach (Row 02 in Publish & SEO)
  els.suggestImprovementsBtn?.addEventListener('click', handleSuggestImprovements);

  // Project switcher & top bar
  els.jobSelect?.addEventListener('change', async () => {
    const nextId = els.jobSelect.value;
    if (!nextId) return;
    try {
      await fetchJob(nextId);
    } catch (err) {
      showToast(err.message || 'Could not load job', 'error');
    }
  });

  els.newVideoBtn?.addEventListener('click', openIntakeModal);
  els.closeIntakeModalBtn?.addEventListener('click', closeIntakeModal);
  els.cancelIntakeBtn?.addEventListener('click', closeIntakeModal);
  els.intakeModal?.addEventListener('click', (e) => {
    if (e.target === els.intakeModal) closeIntakeModal();
  });

  // Top-bar Storage Popover & Collections
  els.storagePopoverBtn?.addEventListener('click', async (e) => {
    e.stopPropagation();
    if (!els.storagePopover) return;
    const isHidden = els.storagePopover.classList.contains('hidden');
    els.storagePopover.classList.toggle('hidden', !isHidden);
    els.storagePopoverBtn.setAttribute('aria-expanded', isHidden ? 'true' : 'false');
    if (!isHidden) {
      state.storageConfirmAction = null;
      renderStorageConfirmBox();
    } else {
      await fetchStorage();
    }
  });
  els.storagePopover?.addEventListener('click', (e) => e.stopPropagation());
  document.addEventListener('click', () => {
    if (els.storagePopover && !els.storagePopover.classList.contains('hidden')) {
      els.storagePopover.classList.add('hidden');
      els.storagePopoverBtn?.setAttribute('aria-expanded', 'false');
      state.storageConfirmAction = null;
      renderStorageConfirmBox();
    }
  });
  els.storageCollectionSelect?.addEventListener('change', () => {
    const val = (els.storageCollectionSelect.value || 'default').trim();
    state.activeCollection = val || 'default';
    renderStoragePopover();
  });
  els.storageCreateCollectionForm?.addEventListener('submit', async (e) => {
    e.preventDefault();
    await createCollection(els.storageNewCollectionInput?.value || '');
  });
  els.storageDeleteCollectionBtn?.addEventListener('click', async () => {
    await deleteCollection(state.activeCollection);
  });
  els.storageClearRawBtn?.addEventListener('click', async () => {
    await clearRawStorage();
  });
  els.storagePurgeAllBtn?.addEventListener('click', () => {
    state.storageConfirmAction = 'purge_all';
    renderStorageConfirmBox();
  });
  els.storageConfirmCancelBtn?.addEventListener('click', () => {
    state.storageConfirmAction = null;
    renderStorageConfirmBox();
  });
  els.storageConfirmProceedBtn?.addEventListener('click', async () => {
    await purgeAllStorage();
  });

  // Intake mode tabs & Vision mode selector
  els.intakeModeTabs?.addEventListener('click', (e) => {
    const tab = e.target.closest('[data-intake-mode]');
    if (!tab) return;
    state.intakeMode = tab.dataset.intakeMode === 'custom_audio' ? 'custom_audio' : 'speech';
    updateIntakeModeUI();
  });
  els.visionModeGroup?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-vision-mode]');
    if (!btn) return;
    state.selectedVisionMode = btn.dataset.visionMode || 'auto';
    updateVisionModeUI();
  });

  // Audio Route Bar (Original | + Music | Replace Audio | Mix Voiceover)
  els.audioSourceModeGroup?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-audio-route]');
    if (!btn) return;
    const clip = getActiveClip();
    if (!clip) return;
    const route = btn.dataset.audioRoute;
    if (route === 'original') {
      if (clip.music_file) {
        await patchClip(clip.clip_id, { music_file: null });
      }
      if (clip.custom_audio_path) {
        await handleRemoveClipAudio();
      }
    } else if (route === 'music') {
      els.clipMusicSelect?.focus();
    } else if (route === 'replace' || route === 'mix') {
      if (!clip.custom_audio_path) {
        els.clipAudioFileInput?.click();
      } else if ((clip.custom_audio_mode || 'replace') !== route) {
        await patchClip(clip.clip_id, { custom_audio_mode: route });
      }
    }
  });

  // Dropzone & file picker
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
    setSelectedFile(els.fileInput.files?.[0] || null);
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

  els.analyzeAudioPickBtn?.addEventListener('click', () => {
    els.analyzeAudioInput?.click();
  });
  els.analyzeAudioInput?.addEventListener('change', () => {
    setSelectedAudioFile(els.analyzeAudioInput.files?.[0] || null);
  });
  els.clearAnalyzeAudioBtn?.addEventListener('click', () => {
    setSelectedAudioFile(null);
  });

  els.maxClipsGroup?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-max-clips]');
    if (!btn) return;
    state.selectedMaxClips = btn.dataset.maxClips || '';
    updateMaxClipsGroupUI();
  });

  els.analyzeForm?.addEventListener('submit', handleAnalyzeSubmit);

  // Batch select & export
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

  // Center underline sub-tabs
  els.centerTabs?.addEventListener('click', (e) => {
    const tabBtn = e.target.closest('[data-tab]');
    if (!tabBtn) return;
    setActiveTab(tabBtn.dataset.tab);
  });

  // Transcript mode, translation, & focus toggle
  els.transcriptModeGroup?.addEventListener('click', (e) => {
    const modeBtn = e.target.closest('[data-click-mode]');
    if (!modeBtn || modeBtn.disabled) return;
    state.transcriptMode = modeBtn.dataset.clickMode || 'seek';
    updateTranscriptModeUI();
  });

  els.translateLangSelect?.addEventListener('change', async () => {
    const targetLanguage = (els.translateLangSelect.value || '').trim();
    if (!targetLanguage) return;
    await handleTranslateClip(targetLanguage);
  });

  els.revertTranslationBtn?.addEventListener('click', handleRevertTranslation);

  els.toggleFullTranscriptBtn?.addEventListener('click', () => {
    state.showFullTranscript = !state.showFullTranscript;
    renderTranscript(getActiveClip());
  });

  // Title sync & patch (header input + publish input)
  const commitTitleChange = async (inputEl) => {
    const clipId = inputEl?.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    const nextTitle = inputEl.value.trim();
    if (els.clipTitleInput && els.clipTitleInput !== inputEl) els.clipTitleInput.value = nextTitle;
    if (els.publishTitleInput && els.publishTitleInput !== inputEl) els.publishTitleInput.value = nextTitle;
    await patchClip(clipId, { title: nextTitle });
  };
  els.clipTitleInput?.addEventListener('input', () => {
    if (els.publishTitleInput) els.publishTitleInput.value = els.clipTitleInput.value;
  });
  els.clipTitleInput?.addEventListener('change', () => commitTitleChange(els.clipTitleInput));
  els.publishTitleInput?.addEventListener('input', () => {
    if (els.clipTitleInput) els.clipTitleInput.value = els.publishTitleInput.value;
  });
  els.publishTitleInput?.addEventListener('change', () => commitTitleChange(els.publishTitleInput));

  // Hook banner live input + 250ms debounced persist
  els.clipHookBannerInput?.addEventListener('input', () => {
    renderLiveCaptionOverlay();
    const clipId = els.clipHookBannerInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    debouncedPatchClip(clipId, { hook_banner: els.clipHookBannerInput.value.trim() }, 'hook_banner', 250);
  });
  els.clipHookBannerInput?.addEventListener('change', async () => {
    const clipId = els.clipHookBannerInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    const prev = state.debouncedPatchTimers.get(`${clipId}:hook_banner`);
    if (prev) {
      window.clearTimeout(prev);
      state.debouncedPatchTimers.delete(`${clipId}:hook_banner`);
    }
    await patchClip(clipId, { hook_banner: els.clipHookBannerInput.value.trim() });
  });

  // SEO fields
  els.clipDescriptionInput?.addEventListener('change', async () => {
    const clipId = els.clipDescriptionInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    await patchClip(clipId, { description: els.clipDescriptionInput.value.trim() });
  });

  els.clipHashtagsInput?.addEventListener('change', async () => {
    const clipId = els.clipHashtagsInput.dataset.clipId || getActiveClip()?.clip_id;
    if (!clipId) return;
    const tags = parseHashtagsInput(els.clipHashtagsInput.value);
    els.clipHashtagsInput.value = tags.join(' ');
    await patchClip(clipId, { hashtags: tags });
  });

  els.copyCaptionTagsBtn?.addEventListener('click', async () => {
    const title = (els.publishTitleInput?.value || els.clipTitleInput?.value || '').trim();
    const desc = (els.clipDescriptionInput?.value || '').trim();
    const tags = (els.clipHashtagsInput?.value || '').trim();
    const text = [title, desc, tags].filter(Boolean).join('\n\n');
    if (!text) return;

    let copied = false;
    try {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) {
      try {
        const helper = document.createElement('textarea');
        helper.value = text;
        helper.setAttribute('readonly', '');
        helper.style.position = 'fixed';
        helper.style.opacity = '0';
        document.body.appendChild(helper);
        helper.select();
        copied = document.execCommand('copy');
        document.body.removeChild(helper);
      } catch {
        copied = false;
      }
    }

    if (copied) {
      if (state.copyFeedbackTimer) window.clearTimeout(state.copyFeedbackTimer);
      els.copyCaptionTagsBtn.textContent = 'Copied';
      state.copyFeedbackTimer = window.setTimeout(() => {
        state.copyFeedbackTimer = null;
        if (els.copyCaptionTagsBtn) {
          els.copyCaptionTagsBtn.textContent = 'Copy Caption + Hashtags';
        }
      }, 1800);
      showToast('Copied caption & hashtags to clipboard', 'success');
    } else {
      showToast('Clipboard copy unavailable', 'error');
    }
  });

  els.extractCoverBtn?.addEventListener('click', handleExtractCover);
  els.generateHooksBtn?.addEventListener('click', handleGenerateHookVariants);

  // Aspect ratio & export quality pills
  els.aspectRatioGroup?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-aspect-ratio]');
    if (!btn) return;
    const clip = getActiveClip();
    if (!clip) return;
    const ratio = btn.dataset.aspectRatio;
    if (!ratio || (clip.aspect_ratio || '9:16') === ratio) return;
    await patchClip(clip.clip_id, { aspect_ratio: ratio });
  });

  els.exportQualityGroup?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-export-quality]');
    if (!btn) return;
    const clip = getActiveClip();
    if (!clip) return;
    const quality = btn.dataset.exportQuality;
    if (!quality || (clip.export_quality || '1080p30') === quality) return;
    await patchClip(clip.clip_id, { export_quality: quality });
  });

  // Reframe layout cards & retention background controls
  els.layoutModeGroup?.addEventListener('click', async (e) => {
    const card = e.target.closest('.layout-card');
    if (!card) return;
    const clip = getActiveClip();
    if (!clip) return;
    const mode = card.dataset.layout;
    if (!mode || clip.layout_mode === mode) return;
    await patchClip(clip.clip_id, { layout_mode: mode });
  });

  els.uploadBackgroundBtn?.addEventListener('click', () => {
    els.backgroundFileInput?.click();
  });
  els.backgroundFileInput?.addEventListener('change', () => {
    const file = els.backgroundFileInput.files?.[0] || null;
    if (file) handleBackgroundUpload(file);
  });
  els.retentionBgSelect?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    const nextBg = (els.retentionBgSelect.value || '').trim() || null;
    if ((clip.retention_background || null) === nextBg) return;
    await patchClip(clip.clip_id, { retention_background: nextBg });
  });

  // Pipeline switches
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
  els.togglePunchZoom?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { punch_zoom_enabled: els.togglePunchZoom.checked });
  });
  els.toggleProfanityBleep?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { profanity_bleep_enabled: els.toggleProfanityBleep.checked });
  });
  els.toggleMicroSfx?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { micro_sfx_enabled: els.toggleMicroSfx.checked });
  });
  els.toggleColorPolish?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { color_polish_enabled: els.toggleColorPolish.checked });
  });
  els.toggleProgressBar?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { progress_bar_enabled: els.toggleProgressBar.checked });
  });
  els.toggleSeamlessLoop?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await patchClip(clip.clip_id, { seamless_loop_enabled: els.toggleSeamlessLoop.checked });
  });

  // Background Music controls
  els.uploadMusicBtn?.addEventListener('click', () => {
    els.musicFileInput?.click();
  });
  els.musicFileInput?.addEventListener('change', () => {
    const file = els.musicFileInput.files?.[0] || null;
    if (file) handleMusicUpload(file);
  });
  els.clipMusicSelect?.addEventListener('change', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    const nextFile = (els.clipMusicSelect.value || '').trim() || null;
    if ((clip.music_file || null) === nextFile) return;
    await patchClip(clip.clip_id, { music_file: nextFile });
  });
  els.clipMusicVolumeInput?.addEventListener('input', () => {
    const pct = clamp(Number(els.clipMusicVolumeInput.value || 0), 0, 50);
    if (els.clipMusicVolumeReadout) {
      els.clipMusicVolumeReadout.textContent = `${Math.round(pct)}%`;
    }
    const clip = getActiveClip();
    if (!clip) return;
    const targetClipId = clip.clip_id;
    const nextVolume = Number((pct / 100).toFixed(2));
    if (state.musicVolumeTimer) window.clearTimeout(state.musicVolumeTimer);
    state.musicVolumeTimer = window.setTimeout(async () => {
      state.musicVolumeTimer = null;
      await patchClip(targetClipId, { music_volume: nextVolume });
    }, 250);
  });
  els.clipMusicVolumeInput?.addEventListener('change', async () => {
    if (state.musicVolumeTimer) {
      window.clearTimeout(state.musicVolumeTimer);
      state.musicVolumeTimer = null;
    }
    const clip = getActiveClip();
    if (!clip) return;
    const pct = clamp(Number(els.clipMusicVolumeInput.value || 0), 0, 50);
    if (els.clipMusicVolumeReadout) {
      els.clipMusicVolumeReadout.textContent = `${Math.round(pct)}%`;
    }
    const nextVolume = Number((pct / 100).toFixed(2));
    if (Math.abs(Number(clip.music_volume ?? 0.22) - nextVolume) < 0.001) return;
    await patchClip(clip.clip_id, { music_volume: nextVolume });
  });

  // Imported Clip Audio & Subtitles controls
  els.importClipAudioBtn?.addEventListener('click', () => {
    els.clipAudioFileInput?.click();
  });
  els.clipAudioFileInput?.addEventListener('change', () => {
    const file = els.clipAudioFileInput.files?.[0] || null;
    if (file) handleClipAudioUpload(file);
  });
  els.removeClipAudioBtn?.addEventListener('click', handleRemoveClipAudio);
  els.customAudioModeGroup?.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-custom-audio-mode]');
    if (!btn) return;
    const clip = getActiveClip();
    if (!clip || !clip.custom_audio_path || state.isImportingClipAudio) return;
    const nextMode = btn.dataset.customAudioMode === 'mix' ? 'mix' : 'replace';
    if ((clip.custom_audio_mode || 'replace') === nextMode) return;
    await patchClip(clip.clip_id, { custom_audio_mode: nextMode });
  });
  els.customAudioVolume?.addEventListener('input', () => {
    const pct = clamp(Number(els.customAudioVolume.value || 0), 0, 200);
    if (els.customAudioVolumeReadout) {
      els.customAudioVolumeReadout.textContent = `${Math.round(pct)}%`;
    }
    const clip = getActiveClip();
    if (!clip) return;
    const targetClipId = clip.clip_id;
    const nextVolume = Number((pct / 100).toFixed(2));
    if (els.livePreviewAudio && isLivePreviewAudioActive(clip)) {
      els.livePreviewAudio.volume = clamp(nextVolume, 0, 1);
    }
    if (state.customAudioVolumeTimer) window.clearTimeout(state.customAudioVolumeTimer);
    state.customAudioVolumeTimer = window.setTimeout(async () => {
      state.customAudioVolumeTimer = null;
      await patchClip(targetClipId, { custom_audio_volume: nextVolume });
    }, 250);
  });
  els.customAudioVolume?.addEventListener('change', async () => {
    if (state.customAudioVolumeTimer) {
      window.clearTimeout(state.customAudioVolumeTimer);
      state.customAudioVolumeTimer = null;
    }
    const clip = getActiveClip();
    if (!clip || !clip.custom_audio_path) return;
    const pct = clamp(Number(els.customAudioVolume.value || 0), 0, 200);
    if (els.customAudioVolumeReadout) {
      els.customAudioVolumeReadout.textContent = `${Math.round(pct)}%`;
    }
    const nextVolume = Number((pct / 100).toFixed(2));
    if (els.livePreviewAudio && isLivePreviewAudioActive(clip)) {
      els.livePreviewAudio.volume = clamp(nextVolume, 0, 1);
    }
    if (Math.abs(Number(clip.custom_audio_volume ?? 1.0) - nextVolume) < 0.001) return;
    await patchClip(clip.clip_id, { custom_audio_volume: nextVolume });
  });

  // YouTube schedule auto-private when publishAt set
  els.uploadPublishAtInput?.addEventListener('change', () => {
    if ((els.uploadPublishAtInput.value || '').trim() && els.uploadPrivacySelect) {
      els.uploadPrivacySelect.value = 'private';
    }
  });
  els.uploadForm?.addEventListener('submit', handleUploadSubmit);

  // Stage top micro-bar controls
  els.safeZoneToggleBtn?.addEventListener('click', () => {
    state.safeZoneVisible = !state.safeZoneVisible;
    renderStage();
  });

  els.stageModeSwitch?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-stage-mode]');
    if (!btn || btn.disabled) return;
    const nextMode = btn.dataset.stageMode;
    if (nextMode !== 'live' && nextMode !== 'rendered') return;
    pauseStage();
    state.stagePreviewMode = nextMode;
    state.stagePreviewManual = true;
    renderStage();
  });

  // Video element events
  els.clipVideo?.addEventListener('loadedmetadata', () => {
    const clip = getActiveClip();
    if (
      clip &&
      isVideoElementVisible() &&
      Number.isFinite(els.clipVideo.duration) &&
      els.clipVideo.duration > 0
    ) {
      const desired = isUsingRawLiveVideo()
        ? Math.max(0, state.playheadSourceTime - Number(clip.start ?? 0))
        : state.playheadOutTime;
      if (desired > 0) {
        els.clipVideo.currentTime = clamp(desired, 0, els.clipVideo.duration);
      }
    }
    updateTransportProgressUI();
  });
  els.clipVideo?.addEventListener('timeupdate', () => {
    if (!isVideoElementVisible()) return;
    const clip = getActiveClip();
    if (!clip) return;
    const map = buildTimelineMap(getEffectiveKeeps(clip));
    const mediaTime = Number(els.clipVideo.currentTime || 0);
    if (isUsingRawLiveVideo()) {
      state.playheadSourceTime = Number(clip.start ?? 0) + mediaTime;
      state.playheadOutTime = clampSourceToOutput(state.playheadSourceTime, map);
    } else {
      state.playheadOutTime = mediaTime;
      state.playheadSourceTime = unmapOutputToSource(state.playheadOutTime, map);
    }
    updateTransportProgressUI();
    updateTimelinePlayheadUI();
    updateTranscriptSpokenHighlight();
    renderLiveCaptionOverlay();
  });
  els.clipVideo?.addEventListener('pause', () => {
    if (els.clipVideo.paused && !isLivePreviewAudioActive(getActiveClip())) {
      stopClockLoop();
    }
  });
  els.clipVideo?.addEventListener('ended', () => {
    const clip = getActiveClip();
    if (
      clip &&
      state.isPlaying &&
      state.stagePreviewMode === 'live' &&
      state.playheadOutTime < getStageDuration(clip) - 0.1
    ) {
      return;
    }
    pauseStage();
  });
  els.clipVideo?.addEventListener('error', () => {
    if (!els.clipVideo?.getAttribute('src')) return;
    if (state.stagePreviewMode === 'live') {
      const clip = getActiveClip();
      if (clip && state.activeJobId) {
        state.rawVideoUnavailableKeys.add(`${state.activeJobId}:${clip.clip_id}`);
      }
      els.clipVideo.classList.add('hidden');
      if (els.liveStageBackdrop) els.liveStageBackdrop.classList.remove('has-video');
      if (els.liveBackdropCenter) els.liveBackdropCenter.classList.remove('hidden');
      if (els.liveRawNotice) els.liveRawNotice.classList.remove('hidden');
      if (els.liveOverlayLayer) els.liveOverlayLayer.classList.add('hidden');
      return;
    }
    showToast('Unable to stream clip MP4 preview', 'error');
  });

  els.livePreviewAudio?.addEventListener('loadedmetadata', () => {
    const clip = getActiveClip();
    if (!clip || !isLivePreviewAudioActive(clip)) return;
    syncLivePreviewAudioSettings(clip);
    if (
      Number.isFinite(els.livePreviewAudio.duration) &&
      els.livePreviewAudio.duration > 0 &&
      state.playheadOutTime > 0
    ) {
      els.livePreviewAudio.currentTime = clamp(
        state.playheadOutTime,
        0,
        els.livePreviewAudio.duration
      );
    }
  });
  els.livePreviewAudio?.addEventListener('ended', () => {
    const clip = getActiveClip();
    if (
      clip &&
      state.isPlaying &&
      (isVideoElementVisible() || state.playheadOutTime < getStageDuration(clip) - 0.1)
    ) {
      return;
    }
    pauseStage();
  });

  // Transport controls
  els.playPauseBtn?.addEventListener('click', togglePlayPause);
  els.seekBack5Btn?.addEventListener('click', () => seekByDelta(-5));
  els.seekFwd5Btn?.addEventListener('click', () => seekByDelta(5));
  els.playbackSpeedBtn?.addEventListener('click', () => {
    const nextIdx = (PLAYBACK_RATES.indexOf(state.playbackRate) + 1) % PLAYBACK_RATES.length;
    state.playbackRate = PLAYBACK_RATES[nextIdx];
    if (els.clipVideo) els.clipVideo.playbackRate = state.playbackRate;
    if (els.livePreviewAudio) els.livePreviewAudio.playbackRate = state.playbackRate;
    updateTransportButtonsUI();
  });
  els.muteBtn?.addEventListener('click', () => {
    state.isMuted = !state.isMuted;
    const clip = getActiveClip();
    if (els.clipVideo) {
      els.clipVideo.muted = Boolean(state.isMuted || shouldMuteDraftVideoForCustomAudio(clip));
    }
    if (els.livePreviewAudio) els.livePreviewAudio.muted = state.isMuted;
    updateTransportButtonsUI();
  });

  // Scrubbers: stage progress & 56px bottom mini timeline
  bindScrubberPointer(els.stageScrubTrack, (ratio) => {
    const clip = getActiveClip();
    if (!clip) return;
    const dur = Math.max(0.1, getStageDuration(clip));
    seekToOutputTime(ratio * dur);
  });

  bindScrubberPointer(els.miniTimelineTrack, (ratio) => {
    const clip = getActiveClip();
    if (!clip) return;
    const bounds = getMiniTimelineBounds(clip);
    const srcTime = bounds.start + ratio * (bounds.end - bounds.start);
    seekToSourceTime(srcTime);
  });

  // Draggable left/right waveform trim bracket handles -> snap to word index
  const bindTrimHandle = (handleEl, edge) => {
    if (!handleEl || !els.miniTimelineTrack) return;
    let dragging = false;
    let previewIdx = null;
    const move = (clientX) => {
      const clip = getActiveClip();
      if (!clip) return;
      const words = Array.isArray(state.job?.transcript?.words) ? state.job.transcript.words : [];
      if (!words.length) return;
      const rect = els.miniTimelineTrack.getBoundingClientRect();
      const ratio = clamp((clientX - rect.left) / Math.max(1, rect.width), 0, 1);
      const bounds = getMiniTimelineBounds(clip);
      const targetTime = bounds.start + ratio * (bounds.end - bounds.start);
      let nearestIdx = 0;
      let bestDist = Infinity;
      for (let i = 0; i < words.length; i += 1) {
        const refT = edge === 'start' ? Number(words[i].start ?? 0) : Number(words[i].end ?? 0);
        const d = Math.abs(refT - targetTime);
        if (d < bestDist) {
          bestDist = d;
          nearestIdx = i;
        }
      }
      previewIdx = nearestIdx;
      const pct = clamp(
        (((edge === 'start' ? words[nearestIdx].start : words[nearestIdx].end) - bounds.start) /
          Math.max(0.1, bounds.end - bounds.start)) *
          100,
        0,
        100
      );
      handleEl.style.left = `${pct.toFixed(3)}%`;
    };
    handleEl.addEventListener('pointerdown', (e) => {
      e.stopPropagation();
      e.preventDefault();
      dragging = true;
      previewIdx = null;
      handleEl.setPointerCapture?.(e.pointerId);
      move(e.clientX);
    });
    handleEl.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      move(e.clientX);
    });
    const finish = async (e) => {
      if (!dragging) return;
      dragging = false;
      handleEl.releasePointerCapture?.(e.pointerId);
      const clip = getActiveClip();
      if (!clip || previewIdx === null) return;
      const words = Array.isArray(state.job?.transcript?.words) ? state.job.transcript.words : [];
      const curBounds = resolveWordBounds(clip, words);
      if (curBounds.startIdx === null || curBounds.endIdx === null) return;
      const nextStart = edge === 'start' ? Math.min(previewIdx, curBounds.endIdx) : curBounds.startIdx;
      const nextEnd = edge === 'end' ? Math.max(previewIdx, curBounds.startIdx) : curBounds.endIdx;
      if (nextStart === curBounds.startIdx && nextEnd === curBounds.endIdx) return;
      await patchClip(clip.clip_id, { start_word_idx: nextStart, end_word_idx: nextEnd });
    };
    handleEl.addEventListener('pointerup', finish);
    handleEl.addEventListener('pointercancel', finish);
  };
  bindTrimHandle(els.miniTimelineBoundStart, 'start');
  bindTrimHandle(els.miniTimelineBoundEnd, 'end');

  // Floating contextual word action bar
  els.wordActionBar?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-word-action]');
    if (!btn) return;
    e.stopPropagation();
    applyWordAction(btn.dataset.wordAction);
  });
  document.addEventListener('click', (e) => {
    if (
      els.wordActionBar &&
      !els.wordActionBar.classList.contains('hidden') &&
      !els.wordActionBar.contains(e.target) &&
      !e.target.closest('.t-word')
    ) {
      hideWordActionBar();
    }
  });

  // Stage Action Row
  els.renderOneBtn?.addEventListener('click', async () => {
    const clip = getActiveClip();
    if (!clip) return;
    await triggerRender([clip.clip_id]);
  });

  els.goToScheduleBtn?.addEventListener('click', () => {
    setActiveTab('publish');
    els.uploadPrivacySelect?.focus();
  });

  // Brand Kit Modal
  els.openBrandKitBtn?.addEventListener('click', openBrandKitModal);
  els.customizePresetLinkBtn?.addEventListener('click', openBrandKitModal);
  els.closeBrandKitModalBtn?.addEventListener('click', closeBrandKitModal);
  els.cancelBrandKitBtn?.addEventListener('click', closeBrandKitModal);
  els.brandKitModal?.addEventListener('click', (e) => {
    if (e.target === els.brandKitModal) closeBrandKitModal();
  });
  els.brandKitForm?.addEventListener('submit', handleBrandKitSubmit);
  els.bkFontName?.addEventListener('change', updateBrandKitPreview);
  els.bkPrimaryColor?.addEventListener('input', updateBrandKitPreview);
  els.bkHighlightColor?.addEventListener('input', updateBrandKitPreview);
  els.bkUppercase?.addEventListener('change', updateBrandKitPreview);
  els.bkBorderStyle?.addEventListener('change', updateBrandKitPreview);

  // Shortcuts Modal
  els.openShortcutsBtn?.addEventListener('click', openShortcutsModal);
  els.closeShortcutsModalBtn?.addEventListener('click', closeShortcutsModal);
  els.shortcutsModal?.addEventListener('click', (e) => {
    if (e.target === els.shortcutsModal) closeShortcutsModal();
  });

  // Global Keyboard Shortcuts
  window.addEventListener('keydown', async (e) => {
    if (e.key === 'Escape') {
      hideWordActionBar();
      if (isAnyModalOpen()) {
        closeAllModals();
      }
      return;
    }

    if (isEditableFocus(e.target) || isEditableFocus(document.activeElement)) {
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) {
      return;
    }

    if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
      e.preventDefault();
      if (els.shortcutsModal?.classList.contains('hidden')) openShortcutsModal();
      else closeShortcutsModal();
      return;
    }

    if (isAnyModalOpen()) return;
    const clip = getActiveClip();
    if (!clip || !state.job) return;

    const lower = e.key.toLowerCase();
    if (e.code === 'Space' || e.key === ' ') {
      e.preventDefault();
      togglePlayPause();
    } else if (lower === 'j') {
      e.preventDefault();
      seekByDelta(-2);
    } else if (lower === 'k') {
      e.preventDefault();
      pauseStage();
    } else if (lower === 'l') {
      e.preventDefault();
      seekByDelta(2);
    } else if (lower === 's') {
      e.preventDefault();
      state.safeZoneVisible = !state.safeZoneVisible;
      renderStage();
    } else if (e.key === '[' || e.key === ']') {
      if (clip.translated_language) return;
      const isCustomAudio = Boolean(clip.custom_audio_path);
      const words = isCustomAudio
        ? (Array.isArray(clip.words) ? clip.words : [])
        : (Array.isArray(state.job?.transcript?.words) ? state.job.transcript.words : []);
      if (!words.length) return;
      e.preventDefault();
      const idx = findWordIndexAtSourceTime(state.playheadSourceTime, words);
      if (idx === null) return;
      const { startIdx, endIdx } = isCustomAudio
        ? { startIdx: 0, endIdx: words.length - 1 }
        : resolveWordBounds(clip, words);
      if (startIdx === null || endIdx === null) return;
      if (e.key === '[') {
        const nextStart = idx <= endIdx ? idx : endIdx;
        if (nextStart !== startIdx) {
          await patchClip(clip.clip_id, { start_word_idx: nextStart, end_word_idx: endIdx });
        }
      } else {
        const nextEnd = idx >= startIdx ? idx : startIdx;
        if (nextEnd !== endIdx) {
          await patchClip(clip.clip_id, { start_word_idx: startIdx, end_word_idx: nextEnd });
        }
      }
    }
  });

  window.addEventListener('beforeunload', () => {
    stopClockLoop();
    closeJobEvents();
    if (state.saveStateTimer) window.clearTimeout(state.saveStateTimer);
    if (state.musicVolumeTimer) window.clearTimeout(state.musicVolumeTimer);
    if (state.customAudioVolumeTimer) window.clearTimeout(state.customAudioVolumeTimer);
    if (state.copyFeedbackTimer) window.clearTimeout(state.copyFeedbackTimer);
    for (const timerId of state.debouncedPatchTimers.values()) {
      window.clearTimeout(timerId);
    }
    state.debouncedPatchTimers.clear();
  });
}

/* ---------- Bootstrap ---------- */

async function bootstrap() {
  cacheElements();
  loadSavedApiMode();
  bindEvents();
  renderApiModeControls();
  updateCreateFormatGroupUI();
  populateCreateDropdowns();
  updateIntakeModeUI();
  updateVisionModeUI();

  await Promise.all([
    fetchConfig(),
    fetchUiSchema(),
    fetchStorage(),
    fetchBrandKits(),
    fetchMusicTracks(),
    fetchBackgrounds(),
  ]);

  try {
    const jobs = await fetchJobs();
    const params = new URLSearchParams(window.location.search);
    const requestedJobId = params.get('job_id');
    const targetJobId = requestedJobId || (jobs.length > 0 ? jobs[0].job_id : null);

    if (targetJobId) {
      await fetchJob(targetJobId);
      if (requestedJobId) {
        setActiveView(getSortedClips().length > 0 ? 'clips' : 'transcript');
      } else {
        setActiveView('create');
      }
    } else {
      setActiveView('create');
      renderPipelineStatus();
      renderWorkspace();
    }
  } catch (err) {
    setActiveView('create');
    renderPipelineStatus();
    renderWorkspace();
    showToast(err.message || 'Failed to initialize studio', 'error');
  }
}

document.addEventListener('DOMContentLoaded', bootstrap);
