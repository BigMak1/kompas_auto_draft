import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

const STORAGE_KEY = 'kompas_auto_draft_api_key';
const FEATURED_IDS = ['KF0031', 'KF0030', 'KF0107', 'KF0012'];

const dom = {
  brandHomeBtn: document.getElementById('brand-home-btn'),
  sessionPanel: document.getElementById('session-panel'),
  userBadge: document.getElementById('user-badge'),
  quotaBadge: document.getElementById('quota-badge'),
  logoutBtn: document.getElementById('logout-btn'),
  apikeyPanel: document.getElementById('apikey-panel'),
  apiKeyInput: document.getElementById('api-key-input'),
  toggleKeyBtn: document.getElementById('toggle-key-btn'),
  connectBtn: document.getElementById('connect-btn'),
  authStatus: document.getElementById('auth-status'),

  viewUpload: document.getElementById('view-upload'),
  viewRunning: document.getElementById('view-running'),
  viewResult: document.getElementById('view-result'),

  resumeResultBar: document.getElementById('resume-result-bar'),
  resumeResultLabel: document.getElementById('resume-result-label'),
  resumeResultBtn: document.getElementById('resume-result-btn'),

  form: document.getElementById('draft-form'),
  fileInput: document.getElementById('file-input'),
  dropZone: document.getElementById('drop-zone'),
  dropEmpty: document.getElementById('drop-empty'),
  pickFileBtn: document.getElementById('pick-file-btn'),
  dropSelected: document.getElementById('drop-selected'),
  uploadPreviewImg: document.getElementById('upload-preview-img'),
  fileMeta: document.getElementById('file-meta'),
  uploadZoomBtn: document.getElementById('upload-zoom-btn'),
  replaceFileBtn: document.getElementById('replace-file-btn'),
  samplesSelect: document.getElementById('samples-select'),
  featuredSamples: document.getElementById('featured-samples'),
  submitBtn: document.getElementById('submit-btn'),
  uploadError: document.getElementById('upload-error'),
  orientationInput: document.getElementById('orientation-input'),

  runningPreviewImg: document.getElementById('running-preview-img'),
  runningTitle: document.getElementById('running-title'),
  timerBadge: document.getElementById('timer-badge'),
  statusMessage: document.getElementById('status-message'),
  progress: document.getElementById('job-progress'),
  runningStageHint: document.getElementById('running-stage-hint'),
  cancelPollBtn: document.getElementById('cancel-poll-btn'),

  newDrawingBtn: document.getElementById('new-drawing-btn'),
  resultTitle: document.getElementById('result-title'),
  resultSpecs: document.getElementById('result-specs'),
  downloadsBar: document.getElementById('downloads-bar'),
  toggleDimsBtn: document.getElementById('toggle-dims-btn'),
  toggleDimsLabel: document.getElementById('toggle-dims-label'),
  dimsWarnDot: document.getElementById('dims-warn-dot'),
  filesMenu: document.getElementById('files-menu'),

  comparePane: document.getElementById('compare-pane'),
  compareFullscreenBtn: document.getElementById('compare-fullscreen-btn'),
  closeCompareBtn: document.getElementById('close-compare-btn'),
  compareImg: document.getElementById('compare-img'),

  viewerWrap: document.getElementById('viewer-canvas-wrap'),
  viewerPlaceholder: document.getElementById('viewer-placeholder'),
  toggleEdgesBtn: document.getElementById('toggle-edges-btn'),
  toggleWireBtn: document.getElementById('toggle-wire-btn'),
  thumbCompareBtn: document.getElementById('thumb-compare-btn'),
  thumbImg: document.getElementById('thumb-img'),
  thumbLabel: document.getElementById('thumb-label'),

  dimsDrawer: document.getElementById('dims-drawer'),
  attentionBadge: document.getElementById('attention-badge'),
  closeDimsBtn: document.getElementById('close-dims-btn'),
  manualChecksWrap: document.getElementById('manual-checks-wrap'),
  notesWrap: document.getElementById('notes-wrap'),
  dimsList: document.getElementById('dims-list'),

  drawingDialog: document.getElementById('drawing-dialog'),
  dialogTitle: document.getElementById('dialog-title'),
  dialogImage: document.getElementById('dialog-image'),
  closeDialogBtn: document.getElementById('close-dialog-btn'),
};

const state = {
  apiKey: sessionStorage.getItem(STORAGE_KEY) || '',
  samples: [],
  selectedPairId: null,
  selectedLabel: '',
  currentView: 'upload',
  currentJob: null,
  activePollToken: 0,
  timerInterval: null,
  jobStartedAt: 0,
  previewUrl: null,
  showEdges: true,
  wireframe: false,
  viewer: null,
};

function authHeaders() {
  return state.apiKey ? { 'X-API-Key': state.apiKey } : {};
}

function clearElement(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

function setAuthHint(text, cls) {
  dom.authStatus.textContent = text;
  dom.authStatus.className = `auth-hint ${cls || ''}`.trim();
}

function showUploadError(message) {
  if (!message) {
    dom.uploadError.hidden = true;
    dom.uploadError.textContent = '';
    return;
  }
  dom.uploadError.textContent = message;
  dom.uploadError.hidden = false;
}

function resizeViewer() {
  if (state.viewer && typeof state.viewer.resize === 'function') {
    state.viewer.resize();
  }
}

function transitionDOM(updateFn) {
  const prefersMotion = window.matchMedia('(prefers-reduced-motion: no-preference)').matches;
  if (typeof document.startViewTransition === 'function' && prefersMotion) {
    document.startViewTransition(updateFn);
  } else {
    updateFn();
  }
}

function showView(step) {
  state.currentView = step;
  transitionDOM(() => {
    dom.viewUpload.hidden = step !== 'upload';
    dom.viewRunning.hidden = step !== 'running';
    dom.viewResult.hidden = step !== 'result';
    const hasCompleted = Boolean(state.currentJob && state.currentJob.status === 'succeeded');
    dom.resumeResultBar.hidden = !(step === 'upload' && hasCompleted);
  });
  if (step === 'result') {
    requestAnimationFrame(() => resizeViewer());
  }
}

function setPreviewFile(file, metaText, titleText) {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = URL.createObjectURL(file);
  state.selectedLabel = titleText || file.name;

  dom.uploadPreviewImg.src = state.previewUrl;
  dom.runningPreviewImg.src = state.previewUrl;
  dom.runningPreviewImg.hidden = false;
  dom.compareImg.src = state.previewUrl;
  dom.thumbImg.src = state.previewUrl;
  dom.thumbCompareBtn.hidden = false;
  dom.dialogImage.src = state.previewUrl;
  dom.dialogTitle.textContent = `Исходный чертёж · ${state.selectedLabel}`;

  dom.fileMeta.textContent = metaText;
  dom.dropEmpty.hidden = true;
  dom.dropSelected.hidden = false;
  showUploadError('');
}

function syncActiveSampleUI(pairId) {
  dom.samplesSelect.value = pairId || '';
  for (const chip of dom.featuredSamples.querySelectorAll('.sample-chip')) {
    chip.classList.toggle('is-active', chip.dataset.pairId === pairId);
  }
}

function initViewer() {
  if (state.viewer) return state.viewer;
  try {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    const initW = dom.viewerWrap.clientWidth || 720;
    const initH = dom.viewerWrap.clientHeight || 500;
    renderer.setSize(initW, initH);
    dom.viewerWrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, initW / initH, 0.1, 5000);
    camera.up.set(0, 0, 1);
    camera.position.set(140, -140, 110);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    scene.add(new THREE.AmbientLight(0xffffff, 0.8));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.0);
    keyLight.position.set(160, -180, 240);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xe2e8f0, 0.55);
    fillLight.position.set(-160, 140, 90);
    scene.add(fillLight);

    const grid = new THREE.GridHelper(240, 24, 0xa1a1aa, 0xd4d4d8);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);

    const modelGroup = new THREE.Group();
    scene.add(modelGroup);

    const resize = () => {
      const w = dom.viewerWrap.clientWidth;
      const h = dom.viewerWrap.clientHeight;
      if (w > 0 && h > 0) {
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    };
    const observer = new ResizeObserver(resize);
    observer.observe(dom.viewerWrap);

    let rafId = 0;
    const tick = () => {
      rafId = requestAnimationFrame(tick);
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    state.viewer = {
      renderer,
      scene,
      camera,
      controls,
      modelGroup,
      mesh: null,
      edges: null,
      center: new THREE.Vector3(0, 0, 0),
      radius: 60,
      resize,
      rafId,
    };
    return state.viewer;
  } catch (err) {
    dom.viewerPlaceholder.hidden = false;
    dom.viewerPlaceholder.style.display = 'grid';
    dom.viewerPlaceholder.textContent = `WebGL недоступен в браузере: ${err.message}. Файлы STEP и STL доступны для скачивания.`;
    return null;
  }
}

function setCameraView(preset) {
  const v = state.viewer;
  for (const btn of document.querySelectorAll('.viewer-hud button[data-view]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.view === preset));
  }
  if (!v) return;
  const d = Math.max(v.radius * 2.55, 40);
  const c = v.center;
  if (preset === 'front') {
    v.camera.position.set(c.x, c.y - d, c.z);
  } else if (preset === 'top') {
    v.camera.position.set(c.x, c.y - 0.01 * d, c.z + d);
  } else {
    v.camera.position.set(c.x + d * 0.72, c.y - d * 0.72, c.z + d * 0.58);
  }
  v.controls.target.copy(c);
  v.controls.update();
}

function renderStlBuffer(arrayBuffer) {
  const v = initViewer();
  if (!v) return;

  while (v.modelGroup.children.length > 0) {
    const child = v.modelGroup.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }

  const loader = new STLLoader();
  const geometry = loader.parse(arrayBuffer);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();

  const material = new THREE.MeshStandardMaterial({
    color: 0x6b8cae,
    metalness: 0.24,
    roughness: 0.42,
    wireframe: state.wireframe,
  });
  const mesh = new THREE.Mesh(geometry, material);
  v.modelGroup.add(mesh);

  const edgeGeom = new THREE.EdgesGeometry(geometry, 25);
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x18181b, transparent: true, opacity: 0.55 });
  const edges = new THREE.LineSegments(edgeGeom, edgeMat);
  edges.visible = state.showEdges;
  v.modelGroup.add(edges);

  v.mesh = mesh;
  v.edges = edges;

  const box = geometry.boundingBox;
  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  box.getCenter(center);
  box.getSize(size);
  v.center.copy(center);
  v.radius = Math.max(size.length() * 0.5, 10);
  v.camera.near = Math.max(0.1, v.radius / 200);
  v.camera.far = Math.max(5000, v.radius * 30);
  v.camera.updateProjectionMatrix();

  dom.viewerPlaceholder.hidden = true;
  dom.viewerPlaceholder.style.display = 'none';
  v.resize();
  setCameraView('iso');
}

function formatVolume(volumeMm3) {
  if (!volumeMm3 || Number.isNaN(Number(volumeMm3))) return '';
  const mm3 = Number(volumeMm3);
  if (mm3 >= 1000) {
    return `${(mm3 / 1000).toFixed(1)} см³`;
  }
  return `${mm3.toFixed(1)} мм³`;
}

function updateResultBar(job) {
  const cad = job.cad || {};
  const timings = job.timings_ms || {};
  const parts = [];

  if (cad.bounds_mm) {
    const ext = [0, 1, 2].map((i) => (cad.bounds_mm[1][i] - cad.bounds_mm[0][i]).toFixed(1));
    parts.push(`${ext[0]} × ${ext[1]} × ${ext[2]} мм`);
  }
  const volText = formatVolume(cad.volume_mm3);
  if (volText) parts.push(volText);
  if (timings.total_ms) {
    parts.push(`${(timings.total_ms / 1000).toFixed(1)} с`);
  }

  const label = state.selectedLabel || job.pair_id || job.job_id;
  dom.resultTitle.textContent = label;
  dom.resultSpecs.textContent = parts.join(' · ') || '—';
  if (cad.volume_mm3) {
    dom.resultSpecs.title = `Объём: ${Number(cad.volume_mm3).toFixed(1)} мм³`;
  }
  dom.resumeResultLabel.textContent = `Готова модель: ${label}`;

  const available = job.artifacts || {};
  for (const btn of dom.downloadsBar.querySelectorAll('button[data-artifact]')) {
    btn.disabled = !available[btn.dataset.artifact];
  }
}

function renderCard(card) {
  const checks = card.manual_checks || [];
  const dims = card.dimensions || [];

  dom.toggleDimsLabel.textContent = `Размеры (${dims.length})`;
  dom.dimsWarnDot.hidden = checks.length === 0;

  dom.attentionBadge.textContent =
    checks.length > 0 ? `Требует проверки: ${checks.length}` : 'Замечаний не выявлено';
  dom.attentionBadge.className = `attention-line ${checks.length > 0 ? 'is-warn' : 'is-ok'}`;

  clearElement(dom.manualChecksWrap);
  dom.manualChecksWrap.hidden = false;
  if (checks.length === 0) {
    const okDiv = document.createElement('div');
    okDiv.className = 'check-item is-ok';
    okDiv.textContent = 'Неоднозначностей в размерах не выявлено. Выполните контрольную сверку габаритов в КОМПАС-3D.';
    dom.manualChecksWrap.appendChild(okDiv);
  } else {
    for (const item of checks) {
      const div = document.createElement('div');
      div.className = 'check-item';
      const title = document.createElement('p');
      title.className = 'check-item-title';
      title.textContent = item.source_id ? `${item.source_id} · проверка` : 'Требует проверки';
      const reason = document.createElement('p');
      reason.textContent = item.reason;
      div.append(title, reason);
      if (item.recommended_action) {
        const rec = document.createElement('p');
        rec.textContent = item.recommended_action;
        div.append(rec);
      }
      dom.manualChecksWrap.appendChild(div);
    }
  }

  clearElement(dom.notesWrap);
  const hasNotes = Boolean((card.coordinates && card.coordinates.origin) || (card.general_notes && card.general_notes.length));
  dom.notesWrap.hidden = !hasNotes;
  if (card.coordinates && card.coordinates.origin) {
    const line = document.createElement('div');
    const strong = document.createElement('strong');
    strong.textContent = 'База осей: ';
    const span = document.createElement('span');
    span.textContent = `${card.coordinates.origin} (${card.coordinates.axis_z})`;
    line.append(strong, span);
    dom.notesWrap.appendChild(line);
  }
  if (card.general_notes && card.general_notes.length > 0) {
    const line = document.createElement('div');
    const strong = document.createElement('strong');
    strong.textContent = 'Примечания: ';
    const span = document.createElement('span');
    span.textContent = card.general_notes.map((n) => n.raw).join('; ');
    line.append(strong, span);
    dom.notesWrap.appendChild(line);
  }

  clearElement(dom.dimsList);
  for (const dim of dims) {
    const li = document.createElement('li');
    const needsCheck =
      (dim.reading_status && dim.reading_status !== 'exact' && dim.reading_status !== 'read') ||
      (dim.binding_status && dim.binding_status === 'unresolved');
    li.className = `dim-row${needsCheck ? ' is-attention' : ''}`;

    const nameSpan = document.createElement('span');
    nameSpan.className = 'dim-name';
    nameSpan.textContent = dim.name || dim.id;

    const valSpan = document.createElement('span');
    valSpan.className = 'dim-val';
    if (dim.raw) {
      valSpan.textContent = dim.raw;
    } else if (dim.value !== null && dim.value !== undefined) {
      valSpan.textContent = `${dim.value}${dim.unit ? ` ${dim.unit}` : ''}`;
    } else {
      valSpan.textContent = '—';
    }

    li.append(nameSpan, valSpan);
    dom.dimsList.appendChild(li);
  }
}

function renderQuota(quota) {
  if (!quota) {
    dom.quotaBadge.textContent = '';
    return;
  }
  if (quota.unlimited) {
    dom.quotaBadge.textContent = 'Без лимита';
    dom.quotaBadge.className = 'meta-quota';
    return;
  }
  dom.quotaBadge.textContent = `Расчётов сегодня: ${quota.remaining} / ${quota.limit}`;
  dom.quotaBadge.className = quota.remaining > 0 ? 'meta-quota' : 'meta-quota is-warn';
}

async function refreshAuthStatus() {
  try {
    const resp = await fetch('/api/v1/auth/me', {
      headers: authHeaders(),
      credentials: 'same-origin',
    });
    if (resp.status === 401) {
      dom.sessionPanel.hidden = true;
      dom.apikeyPanel.hidden = false;
      setAuthHint('Требуется ключ', 'is-error');
      return false;
    }
    if (!resp.ok) return false;

    const info = await resp.json();
    if (info.auth_method === 'session') {
      dom.apikeyPanel.hidden = true;
      dom.sessionPanel.hidden = false;
      dom.userBadge.textContent = info.username;
      dom.logoutBtn.hidden = false;
      renderQuota(info.openai_quota);
    } else if (info.auth_method === 'open') {
      dom.apikeyPanel.hidden = true;
      dom.sessionPanel.hidden = false;
      dom.userBadge.textContent = 'Локальный режим';
      dom.logoutBtn.hidden = true;
      renderQuota(info.openai_quota);
    } else {
      dom.sessionPanel.hidden = true;
      dom.apikeyPanel.hidden = false;
      setAuthHint('Подключено', 'is-ok');
    }
    return true;
  } catch {
    return false;
  }
}

function renderSamplesUI(items) {
  state.samples = items;
  clearElement(dom.samplesSelect);
  clearElement(dom.featuredSamples);

  const placeholderOpt = document.createElement('option');
  placeholderOpt.value = '';
  placeholderOpt.textContent = `Все чертежи (${items.length})…`;
  dom.samplesSelect.appendChild(placeholderOpt);

  for (const item of items) {
    const opt = document.createElement('option');
    opt.value = item.pair_id;
    opt.textContent = `${item.pair_id} · ${item.name}`;
    dom.samplesSelect.appendChild(opt);
  }

  const byId = new Map(items.map((item) => [item.pair_id, item]));
  const featured = [];
  for (const id of FEATURED_IDS) {
    if (byId.has(id)) featured.push(byId.get(id));
  }
  for (const item of items) {
    if (featured.length >= 4) break;
    if (!featured.includes(item)) featured.push(item);
  }

  for (const item of featured) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'sample-chip';
    btn.dataset.pairId = item.pair_id;
    btn.textContent = `${item.pair_id} · ${item.name}`;
    btn.addEventListener('click', () => loadSample(item));
    dom.featuredSamples.appendChild(btn);
  }
}

async function fetchSamples() {
  try {
    const resp = await fetch('/api/v1/samples', {
      headers: authHeaders(),
      credentials: 'same-origin',
    });
    if (resp.status === 401) {
      setAuthHint('Неверный ключ', 'is-error');
      return false;
    }
    if (!resp.ok) return false;
    const payload = await resp.json();
    renderSamplesUI(payload.items || []);
    return true;
  } catch {
    return false;
  }
}

async function loadSample(item) {
  showUploadError('');
  const resp = await fetch(`/api/v1/samples/${encodeURIComponent(item.pair_id)}/png`, {
    headers: authHeaders(),
    credentials: 'same-origin',
  });
  if (!resp.ok) {
    showUploadError(`Не удалось загрузить пример ${item.pair_id} (HTTP ${resp.status}).`);
    return;
  }
  const blob = await resp.blob();
  const file = new File([blob], `${item.pair_id}.png`, { type: 'image/png' });
  const dt = new DataTransfer();
  dt.items.add(file);
  dom.fileInput.files = dt.files;

  state.selectedPairId = item.pair_id;
  dom.orientationInput.value = item.orientation || '';
  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  setPreviewFile(file, `${item.pair_id}.png · ${sizeKb} КБ · ${item.name}`, `${item.pair_id} · ${item.name}`);
  syncActiveSampleUI(item.pair_id);
}

function startTimer() {
  stopTimer();
  state.jobStartedAt = performance.now();
  dom.timerBadge.textContent = '0.0 с';
  state.timerInterval = setInterval(() => {
    const elapsed = (performance.now() - state.jobStartedAt) / 1000;
    dom.timerBadge.textContent = `${elapsed.toFixed(1)} с`;
  }, 150);
}

function stopTimer(finalTotalMs) {
  if (state.timerInterval) {
    clearInterval(state.timerInterval);
    state.timerInterval = null;
  }
  if (typeof finalTotalMs === 'number') {
    dom.timerBadge.textContent = `${(finalTotalMs / 1000).toFixed(1)} с`;
  }
}

async function loadFinishedArtifacts(job) {
  const [stlResp, cardResp] = await Promise.all([
    fetch(job.artifacts['model.stl'], { headers: authHeaders(), credentials: 'same-origin' }),
    fetch(job.artifacts['card.json'], { headers: authHeaders(), credentials: 'same-origin' }),
  ]);
  if (cardResp.ok) {
    const card = await cardResp.json();
    renderCard(card);
  }
  if (stlResp.ok) {
    const buf = await stlResp.arrayBuffer();
    renderStlBuffer(buf);
  }
}

async function pollJob(jobId, pollToken) {
  const progressByStatus = {
    queued: 14,
    reading_passport: 42,
    building_recipe: 72,
    compiling_cad: 90,
    succeeded: 100,
    failed: 100,
  };
  const labelsByStatus = {
    queued: 'Подготовка и проверка чертежа…',
    reading_passport: 'Чтение размеров и видов чертежа…',
    building_recipe: 'Построение геометрической модели…',
    compiling_cad: 'Экспорт твердотельной модели STEP и STL…',
  };
  const stageByStatus = {
    queued: 'Этап 1 из 3 · Подготовка',
    reading_passport: 'Этап 1 из 3 · Чтение чертежа',
    building_recipe: 'Этап 2 из 3 · Расчёт геометрии',
    compiling_cad: 'Этап 3 из 3 · Сборка STEP и STL',
  };

  while (pollToken === state.activePollToken) {
    const resp = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`, {
      headers: authHeaders(),
      credentials: 'same-origin',
    });
    if (pollToken !== state.activePollToken) return;
    if (!resp.ok) {
      throw new Error(`Ошибка проверки статуса (HTTP ${resp.status})`);
    }
    const job = await resp.json();
    state.currentJob = job;
    dom.progress.value = progressByStatus[job.status] ?? 25;

    if (job.status === 'succeeded') {
      stopTimer((job.timings_ms || {}).total_ms);
      updateResultBar(job);
      showView('result');
      await loadFinishedArtifacts(job);
      await refreshAuthStatus();
      return;
    }
    if (job.status === 'failed') {
      stopTimer((job.timings_ms || {}).total_ms);
      await refreshAuthStatus();
      const errMsg = (job.error && (job.error.summary || job.error.message)) || 'Не удалось построить 3D-модель';
      showView('upload');
      showUploadError(errMsg);
      return;
    }
    dom.statusMessage.textContent = labelsByStatus[job.status] || 'Выполняется построение…';
    dom.runningStageHint.textContent = stageByStatus[job.status] || 'Обработка…';
    await new Promise((resolve) => setTimeout(resolve, 900));
  }
}

function setDimsDrawer(open) {
  dom.dimsDrawer.hidden = !open;
  dom.toggleDimsBtn.setAttribute('aria-expanded', String(open));
  requestAnimationFrame(() => resizeViewer());
}

function setComparePane(open) {
  dom.comparePane.hidden = !open;
  dom.thumbLabel.textContent = open ? 'Скрыть чертёж' : 'Чертёж · сравнить';
  requestAnimationFrame(() => resizeViewer());
}

function openDrawingDialog() {
  if (typeof dom.drawingDialog.showModal === 'function') {
    dom.drawingDialog.showModal();
  }
}

// События шапки и авторизации
dom.brandHomeBtn.addEventListener('click', () => {
  if (state.currentView === 'result') {
    showView('upload');
  }
});

dom.resumeResultBtn.addEventListener('click', () => {
  if (state.currentJob && state.currentJob.status === 'succeeded') {
    showView('result');
  }
});

dom.toggleKeyBtn.addEventListener('click', () => {
  const showing = dom.apiKeyInput.type === 'text';
  dom.apiKeyInput.type = showing ? 'password' : 'text';
  dom.toggleKeyBtn.setAttribute('aria-pressed', String(!showing));
  dom.toggleKeyBtn.textContent = showing ? 'Показать' : 'Скрыть';
});

dom.connectBtn.addEventListener('click', async () => {
  state.apiKey = dom.apiKeyInput.value.trim();
  if (state.apiKey) {
    sessionStorage.setItem(STORAGE_KEY, state.apiKey);
  } else {
    sessionStorage.removeItem(STORAGE_KEY);
  }
  const ok = await refreshAuthStatus();
  if (ok) {
    await fetchSamples();
  }
});

dom.logoutBtn.addEventListener('click', async () => {
  await fetch('/api/v1/auth/logout', { method: 'POST', credentials: 'same-origin' });
  window.location.assign('/login');
});

// Выбор файла и drag-and-drop
dom.pickFileBtn.addEventListener('click', () => dom.fileInput.click());
dom.replaceFileBtn.addEventListener('click', () => dom.fileInput.click());

dom.fileInput.addEventListener('change', () => {
  const file = dom.fileInput.files && dom.fileInput.files[0];
  if (!file) return;
  state.selectedPairId = null;
  syncActiveSampleUI('');
  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  setPreviewFile(file, `${file.name} · ${sizeKb} КБ`, file.name);
});

dom.dropZone.addEventListener('dragover', (event) => {
  event.preventDefault();
  dom.dropZone.classList.add('is-dragover');
});

dom.dropZone.addEventListener('dragleave', () => {
  dom.dropZone.classList.remove('is-dragover');
});

dom.dropZone.addEventListener('drop', (event) => {
  event.preventDefault();
  dom.dropZone.classList.remove('is-dragover');
  const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  dom.fileInput.files = dt.files;
  state.selectedPairId = null;
  syncActiveSampleUI('');
  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  setPreviewFile(file, `${file.name} · ${sizeKb} КБ`, file.name);
});

dom.samplesSelect.addEventListener('change', () => {
  const id = dom.samplesSelect.value;
  if (!id) return;
  const found = state.samples.find((item) => item.pair_id === id);
  if (found) loadSample(found);
});

// Просмотр чертежа и боковые шторки
dom.uploadZoomBtn.addEventListener('click', openDrawingDialog);
dom.compareFullscreenBtn.addEventListener('click', openDrawingDialog);
dom.closeDialogBtn.addEventListener('click', () => dom.drawingDialog.close());
dom.drawingDialog.addEventListener('click', (event) => {
  if (event.target === dom.drawingDialog) dom.drawingDialog.close();
});

dom.toggleDimsBtn.addEventListener('click', () => setDimsDrawer(dom.dimsDrawer.hidden));
dom.closeDimsBtn.addEventListener('click', () => setDimsDrawer(false));

dom.thumbCompareBtn.addEventListener('click', () => setComparePane(dom.comparePane.hidden));
dom.closeCompareBtn.addEventListener('click', () => setComparePane(false));

dom.newDrawingBtn.addEventListener('click', () => {
  dom.filesMenu.open = false;
  showView('upload');
});

dom.cancelPollBtn.addEventListener('click', () => {
  state.activePollToken += 1;
  stopTimer();
  dom.submitBtn.disabled = false;
  showView('upload');
});

// Закрытие выпадающего меню «Файлы» по клику снаружи и Esc
document.addEventListener('click', (event) => {
  if (dom.filesMenu.open && !dom.filesMenu.contains(event.target)) {
    dom.filesMenu.open = false;
  }
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && dom.filesMenu.open) {
    dom.filesMenu.open = false;
  }
});

// Управление камерой и отображением 3D
for (const btn of document.querySelectorAll('.viewer-hud button[data-view]')) {
  btn.addEventListener('click', () => setCameraView(btn.dataset.view));
}

dom.toggleEdgesBtn.addEventListener('click', () => {
  state.showEdges = !state.showEdges;
  dom.toggleEdgesBtn.setAttribute('aria-pressed', String(state.showEdges));
  if (state.viewer && state.viewer.edges) {
    state.viewer.edges.visible = state.showEdges;
  }
});

dom.toggleWireBtn.addEventListener('click', () => {
  state.wireframe = !state.wireframe;
  dom.toggleWireBtn.setAttribute('aria-pressed', String(state.wireframe));
  if (state.viewer && state.viewer.mesh) {
    state.viewer.mesh.material.wireframe = state.wireframe;
  }
});

// Скачивание артефактов
for (const btn of dom.downloadsBar.querySelectorAll('button[data-artifact]')) {
  btn.addEventListener('click', async () => {
    const job = state.currentJob;
    const artifact = btn.dataset.artifact;
    dom.filesMenu.open = false;
    if (!job || !job.artifacts || !job.artifacts[artifact]) return;
    const resp = await fetch(job.artifacts[artifact], {
      headers: authHeaders(),
      credentials: 'same-origin',
    });
    if (!resp.ok) return;
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const prefix = job.pair_id || job.job_id;
    link.download = artifact.startsWith('model.')
      ? `${prefix}.${artifact.split('.')[1]}`
      : `${prefix}_${artifact}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  });
}

// Отправка формы на построение
dom.form.addEventListener('submit', async (event) => {
  event.preventDefault();
  showUploadError('');

  const file = dom.fileInput.files && dom.fileInput.files[0];
  if (!file) {
    showUploadError('Выберите PNG-файл чертежа или один из готовых примеров.');
    dom.pickFileBtn.focus();
    return;
  }

  const formData = new FormData();
  formData.append('file', file);
  const modeInput = dom.form.querySelector('input[name="vlm_mode"]:checked');
  if (modeInput) {
    formData.append('vlm_mode', modeInput.value);
  }
  const orientation = dom.orientationInput.value.trim();
  if (orientation) {
    formData.append('orientation', orientation);
  }
  if (state.selectedPairId) {
    formData.append('pair_id', state.selectedPairId);
  }

  state.activePollToken += 1;
  const pollToken = state.activePollToken;
  dom.submitBtn.disabled = true;
  dom.runningTitle.textContent = state.selectedLabel || file.name;
  dom.statusMessage.textContent = 'Отправка и проверка чертежа…';
  dom.runningStageHint.textContent = 'Этап 1 из 3 · Подготовка';
  dom.progress.removeAttribute('value');
  setDimsDrawer(false);
  setComparePane(false);
  showView('running');
  startTimer();

  try {
    const submitResp = await fetch('/api/v1/jobs', {
      method: 'POST',
      headers: authHeaders(),
      credentials: 'same-origin',
      body: formData,
    });
    const body = await submitResp.json().catch(() => ({}));
    if (pollToken !== state.activePollToken) return;
    if (!submitResp.ok) {
      stopTimer();
      dom.progress.value = 0;
      const detail = body.detail
        ? body.detail.message || JSON.stringify(body.detail)
        : `HTTP ${submitResp.status}`;
      showView('upload');
      showUploadError(detail);
      return;
    }
    await pollJob(body.job_id, pollToken);
  } catch (err) {
    if (pollToken !== state.activePollToken) return;
    stopTimer();
    dom.progress.value = 0;
    showView('upload');
    showUploadError(`Сбой соединения с сервером: ${err.message}`);
  } finally {
    if (pollToken === state.activePollToken) {
      dom.submitBtn.disabled = false;
    }
  }
});

// Инициализация
if (state.apiKey) {
  dom.apiKeyInput.value = state.apiKey;
}
(async () => {
  const ok = await refreshAuthStatus();
  if (ok) {
    await fetchSamples();
  }
})();
