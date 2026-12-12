import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';

const STORAGE_KEY = 'kompas_auto_draft_api_key';

const dom = {
  sessionPanel: document.getElementById('session-panel'),
  userBadge: document.getElementById('user-badge'),
  quotaBadge: document.getElementById('quota-badge'),
  logoutBtn: document.getElementById('logout-btn'),
  apikeyPanel: document.getElementById('apikey-panel'),
  apiKeyInput: document.getElementById('api-key-input'),
  toggleKeyBtn: document.getElementById('toggle-key-btn'),
  connectBtn: document.getElementById('connect-btn'),
  authStatus: document.getElementById('auth-status'),
  form: document.getElementById('draft-form'),
  samplesList: document.getElementById('samples-list'),
  samplesHint: document.getElementById('samples-hint'),
  dropZone: document.getElementById('drop-zone'),
  fileInput: document.getElementById('file-input'),
  fileMeta: document.getElementById('file-meta'),
  previewWrap: document.getElementById('preview-wrap'),
  drawingPreview: document.getElementById('drawing-preview'),
  zoomDrawingBtn: document.getElementById('zoom-drawing-btn'),
  drawingDialog: document.getElementById('drawing-dialog'),
  dialogImage: document.getElementById('dialog-image'),
  closeDialogBtn: document.getElementById('close-dialog-btn'),
  orientationInput: document.getElementById('orientation-input'),
  submitBtn: document.getElementById('submit-btn'),
  progress: document.getElementById('job-progress'),
  timerBadge: document.getElementById('timer-badge'),
  statusMessage: document.getElementById('status-message'),
  stageGate: document.getElementById('stage-gate'),
  stagePassport: document.getElementById('stage-passport'),
  stageRecipe: document.getElementById('stage-recipe'),
  stageCad: document.getElementById('stage-cad'),
  viewerWrap: document.getElementById('viewer-canvas-wrap'),
  viewerPlaceholder: document.getElementById('viewer-placeholder'),
  toggleEdgesBtn: document.getElementById('toggle-edges-btn'),
  toggleWireBtn: document.getElementById('toggle-wire-btn'),
  mVolume: document.getElementById('m-volume'),
  mBounds: document.getElementById('m-bounds'),
  mOps: document.getElementById('m-ops'),
  mTokens: document.getElementById('m-tokens'),
  mTime: document.getElementById('m-time'),
  downloadsBar: document.getElementById('downloads-bar'),
  attentionBadge: document.getElementById('attention-badge'),
  manualChecksWrap: document.getElementById('manual-checks-wrap'),
  notesWrap: document.getElementById('notes-wrap'),
  dimsRegion: document.getElementById('dims-region'),
  dimsTbody: document.getElementById('dims-tbody'),
};

const state = {
  apiKey: sessionStorage.getItem(STORAGE_KEY) || '',
  selectedPairId: null,
  currentJob: null,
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

function setAuthPill(text, cls) {
  dom.authStatus.textContent = text;
  dom.authStatus.className = `pill ${cls}`;
}

function clearElement(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

function setPreviewFile(file, labelText) {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.previewUrl = URL.createObjectURL(file);
  dom.drawingPreview.src = state.previewUrl;
  dom.dialogImage.src = state.previewUrl;
  dom.previewWrap.hidden = false;
  dom.fileMeta.textContent = labelText;
}

function setStages(activeStatus) {
  const map = {
    idle: ['idle', 'idle', 'idle', 'idle'],
    queued: ['done', 'idle', 'idle', 'idle'],
    reading_passport: ['done', 'active', 'idle', 'idle'],
    building_recipe: ['done', 'done', 'active', 'idle'],
    compiling_cad: ['done', 'done', 'done', 'active'],
    succeeded: ['done', 'done', 'done', 'done'],
    failed: ['done', 'error', 'error', 'error'],
  };
  const states = map[activeStatus] || map.idle;
  dom.stageGate.dataset.state = states[0];
  dom.stagePassport.dataset.state = states[1];
  dom.stageRecipe.dataset.state = states[2];
  dom.stageCad.dataset.state = states[3];
}

function initViewer() {
  if (state.viewer) return state.viewer;
  try {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(dom.viewerWrap.clientWidth || 640, dom.viewerWrap.clientHeight || 420);
    dom.viewerWrap.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(
      40,
      (dom.viewerWrap.clientWidth || 640) / (dom.viewerWrap.clientHeight || 420),
      0.1,
      5000
    );
    camera.up.set(0, 0, 1);
    camera.position.set(140, -140, 110);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    scene.add(new THREE.AmbientLight(0xffffff, 0.75));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.05);
    keyLight.position.set(160, -180, 240);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.55);
    fillLight.position.set(-160, 140, 80);
    scene.add(fillLight);

    const grid = new THREE.GridHelper(240, 24, 0x64748b, 0xcbd5e1);
    grid.rotation.x = Math.PI / 2;
    scene.add(grid);
    scene.add(new THREE.AxesHelper(45));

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
      rafId,
    };
    return state.viewer;
  } catch (err) {
    dom.viewerPlaceholder.textContent = `WebGL недоступен в браузере: ${err.message}. Файлы STEP/STL доступны для скачивания.`;
    return null;
  }
}

function setCameraView(preset) {
  const v = state.viewer;
  if (!v) return;
  const d = Math.max(v.radius * 2.5, 40);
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
    color: 0x38bdf8,
    metalness: 0.22,
    roughness: 0.36,
    wireframe: state.wireframe,
  });
  const mesh = new THREE.Mesh(geometry, material);
  v.modelGroup.add(mesh);

  const edgeGeom = new THREE.EdgesGeometry(geometry, 25);
  const edgeMat = new THREE.LineBasicMaterial({ color: 0x0f172a, transparent: true, opacity: 0.65 });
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
  setCameraView('iso');
}

function renderCard(card) {
  const checks = card.manual_checks || [];
  dom.attentionBadge.textContent = checks.length > 0
    ? `Требует проверки: ${checks.length}`
    : 'Замечаний не выявлено';
  dom.attentionBadge.className = `pill ${checks.length > 0 ? 'pill-warn' : 'pill-ok'}`;

  clearElement(dom.manualChecksWrap);
  dom.manualChecksWrap.hidden = false;
  if (checks.length === 0) {
    const okDiv = document.createElement('div');
    okDiv.className = 'check-item is-ok';
    okDiv.textContent = 'Явных 2.5D-упрощений или неоднозначностей в паспорте не найдено. Выполните контрольную сверку габаритов в КОМПАС-3D.';
    dom.manualChecksWrap.appendChild(okDiv);
  } else {
    for (const item of checks) {
      const div = document.createElement('div');
      div.className = 'check-item';
      const title = document.createElement('strong');
      title.textContent = `[${item.category}] ${item.source_id}: `;
      const reason = document.createElement('span');
      reason.textContent = item.reason;
      const action = document.createElement('p');
      action.className = 'check-action';
      action.textContent = `Рекомендация: ${item.recommended_action}`;
      div.append(title, reason, action);
      dom.manualChecksWrap.appendChild(div);
    }
  }

  clearElement(dom.notesWrap);
  dom.notesWrap.hidden = false;
  const coordP = document.createElement('div');
  const coordLabel = document.createElement('strong');
  coordLabel.textContent = 'Система координат: ';
  const coordVal = document.createElement('span');
  coordVal.textContent = `${card.coordinates.origin} (${card.coordinates.axis_z})`;
  coordP.append(coordLabel, coordVal);
  dom.notesWrap.appendChild(coordP);

  if (card.general_notes && card.general_notes.length > 0) {
    const notesTitle = document.createElement('div');
    notesTitle.style.marginTop = '0.35rem';
    const strong = document.createElement('strong');
    strong.textContent = 'Технические требования: ';
    const text = document.createElement('span');
    text.textContent = card.general_notes.map((n) => n.raw).join('; ');
    notesTitle.append(strong, text);
    dom.notesWrap.appendChild(notesTitle);
  }

  clearElement(dom.dimsTbody);
  const dims = card.dimensions || [];
  dom.dimsRegion.hidden = dims.length === 0;
  for (const dim of dims) {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.textContent = dim.id;
    tr.appendChild(th);

    const cells = [
      dim.name,
      dim.raw || '—',
      dim.value === null || dim.value === undefined ? '—' : String(dim.value),
      dim.unit || '—',
      dim.reading_status,
      dim.binding_status,
    ];
    for (const val of cells) {
      const td = document.createElement('td');
      td.textContent = val;
      tr.appendChild(td);
    }
    dom.dimsTbody.appendChild(tr);
  }
}

function updateResultMetrics(job) {
  const cad = job.cad || {};
  const timings = job.timings_ms || {};
  const usage = job.usage || {};
  const bounds = cad.bounds_mm || [[0, 0, 0], [0, 0, 0]];
  const ext = [0, 1, 2].map((i) => (bounds[1][i] - bounds[0][i]).toFixed(1));

  dom.mVolume.textContent = cad.volume_mm3 ? `${Number(cad.volume_mm3).toFixed(1)} мм³` : '—';
  dom.mBounds.textContent = cad.bounds_mm ? `${ext[0]} × ${ext[1]} × ${ext[2]} мм` : '—';
  dom.mOps.textContent = cad.operations ? `${cad.operations} шагов` : '—';
  dom.mTokens.textContent = usage.output_tokens !== undefined
    ? `${usage.input_tokens} / ${usage.output_tokens}`
    : '0 / 0';
  const cadSec = timings.cad_ms ? (timings.cad_ms / 1000).toFixed(1) : '—';
  const totSec = timings.total_ms ? (timings.total_ms / 1000).toFixed(1) : '—';
  dom.mTime.textContent = `${cadSec} с / ${totSec} с`;

  const available = job.artifacts || {};
  for (const btn of dom.downloadsBar.querySelectorAll('button[data-artifact]')) {
    const name = btn.dataset.artifact;
    btn.disabled = !available[name];
  }
}

function renderQuotaBadge(quota) {
  if (!quota) return;
  if (quota.unlimited) {
    dom.quotaBadge.textContent = 'OpenAI: безлимит';
    dom.quotaBadge.className = 'pill pill-neutral';
    return;
  }
  const rem = quota.remaining;
  const lim = quota.limit;
  dom.quotaBadge.textContent = `OpenAI сегодня: ${rem} / ${lim}`;
  dom.quotaBadge.className = rem > 0 ? 'pill pill-neutral' : 'pill pill-warn';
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
      setAuthPill('Требуется ключ', 'pill-err');
      dom.samplesHint.textContent = 'Введите X-API-Key сверху и нажмите «Подключить»';
      return false;
    }
    if (!resp.ok) {
      return false;
    }
    const info = await resp.json();
    if (info.auth_method === 'session') {
      dom.apikeyPanel.hidden = true;
      dom.sessionPanel.hidden = false;
      dom.userBadge.textContent = `Вход: ${info.username}`;
      dom.logoutBtn.hidden = false;
      renderQuotaBadge(info.openai_quota);
    } else if (info.auth_method === 'open') {
      dom.apikeyPanel.hidden = true;
      dom.sessionPanel.hidden = false;
      dom.userBadge.textContent = `Локальный режим (${info.vlm_mode})`;
      dom.logoutBtn.hidden = true;
      renderQuotaBadge(info.openai_quota);
    } else {
      dom.sessionPanel.hidden = true;
      dom.apikeyPanel.hidden = false;
      setAuthPill(`Подключено (${info.vlm_mode})`, 'pill-ok');
    }
    return true;
  } catch {
    return false;
  }
}

async function fetchSamples() {
  clearElement(dom.samplesList);
  try {
    const resp = await fetch('/api/v1/samples', {
      headers: authHeaders(),
      credentials: 'same-origin',
    });
    if (resp.status === 401) {
      setAuthPill('Неверный или пустой ключ', 'pill-err');
      dom.samplesHint.textContent = 'Введите X-API-Key сверху и нажмите «Подключить»';
      return false;
    }
    if (!resp.ok) {
      setAuthPill(`Ошибка ${resp.status}`, 'pill-err');
      return false;
    }
    const payload = await resp.json();
    if (!dom.apikeyPanel.hidden) {
      setAuthPill(`Подключено (${payload.default_vlm_mode})`, 'pill-ok');
    }
    dom.samplesHint.textContent = `${payload.items.length} деталей доступно`;

    for (const item of payload.items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `sample-chip ${item.split === 'val' ? 'is-val' : ''}`;
      btn.textContent = `${item.pair_id} (${item.split})`;
      btn.title = item.name;
      btn.addEventListener('click', () => loadSample(item));
      dom.samplesList.appendChild(btn);
    }
    return true;
  } catch (err) {
    setAuthPill('Сервер недоступен', 'pill-err');
    dom.samplesHint.textContent = err.message;
    return false;
  }
}

async function loadSample(item) {
  dom.statusMessage.textContent = `Загружаю чертёж ${item.pair_id}…`;
  const resp = await fetch(`/api/v1/samples/${encodeURIComponent(item.pair_id)}/png`, {
    headers: authHeaders(),
  });
  if (!resp.ok) {
    dom.statusMessage.textContent = `Не удалось загрузить пример ${item.pair_id} (HTTP ${resp.status}).`;
    return;
  }
  const blob = await resp.blob();
  const file = new File([blob], `${item.pair_id}.png`, { type: 'image/png' });
  const dt = new DataTransfer();
  dt.items.add(file);
  dom.fileInput.files = dt.files;

  state.selectedPairId = item.pair_id;
  dom.orientationInput.value = item.orientation || '';
  setPreviewFile(file, `${item.pair_id}.png · ${(file.size / 1024).toFixed(0)} КиБ (из датасета ${item.split})`);
  dom.statusMessage.textContent = `Чертёж ${item.pair_id} выбран. Нажмите «Построить 3D-модель».`;
}

function startTimer() {
  stopTimer();
  state.jobStartedAt = performance.now();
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
    fetch(job.artifacts['model.stl'], { headers: authHeaders() }),
    fetch(job.artifacts['card.json'], { headers: authHeaders() }),
  ]);
  if (stlResp.ok) {
    const buf = await stlResp.arrayBuffer();
    renderStlBuffer(buf);
  }
  if (cardResp.ok) {
    const card = await cardResp.json();
    renderCard(card);
  }
}

async function pollJob(jobId) {
  const progressByStatus = {
    queued: 15,
    reading_passport: 42,
    building_recipe: 72,
    compiling_cad: 90,
    succeeded: 100,
    failed: 100,
  };
  const labelsByStatus = {
    queued: 'Задача в очереди…',
    reading_passport: 'Этап 1/2: VLM считывает паспорт чертежа…',
    building_recipe: 'Этап 2/2: VLM строит числовой CSG-рецепт…',
    compiling_cad: 'Сборка 3D-геометрии CadQuery (STEP + STL)…',
  };

  while (true) {
    const resp = await fetch(`/api/v1/jobs/${encodeURIComponent(jobId)}`, { headers: authHeaders() });
    if (!resp.ok) {
      throw new Error(`Ошибка проверки статуса (HTTP ${resp.status})`);
    }
    const job = await resp.json();
    state.currentJob = job;
    setStages(job.status);
    dom.progress.value = progressByStatus[job.status] ?? 25;

    if (job.status === 'succeeded') {
      stopTimer((job.timings_ms || {}).total_ms);
      updateResultMetrics(job);
      await loadFinishedArtifacts(job);
      await refreshAuthStatus();
      dom.statusMessage.textContent = `Готово (${job.vlm_mode}): модель STEP + STL и карточка проверки сформированы.`;
      return;
    }
    if (job.status === 'failed') {
      stopTimer((job.timings_ms || {}).total_ms);
      updateResultMetrics(job);
      await refreshAuthStatus();
      const errMsg = (job.error && (job.error.summary || job.error.message)) || 'Сбой генерации';
      dom.statusMessage.textContent = `Ошибка: ${errMsg}`;
      return;
    }
    dom.statusMessage.textContent = labelsByStatus[job.status] || `Статус: ${job.status}`;
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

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
  await refreshAuthStatus();
  await fetchSamples();
});

dom.logoutBtn.addEventListener('click', async () => {
  await fetch('/api/v1/auth/logout', { method: 'POST', credentials: 'same-origin' });
  window.location.assign('/login');
});

dom.fileInput.addEventListener('change', () => {
  const file = dom.fileInput.files && dom.fileInput.files[0];
  if (!file) return;
  state.selectedPairId = null;
  setPreviewFile(file, `${file.name} · ${(file.size / 1024).toFixed(0)} КиБ`);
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
  setPreviewFile(file, `${file.name} · ${(file.size / 1024).toFixed(0)} КиБ`);
});

dom.zoomDrawingBtn.addEventListener('click', () => {
  if (typeof dom.drawingDialog.showModal === 'function') {
    dom.drawingDialog.showModal();
  }
});

dom.closeDialogBtn.addEventListener('click', () => {
  dom.drawingDialog.close();
});

dom.drawingDialog.addEventListener('click', (event) => {
  if (event.target === dom.drawingDialog) {
    dom.drawingDialog.close();
  }
});

for (const btn of document.querySelectorAll('button[data-view]')) {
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

for (const btn of dom.downloadsBar.querySelectorAll('button[data-artifact]')) {
  btn.addEventListener('click', async () => {
    const job = state.currentJob;
    const artifact = btn.dataset.artifact;
    if (!job || !job.artifacts || !job.artifacts[artifact]) return;
    const resp = await fetch(job.artifacts[artifact], { headers: authHeaders() });
    if (!resp.ok) {
      dom.statusMessage.textContent = `Ошибка скачивания ${artifact}: HTTP ${resp.status}`;
      return;
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const prefix = job.pair_id || job.job_id;
    link.download = artifact.startsWith('model.') ? `${prefix}.${artifact.split('.')[1]}` : `${prefix}_${artifact}`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  });
}

dom.form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const file = dom.fileInput.files && dom.fileInput.files[0];
  if (!file) {
    dom.statusMessage.textContent = 'Сначала выберите PNG-файл чертежа.';
    dom.fileInput.focus();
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

  dom.submitBtn.disabled = true;
  dom.progress.removeAttribute('value');
  setStages('queued');
  startTimer();
  dom.statusMessage.textContent = 'Отправка чертежа и проверка Input Gate…';

  try {
    const submitResp = await fetch('/api/v1/jobs', {
      method: 'POST',
      headers: authHeaders(),
      body: formData,
    });
    const body = await submitResp.json();
    if (!submitResp.ok) {
      stopTimer();
      dom.progress.value = 0;
      setStages('failed');
      const detail = body.detail ? (body.detail.message || JSON.stringify(body.detail)) : `HTTP ${submitResp.status}`;
      dom.statusMessage.textContent = `Отклонено: ${detail}`;
      return;
    }
    await pollJob(body.job_id);
  } catch (err) {
    stopTimer();
    dom.progress.value = 0;
    setStages('failed');
    dom.statusMessage.textContent = `Сбой соединения: ${err.message}`;
  } finally {
    dom.submitBtn.disabled = false;
  }
});

if (state.apiKey) {
  dom.apiKeyInput.value = state.apiKey;
}
(async () => {
  const ok = await refreshAuthStatus();
  if (ok) {
    await fetchSamples();
  }
})();
