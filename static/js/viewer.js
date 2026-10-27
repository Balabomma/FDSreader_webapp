/* ═══════════════════════════════════════════════════════════════════════════
   FDS Viewer — Frontend Application Logic (viewer.js)
   Bootstrap 5 multi-page version
   ═══════════════════════════════════════════════════════════════════════════ */

// ── Global state ──────────────────────────────────────────────────────────
let SIM_PATH = localStorage.getItem('fds_sim_path') || '';
let sliceMeta = [];      // slice metadata array from /api/slices
let obstMeta  = [];      // obstruction metadata from /api/obstructions
let devcMeta  = [];      // device metadata from /api/devices
let hrrMeta   = {};      // HRR metadata from /api/hrr
let animFrames = [];     // animation frame array
let animIdx    = 0;
let animTimer  = null;
let animPlaying = false;

// ── Helpers ───────────────────────────────────────────────────────────────

// Notifications: non-blocking toasts instead of browser alert() popups, which froze the page
// and lost the message once dismissed. alert() is routed here so every existing call benefits.
function notify(msg, kind) {
  msg = String(msg == null ? '' : msg).replace(/^Error:\s*/, '');
  if (!kind) kind = /error|fail|cannot|could not|not found|invalid|unexpected|refused/i.test(msg) ? 'danger'
    : /first|select|enter|choose|no |nothing|pick/i.test(msg) ? 'warning' : 'info';
  let box = document.getElementById('toastBox');
  if (!box) {
    box = document.createElement('div');
    box.id = 'toastBox';
    box.className = 'toast-box';
    box.setAttribute('aria-live', 'polite');
    document.body.appendChild(box);
  }
  const icons = { danger: 'exclamation-octagon-fill', warning: 'exclamation-triangle-fill', info: 'info-circle-fill', success: 'check-circle-fill' };
  const t = document.createElement('div');
  t.className = `app-toast app-toast-${kind}`;
  t.setAttribute('role', kind === 'danger' ? 'alert' : 'status');
  t.innerHTML = `<i class="bi bi-${icons[kind] || icons.info}"></i><div class="app-toast-msg"></div><button class="app-toast-close" title="Close">&times;</button>`;
  t.querySelector('.app-toast-msg').textContent = msg;
  const close = () => { t.classList.add('app-toast-out'); setTimeout(() => t.remove(), 250); };
  t.querySelector('.app-toast-close').onclick = close;
  box.appendChild(t);
  while (box.children.length > 4) box.firstChild.remove();
  setTimeout(close, kind === 'danger' ? 12000 : 6000);
}
window.alert = (m) => notify(m);

let _loadingTimer = null;
function showLoading(msg) {
  const overlay = document.getElementById('loadingOverlay');
  if (!overlay) return;
  document.getElementById('loadingText').textContent = msg || 'Loading...';
  let el = document.getElementById('loadingElapsed');
  if (!el) {
    el = document.createElement('p');
    el.id = 'loadingElapsed';
    el.className = 'text-secondary small mb-0';
    document.getElementById('loadingText').after(el);
  }
  el.textContent = '';
  const t0 = Date.now();
  clearInterval(_loadingTimer);
  _loadingTimer = setInterval(() => {
    const s = Math.round((Date.now() - t0) / 1000);
    if (s < 3) return;
    el.textContent = `${s} s` + (s >= 10 ? ' — large cases are slow the first time a quantity is read; later requests use the cache.' : '');
  }, 1000);
  overlay.classList.remove('d-none');
}

function hideLoading() {
  clearInterval(_loadingTimer);
  const overlay = document.getElementById('loadingOverlay');
  if (overlay) overlay.classList.add('d-none');
}

async function _apiFetch(url, opts) {
  let resp;
  try {
    resp = await fetch(url, opts);
  } catch (e) {
    throw new Error('Cannot reach the app server. Is "python app.py" still running?');
  }
  let data;
  try {
    data = await resp.json();
  } catch (e) {
    throw new Error(`Server error (HTTP ${resp.status}); details are in the terminal running app.py.`);
  }
  if (!resp.ok || data.error) {
    const err = new Error(data.error || `Server error (HTTP ${resp.status})`);
    err.data = data;
    throw err;
  }
  return data;
}

// The request behind the plot on screen: the HD PNG buttons replay it at export DPI / theme
let _pendingView = null, _shownView = null;

async function apiPost(url, body) {
  const data = await _apiFetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });
  if (data && typeof data.image_b64 === 'string') _pendingView = { route: url, body };
  return data;
}

async function apiGet(url) {
  return _apiFetch(url);
}

function _escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function _setPlaceholder(html) {
  const ph = document.querySelector('#placeholderMsg p');
  if (ph) ph.innerHTML = html;
}

function _noSim() {
  // Viewer opened before any case was loaded: say so, instead of an empty "Select…" list
  document.querySelectorAll('.main-wrapper select').forEach(s => {
    if (s.options.length <= 1) { s.innerHTML = '<option value="">— no simulation loaded —</option>'; s.disabled = true; }
  });
  _setPlaceholder('No simulation loaded. <a href="/" class="text-info">Load a case on the Home page</a> first.');
  ['devcCheckboxList', 'hrrCheckboxList', 'perfCheckboxList'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = '<small class="text-warning">No simulation loaded — <a href="/" class="text-info">load one on Home</a>.</small>';
  });
}

function _listFailed(e, sel) {
  // Loading the list failed (case moved or deleted, fdsreader error): show why, not an empty list
  console.error(e);
  if (sel) { sel.innerHTML = '<option value="">— could not read this case —</option>'; sel.disabled = true; }
  _setPlaceholder(`Could not read <code>${_escapeHtml(SIM_PATH)}</code>:<br><span class="text-danger">${_escapeHtml(e.message)}</span><br>` +
    '<a href="/" class="text-info">Reload it, or load another case, on the Home page</a>.');
  notify(e.message, 'danger');
}

function _autoPick(sel, onSelected) {
  // Open the first dataset straight away: the controls only appear once something is selected
  if (sel && sel.options.length > 1 && !sel.value) {
    sel.selectedIndex = 1;
    onSelected();
    _setPlaceholder(`<strong>${_escapeHtml(sel.options[1].text)}</strong> is selected (${sel.options.length - 1} available in the list on the left). ` +
      'Pick a time and view mode, then click <strong>Render</strong>.');
  }
}

function numOrNull(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  const v = el.value;
  return (v === '' || v === null) ? null : parseFloat(v);
}

function stopPlayback() {
  // A new render must not be overwritten by a still-running animation timer
  if (animTimer) { clearInterval(animTimer); animTimer = null; }
  animPlaying = false;
  if (typeof s3dAnimTimer !== 'undefined' && s3dAnimTimer) { clearInterval(s3dAnimTimer); s3dAnimTimer = null; }
  [['btnPlayIcon', 'btnPlayText'], ['bndfBtnPlayIcon', 'bndfBtnPlayText']].forEach(([i, t]) => {
    const icon = document.getElementById(i), text = document.getElementById(t);
    if (icon) icon.className = 'bi bi-play-fill';
    if (text) text.textContent = 'Play';
  });
  const b = document.getElementById('s3dAnimPlayBtn');
  if (b) b.innerHTML = '<i class="bi bi-play"></i>';
}

function showPlot(imgSrc, title, fromAnimation = false) {
  if (!fromAnimation) stopPlayback();
  // an animation frame is not a replayable request: HD then falls back to the viewer's controls
  _shownView = (!fromAnimation && _pendingView) ? Object.assign({ name: title }, _pendingView) : null;
  _pendingView = null;
  const img = document.getElementById('plotImage');
  const ph  = document.getElementById('placeholderMsg');
  const badge = document.getElementById('displayBadge');
  if (ph)    ph.classList.add('d-none');
  if (img)   { img.src = imgSrc; img.classList.remove('d-none'); }
  if (badge) { badge.textContent = title || 'Rendered'; badge.className = 'badge bg-success'; }
}

function updateNavStatus() {
  const el = document.getElementById('navSimStatus');
  if (!el) return;
  if (SIM_PATH) {
    // CHID, not the folder name: many cases live in folders called rundir/, output/, ...
    const name = localStorage.getItem('fds_sim_chid') || SIM_PATH.split(/[/\\]/).filter(Boolean).pop();
    el.innerHTML = `<a href="/overview" class="badge bg-success text-decoration-none" title="${_escapeHtml(SIM_PATH)} (click for the case overview)">` +
      `<i class="bi bi-check-circle"></i> ${_escapeHtml(name)}</a>`;
  } else {
    el.innerHTML = '<a href="/" class="badge bg-secondary text-decoration-none" title="Load a case on the Home page">No simulation</a>';
  }
}


// ═══════════════════════════════════════════════════════════════════════════
//  INDEX PAGE — Load Simulation
// ═══════════════════════════════════════════════════════════════════════════

const RECENT_KEY = 'fds_recent_cases';

function _recentCases() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) || '[]'); } catch (e) { return []; }
}

function _rememberCase(path, chid) {
  const key = path.toLowerCase();
  const list = _recentCases().filter(r => r.path.toLowerCase() !== key);
  list.unshift({ path, chid, t: Date.now() });
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 8))); } catch (e) { /* storage full / blocked */ }
}

function forgetRecent(path) {
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(_recentCases().filter(r => r.path !== path))); } catch (e) { /* ignore */ }
  renderRecentCases();
}

function renderRecentCases() {
  const box = document.getElementById('recentCases');
  if (!box) return;
  const list = _recentCases();
  if (!list.length) { box.classList.add('d-none'); return; }
  box.classList.remove('d-none');
  box.innerHTML = '<div class="small text-secondary mb-1"><i class="bi bi-clock-history"></i> Recent cases</div>' +
    list.map((r, i) => `
      <div class="recent-case d-flex align-items-center gap-2">
        <a href="#" class="flex-grow-1 text-decoration-none text-truncate" data-i="${i}" title="${_escapeHtml(r.path)}">
          <span class="fw-semibold text-info">${_escapeHtml(r.chid || '?')}</span>
          <span class="text-secondary small ms-2">${_escapeHtml(r.path)}</span></a>
        <button class="btn btn-sm btn-link text-secondary p-0" data-forget="${i}" title="Remove from this list"><i class="bi bi-x-lg"></i></button>
      </div>`).join('');
  box.querySelectorAll('a[data-i]').forEach(a => a.onclick = (e) => {
    e.preventDefault();
    document.getElementById('simPath').value = list[+a.dataset.i].path;
    loadSimulation();
  });
  box.querySelectorAll('button[data-forget]').forEach(btn => btn.onclick = () => forgetRecent(list[+btn.dataset.forget].path));
}

function _showLoadError(msg, candidates) {
  const box = document.getElementById('loadError');
  if (!box) return notify(msg, 'danger');
  let html = `<i class="bi bi-exclamation-octagon-fill"></i> ${_escapeHtml(msg.replace(/^Error:\s*/, ''))}`;
  if (candidates && candidates.length) {
    // Show each case relative to the folder that was typed: many cases share a CHID (pool_fire.smv)
    const base = (document.getElementById('simPath')?.value || '').trim().replace(/^["']|["']$/g, '').replace(/[\/]+$/, '');
    const rel = c => (base && c.toLowerCase().startsWith(base.toLowerCase())) ? '…' + c.slice(base.length) : c;
    html += '<div class="list-group list-group-flush mt-2 load-candidates">' + candidates.map((c, i) =>
      `<a href="#" class="list-group-item list-group-item-action py-1 small" data-c="${i}" title="${_escapeHtml(c)}"><i class="bi bi-fire text-danger me-1"></i>${_escapeHtml(rel(c))}</a>`).join('') + '</div>';
  }
  box.innerHTML = html;
  // A list of cases to pick from is a hint, not a failure
  box.className = `alert ${candidates && candidates.length ? 'alert-warning' : 'alert-danger'} small mt-3 mb-0`;
  box.querySelectorAll('a[data-c]').forEach(a => a.onclick = (e) => {
    e.preventDefault();
    document.getElementById('simPath').value = candidates[+a.dataset.c];
    loadSimulation();
  });
}

async function loadSimulation(opts) {
  opts = opts || {};
  const pathEl = document.getElementById('simPath');
  if (!pathEl) return;
  const path = pathEl.value.trim();
  const errBox = document.getElementById('loadError');
  if (errBox) errBox.classList.add('d-none');
  if (!path) { _showLoadError('Enter the path of an FDS output folder (or its CHID.smv file), or click the folder button to browse.'); pathEl.focus(); return; }

  showLoading(opts.reopen ? 'Re-opening the last case...' : 'Loading simulation data...');
  try {
    const data = await apiPost('/api/load', { path });
    SIM_PATH = data.path || path;          // server strips quotes and normalises separators
    pathEl.value = SIM_PATH;
    const info = data.info;
    localStorage.setItem('fds_sim_path', SIM_PATH);
    localStorage.setItem('fds_sim_chid', info.chid || '');
    _rememberCase(SIM_PATH, info.chid);
    renderRecentCases();
    updateNavStatus();

    const card = document.getElementById('simSummaryCard');
    const grid = document.getElementById('simSummaryGrid');
    if (card && grid) {
      card.classList.remove('d-none');
      const counts = [
        [info.meshes, 'Meshes'], [info.n_slices, 'Slices'], [info.n_obstructions, 'BNDF obstructions'],
        [info.n_devices, 'Devices'], [info.n_hrr_columns || 0, 'HRR columns'], [info.n_plot3d || 0, 'Plot3D times'],
        [info.n_smoke3d || 0, 'Smoke3D'], [info.n_particles || 0, 'Particle classes'],
        [info.n_isosurfaces || 0, 'Isosurfaces'], [info.n_profiles || 0, 'Wall profiles']];
      document.getElementById('simSummaryChid').innerHTML =
        `<span class="text-info fw-bold">${_escapeHtml(info.chid)}</span> <small class="text-secondary ms-2">${_escapeHtml(SIM_PATH)}</small>`;
      grid.innerHTML = counts.map(([n, label]) =>
        `<div class="col"><div class="p-2"><h4 class="mb-0 ${n ? '' : 'text-secondary'}">${n}</h4><small class="text-secondary">${label}</small></div></div>`).join('');
      let warn = document.getElementById('simLoadWarnings');
      if (!warn) { warn = document.createElement('div'); warn.id = 'simLoadWarnings'; grid.after(warn); }
      warn.innerHTML = typeof xLoadErrorsHtml === 'function' ? xLoadErrorsHtml(info.load_errors, info.bndf_fix) : '';

      // Dim the viewers this case has no data for (they still open, and explain why)
      const has = {
        slices: info.n_slices, boundaries: info.n_obstructions, devices: info.n_devices, hrr: info.n_hrr_columns,
        plot3d: info.n_plot3d, smoke3d: info.n_smoke3d, particles: info.n_particles, isosurfaces: info.n_isosurfaces,
        profiles: info.n_profiles, performance: info.has_cpu || info.has_steps,
      };
      card.querySelectorAll('a[data-feature]').forEach(a => {
        const f = a.dataset.feature;
        if (!(f in has)) return;
        const empty = !has[f];
        a.classList.toggle('tile-empty', empty);
        a.title = empty ? 'This case has no output for this viewer' : '';
      });
    }
    hideLoading();
    if (!opts.reopen) card?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } catch (e) {
    hideLoading();
    if (opts.reopen) {
      // The remembered case was moved or deleted: forget it rather than break every viewer
      SIM_PATH = '';
      localStorage.removeItem('fds_sim_path');
      localStorage.removeItem('fds_sim_chid');
      updateNavStatus();
      _showLoadError('The last case could not be re-opened: ' + e.message, e.data?.candidates);
    } else {
      _showLoadError(e.message, e.data?.candidates);
    }
  }
}


// ═══════════════════════════════════════════════════════════════════════════
//  SLICE VIEWER
// ═══════════════════════════════════════════════════════════════════════════

function _noData(sel, list, what) {
  // A case without this output: say so instead of showing an empty list
  if (list && list.length) return false;
  sel.innerHTML = `<option value="">— no ${what} in this case —</option>`;
  sel.disabled = true;
  const ph = document.querySelector('#placeholderMsg p');
  if (ph) ph.innerHTML = `This case has no ${what}. The Overview page lists what it contains.`;
  // nothing to plot or export: grey out the controls rather than answer every click with a warning
  const card = sel.closest('.sticky-sidebar');
  if (card) card.querySelectorAll('button, input, select').forEach(el => {
    el.disabled = true;
    el.title = `This case has no ${what.replace(/&amp;/g, '&')}`;
  });
  return true;
}

async function fetchSliceList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('sliceSelect');
  if (!sel) return;
  try {
    sliceMeta = await apiGet('/api/slices?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, sliceMeta, 'slice output (&amp;SLCF)')) return;
    sel.innerHTML = '<option value="">-- Select a slice --</option>';
    sliceMeta.forEach((s, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      const idLabel = s.id ? ` ID="${s.id}"` : '';
      const orientNames = { 0: '3D', 1: 'X-normal', 2: 'Y-normal', 3: 'Z-normal' };
      const oName = orientNames[s.orientation] || `orient=${s.orientation}`;
      // two PBX TEMPERATURE slices read the same without the plane they cut
      const where = s.agl != null ? `${s.agl} m above terrain`
        : s.position != null ? `${s.normal} = ${+s.position.toFixed(4)} m` : oName;
      opt.textContent = `Slice ${i}${idLabel} — ${s.quantity} (${where})`;
      sel.appendChild(opt);
    });
    _autoPick(sel, onSliceSelected);
  } catch (e) { _listFailed(e, sel); }
}

function _getSelectedSlice() {
  const idx = parseInt(document.getElementById('sliceSelect').value);
  if (isNaN(idx)) return null;
  return sliceMeta[idx];
}

function onSliceSelected() {
  const s = _getSelectedSlice();
  const panel = document.getElementById('sliceInfoPanel');
  if (!s) { if (panel) panel.classList.add('d-none'); return; }
  if (panel) panel.classList.remove('d-none');

  // Info box
  const info = document.getElementById('sliceInfoBox');
  if (info) {
    const idLine = s.id ? `<strong>ID:</strong> ${s.id} | ` : '';
    const plane = s.agl != null ? `terrain-following, ${s.agl} m above ground`
      : s.position != null ? `${s.normal} = ${+s.position.toFixed(4)} m` : '3-D block';
    info.innerHTML =
      `${idLine}<strong>${s.quantity}</strong> (${s.unit})<br>` +
      `Plane: ${plane} | ${s.cell_centered ? 'cell-centred' : 'node values'}<br>` +
      `Extent: [${s.extent.map(v => v.toFixed(2)).join(', ')}]<br>` +
      `Meshes: ${s.n_meshes} | Timesteps: ${s.n_timesteps} (${s.t_start.toFixed(1)}–${s.t_end.toFixed(1)} s)`;
  }

  // Populate timestep selectors
  _populateTimestepSelect('tsSelect', s.times);
  _populateTimestepSelect('tsMultiSelect', s.times);

  // Mesh selector
  const meshSel = document.getElementById('meshSelect');
  if (meshSel && s.meshes) {
    meshSel.innerHTML = '';
    s.meshes.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.mesh_index;
      opt.textContent = `Mesh ${m.mesh_index}` + (m.shape.length ? ` (${m.shape.join('x')})` : '');
      meshSel.appendChild(opt);
    });
  }

  // Profile directions
  const dirSel = document.getElementById('profileDir');
  if (dirSel && s.extent_dirs) {
    dirSel.innerHTML = '';
    s.extent_dirs.slice(0, 2).forEach(d => {   // a 3-D slice is profiled in its mid-z plane
      const opt = document.createElement('option');
      opt.value = d; opt.textContent = d;
      dirSel.appendChild(opt);
    });
  }

  // Profile defaults: mid-plane at the last output, not 0 m / 100 s (often outside the slice or the run)
  _profileDefaults();
  if (dirSel) dirSel.onchange = _profileDefaults;
  const pt = document.getElementById('profileTime');
  if (pt && s.times.length) pt.value = s.times[s.times.length - 1];

  // Time-series coord labels
  if (s.extent_dirs && s.extent_dirs.length >= 2) {
    const l0 = document.getElementById('tsCoord0Label');
    const l1 = document.getElementById('tsCoord1Label');
    if (l0) l0.textContent = s.extent_dirs[0] + ' (m)';
    if (l1) l1.textContent = s.extent_dirs[1] + ' (m)';
  }

  // Reset view mode
  onViewModeChange();
  if (typeof xSliceSelected === 'function') xSliceSelected();
}

function _profileDefaults() {
  const s = _getSelectedSlice();
  const d = document.getElementById('profileDir')?.value;
  const pos = document.getElementById('profilePos');
  if (!s || !pos || !d) return;
  const k = (s.extent_dirs || []).indexOf(d);
  if (k >= 0 && s.extent.length >= 2 * k + 2) {
    const lo = s.extent[2 * k], hi = s.extent[2 * k + 1];
    pos.value = +((lo + hi) / 2).toFixed(3);
    pos.min = lo; pos.max = hi;
    pos.title = `${d} from ${lo.toFixed(3)} to ${hi.toFixed(3)} m`;
  }
}

function _populateTimestepSelect(selId, times) {
  const sel = document.getElementById(selId);
  if (!sel) return;
  sel.innerHTML = '';
  times.forEach(t => {
    const opt = document.createElement('option');
    opt.value = t;
    opt.textContent = `t = ${t.toFixed(1)} s`;
    sel.appendChild(opt);
  });
  _timeSlider(sel);
}

function _timeSlider(sel) {
  // A slider beside long time lists: a 1801-entry dropdown cannot be scrolled to a time
  if (!sel || sel.multiple) return;
  let r = document.getElementById(sel.id + 'Slider');
  if (sel.options.length < 20) { if (r) r.classList.add('d-none'); return; }
  if (!r) {
    r = document.createElement('input');
    r.type = 'range';
    r.id = sel.id + 'Slider';
    r.className = 'form-range mt-1';
    r.title = 'Drag to pick a time; ←/→ keys step one output time';
    r.addEventListener('input', () => { sel.selectedIndex = +r.value; sel.dispatchEvent(new Event('change')); });
    sel.addEventListener('change', () => { r.value = sel.selectedIndex; });
    sel.after(r);
  }
  r.classList.remove('d-none');
  r.min = 0; r.max = sel.options.length - 1; r.step = 1;
  r.value = Math.max(0, sel.selectedIndex);
}

function onViewModeChange() {
  const mode = document.getElementById('viewMode')?.value || 'single';
  const panels = ['panelSingle', 'panelMulti', 'panelAnimation', 'panelProfile', 'panelTimeseries'];
  panels.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.add('d-none');
  });
  const target = {
    single: 'panelSingle', multi: 'panelMulti', animation: 'panelAnimation',
    profile: 'panelProfile', timeseries: 'panelTimeseries'
  }[mode];
  if (target) document.getElementById(target)?.classList.remove('d-none');
}

function onModeChange() {
  const isGlobal = document.getElementById('modeGlobal')?.checked;
  const meshGrp = document.getElementById('meshSelectGroup');
  if (meshGrp) {
    meshGrp.classList.toggle('d-none', isGlobal);
  }
}

function _slicePayload() {
  const idx = parseInt(document.getElementById('sliceSelect').value);
  const s = sliceMeta[idx];
  const isGlobal = document.getElementById('modeGlobal')?.checked !== false;
  const payload = { path: SIM_PATH, slice_id: idx };
  if (s && s.id) payload.slice_id = s.id;
  else payload.slice_id = idx;
  payload.use_global = isGlobal;
  if (!isGlobal) {
    payload.mesh_index = parseInt(document.getElementById('meshSelect')?.value) || 0;
  }
  payload.cmap = document.getElementById('sliceCmap')?.value || 'jet';
  payload.vmin = numOrNull('sliceVMin');
  payload.vmax = numOrNull('sliceVMax');
  payload.show_colorbar = document.getElementById('showColorbar')?.checked !== false;
  payload.show_labels = document.getElementById('showLabels')?.checked !== false;
  return payload;
}


// ── Single Slice Render ───────────────────────────────────────────────────
async function renderSingleSlice() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const t = parseFloat(document.getElementById('tsSelect').value);

  showLoading('Rendering slice...');
  try {
    const payload = _slicePayload();
    payload.timestep = t;
    const data = await apiPost('/api/slice/render', payload);
    showPlot(data.image_b64, `${s.quantity} | t = ${data.actual_time.toFixed(1)} s`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Multi Slice Render ────────────────────────────────────────────────────
async function renderMultiSlice() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const sel = document.getElementById('tsMultiSelect');
  const times = Array.from(sel.selectedOptions).map(o => parseFloat(o.value));
  if (times.length < 2) return alert('Select at least 2 timesteps (hold Ctrl)');

  showLoading('Generating multi-time grid...');
  try {
    const payload = _slicePayload();
    payload.timesteps = times;
    const data = await apiPost('/api/slice/render_multi', payload);
    showPlot(data.image_b64, `${s.quantity} — ${times.length} timesteps`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Slice Animation ───────────────────────────────────────────────────────
async function generateSliceAnimation() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');

  showLoading('Generating animation frames...');
  try {
    const payload = _slicePayload();
    payload.t_start = numOrNull('animTStart') || 0;
    payload.t_end = numOrNull('animTEnd');
    payload.n_frames = parseInt(document.getElementById('animFrames').value) || 20;
    const data = await apiPost('/api/slice/animation_frames', payload);
    animFrames = data.frames;
    animIdx = 0;
    hideLoading();

    // Show play controls
    const pc = document.getElementById('animPlayControls');
    if (pc) pc.classList.remove('d-none');
    const scrubber = document.getElementById('animScrubber');
    if (scrubber) { scrubber.max = animFrames.length - 1; scrubber.value = 0; }
    _showAnimFrame(0);
  } catch (e) { hideLoading(); alert(e.message); }
}

function _showAnimFrame(i) {
  if (!animFrames[i]) return;
  showPlot(animFrames[i].image_b64, `Frame ${i + 1}/${animFrames.length} | t = ${animFrames[i].time.toFixed(1)} s`, true);
  const label = document.getElementById('animTimeLabel');
  if (label) label.textContent = `t = ${animFrames[i].time.toFixed(1)} s  [${i + 1}/${animFrames.length}]`;
  const scrubber = document.getElementById('animScrubber');
  if (scrubber) scrubber.value = i;
}

function toggleSlicePlayback() {
  animPlaying = !animPlaying;
  const icon = document.getElementById('btnPlayIcon');
  const text = document.getElementById('btnPlayText');
  if (animPlaying) {
    if (icon) icon.className = 'bi bi-pause-fill';
    if (text) text.textContent = 'Pause';
    const fps = parseInt(document.getElementById('animFPS').value) || 5;
    animTimer = setInterval(() => {
      animIdx = (animIdx + 1) % animFrames.length;
      _showAnimFrame(animIdx);
    }, 1000 / fps);
  } else {
    if (icon) icon.className = 'bi bi-play-fill';
    if (text) text.textContent = 'Play';
    if (animTimer) { clearInterval(animTimer); animTimer = null; }
  }
}

function scrubSliceAnim(val) {
  animIdx = parseInt(val);
  _showAnimFrame(animIdx);
}

async function downloadSliceGIF() {
  const s = _getSelectedSlice();
  if (!s) return;
  showLoading('Generating GIF...');
  try {
    const payload = _slicePayload();
    payload.t_start = numOrNull('animTStart') || 0;
    payload.t_end = numOrNull('animTEnd');
    payload.n_frames = parseInt(document.getElementById('animFrames').value) || 20;
    payload.fps = parseInt(document.getElementById('animFPS').value) || 5;
    const resp = await fetch('/api/download/slice/gif', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || 'slice_animation.gif';
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Profile ───────────────────────────────────────────────────────────────
async function renderSliceProfile() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  showLoading('Extracting profile...');
  try {
    const payload = _slicePayload();
    payload.direction = document.getElementById('profileDir').value;
    payload.position = parseFloat(document.getElementById('profilePos').value) || 0;
    payload.time = numOrNull('profileTime') ?? 100;
    const data = await apiPost('/api/slice/profile', payload);
    showPlot(data.image_b64, data.position !== undefined
      ? `Line Profile | ${payload.direction} = ${data.position.toFixed(3)} m | t = ${data.actual_time.toFixed(1)} s` : 'Line Profile');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Time-series ───────────────────────────────────────────────────────────
async function renderSliceTimeseries() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const point = {};
  const v0 = parseFloat(document.getElementById('tsCoord0').value);
  const v1 = parseFloat(document.getElementById('tsCoord1').value);
  if (!isNaN(v0) && s.extent_dirs[0]) point[s.extent_dirs[0]] = v0;
  if (!isNaN(v1) && s.extent_dirs[1]) point[s.extent_dirs[1]] = v1;

  showLoading('Extracting time-series...');
  try {
    const payload = _slicePayload();
    payload.point = point;
    const data = await apiPost('/api/slice/timeseries', payload);
    const at = data.point ? ' | ' + Object.entries(data.point).map(([k, v]) => `${k} = ${v.toFixed(3)} m`).join(', ') : '';
    showPlot(data.image_b64, 'Point Time-Series' + at);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  BOUNDARY VIEWER
// ═══════════════════════════════════════════════════════════════════════════

async function fetchObstructionList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('obstSelect');
  if (!sel) return;
  try {
    obstMeta = await apiGet('/api/obstructions?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, obstMeta, 'boundary output (&amp;BNDF)')) return;
    sel.innerHTML = '<option value="">-- Select obstruction --</option>';
    obstMeta.forEach((o, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      const bbStr = o.bounding_box.length ? ` [${o.bounding_box.map(v => v.toFixed(1)).join(', ')}]` : '';
      opt.textContent = `Obst "${o.id}"${bbStr} — ${o.quantities.join(', ')}`;
      sel.appendChild(opt);
    });
    const hint = sel.parentElement.querySelector('small');
    if (hint && obstMeta.length > 200)      // e.g. a WUI terrain of 6787 blocks: one block at a time says little
      hint.innerHTML = `Only obstructions with boundary data are listed (${obstMeta.length.toLocaleString()} here). For the whole terrain or building at once use <a href="/smokeview" class="text-info">Smokeview</a> (boundary data) or the <a href="/scene" class="text-info">3D Scene</a>.`;
    _autoPick(sel, onObstSelected);
  } catch (e) { _listFailed(e, sel); }
}

function _getSelectedObst() {
  const idx = parseInt(document.getElementById('obstSelect')?.value);
  if (isNaN(idx)) return null;
  return obstMeta[idx];
}

function onObstSelected() {
  const o = _getSelectedObst();
  const panel = document.getElementById('bndfInfoPanel');
  if (!o) { if (panel) panel.classList.add('d-none'); return; }
  if (panel) panel.classList.remove('d-none');

  // Info box
  const info = document.getElementById('bndfInfoBox');
  if (info) {
    info.innerHTML =
      `<strong>ID:</strong> ${o.id} | Index: ${o.index}<br>` +
      `Box: [${o.bounding_box.map(v => v.toFixed(2)).join(', ')}]<br>` +
      `Quantities: ${o.quantities.join(', ')}<br>` +
      `Orientations: ${o.orientation_labels.join(', ')}<br>` +
      `Meshes: ${o.n_meshes} | Timesteps: ${o.n_timesteps}`;
  }

  // Quantity dropdown
  const qtySel = document.getElementById('bndfQty');
  if (qtySel) {
    qtySel.innerHTML = '';
    o.quantities.forEach((q, i) => {
      const opt = document.createElement('option');
      opt.value = q;
      opt.textContent = q + (o.quantity_units && o.quantity_units[i] ? ` (${o.quantity_units[i]})` : '');
      qtySel.appendChild(opt);
    });
  }

  // Orientation dropdown
  const oSel = document.getElementById('bndfOrient');
  if (oSel) {
    oSel.innerHTML = '';
    o.orientations.forEach((ov, i) => {
      const opt = document.createElement('option');
      opt.value = ov;
      opt.textContent = o.orientation_labels[i] || ov;
      oSel.appendChild(opt);
    });
  }

  // Timestep selectors
  _populateTimestepSelect('bndfTsSelect', o.times);
  _populateTimestepSelect('bndfTsMultiSelect', o.times);

  onBndfViewModeChange();
}

function onBndfViewModeChange() {
  const mode = document.getElementById('bndfViewMode')?.value || 'single';
  const panels = ['bndfPanelSingle', 'bndfPanelMulti', 'bndfPanelAnimation', 'bndfPanelTimeseries'];
  panels.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.add('d-none');
  });
  const target = {
    single: 'bndfPanelSingle', multi: 'bndfPanelMulti',
    animation: 'bndfPanelAnimation', timeseries: 'bndfPanelTimeseries'
  }[mode];
  if (target) document.getElementById(target)?.classList.remove('d-none');
}

function _bndfPayload() {
  const o = _getSelectedObst();
  return {
    path: SIM_PATH,
    obst_id: o ? (o.id || o.index) : 0,
    quantity: document.getElementById('bndfQty')?.value || '',
    orientation: parseInt(document.getElementById('bndfOrient')?.value) || 3,
    cmap: document.getElementById('bndfCmap')?.value || 'hot',
    vmin: numOrNull('bndfVMin'),
    vmax: numOrNull('bndfVMax'),
    show_colorbar: document.getElementById('bndfShowColorbar')?.checked !== false,
  };
}

// ── Single Boundary Render ────────────────────────────────────────────────
async function renderSingleBoundary() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');
  const t = parseFloat(document.getElementById('bndfTsSelect').value);

  showLoading('Rendering boundary...');
  try {
    const payload = _bndfPayload();
    payload.timestep = t;
    const data = await apiPost('/api/boundary/render', payload);
    showPlot(data.image_b64, `${payload.quantity} | t = ${data.actual_time.toFixed(1)} s`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Multi Boundary Render ─────────────────────────────────────────────────
async function renderMultiBoundary() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');
  const sel = document.getElementById('bndfTsMultiSelect');
  const times = Array.from(sel.selectedOptions).map(op => parseFloat(op.value));
  if (times.length < 2) return alert('Select at least 2 timesteps');

  showLoading('Generating multi-time grid...');
  try {
    const payload = _bndfPayload();
    payload.timesteps = times;
    const data = await apiPost('/api/boundary/render_multi', payload);
    showPlot(data.image_b64, `${payload.quantity} — ${times.length} timesteps`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Boundary Animation ────────────────────────────────────────────────────
async function generateBndfAnimation() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');

  showLoading('Generating boundary animation...');
  try {
    const payload = _bndfPayload();
    payload.t_start = numOrNull('bndfAnimTStart') || 0;
    payload.t_end = numOrNull('bndfAnimTEnd');
    payload.n_frames = parseInt(document.getElementById('bndfAnimFrames').value) || 20;
    const data = await apiPost('/api/boundary/animation_frames', payload);
    animFrames = data.frames;
    animIdx = 0;
    hideLoading();

    const pc = document.getElementById('bndfAnimPlayControls');
    if (pc) pc.classList.remove('d-none');
    const scrubber = document.getElementById('bndfAnimScrubber');
    if (scrubber) { scrubber.max = animFrames.length - 1; scrubber.value = 0; }
    _showBndfAnimFrame(0);
  } catch (e) { hideLoading(); alert(e.message); }
}

function _showBndfAnimFrame(i) {
  if (!animFrames[i]) return;
  showPlot(animFrames[i].image_b64, `Frame ${i + 1}/${animFrames.length} | t = ${animFrames[i].time.toFixed(1)} s`, true);
  const label = document.getElementById('bndfAnimTimeLabel');
  if (label) label.textContent = `t = ${animFrames[i].time.toFixed(1)} s  [${i + 1}/${animFrames.length}]`;
  const scrubber = document.getElementById('bndfAnimScrubber');
  if (scrubber) scrubber.value = i;
}

function toggleBndfPlayback() {
  animPlaying = !animPlaying;
  const icon = document.getElementById('bndfBtnPlayIcon');
  const text = document.getElementById('bndfBtnPlayText');
  if (animPlaying) {
    if (icon) icon.className = 'bi bi-pause-fill';
    if (text) text.textContent = 'Pause';
    const fps = parseInt(document.getElementById('bndfAnimFPS').value) || 5;
    animTimer = setInterval(() => {
      animIdx = (animIdx + 1) % animFrames.length;
      _showBndfAnimFrame(animIdx);
    }, 1000 / fps);
  } else {
    if (icon) icon.className = 'bi bi-play-fill';
    if (text) text.textContent = 'Play';
    if (animTimer) { clearInterval(animTimer); animTimer = null; }
  }
}

function scrubBndfAnim(val) {
  animIdx = parseInt(val);
  _showBndfAnimFrame(animIdx);
}

async function downloadBndfGIF() {
  const o = _getSelectedObst();
  if (!o) return;
  showLoading('Generating boundary GIF...');
  try {
    const payload = _bndfPayload();
    payload.t_start = numOrNull('bndfAnimTStart') || 0;
    payload.t_end = numOrNull('bndfAnimTEnd');
    payload.n_frames = parseInt(document.getElementById('bndfAnimFrames').value) || 20;
    payload.fps = parseInt(document.getElementById('bndfAnimFPS').value) || 5;
    const resp = await fetch('/api/download/boundary/gif', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || 'boundary_animation.gif';
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Boundary Time-Series ──────────────────────────────────────────────────
async function renderBndfTimeseries() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');

  showLoading('Extracting boundary time-series...');
  try {
    const data = await apiPost('/api/boundary/timeseries', _bndfPayload());
    showPlot(data.image_b64, 'Boundary Time-Series');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  DEVICE VIEWER
// ═══════════════════════════════════════════════════════════════════════════

async function fetchDeviceList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const checkboxList = document.getElementById('devcCheckboxList');
  if (!checkboxList) return;
  try {
    devcMeta = await apiGet('/api/devices?path=' + encodeURIComponent(SIM_PATH));
    if (devcMeta.length === 0) {
      checkboxList.innerHTML = '<small class="text-secondary">No devices found in this simulation.</small>';
      return;
    }

    // Build quantity filter dropdown
    const qtyFilter = document.getElementById('devcQtyFilter');
    if (qtyFilter) {
      // quantity + unit: an AREA INTEGRAL of U-VELOCITY (m3/s) is not the same thing as a point U-VELOCITY (m/s)
      const quantities = [...new Set(devcMeta.map(_devcQtyKey).filter(Boolean))];
      qtyFilter.innerHTML = '<option value="">All Quantities</option>';
      quantities.forEach(q => {
        const n = devcMeta.filter(d => _devcQtyKey(d) === q).length;
        const opt = document.createElement('option');
        opt.value = q; opt.textContent = `${q} (${n})`;
        qtyFilter.appendChild(opt);
      });
    }

    // Build checkbox lists
    _buildDevcCheckboxes(checkboxList, 'devc_', devcMeta);
    const rightList = document.getElementById('devcRightCheckboxList');
    if (rightList) _buildDevcCheckboxes(rightList, 'devcR_', devcMeta);

  } catch (e) {
    _listFailed(e);
    checkboxList.innerHTML = `<small class="text-danger">Could not read devices: ${_escapeHtml(e.message)}</small>`;
  }
}

function _devcQtyKey(dv) {
  return dv.quantity ? (dv.unit ? `${dv.quantity} [${dv.unit}]` : dv.quantity) : '';
}

function _buildDevcCheckboxes(container, prefix, devices) {
  container.innerHTML = '';
  devices.forEach((dv, i) => {
    const div = document.createElement('div');
    div.className = 'form-check';
    div.dataset.quantity = _devcQtyKey(dv);
    div.innerHTML = `
      <input class="form-check-input" type="checkbox" id="${prefix}${i}" value="${dv.id}"${dv.has_data === false ? ' disabled' : ''}>
      <label class="form-check-label small${dv.has_data === false ? ' text-secondary' : ''}" for="${prefix}${i}"${dv.has_data === false ? ' title="Not written to CHID_devc.csv (control device, e.g. QUANTITY=TIME with SETPOINT)"' : ''}>
        ${dv.id}${dv.has_data === false ? ' <span class="badge bg-secondary">no data</span>' : ''} <span class="text-secondary">(${dv.quantity}${dv.unit ? ' [' + dv.unit + ']' : ''})</span>${dv.line ? ' <span class="badge bg-info text-dark" title="Point of a line device (POINTS=): one end-of-run value — selected alone, these plot as a profile">profile</span>' : ''}
      </label>`;
    container.appendChild(div);
  });
}

function filterDeviceList() {
  const qty = document.getElementById('devcQtyFilter')?.value || '';
  const containers = ['devcCheckboxList', 'devcRightCheckboxList'];
  containers.forEach(cid => {
    const container = document.getElementById(cid);
    if (!container) return;
    container.querySelectorAll('.form-check').forEach(div => {
      if (!qty || div.dataset.quantity === qty) {
        div.style.display = '';
      } else {
        div.style.display = 'none';
      }
    });
  });
}

function _getCheckedDeviceIds(prefix) {
  const ids = [];
  document.querySelectorAll(`[id^="${prefix}"]`).forEach(cb => {
    if (cb.checked && cb.type === 'checkbox') ids.push(cb.value);
  });
  return ids;
}

function devcSelectAll() {
  const qty = document.getElementById('devcQtyFilter')?.value || '';
  document.querySelectorAll('[id^="devc_"]').forEach(cb => {
    if (cb.type !== 'checkbox' || cb.disabled) return;
    const div = cb.closest('.form-check');
    if (!qty || (div && div.dataset.quantity === qty)) {
      cb.checked = true;
    }
  });
}

function devcSelectNone() {
  document.querySelectorAll('[id^="devc_"]').forEach(cb => {
    if (cb.type === 'checkbox') cb.checked = false;
  });
}

function onDevcViewModeChange() {
  const mode = document.getElementById('devcViewMode')?.value || 'plot';
  const plotPanel = document.getElementById('devcPanelPlot');
  const cmpPanel = document.getElementById('devcPanelCompare');
  if (plotPanel) plotPanel.classList.toggle('d-none', mode !== 'plot');
  if (cmpPanel) cmpPanel.classList.toggle('d-none', mode !== 'compare');
}

async function renderDevicePlot() {
  const ids = _getCheckedDeviceIds('devc_');
  if (ids.length === 0) return alert('Select at least one device');

  showLoading('Plotting device data...');
  try {
    const tStart = numOrNull('devcTStart');
    const tEnd = numOrNull('devcTEnd');
    const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
    const data = await apiPost('/api/device/render', {
      path: SIM_PATH,
      device_ids: ids,
      time_range: timeRange,
      show_grid: document.getElementById('devcShowGrid')?.checked !== false,
    });
    showPlot(data.image_b64, `Devices: ${ids.length} plotted`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

async function renderDeviceComparison() {
  const idsLeft = _getCheckedDeviceIds('devc_');
  const idsRight = _getCheckedDeviceIds('devcR_');
  if (idsLeft.length === 0) return alert('Select at least one left-axis device (main checkboxes)');
  if (idsRight.length === 0) return alert('Select at least one right-axis device');

  showLoading('Generating comparison plot...');
  try {
    const tStart = numOrNull('devcCmpTStart');
    const tEnd = numOrNull('devcCmpTEnd');
    const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
    const data = await apiPost('/api/device/compare', {
      path: SIM_PATH,
      device_ids_left: idsLeft,
      device_ids_right: idsRight,
      time_range: timeRange,
    });
    showPlot(data.image_b64, `Comparison: ${idsLeft.length} vs ${idsRight.length}`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  HRR VIEWER
// ═══════════════════════════════════════════════════════════════════════════

async function fetchHRRMeta() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const checkboxList = document.getElementById('hrrCheckboxList');
  if (!checkboxList) return;
  try {
    hrrMeta = await apiGet('/api/hrr?path=' + encodeURIComponent(SIM_PATH));
    const infoBox = document.getElementById('hrrInfoBox');

    if (!hrrMeta.columns || hrrMeta.columns.length === 0) {
      checkboxList.innerHTML = '<small class="text-secondary">No HRR data found in this simulation.</small>';
      if (infoBox) infoBox.classList.add('d-none');
      return;
    }

    // Show info box
    if (infoBox) {
      infoBox.classList.remove('d-none');
      infoBox.innerHTML =
        `<strong>Columns:</strong> ${hrrMeta.columns.filter(c => c !== 'Time').length}<br>` +
        `<strong>Time:</strong> ${(hrrMeta.t_start || 0).toFixed(1)} – ${(hrrMeta.t_end || 0).toFixed(1)} s<br>` +
        `<strong>Data points:</strong> ${hrrMeta.n_points || 'N/A'}`;
    }

    // Build checkboxes
    checkboxList.innerHTML = '';
    hrrMeta.columns.forEach((col, i) => {
      if (col === 'Time') return;   // x-axis, not a series
      const div = document.createElement('div');
      div.className = 'form-check';
      const checked = (col === 'HRR') ? 'checked' : '';
      div.innerHTML = `
        <input class="form-check-input" type="checkbox" id="hrr_${i}" value="${col}" ${checked}>
        <label class="form-check-label small" for="hrr_${i}">${_escapeHtml(col)}${(hrrMeta.units || {})[col] ? ` <span class="text-secondary">[${_escapeHtml(hrrMeta.units[col])}]</span>` : ''}</label>`;
      checkboxList.appendChild(div);
    });

  } catch (e) {
    _listFailed(e);
    if (checkboxList) checkboxList.innerHTML = `<small class="text-danger">Could not read HRR data: ${_escapeHtml(e.message)}</small>`;
  }
}

function _getCheckedHRRColumns() {
  const cols = [];
  document.querySelectorAll('[id^="hrr_"]').forEach(cb => {
    if (cb.checked && cb.type === 'checkbox') cols.push(cb.value);
  });
  return cols;
}

function hrrSelectAll() {
  document.querySelectorAll('[id^="hrr_"]').forEach(cb => {
    if (cb.type === 'checkbox') cb.checked = true;
  });
}

function hrrSelectNone() {
  document.querySelectorAll('[id^="hrr_"]').forEach(cb => {
    if (cb.type === 'checkbox') cb.checked = false;
  });
}

function hrrPreset(preset) {
  // First clear all
  hrrSelectNone();
  if (preset === 'HRR') {
    document.querySelectorAll('[id^="hrr_"]').forEach(cb => {
      if (cb.value === 'HRR') cb.checked = true;
    });
  } else if (preset === 'all_Q') {
    document.querySelectorAll('[id^="hrr_"]').forEach(cb => {
      if (cb.value.startsWith('Q_') || cb.value === 'HRR') cb.checked = true;
    });
  } else if (preset === 'all') {
    hrrSelectAll();
  }
}

async function renderHRRPlot() {
  const cols = _getCheckedHRRColumns();
  if (cols.length === 0) return alert('Select at least one column');

  showLoading('Plotting HRR data...');
  try {
    const tStart = numOrNull('hrrTStart');
    const tEnd = numOrNull('hrrTEnd');
    const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
    const source = typeof xCsvSource === 'function' ? xCsvSource() : 'hrr';
    const data = await apiPost(source === 'hrr' ? '/api/hrr/render' : '/api/csvdata/render', {
      path: SIM_PATH,
      source,
      columns: cols,
      time_range: timeRange,
      show_grid: document.getElementById('hrrShowGrid')?.checked !== false,
    });
    showPlot(data.image_b64, `${source.toUpperCase()}: ${cols.join(', ')}`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  DIRECTORY BROWSER
// ═══════════════════════════════════════════════════════════════════════════

let _browseCurrentPath = '';

function openBrowseModal() {
  const modal = new bootstrap.Modal(document.getElementById('browseModal'));
  modal.show();
  const startPath = document.getElementById('simPath')?.value || '';
  browseTo(startPath);
}

async function browseTo(path) {
  const list = document.getElementById('browseDirList');
  try {
    const data = await apiGet('/api/browse?path=' + encodeURIComponent(path || ''));
    _browseCurrentPath = data.path || '';
    document.getElementById('browsePath').value = _browseCurrentPath;
    const smvBadge = document.getElementById('browseSmvBadge');
    if (smvBadge) {
      smvBadge.classList.toggle('d-none', !data.has_smv);
      smvBadge.innerHTML = `<i class="bi bi-check-circle"></i> FDS case here: ${_escapeHtml((data.smv_files || []).join(', '))}`;
    }
    const selBtn = document.getElementById('browseSelectBtn');
    if (selBtn) selBtn.innerHTML = data.has_smv ? '<i class="bi bi-lightning-charge-fill"></i> Load this case'
                                                : '<i class="bi bi-check-lg"></i> Select This Folder';

    list.innerHTML = '';
    const cases = new Set(data.case_dirs || []);
    if (cases.size) {
      list.insertAdjacentHTML('beforeend', `<small class="text-secondary px-2 pb-1">${cases.size} FDS case folder(s) here, marked <i class="bi bi-fire text-danger"></i>. Double-click one to load it.</small>`);
    }
    if (data.dirs.length === 0) {
      list.insertAdjacentHTML('beforeend', '<small class="text-secondary p-2">No subdirectories</small>');
      return;
    }
    data.dirs.forEach(d => {
      const fullPath = _browseCurrentPath ? (_browseCurrentPath.replace(/[\\/]$/, '') + '/' + d) : d;
      const isCase = cases.has(d);
      const a = document.createElement('a');
      a.href = '#';
      a.className = 'list-group-item list-group-item-action bg-dark text-light border-secondary';
      a.innerHTML = `<i class="bi ${isCase ? 'bi-fire text-danger' : 'bi-folder text-warning'} me-2"></i>${_escapeHtml(d)}` +
        (isCase ? '<span class="badge bg-success ms-2">FDS case</span>' : '');
      a.onclick = (e) => { e.preventDefault(); browseTo(fullPath); };
      if (isCase) a.ondblclick = (e) => { e.preventDefault(); _browseLoad(fullPath); };
      list.appendChild(a);
    });
  } catch (e) {
    list.innerHTML = `<small class="text-danger p-2">${_escapeHtml(e.message)}</small>`;
  }
}

function browseUp() {
  const parts = _browseCurrentPath.replace(/[\\/]$/, '').split(/[\\/]/);
  parts.pop();
  // "D:" alone is the current directory on that drive, not its root
  let up = parts.join('/');
  if (/^[A-Za-z]:$/.test(up)) up += '/';
  browseTo(up || '');
}

function _browseLoad(path) {
  document.getElementById('simPath').value = path;
  bootstrap.Modal.getInstance(document.getElementById('browseModal'))?.hide();
  loadSimulation();
}

function browseSelect() {
  if (!_browseCurrentPath) return notify('Open a drive or folder first', 'warning');
  // A folder holding a case loads straight away; any other folder gets the sub-folder search
  _browseLoad(_browseCurrentPath);
}


// ═══════════════════════════════════════════════════════════════════════════
//  PLOT3D VIEWER
// ═══════════════════════════════════════════════════════════════════════════

let plot3dMeta = [];

// output time label: one decimal, two when needed (Plot3D at 2.01 s showed as 2.0 s)
function _fmtT(t) { const s = t.toFixed(2); return s.endsWith('0') ? s.slice(0, -1) : s; }
function _maskOn(id) { const el = document.getElementById(id); return el ? el.checked : true; }

async function fetchPlot3DList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('p3dSelect');
  if (!sel) return;
  try {
    plot3dMeta = await apiGet('/api/plot3d?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, plot3dMeta, 'Plot3D output (DT_PL3D)')) return;
    sel.innerHTML = '<option value="">-- Select dataset --</option>';
    plot3dMeta.forEach((p, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      opt.textContent = `Plot3D (${p.n_timesteps} steps, ${p.quantities.length} quantities)`;
      sel.appendChild(opt);
    });
    _autoPick(sel, onP3dSelected);
  } catch (e) { _listFailed(e, sel); }
}

function onP3dSelected() {
  const idx = parseInt(document.getElementById('p3dSelect').value);
  if (isNaN(idx)) return;
  const p = plot3dMeta[idx];
  const info = document.getElementById('p3dInfoBox');
  if (info) {
    info.classList.remove('d-none');
    info.innerHTML = `<strong>Quantities:</strong> ${p.quantities.map(q=>q.name).join(', ')}<br><strong>Timesteps:</strong> ${p.n_timesteps} | Meshes: ${p.n_meshes}`;
  }
  // Populate quantity dropdown
  const qtySel = document.getElementById('p3dQty');
  if (qtySel) {
    qtySel.innerHTML = '';
    p.quantities.forEach((q, qi) => {
      const opt = document.createElement('option');
      opt.value = qi; opt.textContent = `${q.name} (${q.unit})`;
      qtySel.appendChild(opt);
    });
  }
  // Populate timestep dropdown
  const tSel = document.getElementById('p3dTime');
  if (tSel) {
    tSel.innerHTML = '';
    p.times.forEach((t, ti) => {
      const opt = document.createElement('option');
      opt.value = ti; opt.textContent = `t = ${_fmtT(t)} s`;
      tSel.appendChild(opt);
    });
    _timeSlider(tSel);
  }
}

async function renderPlot3D() {
  const idx = parseInt(document.getElementById('p3dSelect').value);
  if (isNaN(idx)) return alert('Select a Plot3D dataset first');
  showLoading('Rendering Plot3D cut-plane...');
  try {
    const posVal = document.getElementById('p3dPos').value;
    const data = await apiPost('/api/plot3d/render', {
      path: SIM_PATH,
      p3d_index: idx,
      time_idx: parseInt(document.getElementById('p3dTime').value) || 0,
      quantity_idx: parseInt(document.getElementById('p3dQty').value) || 0,
      axis: document.getElementById('p3dAxis').value,
      position: posVal !== '' ? parseFloat(posVal) : null,
      cmap: document.getElementById('p3dCmap').value,
      vmin: numOrNull('p3dVMin'),
      vmax: numOrNull('p3dVMax'),
      show_colorbar: true,
      mask_obstructions: _maskOn('p3dMask'),
    });
    showPlot(data.image_b64, 'Plot3D Cut-Plane');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  SMOKE3D VIEWER
// ═══════════════════════════════════════════════════════════════════════════

let smoke3dMeta = [];
let s3dAnimFrames = [];
let s3dAnimIdx = 0;
let s3dAnimTimer = null;

async function fetchSmoke3DList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('s3dSelect');
  if (!sel) return;
  try {
    smoke3dMeta = await apiGet('/api/smoke3d?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, smoke3dMeta, 'Smoke3D output')) return;
    sel.innerHTML = '<option value="">-- Select dataset --</option>';
    smoke3dMeta.forEach((s, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      opt.textContent = `S3D ${i} — ${s.quantity} (${s.n_timesteps} steps)`;
      sel.appendChild(opt);
    });
    _autoPick(sel, onS3dSelected);
  } catch (e) { _listFailed(e, sel); }
}

function _populateS3dTimesteps(selectId, times) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  sel.innerHTML = '';
  times.forEach((t, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    opt.textContent = `${i}: t = ${_fmtT(t)} s`;
    sel.appendChild(opt);
  });
  _timeSlider(sel);
}

function onS3dSelected() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return;
  const s = smoke3dMeta[idx];
  const info = document.getElementById('s3dInfoBox');
  if (info) {
    info.classList.remove('d-none');
    info.innerHTML = `<strong>${s.quantity}</strong> (${s.unit})<br>Timesteps: ${s.n_timesteps} | Meshes: ${s.n_meshes}`;
  }
  // Populate timestep selectors
  _populateS3dTimesteps('s3dTsSelect', s.times);
  _populateS3dTimesteps('s3dProfTsSelect', s.times);
  // Multi-timestep selector
  const multiSel = document.getElementById('s3dMultiTsSelect');
  if (multiSel) {
    multiSel.innerHTML = '';
    s.times.forEach((t, i) => {
      const opt = document.createElement('option');
      opt.value = t;
      opt.textContent = `${i}: t = ${_fmtT(t)} s`;
      multiSel.appendChild(opt);
    });
  }
  // Update profile direction labels based on axis
  _updateS3dProfileDirs();
}

function _updateS3dProfileDirs() {
  const axis = (document.getElementById('s3dAxis')?.value || 'z').toLowerCase();
  const dirPairs = { x: ['y', 'z'], y: ['x', 'z'], z: ['x', 'y'] };
  const [d1, d2] = dirPairs[axis] || ['x', 'y'];
  const profDir = document.getElementById('s3dProfDir');
  if (profDir) {
    profDir.innerHTML = `<option value="${d1}">${d1.toUpperCase()}</option><option value="${d2}">${d2.toUpperCase()}</option>`;
  }
  // Update time-series labels
  const l1 = document.getElementById('s3dTsPtLabel1');
  const l2 = document.getElementById('s3dTsPtLabel2');
  if (l1) l1.textContent = `${d1} (m)`;
  if (l2) l2.textContent = `${d2} (m)`;
}

function onS3dViewModeChange() {
  const mode = document.getElementById('s3dViewMode')?.value || 'single';
  const panels = ['s3dPanelSingle', 's3dPanelMulti', 's3dPanelAnimation', 's3dPanelProfile', 's3dPanelTimeseries'];
  panels.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.add('d-none');
  });
  const target = {
    single: 's3dPanelSingle', multi: 's3dPanelMulti', animation: 's3dPanelAnimation',
    profile: 's3dPanelProfile', timeseries: 's3dPanelTimeseries'
  }[mode];
  if (target) document.getElementById(target)?.classList.remove('d-none');
  _updateS3dProfileDirs();
}

function _s3dCommonPayload() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  const posVal = document.getElementById('s3dPos').value;
  return {
    path: SIM_PATH,
    smoke_index: idx,
    axis: document.getElementById('s3dAxis').value,
    position: posVal !== '' ? parseFloat(posVal) : null,
    mask_obstructions: _maskOn('s3dMask'),
  };
}

// ── Single Cut-Plane ──
async function renderSmoke3D() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  showLoading('Rendering Smoke3D cut-plane...');
  try {
    const payload = _s3dCommonPayload();
    payload.time_idx = parseInt(document.getElementById('s3dTsSelect').value) || 0;
    payload.cmap = document.getElementById('s3dCmap').value;
    payload.vmin = numOrNull('s3dVMin');
    payload.vmax = numOrNull('s3dVMax');
    payload.show_colorbar = true;
    const data = await apiPost('/api/smoke3d/render', payload);
    showPlot(data.image_b64, 'Smoke3D Cut-Plane');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Multi Timestep Grid ──
async function renderSmoke3DMulti() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  const sel = document.getElementById('s3dMultiTsSelect');
  const times = Array.from(sel.selectedOptions).map(o => parseFloat(o.value));
  if (times.length === 0) return alert('Select at least one timestep');
  showLoading('Generating multi-time grid...');
  try {
    const payload = _s3dCommonPayload();
    payload.timesteps = times;
    payload.cmap = document.getElementById('s3dMultiCmap').value;
    payload.vmin = numOrNull('s3dMultiVMin');
    payload.vmax = numOrNull('s3dMultiVMax');
    const data = await apiPost('/api/smoke3d/render_multi', payload);
    showPlot(data.image_b64, `Smoke3D — ${times.length} timesteps`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Animation ──
async function renderSmoke3DAnimation() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  showLoading('Generating animation frames...');
  try {
    const payload = _s3dCommonPayload();
    payload.t_start = parseFloat(document.getElementById('s3dAnimTStart').value) || 0;
    const tEnd = document.getElementById('s3dAnimTEnd').value;
    payload.t_end = tEnd !== '' ? parseFloat(tEnd) : null;
    payload.n_frames = parseInt(document.getElementById('s3dAnimFrames').value) || 20;
    payload.cmap = document.getElementById('s3dAnimCmap').value;
    payload.vmin = numOrNull('s3dAnimVMin');
    payload.vmax = numOrNull('s3dAnimVMax');
    const data = await apiPost('/api/smoke3d/animation_frames', payload);
    s3dAnimFrames = data.frames;
    s3dAnimIdx = 0;
    hideLoading();
    document.getElementById('s3dAnimControls')?.classList.remove('d-none');
    const slider = document.getElementById('s3dAnimSlider');
    if (slider) { slider.max = s3dAnimFrames.length - 1; slider.value = 0; }
    _s3dAnimShowFrame(0);
  } catch (e) { hideLoading(); alert(e.message); }
}

function _s3dAnimShowFrame(i) {
  if (i < 0 || i >= s3dAnimFrames.length) return;
  s3dAnimIdx = i;
  const f = s3dAnimFrames[i];
  showPlot(f.image_b64, `t = ${_fmtT(f.time)} s`, true);
  const slider = document.getElementById('s3dAnimSlider');
  if (slider) slider.value = i;
  const status = document.getElementById('s3dAnimStatus');
  if (status) status.textContent = `Frame ${i + 1} / ${s3dAnimFrames.length} | t = ${_fmtT(f.time)} s`;
}

function s3dAnimPrev() { _s3dAnimShowFrame(Math.max(0, s3dAnimIdx - 1)); }
function s3dAnimNext() { _s3dAnimShowFrame(Math.min(s3dAnimFrames.length - 1, s3dAnimIdx + 1)); }
function s3dAnimSeek(val) { _s3dAnimShowFrame(parseInt(val)); }

function s3dAnimTogglePlay() {
  const btn = document.getElementById('s3dAnimPlayBtn');
  if (s3dAnimTimer) {
    clearInterval(s3dAnimTimer);
    s3dAnimTimer = null;
    if (btn) btn.innerHTML = '<i class="bi bi-play"></i>';
  } else {
    if (btn) btn.innerHTML = '<i class="bi bi-pause"></i>';
    s3dAnimTimer = setInterval(() => {
      const next = (s3dAnimIdx + 1) % s3dAnimFrames.length;
      _s3dAnimShowFrame(next);
    }, 250);
  }
}

// ── Profile ──
async function renderSmoke3DProfile() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  showLoading('Extracting profile...');
  try {
    const payload = _s3dCommonPayload();
    payload.time_idx = parseInt(document.getElementById('s3dProfTsSelect').value) || 0;
    payload.profile_direction = document.getElementById('s3dProfDir').value;
    payload.profile_position = numOrNull('s3dProfPos');            // blank = middle of the domain
    const data = await apiPost('/api/smoke3d/profile', payload);
    showPlot(data.image_b64, 'Smoke3D Profile');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

// ── Time-Series ──
async function renderSmoke3DTimeseries() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  const axis = (document.getElementById('s3dAxis')?.value || 'z').toLowerCase();
  const dirPairs = { x: ['y', 'z'], y: ['x', 'z'], z: ['x', 'y'] };
  const [d1, d2] = dirPairs[axis] || ['x', 'y'];
  const point = {};
  point[d1] = numOrNull('s3dTsPt1');                               // blank = middle of the domain
  point[d2] = numOrNull('s3dTsPt2');
  showLoading('Extracting time-series...');
  try {
    const payload = _s3dCommonPayload();
    payload.point = point;
    const data = await apiPost('/api/smoke3d/timeseries', payload);
    showPlot(data.image_b64, 'Smoke3D Time-Series');
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  PARTICLE VIEWER
// ═══════════════════════════════════════════════════════════════════════════

let particleMeta = [];

async function fetchParticleList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('partClass');
  if (!sel) return;
  try {
    particleMeta = await apiGet('/api/particles?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, particleMeta, 'particle output (&amp;PART)')) return;
    sel.innerHTML = '<option value="">-- Select class --</option>';
    particleMeta.forEach((p, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      opt.textContent = `${p.class_name} (${p.n_timesteps} steps, ${p.quantities.length} quantities)`;
      sel.appendChild(opt);
    });
    _autoPick(sel, onPartClassSelected);
  } catch (e) { _listFailed(e, sel); }
}

function onPartClassSelected() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return;
  const p = particleMeta[idx];
  const info = document.getElementById('partInfoBox');
  if (info) {
    info.classList.remove('d-none');
    info.innerHTML = `<strong>${p.class_name}</strong><br>Quantities: ${p.quantities.map(q=>q.name).join(', ') || 'none'}<br>Timesteps: ${p.n_timesteps}`;
  }
  // Populate color quantity selectors
  const colorSel = document.getElementById('partColorQty');
  const histSel = document.getElementById('partHistQty');
  [colorSel, histSel].forEach(sel => {
    if (!sel) return;
    sel.innerHTML = sel === colorSel ? '<option value="">None (uniform)</option>' : '';
    p.quantities.forEach(q => {
      const opt = document.createElement('option');
      opt.value = q.name; opt.textContent = `${q.name} (${q.unit})`;
      sel.appendChild(opt);
    });
  });
  if (typeof xParticleQuantities === 'function') xParticleQuantities(p.quantities.map(q => q.name));
  // particles are usually injected after t = 0: open on the first frame that has some
  _indexTime('partTimeIdx', p, 'first particles', true);
  _indexTime('partHistTimeIdx', p, 'first particles', true);
}

function onPartViewModeChange() {
  const mode = document.getElementById('partViewMode')?.value || 'scatter';
  document.getElementById('partPanelScatter')?.classList.toggle('d-none', mode !== 'scatter');
  document.getElementById('partPanelHistogram')?.classList.toggle('d-none', mode !== 'histogram');
  document.getElementById('xPartPanelTracks')?.classList.toggle('d-none', mode !== 'tracks');
  document.getElementById('xPartPanelTs')?.classList.toggle('d-none', mode !== 'timeseries');
}

async function renderParticleScatter() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  showLoading('Rendering particle scatter...');
  try {
    const data = await apiPost('/api/particle/scatter', {
      path: SIM_PATH,
      class_index: idx,
      time_idx: parseInt(document.getElementById('partTimeIdx').value) || 0,
      plane: document.getElementById('partPlane').value,
      color_quantity: document.getElementById('partColorQty').value || null,
      cmap: document.getElementById('partCmap').value,
      show_colorbar: true,
    });
    const tl = data.time !== undefined ? ` | t = ${data.time.toFixed(1)} s` : '';
    showPlot(data.image_b64, data.n_particles ? `Particles: ${data.n_particles} points${tl}` : `Particles: none${tl}`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}

async function renderParticleHistogram() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  const qty = document.getElementById('partHistQty').value;
  if (!qty) return alert('Select a quantity');
  showLoading('Rendering histogram...');
  try {
    const data = await apiPost('/api/particle/histogram', {
      path: SIM_PATH,
      class_index: idx,
      quantity: qty,
      time_idx: parseInt(document.getElementById('partHistTimeIdx').value) || 0,
      bins: parseInt(document.getElementById('partHistBins').value) || 50,
    });
    showPlot(data.image_b64, `Particle Histogram${data.time !== undefined ? ' | t = ' + data.time.toFixed(1) + ' s' : ''}`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  ISOSURFACE VIEWER
// ═══════════════════════════════════════════════════════════════════════════

let isoMeta = [];

async function fetchIsosurfaceList() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  const sel = document.getElementById('isoSelect');
  if (!sel) return;
  try {
    isoMeta = await apiGet('/api/isosurfaces?path=' + encodeURIComponent(SIM_PATH));
    if (_noData(sel, isoMeta, 'isosurface output (&amp;ISOF)')) return;
    sel.innerHTML = '<option value="">-- Select isosurface --</option>';
    isoMeta.forEach((iso, i) => {
      const opt = document.createElement('option');
      opt.value = i;
      opt.textContent = `Iso ${i} — ${iso.quantity} (${iso.n_timesteps} steps)`;
      sel.appendChild(opt);
    });
    _autoPick(sel, onIsoSelected);
  } catch (e) { _listFailed(e, sel); }
}

function onIsoSelected() {
  const idx = parseInt(document.getElementById('isoSelect').value);
  if (isNaN(idx)) return;
  const iso = isoMeta[idx];
  const info = document.getElementById('isoInfoBox');
  if (info) {
    info.classList.remove('d-none');
    info.innerHTML = `<strong>${iso.quantity}</strong> (${iso.unit})<br>Timesteps: ${iso.n_timesteps}<br>Color data: ${iso.has_color_data ? 'Yes' : 'No'}`;
  }
  // open on the first output time at which the surface exists (often not t = 0)
  _indexTime('isoTimeIdx', iso, 'surface first appears', true);
}

function _isoTimeLabel() {
  _indexTime('isoTimeIdx', isoMeta[parseInt(document.getElementById('isoSelect').value)], 'surface first appears');
}

function _indexTime(inputId, meta, firstText, setFirst) {
  // An output-index box with the matching time in seconds below it; optionally jump to the first non-empty frame
  const ti = document.getElementById(inputId);
  if (!ti || !meta) return;
  ti.max = Math.max(0, meta.n_timesteps - 1);
  if (setFirst) ti.value = Math.min(meta.first_frame || 0, ti.max);
  let lab = document.getElementById(inputId + 'Label');
  if (!lab) {
    lab = document.createElement('div');
    lab.id = inputId + 'Label';
    lab.className = 'form-text';
    ti.after(lab);
    ti.addEventListener('input', () => _indexTime(inputId, ti._meta, ti._firstText));
  }
  ti._meta = meta; ti._firstText = firstText;
  const times = meta.times || [];
  const i = Math.min(Math.max(parseInt(ti.value) || 0, 0), times.length - 1);
  lab.textContent = (times.length ? `t = ${times[i].toFixed(1)} s` : '') +
    (meta.first_frame > 0 ? ` · ${firstText} at index ${meta.first_frame}` : '');
}

async function renderIsosurface() {
  const idx = parseInt(document.getElementById('isoSelect').value);
  if (isNaN(idx)) return alert('Select an isosurface first');
  showLoading('Rendering isosurface projection...');
  try {
    const data = await apiPost('/api/isosurface/render', {
      path: SIM_PATH,
      iso_index: idx,
      time_idx: parseInt(document.getElementById('isoTimeIdx').value) || 0,
      plane: document.getElementById('isoPlane').value,
      cmap: document.getElementById('isoCmap').value,
      show_colorbar: true,
    });
    const tl = data.time !== undefined ? ` | t = ${data.time.toFixed(1)} s` : '';
    showPlot(data.image_b64, data.n_vertices ? `Isosurface: ${data.n_vertices} vertices${tl}` : `Isosurface: empty${tl}`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  PERFORMANCE VIEWER (CPU + STEPS)
// ═══════════════════════════════════════════════════════════════════════════

let perfCpuMeta = {};
let perfStepsMeta = {};

async function fetchPerfMeta() {
  if (!SIM_PATH) return _noSim();
  updateNavStatus();
  try {
    perfCpuMeta = await apiGet('/api/cpu?path=' + encodeURIComponent(SIM_PATH));
    perfStepsMeta = await apiGet('/api/steps?path=' + encodeURIComponent(SIM_PATH));
    // CHID_cpu.csv is only written at the end of a run (or every DT_CPU) — fall back to steps
    const src = document.getElementById('perfSource');
    if (src && src.value === 'cpu' && !(perfCpuMeta.columns || []).length && (perfStepsMeta.columns || []).length) src.value = 'steps';
    onPerfSourceChange();
  } catch (e) { _listFailed(e); }
}

function onPerfSourceChange() {
  const source = document.getElementById('perfSource')?.value || 'cpu';
  const meta = source === 'cpu' ? perfCpuMeta : perfStepsMeta;
  const info = document.getElementById('perfInfoBox');
  const list = document.getElementById('perfCheckboxList');
  if (!list) return;

  if (!meta.columns || meta.columns.length === 0) {
    list.innerHTML = `<small class="text-secondary">No ${source} data available${source === 'cpu' ? ' (CHID_cpu.csv is written when the run ends, or every DT_CPU)' : ''}.</small>`;
    if (info) { info.classList.remove('d-none'); info.innerHTML = `<span class="text-warning">No ${source} data found.</span>`; }
    return;
  }

  if (info) {
    info.classList.remove('d-none');
    info.innerHTML = source === 'cpu'
      ? `<strong>Routines:</strong> ${meta.columns.length}<br><strong>MPI ranks:</strong> ${meta.n_ranks || 0} <span class="text-secondary">(one bar per rank)</span>`
      : `<strong>Columns:</strong> ${meta.columns.length}<br><strong>Sim. time:</strong> ${(meta.t_start||0).toFixed(1)} – ${(meta.t_end||0).toFixed(1)} s`;
  }

  list.innerHTML = '';
  meta.columns.forEach((col, i) => {
    if (col === 'Time') return;
    const div = document.createElement('div');
    div.className = 'form-check';
    const checked = i < 4 ? 'checked' : '';
    div.innerHTML = `<input class="form-check-input" type="checkbox" id="perf_${i}" value="${col}" ${checked}><label class="form-check-label small" for="perf_${i}">${col}</label>`;
    list.appendChild(div);
  });
}

function _getCheckedPerfCols() {
  const cols = [];
  document.querySelectorAll('[id^="perf_"]').forEach(cb => {
    if (cb.checked && cb.type === 'checkbox') cols.push(cb.value);
  });
  return cols;
}

function perfSelectAll() {
  document.querySelectorAll('[id^="perf_"]').forEach(cb => { if (cb.type === 'checkbox') cb.checked = true; });
}
function perfSelectNone() {
  document.querySelectorAll('[id^="perf_"]').forEach(cb => { if (cb.type === 'checkbox') cb.checked = false; });
}

async function renderPerformance() {
  const cols = _getCheckedPerfCols();
  const source = document.getElementById('perfSource').value;
  const meta = source === 'cpu' ? perfCpuMeta : perfStepsMeta;
  if (!(meta && meta.columns && meta.columns.length))
    return alert(source === 'cpu' ? 'No CHID_cpu.csv in this case: FDS writes it when the run ends (or every DT_CPU). Choose Timestep Data.'
                                  : 'No CHID_steps.csv data in this case.');
  if (cols.length === 0) return alert('Select at least one column');
  const apiUrl = source === 'cpu' ? '/api/cpu/render' : '/api/steps/render';

  showLoading(`Plotting ${source} data...`);
  try {
    const tStart = numOrNull('perfTStart');
    const tEnd = numOrNull('perfTEnd');
    const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
    const data = await apiPost(apiUrl, {
      path: SIM_PATH,
      columns: cols,
      time_range: timeRange,
      show_grid: document.getElementById('perfShowGrid')?.checked !== false,
    });
    showPlot(data.image_b64, `${source.toUpperCase()}: ${cols.length} columns`);
    hideLoading();
  } catch (e) { hideLoading(); alert(e.message); }
}


// ═══════════════════════════════════════════════════════════════════════════
//  DOWNLOAD HELPER
// ═══════════════════════════════════════════════════════════════════════════

function _downloadBlob(blob, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(a.href);
}


// ═══════════════════════════════════════════════════════════════════════════
//  HIGH-RES PNG DOWNLOAD (300 DPI)
// ═══════════════════════════════════════════════════════════════════════════

function _getExportTheme() {
  const el = document.getElementById('exportTheme');
  if (el) return el.value;
  // Follow the app theme: light / sky-blue UI → print-friendly light figures
  return (document.documentElement.getAttribute('data-theme') || 'dark') === 'dark' ? 'dark' : 'light';
}

function _getExportDpi() {
  const el = document.getElementById('exportDpi');
  return el ? parseInt(el.value) || 300 : 300;
}

async function _downloadHighResPNG(dataType, extraPayload) {
  if (_shownView) return downloadViewHD();
  showLoading('Generating high-res PNG (300 DPI)...');
  try {
    const payload = Object.assign({ path: SIM_PATH, data_type: dataType,
      dpi: _getExportDpi(), theme: _getExportTheme() }, extraPayload || {});
    const resp = await fetch('/api/download/png', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || `${dataType}_highres.png`;
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert('PNG download error: ' + e.message); }
}

async function _downloadPNGSequence(dataType, extraPayload) {
  const nFrames = extraPayload.n_frames || 20;
  showLoading(`Generating PNG sequence (${nFrames} frames @ 300 DPI)...`);
  try {
    const payload = Object.assign({ path: SIM_PATH, data_type: dataType,
      dpi: _getExportDpi(), theme: _getExportTheme() }, extraPayload || {});
    const resp = await fetch('/api/download/png/sequence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || `${dataType}_sequence.zip`;
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert('PNG sequence download error: ' + e.message); }
}

// ── Slice high-res download ──
async function downloadSliceHighResPNG() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const payload = _slicePayload();
  payload.timestep = parseFloat(document.getElementById('tsSelect').value) || 0;
  await _downloadHighResPNG('slice', payload);
}

async function downloadSlicePNGSequence() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const payload = _slicePayload();
  payload.t_start = numOrNull('animTStart') || 0;
  payload.t_end = numOrNull('animTEnd');
  payload.n_frames = parseInt(document.getElementById('animFrames')?.value) || 20;
  await _downloadPNGSequence('slice', payload);
}

// ── Boundary high-res download ──
async function downloadBoundaryHighResPNG() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');
  const payload = _bndfPayload();
  payload.timestep = parseFloat(document.getElementById('bndfTsSelect').value) || 0;
  await _downloadHighResPNG('boundary', payload);
}

// ── Slice multi-timestep separate PNGs (ZIP) ──
async function downloadSliceMultiSeparatePNGs() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const sel = document.getElementById('tsMultiSelect');
  const times = Array.from(sel.selectedOptions).map(o => parseFloat(o.value));
  if (times.length < 1) return alert('Select at least 1 timestep');

  showLoading(`Generating ${times.length} separate HD PNGs (shared color scale)...`);
  try {
    const payload = _slicePayload();
    payload.timesteps = times;
    payload.dpi = _getExportDpi();
    payload.theme = _getExportTheme();
    const resp = await fetch('/api/download/slice/multi_pngs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || 'slice_multi.zip';
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert('Download error: ' + e.message); }
}

// ── Boundary multi-timestep separate PNGs (ZIP) ──
async function downloadBoundaryMultiSeparatePNGs() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');
  const sel = document.getElementById('bndfTsMultiSelect');
  const times = Array.from(sel.selectedOptions).map(op => parseFloat(op.value));
  if (times.length < 1) return alert('Select at least 1 timestep');

  showLoading(`Generating ${times.length} separate HD PNGs (shared color scale)...`);
  try {
    const payload = _bndfPayload();
    payload.timesteps = times;
    payload.dpi = _getExportDpi();
    payload.theme = _getExportTheme();
    const resp = await fetch('/api/download/boundary/multi_pngs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (!resp.ok) { const err = await resp.json(); throw new Error(err.error); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || 'boundary_multi.zip';
    _downloadBlob(blob, fname);
    hideLoading();
  } catch (e) { hideLoading(); alert('Download error: ' + e.message); }
}

async function downloadBoundaryPNGSequence() {
  const o = _getSelectedObst();
  if (!o) return alert('Select an obstruction first');
  const payload = _bndfPayload();
  payload.t_start = numOrNull('bndfAnimTStart') || 0;
  payload.t_end = numOrNull('bndfAnimTEnd');
  payload.n_frames = parseInt(document.getElementById('bndfAnimFrames')?.value) || 20;
  await _downloadPNGSequence('boundary', payload);
}

// ── Device high-res download ──
async function downloadDeviceHighResPNG() {
  const ids = _getCheckedDeviceIds('devc_');
  if (ids.length === 0) return alert('Select at least one device');
  const tStart = numOrNull('devcTStart');
  const tEnd = numOrNull('devcTEnd');
  const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
  await _downloadHighResPNG('device', { device_ids: ids, time_range: timeRange });
}

// ── HRR high-res download ──
async function downloadHRRHighResPNG() {
  const cols = _getCheckedHRRColumns();
  if (cols.length === 0) return alert('Select at least one column');
  const tStart = numOrNull('hrrTStart');
  const tEnd = numOrNull('hrrTEnd');
  const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
  await _downloadHighResPNG('hrr', { columns: cols, time_range: timeRange });
}

// ── Plot3D high-res download ──
async function downloadPlot3DHighResPNG() {
  const idx = parseInt(document.getElementById('p3dSelect').value);
  if (isNaN(idx)) return alert('Select a Plot3D dataset first');
  const posVal = document.getElementById('p3dPos').value;
  await _downloadHighResPNG('plot3d', {
    p3d_index: idx,
    time_idx: parseInt(document.getElementById('p3dTime').value) || 0,
    quantity_idx: parseInt(document.getElementById('p3dQty').value) || 0,
    axis: document.getElementById('p3dAxis').value,
    position: posVal !== '' ? parseFloat(posVal) : null,
    cmap: document.getElementById('p3dCmap').value,
    vmin: numOrNull('p3dVMin'),
    vmax: numOrNull('p3dVMax'),
    mask_obstructions: _maskOn('p3dMask'),
  });
}

// ── Smoke3D high-res download ──
async function downloadSmoke3DHighResPNG() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  const posVal = document.getElementById('s3dPos').value;
  await _downloadHighResPNG('smoke3d', {
    smoke_index: idx,
    time_idx: parseInt(document.getElementById('s3dTsSelect').value) || 0,
    axis: document.getElementById('s3dAxis').value,
    position: posVal !== '' ? parseFloat(posVal) : null,
    cmap: document.getElementById('s3dCmap').value,
    vmin: numOrNull('s3dVMin'),
    vmax: numOrNull('s3dVMax'),
    mask_obstructions: _maskOn('s3dMask'),
  });
}

async function downloadSmoke3DPNGSequence() {
  const idx = parseInt(document.getElementById('s3dSelect').value);
  if (isNaN(idx)) return alert('Select a Smoke3D dataset first');
  const posVal = document.getElementById('s3dPos').value;
  await _downloadPNGSequence('smoke3d', {
    smoke_index: idx,
    axis: document.getElementById('s3dAxis').value,
    position: posVal !== '' ? parseFloat(posVal) : null,
    cmap: document.getElementById('s3dCmap').value,
    vmin: numOrNull('s3dVMin'),
    vmax: numOrNull('s3dVMax'),
    mask_obstructions: _maskOn('s3dMask'),
    t_start: 0,
    t_end: null,
    n_frames: 20,
  });
}

// ── Particle high-res download ──
async function downloadParticleHighResPNG() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  await _downloadHighResPNG('particle', {
    class_index: idx,
    time_idx: parseInt(document.getElementById('partTimeIdx').value) || 0,
    plane: document.getElementById('partPlane').value,
    color_quantity: document.getElementById('partColorQty').value || null,
    cmap: document.getElementById('partCmap').value,
  });
}

async function downloadParticlePNGSequence() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  await _downloadPNGSequence('particle', {
    class_index: idx,
    plane: document.getElementById('partPlane').value,
    color_quantity: document.getElementById('partColorQty').value || null,
    cmap: document.getElementById('partCmap').value,
    t_start: 0,
    t_end: null,
    n_frames: 20,
  });
}

// ── Isosurface high-res download ──
async function downloadIsosurfaceHighResPNG() {
  const idx = parseInt(document.getElementById('isoSelect').value);
  if (isNaN(idx)) return alert('Select an isosurface first');
  await _downloadHighResPNG('isosurface', {
    iso_index: idx,
    time_idx: parseInt(document.getElementById('isoTimeIdx').value) || 0,
    plane: document.getElementById('isoPlane').value,
    cmap: document.getElementById('isoCmap').value,
  });
}

// ── Performance (CPU/Steps) high-res download ──
async function downloadPerfHighResPNG() {
  const cols = _getCheckedPerfCols();
  const source = document.getElementById('perfSource').value;
  const meta = source === 'cpu' ? perfCpuMeta : perfStepsMeta;
  if (!(meta && meta.columns && meta.columns.length))
    return alert(source === 'cpu' ? 'No CHID_cpu.csv in this case: FDS writes it when the run ends (or every DT_CPU). Choose Timestep Data.'
                                  : 'No CHID_steps.csv data in this case.');
  if (cols.length === 0) return alert('Select at least one column');
  const tStart = numOrNull('perfTStart');
  const tEnd = numOrNull('perfTEnd');
  const timeRange = (tStart !== null || tEnd !== null) ? [tStart ?? -1e30, tEnd ?? 1e30] : null;
  await _downloadHighResPNG(source, { columns: cols, time_range: timeRange });
}


// HD PNG of exactly what is on screen (multi-time grids, profiles, time series, comparisons, ...)
async function downloadViewHD() {
  if (!_shownView) return alert('Render a plot first');
  const dpi = _getExportDpi();
  showLoading(`Generating HD PNG (${dpi} DPI)...`);
  try {
    const resp = await fetch('/api/download/view', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ dpi, theme: _getExportTheme() }, _shownView))
    });
    if (!resp.ok) { const e = await resp.json().catch(() => ({})); throw new Error(e.error || `HTTP ${resp.status}`); }
    const blob = await resp.blob();
    const fname = resp.headers.get('Content-Disposition')?.match(/filename="?(.+?)"?$/)?.[1] || 'view_hd.png';
    _downloadBlob(blob, fname);
  } catch (e) { alert('PNG download error: ' + e.message); }
  finally { hideLoading(); }
}

function downloadCurrentImage() {
  const img = document.getElementById('plotImage');
  if (!img || !img.src || img.classList.contains('d-none')) return alert('No plot to download');
  const badge = document.getElementById('displayBadge');
  const title = badge ? badge.textContent : 'plot';
  const fname = title.replace(/[^a-zA-Z0-9_\-\.]/g, '_').replace(/_+/g, '_').slice(0, 80) + '.png';
  const a = document.createElement('a');
  a.href = img.src;
  a.download = fname;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}


// ═══════════════════════════════════════════════════════════════════════════
//  ON PAGE LOAD
// ═══════════════════════════════════════════════════════════════════════════

document.addEventListener('DOMContentLoaded', () => {
  updateNavStatus();
  const pathEl = document.getElementById('simPath');
  if (pathEl) {
    renderRecentCases();
    // Home page: show what is loaded (and check the remembered case still exists)
    if (SIM_PATH) { pathEl.value = SIM_PATH; loadSimulation({ reopen: true }); }
    else pathEl.focus();
  }
});


// ═══════════════════════════════════════════════════════════════════════════
//  KEYBOARD SHORTCUTS — Space: play/pause, ←/→: step frame, Home/End: first/last
// ═══════════════════════════════════════════════════════════════════════════

document.addEventListener('keydown', (e) => {
  const tag = (e.target.tagName || '').toLowerCase();
  if (['input', 'select', 'textarea'].includes(tag) || e.ctrlKey || e.metaKey || e.altKey) return;
  const page = window.location.pathname;

  let n, idx, show, toggle;
  if (page === '/smoke3d') {
    n = s3dAnimFrames.length; idx = s3dAnimIdx;
    show = _s3dAnimShowFrame; toggle = s3dAnimTogglePlay;
  } else if (page === '/slices' || page === '/boundaries') {
    n = animFrames.length; idx = animIdx;
    const slice = page === '/slices';
    show = (i) => { animIdx = i; (slice ? _showAnimFrame : _showBndfAnimFrame)(i); };
    toggle = slice ? toggleSlicePlayback : toggleBndfPlayback;
  } else {
    return;
  }
  if (!n) return;

  const targets = { ArrowLeft: Math.max(0, idx - 1), ArrowRight: Math.min(n - 1, idx + 1), Home: 0, End: n - 1 };
  if (e.code === 'Space') {
    e.preventDefault();
    toggle();
  } else if (e.key in targets) {
    e.preventDefault();
    show(targets[e.key]);
  }
});
