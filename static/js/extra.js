/* ═══════════════════════════════════════════════════════════
   Extended fdsreader capabilities — overview, 3-D scene, and the
   extra controls on the existing viewers. Relies on viewer.js
   (SIM_PATH, apiGet/apiPost, showLoading/hideLoading, showPlot, numOrNull).
   ═══════════════════════════════════════════════════════════ */

const _esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const _f = (v, d = 3) => (v === null || v === undefined || !isFinite(v)) ? '—' : Number(Number(v).toPrecision(d)).toString();

function _needSim() {
  if (!SIM_PATH) { alert('Load a simulation on the Home page first.'); return false; }
  return true;
}

async function _postDownload(url, payload, fallbackName) {
  showLoading('Preparing download…');
  try {
    const resp = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ path: SIM_PATH }, payload)) });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    const blob = await resp.blob();
    const cd = resp.headers.get('Content-Disposition') || '';
    const m = cd.match(/filename\*?=(?:UTF-8'')?"?([^";]+)"?/i);
    _downloadBlob(blob, m ? decodeURIComponent(m[1]) : fallbackName);
  } catch (e) { alert(e.message); }
  finally { hideLoading(); }
}

async function _renderTo(url, payload, title) {
  if (!_needSim()) return null;
  showLoading('Rendering…');
  try {
    const data = await apiPost(url, Object.assign({ path: SIM_PATH }, payload));
    if (data.image_b64) showPlot(data.image_b64, title || 'Result');
    return data;
  } catch (e) { alert(e.message); return null; }
  finally { hideLoading(); }
}

function _timeRange(a, b) {
  const t0 = numOrNull(a), t1 = numOrNull(b);
  return (t0 === null && t1 === null) ? null : [t0 ?? -1e30, t1 ?? 1e30];
}

// ═══ OVERVIEW ═══════════════════════════════════════════════

async function ovLoad() {
  const sum = document.getElementById('ovSummary');
  if (!SIM_PATH) { _noSim(); sum.innerHTML = '<span class="text-warning">No simulation loaded — load one on the <a class="text-info" href="/">Home</a> page.</span>'; return; }
  document.getElementById('ovPath').textContent = SIM_PATH;
  showLoading('Reading simulation overview…');
  try {
    const o = await apiGet('/api/overview?path=' + encodeURIComponent(SIM_PATH));
    const kv = (k, v) => `<div class="col-6 col-md-3 col-xl-2"><div class="small text-secondary">${k}</div><div class="fw-semibold">${v}</div></div>`;
    sum.innerHTML = `<div class="row g-3">
      ${kv('CHID', _esc(o.chid))}${kv('Title', _esc(o.title) || '—')}${kv('FDS version', _esc(o.fds_version))}
      ${kv('fdsreader', _esc(o.fdsreader_version))}${kv('Time range', (o.time_range || []).map(t => _f(t, 5)).join(' – ') + ' s')}
      ${kv('HRRPUV cutoff', _f(o.hrrpuv_cutoff, 4) + ' kW/m³')}${kv('Meshes', o.meshes.length)}${kv('Cells', o.total_cells.toLocaleString('en-GB'))}
      ${kv('Obstructions', o.obstructions.length)}${kv('Surfaces', o.surfaces.length)}${kv('Vents', o.vents.length)}${kv('.smv', '<span class="small">' + _esc(o.smv_file) + '</span>')}
    </div>` + xLoadErrorsHtml(o.load_errors, o.bndf_fix);
    const out = o.out || {};
    document.getElementById('ovOut').innerHTML = !out.exists ? '<span class="text-secondary">No .out file found.</span>' :
      `<div class="mb-2">${out.completed ? '<span class="badge bg-success">FDS completed successfully</span>' :
        '<span class="badge bg-warning text-dark">Not completed (running or stopped)</span>'}
        ${out.last_sim_time !== null && out.last_sim_time !== undefined ? ` <span class="ms-2">last simulated time: <strong>${_f(out.last_sim_time, 6)} s</strong> of ${_f((o.time_range || [])[1], 6)} s</span>` : ''}</div>
       ${out.stop_message ? `<div class="mb-2"><code>${_esc(out.stop_message)}</code></div>` : ''}
       <pre class="snippet" style="max-height:220px">${_esc(out.tail)}</pre>`;

    const links = { slices: '/slices', geomslices: '/scene', 'boundary obstructions': '/boundaries', 'geom boundaries': '/scene',
      plot3d: '/plot3d', smoke3d: '/smoke3d', profiles: '/profiles', isosurfaces: '/isosurfaces', particles: '/particles',
      devices: '/devices', 'hrr columns': '/hrr', cpu: '/performance', steps: '/performance' };
    document.getElementById('ovInventory').innerHTML = '<thead><tr><th>Data</th><th>Count</th><th>Quantities</th></tr></thead><tbody>' +
      Object.entries(o.inventory).map(([k, v]) => `<tr class="${v.count ? '' : 'text-secondary'}"><td>${v.count ? `<a class="text-info" href="${links[k] || '#'}">${k}</a>` : k}</td>
        <td>${v.count}</td><td class="small">${_esc((v.quantities || []).slice(0, 12).join(', '))}${(v.quantities || []).length > 12 ? ' …' : ''}</td></tr>`).join('') + '</tbody>';

    document.getElementById('ovMeshes').innerHTML = '<thead><tr><th>ID</th><th>IJK</th><th>Cells</th><th>Extent (m)</th><th>Obst.</th></tr></thead><tbody>' +
      o.meshes.map(m => `<tr><td>${_esc(m.id)}</td><td>${m.ijk.join('×')}</td><td>${m.cells.toLocaleString('en-GB')}</td>
        <td class="small">${m.extent ? m.extent.map(v => _f(v, 4)).join(', ') : '—'}</td><td>${m.n_obstructions}</td></tr>`).join('') + '</tbody>';

    document.getElementById('ovSurfaces').innerHTML = '<thead><tr><th>Surface</th><th>Colour</th><th>ε</th><th>T<sub>m</sub></th></tr></thead><tbody>' +
      o.surfaces.map(s => `<tr><td>${_esc(s.name)}</td><td>${s.rgb && s.rgb.length === 3 && s.rgb[0] >= 0 ?
        `<span style="display:inline-block;width:14px;height:14px;border-radius:3px;background:rgb(${s.rgb.map(c => Math.round(c <= 1 ? c * 255 : c)).join(',')})"></span>` : '—'}</td>
        <td>${_f(s.emissivity, 3)}</td><td>${_f(s.tmpm, 4)}</td></tr>`).join('') + '</tbody>';
    document.getElementById('ovVents').innerHTML = '<thead><tr><th>Vent surface</th><th>Meshes</th><th>Open / close (s)</th></tr></thead><tbody>' +
      (o.vents.length ? o.vents.map(v => `<tr><td>${_esc(v.surface)}</td><td class="small">${_esc(v.meshes.join(', '))}</td>
        <td>${_f(v.open_time, 4)} / ${_f(v.close_time, 4)}</td></tr>`).join('') : '<tr><td colspan="3" class="text-secondary">No vents parsed</td></tr>') + '</tbody>';

    document.getElementById('ovObsts').innerHTML = '<thead><tr><th>ID</th><th>Bounding box (m)</th><th>BNDF</th><th>Faces</th><th>Quantities</th><th>Visible</th></tr></thead><tbody>' +
      o.obstructions.map(b => `<tr><td>${_esc(b.id)}</td><td class="small">${b.bbox ? b.bbox.map(v => _f(v, 4)).join(', ') : '—'}</td>
        <td>${b.has_bndf ? '<i class="bi bi-check-lg text-success"></i>' : ''}</td><td>${(b.orientations || []).join(' ')}</td>
        <td class="small">${_esc((b.quantities || []).join(', '))}</td>
        <td class="small">${b.visible_fraction === undefined ? '—' : b.visible_fraction >= 0.999 ? 'always' :
          (b.visible_from_to ? `${_f(b.visible_from_to[0], 4)}–${_f(b.visible_from_to[1], 4)} s (${Math.round(100 * b.visible_fraction)} %)` : 'never')}</td></tr>`).join('') + '</tbody>';

    const st = o.settings || {};
    document.getElementById('ovSettings').innerHTML = Object.entries(st).map(([k, v]) =>
      `<div class="form-check form-switch"><input class="form-check-input" type="checkbox" id="ovSet_${k}" ${v ? 'checked' : ''} onchange="ovSetting('${k}', this.checked)">
       <label class="form-check-label" for="ovSet_${k}"><code>${k}</code></label></div>`).join('');
  } catch (e) {
    sum.innerHTML = `<span class="text-danger">${_esc(e.message)}</span> — <a href="/" class="text-info">reload it, or load another case, on the Home page</a>.`;
  } finally { hideLoading(); }
}

async function ovSetting(name, value) {
  try { await apiPost('/api/settings', { settings: { [name]: value } }); }
  catch (e) { alert(e.message); }
}

async function ovReload() {
  if (!_needSim()) return;
  showLoading('Re-reading case…');
  try { await apiPost('/api/reload', { path: SIM_PATH }); }
  catch (e) { alert(e.message); }
  finally { hideLoading(); }
  ovLoad();
}

async function ovLayout() {
  if (!_needSim()) return;
  showLoading('Drawing geometry…');
  try {
    const d = await apiPost('/api/geometry/layout', { path: SIM_PATH, time: numOrNull('ovLayoutTime'),
      show_devices: document.getElementById('ovLayoutDevc').checked });
    document.getElementById('ovLayoutArea').innerHTML = `<img src="${d.image_b64}" class="img-fluid rounded" alt="geometry layout">`;
  } catch (e) { alert(e.message); }
  finally { hideLoading(); }
}

function ovExport() {
  if (!_needSim()) return;
  const kind = document.getElementById('ovExpKind').value;
  const raw = document.getElementById('ovExpIndex').value.trim();
  const index = kind === 'all' ? null : (/^\d+$/.test(raw) ? parseInt(raw) : raw);
  _postDownload('/api/export/raw', { kind, index }, 'export.zip');
}

// ═══ 3-D SCENE ══════════════════════════════════════════════

let scOpts = null;

async function scInit() {
  if (!SIM_PATH) { _noSim(); document.getElementById('scNotes').innerHTML = '<span class="text-warning">No simulation loaded — <a href="/" class="text-info">load one on the Home page</a>.</span>'; return; }
  updateNavStatus();
  try {
    scOpts = await apiGet('/api/scene/options?path=' + encodeURIComponent(SIM_PATH));
  } catch (e) { _listFailed(e); document.getElementById('scNotes').textContent = e.message; return; }
  const fill = (id, items, layer) => {
    const el = document.getElementById(id);
    const list = (items || []).filter(Boolean);
    el.innerHTML = list.length ? list.map(o => `<option value="${o.index}">${_esc(o.label)}</option>`).join('') : '<option value="">— none in this case —</option>';
    el.disabled = !list.length;
    const cb = document.getElementById(layer);
    if (cb && !list.length) { cb.disabled = true; cb.checked = false; }
  };
  fill('scIso', scOpts.isosurfaces, 'scL_iso');
  fill('scSlice', scOpts.slices, 'scL_slice');
  fill('scPart', scOpts.particles, 'scL_part');
  fill('scGeom', scOpts.geom, 'scL_geom');
  // GEOM is usually the terrain or the building itself: on by default, as in the Smokeview page
  if ((scOpts.geom || []).length) document.getElementById('scL_geom').checked = true;
  const geomSel = document.getElementById('scGeom'), geomCol = document.getElementById('scGeomColour');
  const syncGeomColour = () => {      // GEOM shapes (no boundary output) can only be coloured by SURF
    const shapes = geomSel.value === '-1';
    if (shapes) geomCol.value = 'surface';
    geomCol.disabled = shapes;
  };
  geomSel.addEventListener('change', syncGeomColour); syncGeomColour();
  fill('scGslice', scOpts.geomslices, 'scL_gslc');
  fill('scSmoke', scOpts.smoke3d, 'scL_smoke');
  const obstOp = document.getElementById('scObstOpacity');
  obstOp.addEventListener('input', () => {      // restyle in place: no new request for a see-through change
    document.getElementById('scObstOpacityV').textContent = (+obstOp.value).toFixed(2);
    const g = document.getElementById('scPlot'), idx = [], ops = [];
    (g.data || []).forEach((t, k) => { if (t.meta && t.meta.fds_alpha !== undefined) { idx.push(k); ops.push(+obstOp.value * t.meta.fds_alpha); } });
    if (idx.length) Plotly.restyle(g, { opacity: ops }, idx);
  });
  for (const [id, fmt] of [['scSmokeOpacity', v => (+v).toFixed(2)], ['scSmokeThr', v => v]]) {
    const el = document.getElementById(id);
    el.addEventListener('input', () => { document.getElementById(id + 'V').textContent = fmt(el.value); });
  }
  const isoSel = document.getElementById('scIso');
  const setLevels = () => {
    const iso = (scOpts.isosurfaces || [])[parseInt(isoSel.value)];
    document.getElementById('scIsoLevel').innerHTML = '<option value="">all levels</option>' +
      ((iso && iso.levels) || []).map((v, i) => `<option value="${i}">level ${v}</option>`).join('');
  };
  isoSel.addEventListener('change', setLevels); setLevels();
  const [t0, t1] = scOpts.time_range || [0, 0];
  const rng = document.getElementById('scTime'), num = document.getElementById('scTimeNum');
  rng.min = t0; rng.max = t1; rng.step = Math.max((t1 - t0) / 200, 0.01); rng.value = t1; num.value = t1;
  if (scOpts.t_end != null && scOpts.t_end > t1 + 1e-6)      // the .smv T_END was never reached
    document.getElementById('scTimeInfo').textContent = `run stopped at ${(+t1).toFixed(2)} s of T_END ${scOpts.t_end} s`;
  rng.addEventListener('input', () => { num.value = rng.value; });
  rng.addEventListener('change', () => { if (document.getElementById('scAuto').checked) scRender(); });
  num.addEventListener('change', () => { rng.value = num.value; if (document.getElementById('scAuto').checked) scRender(); });
  const q = new URLSearchParams(location.search);
  if (q.has('iso') && !document.getElementById('scL_iso').disabled) { document.getElementById('scL_iso').checked = true; isoSel.value = q.get('iso'); setLevels(); }
  scRender();
}

async function scRender() {
  if (!_needSim()) return;
  const layers = [...document.querySelectorAll('.sc-layer:checked')].map(c => c.value);
  const val = id => { const el = document.getElementById(id); return el && !el.disabled && el.value !== '' ? el.value : null; };
  showLoading('Building 3D scene…');
  try {
    const d = await apiPost('/api/scene', {
      path: SIM_PATH, time: parseFloat(document.getElementById('scTimeNum').value) || 0, layers,
      iso_index: val('scIso'), iso_level: val('scIsoLevel'), slice_index: val('scSlice'),
      part_index: val('scPart'), geom_index: val('scGeom'), gslice_index: val('scGslice'),
      geom_colour: document.getElementById('scGeomColour')?.value || 'data',
      smoke_index: val('scSmoke'), smoke_detail: document.getElementById('scSmokeDetail').value,
      smoke_opacity: parseFloat(document.getElementById('scSmokeOpacity').value),
      smoke_threshold: parseFloat(document.getElementById('scSmokeThr').value) / 100,
      obst_opacity: parseFloat(document.getElementById('scObstOpacity').value),
    });
    const css = getComputedStyle(document.documentElement);
    const fg = css.getPropertyValue('--text-primary').trim() || '#e0e0f0';
    const ax = t => ({ title: t, color: fg, gridcolor: 'rgba(128,128,160,0.25)', backgroundcolor: 'rgba(0,0,0,0)', showbackground: false });
    Plotly.react('scPlot', d.traces, {
      paper_bgcolor: 'rgba(0,0,0,0)', font: { color: fg }, margin: { l: 0, r: 0, t: 10, b: 0 },
      scene: { aspectmode: 'data', xaxis: ax('x (m)'), yaxis: ax('y (m)'), zaxis: ax('z (m)') },
      legend: { orientation: 'h', y: 0.02 },
    }, { displaylogo: false, responsive: true });
    document.getElementById('scNotes').innerHTML = (d.notes || []).map(_esc).join('<br>');
  } catch (e) { alert(e.message); }
  finally { hideLoading(); }
}

// ═══ SLICE VIEWER EXTRAS ════════════════════════════════════

function _xSlicePayload() {
  const p = _slicePayload();
  p.masked = document.getElementById('xMasked')?.checked || false;
  p.vectors = document.getElementById('xVectors')?.checked || false;
  p.vector_stride = parseInt(document.getElementById('xStride')?.value) || 2;
  const ax = document.getElementById('xCutAxis')?.value || '';
  if (ax) { p.cut_axis = ax; p.cut_value = numOrNull('xCutValue'); }
  return p;
}

function xSliceSelected() {
  const s = _getSelectedSlice();
  const box = document.getElementById('xCutBox');
  if (box) box.classList.toggle('d-none', !(s && (s.type === '3D' || (s.extent_dirs || []).length === 3)));
}

async function xRenderSliceFrame() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const p = _xSlicePayload();
  p.mode = 'frame';
  p.timestep = parseFloat(document.getElementById('tsSelect').value) || 0;
  const d = await _renderTo('/api/slice/advanced', p, `${s.quantity} | t = ${p.timestep}`);
  if (d) _xStats('xSliceStats', d.stats);
}

async function xRenderSliceStat() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const p = _xSlicePayload();
  p.mode = 'stat';
  p.stat = document.getElementById('xStat').value;
  p.time_range = _timeRange('xStatT0', 'xStatT1');
  p.vectors = false;
  const d = await _renderTo('/api/slice/advanced', p, `${s.quantity} | ${p.stat}`);
  if (d) _xStats('xSliceStats', d.stats);
}

function xSliceCsv() {
  const s = _getSelectedSlice();
  if (!s) return alert('Select a slice first');
  const p = _xSlicePayload();
  p.timestep = parseFloat(document.getElementById('tsSelect').value) || 0;
  _postDownload('/api/download/slice_csv', p, 'slice.csv');
}

function _xStats(id, st) {
  const el = document.getElementById(id);
  if (el && st) el.innerHTML = `min ${_f(st.min, 4)} · max ${_f(st.max, 4)}${st.mean !== undefined ? ' · mean ' + _f(st.mean, 4) : ''}`;
}

// ═══ BOUNDARY VIEWER EXTRAS ═════════════════════════════════

async function xRenderBndfStat() {
  if (!_getSelectedObst()) return alert('Select an obstruction first');
  const p = _bndfPayload();
  p.stat = document.getElementById('xBndfStat').value;
  p.time_range = _timeRange('xBndfT0', 'xBndfT1');
  const d = await _renderTo('/api/boundary/stat', p, `${p.quantity} | ${p.stat}`);
  if (d) _xStats('xBndfStats', d.stats);
}

function xBndfCsv() {
  if (!_getSelectedObst()) return alert('Select an obstruction first');
  _postDownload('/api/download/boundary_csv', _bndfPayload(), 'boundary.csv');
}

// ═══ DEVICE VIEWER EXTRAS ═══════════════════════════════════

async function xDeviceStats() {
  const ids = _getCheckedDeviceIds('devc_');
  if (!ids.length) return alert('Select at least one device');
  if (!_needSim()) return;
  showLoading('Computing statistics…');
  try {
    const d = await apiPost('/api/device/stats', { path: SIM_PATH, device_ids: ids, time_range: _timeRange('devcTStart', 'devcTEnd') });
    const rows = d.rows.map(r => `<tr><td>${_esc(r.id)}</td><td>${_esc(r.quantity)}</td><td>${_esc(r.unit)}</td>
      <td class="small">${(r.position || []).map(v => _f(v, 3)).join(', ')}</td>
      ${r.line ? `<td colspan="5" class="text-secondary">line-device point (end of run)</td><td>${_f(r.final, 4)}</td>` :
        `<td>${_f(r.min, 4)}</td><td>${_f(r.max, 4)}</td><td>${_f(r.t_max, 4)}</td><td>${_f(r.mean, 4)}</td><td>${_f(r.std, 3)}</td><td>${_f(r.final, 4)}</td>`}</tr>`).join('');
    const area = document.getElementById('displayArea');
    document.getElementById('placeholderMsg')?.classList.add('d-none');
    document.getElementById('plotImage')?.classList.add('d-none');
    let tbl = document.getElementById('xDevcTable');
    if (!tbl) { tbl = document.createElement('div'); tbl.id = 'xDevcTable'; tbl.className = 'table-responsive text-start'; area.appendChild(tbl); }
    tbl.innerHTML = `<table class="table table-sm small"><thead><tr><th>Device</th><th>Quantity</th><th>Unit</th><th>Position</th>
      <th>Min</th><th>Max</th><th>t at max (s)</th><th>Mean</th><th>Std</th><th>Final</th></tr></thead><tbody>${rows}</tbody></table>`;
    tbl.classList.remove('d-none');
    document.getElementById('displayBadge').textContent = `Statistics: ${d.rows.length} devices`;
  } catch (e) { alert(e.message); }
  finally { hideLoading(); }
}

function xDevicesCsv(all) {
  const ids = all ? [] : _getCheckedDeviceIds('devc_');
  if (!all && !ids.length) return alert('Select at least one device');
  _postDownload('/api/download/devices_csv', { device_ids: ids }, 'devices.csv');
}

// keep the stats table out of the way when a plot is shown again
(function () {
  const orig = typeof showPlot === 'function' ? showPlot : null;
  if (!orig) return;
  window.showPlot = function (src, title, fromAnimation) {
    const t = document.getElementById('xDevcTable');
    if (t) t.classList.add('d-none');
    return orig(src, title, fromAnimation);
  };
})();

// ═══ HRR VIEWER: hrr / mass / ctrl sources ══════════════════

let xCsvMeta = null;

async function xCsvInit() {
  const sel = document.getElementById('xCsvSource');
  if (!sel || !SIM_PATH) return;
  try {
    xCsvMeta = await apiGet('/api/csvdata?path=' + encodeURIComponent(SIM_PATH));
    [...sel.options].forEach(o => {
      const m = xCsvMeta[o.value];
      o.disabled = !m || !m.columns.length;
      o.textContent = `${o.dataset.label} (${m ? m.columns.length : 0} columns)`;
    });
  } catch (e) { /* hrr-only fallback */ }
}

function xCsvSourceChanged() {
  const src = document.getElementById('xCsvSource').value;
  if (src === 'hrr') { fetchHRRMeta(); return; }
  const m = (xCsvMeta || {})[src];
  const list = document.getElementById('hrrCheckboxList');
  list.innerHTML = '';
  (m ? m.columns : []).forEach((c, i) => {
    const div = document.createElement('div');
    div.className = 'form-check';
    div.innerHTML = `<input class="form-check-input" type="checkbox" id="hrr_${i}" value="${_esc(c)}" ${i < 4 ? 'checked' : ''}>
      <label class="form-check-label small" for="hrr_${i}">${_esc(c)}${(m.units || {})[c] ? ` <span class="text-secondary">[${_esc(m.units[c])}]</span>` : ''}</label>`;
    list.appendChild(div);
  });
  const info = document.getElementById('hrrInfoBox');
  if (info && m) { info.classList.remove('d-none'); info.innerHTML = `<strong>${m.file}</strong><br>Columns: ${m.columns.length} | ${_f(m.t_start, 5)}–${_f(m.t_end, 5)} s`; }
}

function xCsvSource() {
  const el = document.getElementById('xCsvSource');
  return el ? el.value : 'hrr';
}

function xCsvDownload() {
  _postDownload('/api/download/csvdata', { source: xCsvSource() }, 'data.csv');
}

// ═══ PARTICLE VIEWER EXTRAS ═════════════════════════════════

async function xRenderParticleTracks() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  const d = await _renderTo('/api/particle/tracks', {
    class_index: idx, n_tracks: parseInt(document.getElementById('xPartN').value) || 25,
    plane: document.getElementById('xPartPlane').value, color_quantity: document.getElementById('xPartColor').value || null,
  }, 'Particle tracks');
  if (d) document.getElementById('displayBadge').textContent = `${d.n_tracks} tracks of ${d.n_unique_tags} tagged particles`;
}

async function xRenderParticleTimeseries() {
  const idx = parseInt(document.getElementById('partClass').value);
  if (isNaN(idx)) return alert('Select a particle class first');
  await _renderTo('/api/particle/timeseries', { class_index: idx, quantity: document.getElementById('xPartTsQty').value || null },
    'Particle statistics vs time');
}

function xParticleQuantities(qtys) {
  ['xPartColor', 'xPartTsQty'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = '<option value="">None</option>' + (qtys || []).map(q => `<option>${_esc(q)}</option>`).join('');
  });
}

// ═══ PLOT3D / SMOKE3D statistics ════════════════════════════

async function xVolumeStats(kind) {
  const sel = document.getElementById(kind === 'plot3d' ? 'p3dQty' : 's3dSelect');
  const idx = sel ? parseInt(sel.value) : NaN;
  if (isNaN(idx)) return alert('Select a dataset first');
  const d = await _renderTo('/api/volume/stats', { kind, index: idx }, `${kind} domain statistics`);
  if (d) document.getElementById('displayBadge').textContent =
    `mean ${_f(d.overall.mean, 4)} · std ${_f(d.overall.std, 3)} · min ${_f(d.overall.min, 4)} · max ${_f(d.overall.max, 4)}`;
}


// ═══ LOAD DIAGNOSTICS (Simulation.load_errors) ══════════════

function xLoadErrorsHtml(errs, fix) {
  let html = '';
  if (errs && errs.length) html += `<div class="alert alert-warning small py-2 mb-0 mt-2"><i class="bi bi-exclamation-triangle"></i>
    <strong>fdsreader skipped part of this case</strong> (<code>Simulation.load_errors</code>), so some output is missing:
    <ul class="mb-1">${errs.map(e => `<li><strong>${_esc(e.what)}</strong>: <code>${_esc(e.error)}</code>${e.count > 1 ? ` (${e.count} files)` : ''}</li>`).join('')}</ul>
    Everything else loaded normally; fdsreader could not parse this part of the output files.</div>`;
  if (fix && (fix.moved || fix.dropped)) html += `<div class="alert alert-info small py-2 mb-0 mt-2"><i class="bi bi-wrench-adjustable"></i>
    <strong>Boundary data corrected:</strong> ${fix.moved.toLocaleString('en-GB')} patch(es) on obstruction faces at mesh interfaces were attached
    to the obstruction they lie on (fdsreader numbers them in the wrong mesh)${fix.dropped ? `; ${fix.dropped} could not be placed and were skipped` : ''}.
    ${fix.kept.toLocaleString('en-GB')} patches were already right.</div>`;
  return html;
}

// ═══ POINT LOCATOR (Mesh.coordinate_to_index / get_obstruction_mask) ═══

async function ovLocate() {
  if (!_needSim()) return;
  const v = id => parseFloat(document.getElementById(id).value);
  const box = document.getElementById('ovLocateOut');
  if ([v('ovLocX'), v('ovLocY'), v('ovLocZ')].some(isNaN)) { box.innerHTML = '<span class="text-warning">Enter x, y and z.</span>'; return; }
  try {
    const r = await apiPost('/api/locate', { path: SIM_PATH, x: v('ovLocX'), y: v('ovLocY'), z: v('ovLocZ'),
      time: numOrNull('ovLocT') ?? 0 });
    const xyz = a => '(' + a.map(c => _f(c, 4)).join(', ') + ')';
    box.innerHTML = (r.note ? `<div class="text-warning mb-1">${_esc(r.note)}</div>` : '') +
      (r.meshes.length ? `<table class="table table-sm mb-2"><thead><tr><th>Mesh</th><th>Cell (i,j,k)</th><th>Cell centre</th><th>Nearest node</th><th>δx, δy, δz (m)</th><th>At t</th></tr></thead><tbody>` +
        r.meshes.map(m => `<tr><td>${_esc(m.mesh)}</td><td>${m.cell_index.join(', ')}</td><td>${xyz(m.cell_centre)}</td><td>${xyz(m.nearest_node)}</td>
          <td>${m.cell_size.map(c => _f(c, 3)).join(', ')}</td><td>${m.solid ? `<span class="badge bg-secondary">solid</span> <span class="text-secondary">${_esc((m.obstructions || []).join(', '))}</span>` : '<span class="badge bg-info text-dark">gas</span>'}</td></tr>`).join('') +
        '</tbody></table>' : '') +
      (r.meshes.length > 1 ? '<div class="text-secondary mb-1">The point lies on a mesh interface: each mesh owns a copy of the boundary.</div>' : '') +
      `<div class="text-secondary">Nearest devices: ${r.nearest_devices.map(d => `${_esc(d.id)} <span class="text-secondary">(${_f(d.distance, 3)} m)</span>`).join(', ') || '—'}</div>`;
  } catch (e) { box.innerHTML = `<span class="text-danger">${_esc(e.message)}</span>`; }
}

// ═══ DEVICE ACTIVATION (Device.activation_times) ════════════

async function xActivations() {
  if (!_needSim()) return;
  const box = document.getElementById('xActTable');
  const rows = await apiGet('/api/device/activations?path=' + encodeURIComponent(SIM_PATH)).catch(() => null);
  if (rows && !rows.length) {
    if (box) box.innerHTML = '<span class="text-secondary small">No device switches state in this case (no sprinkler, detector, SETPOINT or timer events).</span>';
    return;
  }
  const d = await _renderTo('/api/device/activations/render', {}, 'Device activation');
  if (!d || !box) return;
  box.innerHTML = '<table class="table table-sm small mb-0"><thead><tr><th>Device</th><th>Quantity</th><th>First ON (s)</th><th>Events</th></tr></thead><tbody>' +
    d.rows.map(r => `<tr><td>${_esc(r.id)}${r.has_data ? '' : ' <span class="badge bg-secondary">control</span>'}</td><td>${_esc(r.quantity)}</td>
      <td>${_f(r.first_on, 5)}</td><td>${r.events.map(e => `${_f(e.time, 4)} s ${e.state ? 'ON' : 'OFF'}`).join(', ')}</td></tr>`).join('') + '</tbody></table>';
}

// ═══ BOUNDARY VALUE AT A POINT ══════════════════════════════

async function xBndfPoint() {
  const o = typeof _getSelectedObst === 'function' ? _getSelectedObst() : null;
  if (!o) return alert('Select an obstruction first');
  const v = id => parseFloat(document.getElementById(id).value);
  if ([v('xBpX'), v('xBpY'), v('xBpZ')].some(isNaN)) {
    // default: centre of the selected face of the obstruction's bounding box
    const bb = o.bounding_box || [];
    const ori = parseInt(document.getElementById('bndfOrient')?.value) || 3;
    if (bb.length === 6) {
      const c = [(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2, (bb[4] + bb[5]) / 2];
      const ax = Math.abs(ori) - 1;
      c[ax] = ori < 0 ? bb[2 * ax] : bb[2 * ax + 1];
      ['xBpX', 'xBpY', 'xBpZ'].forEach((id, i) => { document.getElementById(id).value = +c[i].toFixed(4); });
    } else return alert('Enter x, y and z of the point on the surface');
  }
  const q = document.getElementById('bndfQty')?.value || '';
  const d = await _renderTo('/api/boundary/point', { obst_id: o.id || o.index, quantity: q, x: v('xBpX'), y: v('xBpY'), z: v('xBpZ') },
    `${q} at a point`);
  if (d) document.getElementById('xBndfStats').innerHTML =
    `Cell (${_f(d.cell.x, 4)}, ${_f(d.cell.y, 4)}, ${_f(d.cell.z, 4)}) m on face ${_esc(d.face)}, mesh ${_esc(d.mesh)}` +
    (d.distance > 1e-6 ? ` <span class="text-warning">(${_f(d.distance, 3)} m from the point)</span>` : '') +
    `<br>max ${_f(d.max, 4)} at ${_f(d.t_max, 4)} s · final ${_f(d.final, 4)}`;
}

// ═══ WALL PROFILES (&PROF) ══════════════════════════════════

let pfMeta = [];

async function pfInit() {
  if (!SIM_PATH) { _noSim(); document.getElementById('pfInfo').innerHTML = '<span class="text-warning">Load a simulation on the Home page first.</span>'; return; }
  updateNavStatus();
  try { pfMeta = await apiGet('/api/profiles?path=' + encodeURIComponent(SIM_PATH)); }
  catch (e) { _listFailed(e, document.getElementById('pfSelect')); document.getElementById('pfInfo').textContent = e.message; return; }
  const sel = document.getElementById('pfSelect');
  if (!pfMeta.length) {
    sel.innerHTML = '<option value="">— no &PROF output —</option>'; sel.disabled = true;
    document.querySelectorAll('#pfControls button').forEach(b => b.disabled = true);
    document.getElementById('pfInfo').innerHTML = '<span class="text-warning">This case has no wall profiles.</span> Add e.g. ' +
      '<code>&amp;PROF ID=\'Wall_T\', XYZ=…, IOR=-1, QUANTITY=\'TEMPERATURE\' /</code> (FDS writes CHID_prof_n.csv).';
    _setPlaceholder('This case has no wall profiles (&amp;PROF). The Overview page lists what it contains.');
    return;
  }
  sel.innerHTML = pfMeta.map(p => `<option value="${_esc(p.id)}">${_esc(p.id)}</option>`).join('');
  pfSelected();
}

function pfSelected() {
  const p = pfMeta.find(x => x.id === document.getElementById('pfSelect').value);
  if (!p) return;
  document.getElementById('pfInfo').innerHTML = `${p.n_times} output times, ${_f(p.t_start, 4)}–${_f(p.t_end, 5)} s<br>` +
    `${p.n_points} points through ${_f(p.max_depth * 1000, 4)} mm of solid`;
  const dz = document.getElementById('pfDepths');
  if (dz && !dz.value) dz.placeholder = `e.g. 0, ${_f(p.max_depth * 500, 3)}, ${_f(p.max_depth * 1000, 3)}`;
}

function _pfList(id, scale = 1) {
  const s = (document.getElementById(id)?.value || '').trim();
  return s ? s.split(/[,;\s]+/).map(Number).filter(v => isFinite(v)).map(v => v * scale) : null;
}

function pfRender(mode) {
  const id = document.getElementById('pfSelect').value;
  if (!id) return;
  return _renderTo('/api/profile/render', { profile_id: id, mode, times: _pfList('pfTimes'), depths: _pfList('pfDepths', 0.001),
    n_curves: parseInt(document.getElementById('pfCurves').value) || 6 }, `${id} — ${mode === 'time' ? 'history' : 'profile'}`);
}

function pfCsv() {
  const id = document.getElementById('pfSelect').value;
  if (id) _postDownload('/api/download/profile_csv', { profile_id: id }, `${id}_profile.csv`);
}

// ═══ TRIANGLE EXPORT (OBJ / STL / PLY) ══════════════════════

function xExportTriangles(kind, indexElId, timeElId) {
  if (!_needSim()) return;
  const idx = document.getElementById(indexElId)?.value;
  if (idx === undefined || idx === '') return alert('Nothing selected to export');
  const fmt = document.getElementById(kind === 'isosurface' && indexElId === 'isoSelect' ? 'xIsoFmt' : 'scExpFmt')?.value || 'obj';
  let t = parseFloat(document.getElementById(timeElId)?.value);
  if (timeElId === 'isoTimeIdx' && typeof isoMeta !== 'undefined') {
    const iso = (isoMeta || [])[parseInt(idx)];
    const times = iso && (iso.times || []);
    if (times && times.length) t = times[Math.min(parseInt(document.getElementById(timeElId).value) || 0, times.length - 1)];
  }
  _postDownload('/api/download/triangles', { kind, index: parseInt(idx), time: isFinite(t) ? t : 0, format: fmt }, `${kind}.${fmt}`);
}

function scExport() {
  const kind = document.getElementById('scExpKind').value;
  const el = { isosurface: 'scIso', geom: 'scGeom', geomslice: 'scGslice' }[kind];
  xExportTriangles(kind, el, 'scTimeNum');
}
