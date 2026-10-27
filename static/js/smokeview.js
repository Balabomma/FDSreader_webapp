// Smokeview-style 3-D viewer (templates/smokeview.html, data from smokeview.py).
// Smoke, fire and temperature volumes are ray-marched in one shader (front-to-back, Beer–Lambert for
// soot), stopped at opaque geometry by a depth pre-pass. Slices and boundary faces are textured quads
// coloured in the shader from a colour-map lookup texture.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const $ = id => document.getElementById(id);
// ?path=… opens that case here without changing the case loaded in the other pages
const URL_PATH = new URLSearchParams(location.search).get('path');
const sim = () => URL_PATH || (typeof SIM_PATH !== 'undefined' ? SIM_PATH : '') || localStorage.getItem('fds_sim_path') || '';

// ═══ colour maps ═══════════════════════════════════════════════════════════
const CMAPS = {
  rainbow: [[0, 0, 0, 1], [0.25, 0, 1, 1], [0.5, 0, 1, 0], [0.75, 1, 1, 0], [1, 1, 0, 0]],
  hot: [[0, 0.04, 0, 0], [0.37, 1, 0, 0], [0.75, 1, 1, 0], [1, 1, 1, 1]],
  viridis: [[0, 0.267, 0.005, 0.329], [0.25, 0.229, 0.322, 0.546], [0.5, 0.128, 0.567, 0.551], [0.75, 0.369, 0.789, 0.383], [1, 0.993, 0.906, 0.144]],
  coolwarm: [[0, 0.23, 0.299, 0.754], [0.5, 0.865, 0.865, 0.865], [1, 0.706, 0.016, 0.15]],
  grey: [[0, 0.1, 0.1, 0.1], [1, 0.95, 0.95, 0.95]],
};
function cmapRGB(name, t) {
  const s = CMAPS[name] || CMAPS.rainbow;
  t = Math.min(1, Math.max(0, t));
  for (let i = 1; i < s.length; i++) {
    if (t <= s[i][0]) {
      const f = (t - s[i - 1][0]) / (s[i][0] - s[i - 1][0] || 1);
      return [0, 1, 2].map(k => s[i - 1][k + 1] + f * (s[i][k + 1] - s[i - 1][k + 1]));
    }
  }
  return s[s.length - 1].slice(1);
}
function makeLut(name) {
  const d = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const c = cmapRGB(name, i / 255);
    d.set([c[0] * 255, c[1] * 255, c[2] * 255, 255], i * 4);
  }
  const t = new THREE.DataTexture(d, 256, 1, THREE.RGBAFormat);
  t.magFilter = t.minFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

// ═══ state ═════════════════════════════════════════════════════════════════
let M = null;                       // manifest
let renderer, scene, camera, controls, labelRenderer, depthRT;
let lut = null;
const groups = {};                  // THREE.Group per layer
const S = { it: 0, playing: false, clip: null, bndf: null, slices: {}, vol: {}, obstSig: null };
const cache = new Map();            // fetch promises, LRU
const CACHE_MAX = 90;
let renderQueued = false;

// ═══ data fetching ═════════════════════════════════════════════════════════
async function fetchBin(route, body) {
  const r = await fetch(route, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: sim(), ...body }) });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  const buf = await r.arrayBuffer();
  const n = new DataView(buf).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  return { meta, buf, off: 4 + n };
}
function cached(key, fn) {
  if (cache.has(key)) {
    const p = cache.get(key);
    cache.delete(key); cache.set(key, p);       // most recent last
    return p;
  }
  const p = fn().catch(e => { cache.delete(key); throw e; });
  cache.set(key, p);
  while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value);
  return p;
}
const timeAt = it => M.times[Math.max(0, Math.min(M.times.length - 1, it))];

// ═══ shaders ═══════════════════════════════════════════════════════════════
const VOL_VS = `
out vec3 vWorld;
void main() {
  vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}`;
const VOL_FS = `
precision highp float;
precision highp sampler3D;
in vec3 vWorld;
out vec4 outColor;
uniform sampler3D tSoot, tFire, tTemp;
uniform bool useSoot, useFire, useTemp, useDepth;
uniform vec3 sLo, sHi, sN, fLo, fHi, fN, tLo, tHi, tN;
uniform float sootMax, kExt, smokeScale, fireMax, fireCut, fireKappa, tempMin, tempMax, tempLo, tempHi, tempKappa, ds, cLo, cHi;
uniform vec3 smokeColor, boxMin, boxMax;
uniform sampler2D lut, tDepth;
uniform vec2 resolution;
uniform mat4 invProj, invView;
float samp(sampler3D t, vec3 p, vec3 lo, vec3 hi, vec3 n) {
  vec3 u = clamp((p - lo) / max(hi - lo, vec3(1e-6)), 0.0, 1.0);
  return texture(t, (u * (n - 1.0) + 0.5) / n).r;
}
void main() {
  vec3 ro = cameraPosition;
  vec3 rd = normalize(vWorld - ro);
  vec3 inv = 1.0 / rd;
  vec3 ta = (boxMin - ro) * inv, tb = (boxMax - ro) * inv;
  vec3 tmn = min(ta, tb), tmx = max(ta, tb);
  float t0 = max(max(tmn.x, tmn.y), max(tmn.z, 0.0));
  float t1 = min(min(tmx.x, tmx.y), tmx.z);
  if (useDepth) {
    float d = texture(tDepth, gl_FragCoord.xy / resolution).r;
    if (d < 1.0) {
      vec4 v = invProj * vec4(gl_FragCoord.xy / resolution * 2.0 - 1.0, d * 2.0 - 1.0, 1.0);
      v /= v.w;
      t1 = min(t1, distance((invView * v).xyz, ro));
    }
  }
  if (t1 <= t0) discard;
  int n = min(int(ceil((t1 - t0) / ds)), 900);
  float t = t0 + ds * fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  vec3 C = vec3(0.0);
  float A = 0.0;
  for (int i = 0; i < 900; i++) {
    if (i >= n || t > t1) break;
    vec3 p = ro + rd * t;
    float L = min(ds, t1 - t);
    if (useSoot) {
      float rho = samp(tSoot, p, sLo, sHi, sN) * sootMax;
      float a = 1.0 - exp(-kExt * smokeScale * rho * L);
      C += (1.0 - A) * a * smokeColor; A += (1.0 - A) * a;
    }
    if (useFire) {
      float h = samp(tFire, p, fLo, fHi, fN) * fireMax;
      if (h > fireCut) {
        float w = clamp((h - fireCut) / max(fireMax - fireCut, 1e-6), 0.0, 1.0);
        float a = 1.0 - exp(-fireKappa * L * (0.35 + 0.65 * w));
        vec3 fc = mix(vec3(1.0, 0.32, 0.03), vec3(1.0, 0.92, 0.45), w);
        C += (1.0 - A) * a * fc; A += (1.0 - A) * a;
      }
    }
    if (useTemp) {
      float T = tempMin + samp(tTemp, p, tLo, tHi, tN) * (tempMax - tempMin);
      float u = (T - tempLo) / max(tempHi - tempLo, 1e-6);
      if (u > 0.0) {
        u = min(u, 1.0);
        float a = 1.0 - exp(-tempKappa * L * u);
        float uc = clamp((T - cLo) / max(cHi - cLo, 1e-6), 0.0, 1.0);
        C += (1.0 - A) * a * texture(lut, vec2(uc, 0.5)).rgb; A += (1.0 - A) * a;
      }
    }
    if (A > 0.985) break;
    t += ds;
  }
  if (A < 0.002) discard;
  outColor = vec4(C / A, A);
}`;
const FIELD_VS = `
out vec2 vUv;
out vec3 vWorld;
void main() {
  vUv = uv;
  vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}`;
const FIELD_FS = `
precision highp float;
in vec2 vUv;
in vec3 vWorld;
out vec4 outColor;
uniform sampler2D tex, lut;
uniform vec2 n;
uniform float rmin, rmax, umin, umax, opacity;
uniform vec3 clipMin, clipMax;
void main() {
  if (any(lessThan(vWorld, clipMin)) || any(greaterThan(vWorld, clipMax))) discard;
  float v = texture(tex, (vUv * (n - 1.0) + 0.5) / n).r;
  if (isnan(v) || v < -0.5) discard;      // no value: the server sends -1 (D3D11 filters NaN to 0)
  float u = clamp((rmin + v * (rmax - rmin) - umin) / max(umax - umin, 1e-12), 0.0, 1.0);
  outColor = vec4(texture(lut, vec2(u, 0.5)).rgb, opacity);
}`;

// GEOM surfaces (terrain): non-indexed triangles; face k = gl_VertexID / 3 looks up its value and SURF colour
// in two textures, so a new frame uploads one float per face
const GEOM_VS = `
uniform sampler2D vals, rgbs;
uniform int texW;
out vec3 vWorld;
flat out float vVal;
flat out vec3 vRgb;
void main() {
  int f = gl_VertexID / 3;
  ivec2 c = ivec2(f % texW, f / texW);
  vVal = texelFetch(vals, c, 0).r;
  vRgb = texelFetch(rgbs, c, 0).rgb;
  vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}`;
const GEOM_FS = `
precision highp float;
in vec3 vWorld;
flat in float vVal;
flat in vec3 vRgb;
out vec4 outColor;
uniform sampler2D lut;
uniform float umin, umax;
uniform int mode;                 // 0 data, 1 SURF colours
uniform vec3 clipMin, clipMax;
void main() {
  if (any(lessThan(vWorld, clipMin)) || any(greaterThan(vWorld, clipMax))) discard;
  vec3 n = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  float shade = 0.55 + 0.45 * abs(dot(n, normalize(vec3(0.35, -0.45, 0.82))));
  vec3 c;
  if (mode == 1) c = vRgb * shade;
  else if (isnan(vVal)) c = vec3(0.54, 0.56, 0.60) * shade;          // no value (e.g. fire not arrived yet)
  else c = texture(lut, vec2(clamp((vVal - umin) / max(umax - umin, 1e-12), 0.0, 1.0), 0.5)).rgb * (0.8 + 0.2 * shade);
  outColor = vec4(c, 1.0);
}`;
// Cut-cell (GEOM) slices: FDS's own triangles with a value per vertex (interpolated) or per face (CELL_CENTERED,
// three corners of its own); NO_VAL marks a mesh without that frame
const GSLC_VS = `
in float val;
out float vVal;
out vec3 vWorld;
void main() {
  vVal = val;
  vWorld = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * viewMatrix * vec4(vWorld, 1.0);
}`;
const GSLC_FS = `
precision highp float;
in float vVal;
in vec3 vWorld;
out vec4 outColor;
uniform sampler2D lut;
uniform float umin, umax, opacity;
uniform int grid;                 // 1: CUT_CELLS slice, no values: light grey under its edges
uniform vec3 clipMin, clipMax;
void main() {
  if (any(lessThan(vWorld, clipMin)) || any(greaterThan(vWorld, clipMax))) discard;
  if (vVal < -1e29) discard;
  vec3 c = grid == 1 ? vec3(0.80, 0.82, 0.86)
    : texture(lut, vec2(clamp((vVal - umin) / max(umax - umin, 1e-12), 0.0, 1.0), 0.5)).rgb;
  outColor = vec4(c, opacity);
}`;
const NO_VAL = -1e30;

// ═══ scene setup ═══════════════════════════════════════════════════════════
const BIG = 1e9;
function clipBox() {
  if (!$('svClipOn').checked || !S.clip) return { min: new THREE.Vector3(-BIG, -BIG, -BIG), max: new THREE.Vector3(BIG, BIG, BIG) };
  const c = S.clip;
  // a slice or face lying exactly on a clip plane flickered in and out pixel by pixel (rounding): keep it
  const b = M.bounds, tol = 1e-4 * Math.hypot(b[1] - b[0], b[3] - b[2], b[5] - b[4]);
  return { min: new THREE.Vector3(c.x0 - tol, c.y0 - tol, c.z0 - tol), max: new THREE.Vector3(c.x1 + tol, c.y1 + tol, c.z1 + tol) };
}
function applyClip() {
  const b = clipBox();
  renderer.clippingPlanes = $('svClipOn').checked ? [
    new THREE.Plane(new THREE.Vector3(1, 0, 0), -b.min.x), new THREE.Plane(new THREE.Vector3(-1, 0, 0), b.max.x),
    new THREE.Plane(new THREE.Vector3(0, 1, 0), -b.min.y), new THREE.Plane(new THREE.Vector3(0, -1, 0), b.max.y),
    new THREE.Plane(new THREE.Vector3(0, 0, 1), -b.min.z), new THREE.Plane(new THREE.Vector3(0, 0, -1), b.max.z)] : [];
  scene.traverse(o => {
    const u = o.material && o.material.uniforms;
    if (u && u.clipMin) { u.clipMin.value.copy(b.min); u.clipMax.value.copy(b.max); }
  });
  updateVolumeBox();
  requestRender();
}

function initScene() {
  const host = $('svView');
  renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  host.prepend(renderer.domElement);
  labelRenderer = new CSS2DRenderer();
  labelRenderer.domElement.style.position = 'absolute';
  labelRenderer.domElement.style.top = '0';
  labelRenderer.domElement.style.pointerEvents = 'none';
  host.appendChild(labelRenderer.domElement);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1e5);
  camera.up.set(0, 0, 1);
  scene.add(camera);
  scene.add(new THREE.AmbientLight(0xffffff, 0.55));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(0.4, -0.6, 1);
  camera.add(sun);                                      // light follows the view
  controls = new OrbitControls(camera, renderer.domElement);
  controls.addEventListener('change', requestRender);
  depthRT = new THREE.WebGLRenderTarget(1, 1, { depthTexture: new THREE.DepthTexture(1, 1) });
  for (const k of ['obst', 'mesh', 'bndf', 'geom', 'slice', 'gslc', 'vec', 'iso', 'part', 'dev', 'vol']) { groups[k] = new THREE.Group(); scene.add(groups[k]); }
  new ResizeObserver(resize).observe(host);
  resize();
}
function resize() {
  const host = $('svView');
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
  const pr = renderer.getPixelRatio();
  depthRT.setSize(w * pr, h * pr);
  lineRes();
  requestRender();
}
function requestRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => { renderQueued = false; draw(); });
}
function draw() {
  scene.background = new THREE.Color($('svBg').value);
  // velocity arrows lie in their slice plane: a small step toward the camera keeps them in front of it from
  // either side (a depth offset on the slices instead pushed draped terrain slices under the terrain blocks
  // at grazing view angles)
  if (groups.vec.children.length) groups.vec.position.copy(camera.getWorldDirection(new THREE.Vector3())).multiplyScalar(-diag() * 0.0008);
  const vol = groups.vol.children[0];
  if (vol && vol.visible) {
    // depth of the opaque geometry (layer 1) stops the rays
    camera.layers.set(1);
    renderer.setRenderTarget(depthRT);
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);
    camera.layers.set(0);
    const u = vol.material.uniforms;
    u.tDepth.value = depthRT.depthTexture;
    u.resolution.value.set(depthRT.width, depthRT.height);
    u.invProj.value.copy(camera.projectionMatrixInverse);
    u.invView.value.copy(camera.matrixWorld);
  }
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}
function occluder(o, yes = true) { if (yes) o.layers.enable(1); else o.layers.disable(1); }

// ═══ geometry: obstructions, meshes, devices ══════════════════════════════
function boxEdges(boxes) {
  const p = [];
  for (const [x0, x1, y0, y1, z0, z1] of boxes) {
    const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    for (const [a, b] of [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]]) p.push(...c[a], ...c[b]);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  return g;
}
// edges and mesh outlines as screen-space quads: WebGL draws GL lines 1 px wide whatever the resolution, so a
// 2x / 4x picture lost them; LINE_PX is the width in CSS pixels, scaled with the render's pixel ratio
const LINE_PX = 1.2;
// maxPr caps the scaling: obstruction edges stay at most 2 device px wide, because on stepped OBST terrain the
// block edges really rise through a draped AGL sheet between its nodes (30 m steps) and wide edges striped it
function fatLines(geo, color, dash, maxPr = Infinity) {
  const g = new LineSegmentsGeometry().setPositions(geo.attributes.position.array);
  geo.dispose();
  const m = new LineMaterial({ color, linewidth: LINE_PX, dashed: !!dash, ...(dash || {}) });
  m.userData.maxPr = maxPr;
  const l = new LineSegments2(g, m);
  if (dash) l.computeLineDistances();
  lineRes(m);
  return l;
}
function lineRes(only) {
  if (!renderer) return;
  const pr = renderer.getPixelRatio(), sz = renderer.getSize(new THREE.Vector2());
  const set = m => { m.resolution.set(sz.x * pr, sz.y * pr); m.linewidth = LINE_PX * Math.min(pr, m.userData.maxPr ?? Infinity); };
  if (only) return set(only);
  scene.traverse(o => { if (o.material && o.material.isLineMaterial) set(o.material); });
}
function boxSolid(boxes, colors) {
  const pos = [], idx = [];
  const F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]];   // -z +z -y +y +x -x
  const col = [];
  boxes.forEach(([x0, x1, y0, y1, z0, z1], bi) => {
    const c = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0], [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
    F.forEach((f, fi) => {              // own vertices per face so normals stay flat
      const b = pos.length / 3;
      for (const v of f) pos.push(...c[v]);
      idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
      if (colors) { const h = colors[bi][fi]; for (let k = 0; k < 4; k++) col.push((h >> 16 & 255) / 255, (h >> 8 & 255) / 255, (h & 255) / 255); }
    });
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  if (colors) g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
function clearGroup(g) {
  for (const o of [...g.children]) {
    g.remove(o);
    o.traverse(c => {
      if (c.geometry) c.geometry.dispose();
      // an isosurface mesh has one material per level (an array)
      for (const m of [].concat(c.material || [])) {
        const u = m.uniforms;
        if (u) for (const k in u) if (u[k].value && u[k].value.isTexture && u[k].value !== lut && u[k].value !== depthRT.depthTexture) u[k].value.dispose();
        m.dispose();
      }
      if (c.isCSS2DObject) c.element.remove();
    });
  }
}
function buildObstructions() {
  const g = groups.obst;
  const sig = M.obstructions.map(o => (!o.visible || o.visible[S.it] === '1') ? '1' : '0').join('');
  const op = parseFloat($('svObstOpacity').value);
  if (sig === S.obstSig && g.children.length) {
    for (const m of g.children) {
      if (!m.isMesh) continue;
      const o = (m.userData.alpha ?? 1) * op;
      m.material.opacity = o; m.material.transparent = o < 1; m.material.depthWrite = o >= 1;
      occluder(m, o >= 1);
    }
    g.visible = $('svObstOn').checked;
    return;
  }
  S.obstSig = sig;
  clearGroup(g);
  // FDS colours (SURF or &OBST RGB); obstructions with TRANSPARENCY < 1 in their own see-through meshes
  const byAlpha = new Map();
  M.obstructions.forEach((o, i) => {
    if (sig[i] !== '1' || !o.boxes.length) return;
    const a = Math.min(1, o.alpha ?? 1);
    if (!byAlpha.has(a)) byAlpha.set(a, { boxes: [], colors: [] });
    const e = byAlpha.get(a);
    e.boxes.push(...o.boxes);
    e.colors.push(...(o.colors && o.colors.length === o.boxes.length ? o.colors : o.boxes.map(() => Array(6).fill(0xb4b9c2))));
  });
  if (!byAlpha.size) return;
  const all = [];
  for (const [a, e] of [...byAlpha].sort((p, q) => q[0] - p[0])) {     // opaque first
    const o = a * op;
    const solid = new THREE.Mesh(boxSolid(e.boxes, e.colors), new THREE.MeshLambertMaterial({
      vertexColors: true, opacity: o, transparent: o < 1, depthWrite: o >= 1,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    solid.userData.alpha = a;
    occluder(solid, o >= 1);
    g.add(solid);
    all.push(...e.boxes);
  }
  g.add(fatLines(boxEdges(all), 0x3a3f48, null, 2 / LINE_PX));
  g.visible = $('svObstOn').checked;
}
function obstShownAt(it) {
  const vis = new Map(M.obstructions.map(o => [o.id, !o.visible || o.visible[it] === '1']));
  return id => vis.get(id) !== false;
}
function buildMeshes() {
  clearGroup(groups.mesh);
  const dl = diag() * 0.012;
  groups.mesh.add(fatLines(boxEdges(M.meshes.map(m => m.box)), 0x55aaff, { dashSize: dl, gapSize: dl * 0.6 }));
  groups.mesh.visible = $('svMeshOn').checked;
}
function buildDevices() {
  clearGroup(groups.dev);
  if (!$('svDevOn').checked || !M.devices.length) return;
  const r = diag() * 0.004;
  const inst = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 10, 8), new THREE.MeshLambertMaterial({ color: 0xf5a623 }), M.devices.length);
  const m4 = new THREE.Matrix4();
  M.devices.forEach((d, i) => inst.setMatrixAt(i, m4.makeTranslation(d.xyz[0], d.xyz[1], d.xyz[2])));
  groups.dev.add(inst);
  if ($('svDevLabels').checked) {
    for (const d of M.devices.slice(0, 400)) {
      const el = document.createElement('div');
      el.className = 'sv-label';
      el.textContent = d.id;
      const o = new CSS2DObject(el);
      o.position.set(d.xyz[0], d.xyz[1], d.xyz[2] + r * 2);
      groups.dev.add(o);
    }
  }
}
const diag = () => { const b = M.bounds; return Math.hypot(b[1] - b[0], b[3] - b[2], b[5] - b[4]) || 1; };

// ═══ 2-D fields: slices and boundary faces ═════════════════════════════════
function quad(dirs, normal, pos, a, b) {
  const P = [[a[0], b[0]], [a[1], b[0]], [a[1], b[1]], [a[0], b[1]]].map(([u, v]) => {
    const p = { x: 0, y: 0, z: 0 };
    p[dirs[0]] = u; p[dirs[1]] = v; p[normal] = pos;
    return [p.x, p.y, p.z];
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P.flat(), 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  return g;
}
// Terrain-following (AGL_SLICE) slice: a w x h grid over the same (a, b) rectangle and uv as quad(),
// lifted to the per-node heights the server sends after the field
function drape(m, w, h, z) {
  const P = new Float32Array(w * h * 3), UV = new Float32Array(w * h * 2), idx = [];
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const k = j * w + i, u = w > 1 ? i / (w - 1) : 0, v = h > 1 ? j / (h - 1) : 0;
    P[3 * k] = m.a[0] + u * (m.a[1] - m.a[0]); P[3 * k + 1] = m.b[0] + v * (m.b[1] - m.b[0]); P[3 * k + 2] = z[k];
    UV[2 * k] = u; UV[2 * k + 1] = v;
    if (i < w - 1 && j < h - 1) idx.push(k, k + 1, k + w + 1, k, k + w + 1, k + w);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(P, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(UV, 2));
  g.setIndex(idx);
  return g;
}
function fieldTexture(u16, w, h) {
  const t = new THREE.DataTexture(u16, w, h, THREE.RedFormat, THREE.HalfFloatType);
  t.magFilter = t.minFilter = THREE.LinearFilter;
  t.unpackAlignment = 1;
  t.needsUpdate = true;
  return t;
}
function fieldMaterial(tex, w, h, rmin, rmax, opacity) {
  const b = clipBox();
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: FIELD_VS, fragmentShader: FIELD_FS, side: THREE.DoubleSide,    transparent: opacity < 1, depthWrite: opacity >= 1,
    uniforms: { tex: { value: tex }, lut: { value: lut }, n: { value: new THREE.Vector2(w, h) },
      rmin: { value: rmin }, rmax: { value: rmax }, umin: { value: rmin }, umax: { value: rmax }, opacity: { value: opacity },
      clipMin: { value: b.min.clone() }, clipMax: { value: b.max.clone() } } });
}
function userRange(minId, maxId, rmin, rmax) {
  const lo = parseFloat($(minId).value), hi = parseFloat($(maxId).value);
  return [isFinite(lo) ? lo : rmin, isFinite(hi) ? hi : rmax];
}

// 3-D slices (&SLCF XB= over a volume) are drawn as one plane through the volume: axis + position from the cut box
function sliceInfo(idx) { return (M.slices || []).find(s => s.index === idx) || {}; }
function cutOf(idx) {
  if (!sliceInfo(idx).volume) return null;
  return { axis: $('svCutAxis').value, value: parseFloat($('svCutPos').value) };
}
function sliceKey(idx, it) { const c = cutOf(idx); return `slice|${idx}|${it}` + (c ? `|${c.axis}|${c.value}` : ''); }
function sliceBody(idx, t) { const c = cutOf(idx); return Object.assign({ index: idx, time: t }, c || {}); }
function setCutRange() {
  const vols = [...$('svSlices').selectedOptions].map(o => sliceInfo(parseInt(o.value))).filter(s => s.volume);
  $('svCutBox').classList.toggle('d-none', !vols.length);
  if (!vols.length) return;
  const a = $('svCutAxis').value;
  const lo = Math.min(...vols.map(s => s.extent[a][0])), hi = Math.max(...vols.map(s => s.extent[a][1]));
  const el = $('svCutPos'), v = parseFloat(el.value);
  el.min = lo; el.max = hi; el.step = (hi - lo) / 200 || 0.001;
  if (!(v >= lo && v <= hi) || el.dataset.axis !== a) el.value = (lo + hi) / 2;
  el.dataset.axis = a;
}
function dropSlice(k) {
  groups.slice.remove(S.slices[k].mesh); S.slices[k].mesh.geometry.dispose(); S.slices[k].mesh.material.dispose(); delete S.slices[k];
}

async function updateSlices() {
  const want = [...$('svSlices').selectedOptions].map(o => parseInt(o.value));
  for (const k of Object.keys(S.slices)) {
    if (!want.includes(+k)) dropSlice(k);
  }
  setCutRange();
  const it = S.it;
  const notes = [];
  await Promise.all(want.map(async idx => {
    const r = await cached(sliceKey(idx, it), () => fetchBin('/api/sv/slice', sliceBody(idx, timeAt(it))));
    if (S.it !== it && S.playing) return;
    const m = r.meta;
    const [w, h] = m.shape;
    const u16 = new Uint16Array(r.buf, r.off, w * h);
    const op = parseFloat($('svSliceOpacity').value);
    let s = S.slices[idx];
    if (m.volume) notes.push(`#${idx}: ${m.normal} = ${(+m.position).toFixed(3)} m, frame t = ${(+m.time).toFixed(2)} s`);
    // a moved or re-oriented cut changes the plane and the texture size: build it again
    const sig = m.volume ? `${m.normal}|${m.position}|${w}x${h}` : '';
    if (s && s.sig !== sig) { dropSlice(idx); s = null; }
    if (!s) {
      const tex = fieldTexture(u16.slice(), w, h);
      const geo = m.agl != null
        ? drape(m, w, h, new Float32Array(r.buf, r.off + Math.ceil(w * h * 2 / 4) * 4, w * h))
        : quad(m.dirs, m.normal, m.position, m.a, m.b);
      const mesh = new THREE.Mesh(geo, fieldMaterial(tex, w, h, m.vmin, m.vmax, op));
      occluder(mesh, op >= 1);
      groups.slice.add(mesh);
      s = S.slices[idx] = { mesh, meta: m, sig };
    } else {
      const t = s.mesh.material.uniforms.tex.value;
      t.image.data.set(u16); t.needsUpdate = true;
      s.meta = m;
    }
    const U = s.mesh.material.uniforms;
    U.opacity.value = op; U.lut.value = lut;
    s.mesh.material.transparent = op < 1; s.mesh.material.depthWrite = op >= 1; occluder(s.mesh, op >= 1);
  }));
  // 3-D slices are written every DT_SL3D (a fifth of the run by default), so their frame time can differ
  $('svCutV').textContent = notes.join(' | ');
}

async function updateBoundary() {
  const g = groups.bndf;
  const q = $('svBndf').value;
  if (!$('svBndfOn').checked || !q) { clearGroup(g); S.bndf = null; return; }
  const it = S.it;
  const r = await cached(`bndf|${q}|${it}`, () => fetchBin('/api/sv/boundary', { quantity: q, time: timeAt(it) }));
  if (S.it !== it && S.playing) return;
  const m = r.meta;
  if (!S.bndf || S.bndf.q !== q) {
    clearGroup(g);
    const eps = diag() * 0.0008;
    S.bndf = { q, meshes: [] };
    for (const f of m.faces) {
      if (f.plane == null || f.a[0] === f.a[1] || f.b[0] === f.b[1]) { S.bndf.meshes.push(null); continue; }
      const [w, h] = f.shape;
      const tex = fieldTexture(new Uint16Array(w * h), w, h);
      const mesh = new THREE.Mesh(quad(f.dirs, 'xyz'[Math.abs(f.orient) - 1], f.plane + Math.sign(f.orient) * eps, f.a, f.b),
        fieldMaterial(tex, w, h, m.vmin, m.vmax, 1));
      occluder(mesh);
      g.add(mesh);
      S.bndf.meshes.push(mesh);
    }
  }
  S.bndf.meta = m;
  const all = new Uint16Array(r.buf, r.off);
  const shown = obstShownAt(it);
  m.faces.forEach((f, i) => {
    const mesh = S.bndf.meshes[i];
    if (!mesh) return;
    mesh.visible = shown(f.obst);                       // removed / not yet created obstructions carry no surface
    occluder(mesh, mesh.visible);
    if (!mesh.visible) return;
    const n = f.shape[0] * f.shape[1];
    const t = mesh.material.uniforms.tex.value;
    t.image.data.set(all.subarray(f.offset, f.offset + n)); t.needsUpdate = true;
    mesh.material.uniforms.lut.value = lut;
  });
}

async function updateGeom() {
  const g = groups.geom;
  const sel = $('svGeom').value;
  if (!$('svGeomOn').checked || sel === '') { clearGroup(g); S.geom = null; return; }
  const surf = sel === 'surf' || sel === 'shape', idx = sel === 'shape' ? -1 : sel === 'surf' ? 0 : parseInt(sel);
  // quantities on the same GEOM share one mesh: switching FIRE ARRIVAL TIME -> LS SPREAD RATE keeps it
  const g0 = (M.geoms || []).find(x => x.index === idx), meshId = g0 && g0.mesh !== undefined ? g0.mesh : idx;
  const gm = await cached(`geommesh|${meshId}`, () => fetchBin('/api/sv/geom_mesh', { index: meshId }));
  if (!S.geom || S.geom.meshId !== meshId) {
    clearGroup(g);
    const m = gm.meta, nv = m.n_verts, nf = m.n_faces;
    const V = new Float32Array(gm.buf, gm.off, nv * 3);
    const F = new Uint32Array(gm.buf, gm.off + nv * 12, nf * 3);
    const C = new Uint8Array(gm.buf, gm.off + nv * 12 + nf * 12, nf * 3);
    const P = new Float32Array(nf * 9);
    for (let k = 0; k < nf * 3; k++) { const v = F[k] * 3; P[3 * k] = V[v]; P[3 * k + 1] = V[v + 1]; P[3 * k + 2] = V[v + 2]; }
    const texW = 4096, texH = Math.max(1, Math.ceil(nf / texW));
    const rgba = new Uint8Array(texW * texH * 4);
    for (let k = 0; k < nf; k++) { rgba[4 * k] = C[3 * k]; rgba[4 * k + 1] = C[3 * k + 1]; rgba[4 * k + 2] = C[3 * k + 2]; rgba[4 * k + 3] = 255; }
    const rgbs = new THREE.DataTexture(rgba, texW, texH, THREE.RGBAFormat, THREE.UnsignedByteType);
    const vals = new THREE.DataTexture(new Float32Array(texW * texH).fill(NaN), texW, texH, THREE.RedFormat, THREE.FloatType);
    for (const t of [rgbs, vals]) { t.magFilter = t.minFilter = THREE.NearestFilter; t.needsUpdate = true; }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
    const b = clipBox();
    const mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: GEOM_VS, fragmentShader: GEOM_FS, side: THREE.DoubleSide,
      uniforms: { vals: { value: vals }, rgbs: { value: rgbs }, texW: { value: texW }, lut: { value: lut }, umin: { value: 0 }, umax: { value: 1 },
        mode: { value: 1 }, clipMin: { value: b.min.clone() }, clipMax: { value: b.max.clone() } } });
    const mesh = new THREE.Mesh(geo, mat);
    occluder(mesh);
    g.add(mesh);
    S.geom = { idx, meshId, mesh, meta: null, surfaces: m.surfaces };
  }
  S.geom.idx = idx;
  const U = S.geom.mesh.material.uniforms;
  U.lut.value = lut;
  U.mode.value = surf ? 1 : 0;
  if (surf) { S.geom.meta = null; return; }
  const it = S.it;
  const r = await cached(`geom|${idx}|${it}`, () => fetchBin('/api/sv/geom', { index: idx, time: timeAt(it) }));
  if (S.it !== it && S.playing) return;
  const nf = gm.meta.n_faces;
  const t = U.vals.value;
  t.image.data.set(new Float32Array(r.buf, r.off, nf)); t.needsUpdate = true;
  S.geom.meta = r.meta;
}

// Velocity vectors (&SLCF ... VECTOR=T) on the selected slices: filled arrows from the merged U/V/W of the frame,
// all three components (an arrow can leave the plane, as in Smokeview); the run's fastest arrow is one sample
// spacing long at length x1. Arrows are triangles sized in model units (shaft and head scale with the sample
// spacing), not 1-pixel lines, so they stay readable in large renders and screenshots
async function updateVectors() {
  const g = groups.vec;
  const want = $('svVecOn').checked ? [...$('svSlices').selectedOptions].map(o => parseInt(o.value)).filter(i => sliceInfo(i).vectors) : [];
  if (!want.length) { clearGroup(g); S.vec = null; return; }
  const it = S.it, stride = $('svVecStride').value;
  const rs = await Promise.all(want.map(idx => cached(`vec|${idx}|${it}|${stride}`, () => fetchBin('/api/sv/vectors', { index: idx, time: timeAt(it), stride }))));
  if (S.it !== it && S.playing) return;
  clearGroup(g);
  const lenK = parseFloat($('svVecLen').value), mode = $('svVecColor').value, cm = $('svCmap').value;
  const vmax = Math.max(...rs.map(r => r.meta.speed_max)) || 1;
  let count = 0;
  for (const r of rs) {
    const m = r.meta, [na, nb] = m.shape, n = na * nb;
    const C = {};
    m.keys.forEach((k, j) => { C[k] = new Float32Array(r.buf, r.off + j * n * 4, n); });
    const Z = m.agl != null ? new Float32Array(r.buf, r.off + m.keys.length * n * 4, n) : null;
    const da = na > 1 ? Math.abs(m.a[1] - m.a[0]) : 1, db = nb > 1 ? Math.abs(m.b[1] - m.b[0]) : da;
    const s0 = Math.min(da, db), L0 = s0 * lenK / vmax;
    const iA = 'xyz'.indexOf(m.dirs[0]), iB = 'xyz'.indexOf(m.dirs[1]), iN = 'xyz'.indexOf(m.normal);
    const P = [], Col = [];
    for (let j = 0; j < nb; j++) for (let i = 0; i < na; i++) {
      const k = j * na + i;
      const v = [C.u ? C.u[k] : 0, C.v ? C.v[k] : 0, C.w ? C.w[k] : 0];
      if (!v.every(Number.isFinite)) continue;                 // solid / no value
      const sp = Math.hypot(v[0], v[1], v[2]);
      if (!(sp > 0)) continue;
      const p0 = [0, 0, 0];
      p0[iA] = m.a[i]; p0[iB] = m.b[j]; p0[iN] = Z ? Z[k] : m.position;   // in the plane (draw() steps the arrows toward the camera)
      const L = sp * L0, d = v.map(c => c / sp);
      const p1 = p0.map((c, q) => c + d[q] * L);
      // arrow head in the plane of the arrow and the slice: side = d x normal (an in-plane axis if d is normal)
      let sd = [0, 0, 0];
      const nrm = [0, 0, 0]; nrm[iN] = 1;
      sd = [d[1] * nrm[2] - d[2] * nrm[1], d[2] * nrm[0] - d[0] * nrm[2], d[0] * nrm[1] - d[1] * nrm[0]];
      const sl = Math.hypot(sd[0], sd[1], sd[2]);
      if (sl < 1e-6) { sd = [0, 0, 0]; sd[iA] = 1; } else sd = sd.map(c => c / sl);
      // head: up to 35 % of the arrow, at most 0.3 sample spacings; shaft a quarter of the head width
      const hl = Math.min(0.35 * L, 0.3 * s0), hw = 0.45 * hl, sw = Math.max(0.25 * hw, 0.02 * s0);
      const pb = p1.map((c, q) => c - d[q] * hl);
      const at = (p, t) => p.map((c, q) => c + sd[q] * t);
      const a0 = at(p0, sw), a1 = at(p0, -sw), b0 = at(pb, sw), b1 = at(pb, -sw);
      P.push(...a0, ...a1, ...b1, ...a0, ...b1, ...b0, ...at(pb, hw), ...at(pb, -hw), ...p1);
      const rgb = mode === 'speed' ? cmapRGB(cm, Math.min(1, sp / vmax)) : mode === 'white' ? [1, 1, 1] : [0, 0, 0];
      for (let q = 0; q < 9; q++) Col.push(rgb[0], rgb[1], rgb[2]);
      count++;
    }
    if (!P.length) continue;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(P, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(Col, 3));
    g.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide })));
  }
  S.vec = { vmax, count, mode, time: rs[0].meta.time, idx: want };
}
// a speed-coloured arrow on a speed-coloured plane cannot be seen: with "arrows only" the planes of the slices
// drawing vectors are hidden (their colour bar too), as Smokeview shows a vector slice
function applyVecOnly() {
  const hide = new Set(S.vec && $('svVecOnly').checked ? S.vec.idx : []);
  for (const [k, s] of Object.entries(S.slices)) {
    s.mesh.visible = !hide.has(+k);
    occluder(s.mesh, s.mesh.visible && s.mesh.material.depthWrite);
  }
}

// &SLCF SLICETYPE='INCLUDE_GEOM' / 'CUT_CELLS': triangles sent once, then the values of each frame
async function updateGslc() {
  const g = groups.gslc;
  const sel = $('svGslc').value;
  if (!$('svGslcOn').checked || sel === '') { clearGroup(g); S.gslc = null; return; }
  const idx = parseInt(sel);
  const gm = await cached(`gslcmesh|${idx}`, () => fetchBin('/api/sv/gslice_mesh', { index: idx }));
  const op = parseFloat($('svSliceOpacity').value);
  if (!S.gslc || S.gslc.idx !== idx) {
    clearGroup(g);
    const m = gm.meta, nv = m.n_verts, nf = m.n_faces, grid = m.type === 'CUT_CELLS';
    const V = new Float32Array(gm.buf, gm.off, nv * 3);
    const F = new Uint32Array(gm.buf, gm.off + nv * 12, nf * 3);
    const geo = new THREE.BufferGeometry();
    if (m.per === 'vertex') {
      geo.setAttribute('position', new THREE.BufferAttribute(V.slice(), 3));
      geo.setIndex(new THREE.BufferAttribute(F.slice(), 1));
      geo.setAttribute('val', new THREE.BufferAttribute(new Float32Array(nv), 1));
    } else {
      const P = new Float32Array(nf * 9);
      for (let k = 0; k < nf * 3; k++) { const v = F[k] * 3; P[3 * k] = V[v]; P[3 * k + 1] = V[v + 1]; P[3 * k + 2] = V[v + 2]; }
      geo.setAttribute('position', new THREE.BufferAttribute(P, 3));
      geo.setAttribute('val', new THREE.BufferAttribute(new Float32Array(nf * 3), 1));
    }
    const b = clipBox();
    const mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: GSLC_VS, fragmentShader: GSLC_FS, side: THREE.DoubleSide,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      uniforms: { lut: { value: lut }, umin: { value: 0 }, umax: { value: 1 }, opacity: { value: op }, grid: { value: grid ? 1 : 0 },
        clipMin: { value: b.min.clone() }, clipMax: { value: b.max.clone() } } });
    const mesh = new THREE.Mesh(geo, mat);
    g.add(mesh);
    if (grid) g.add(fatLines(new THREE.WireframeGeometry(geo), 0x30343c));
    S.gslc = { idx, mesh, meta: null, per: m.per, grid };
  }
  const it = S.it;
  const r = await cached(`gslc|${idx}|${it}`, () => fetchBin('/api/sv/gslice', { index: idx, time: timeAt(it) }));
  if (S.it !== it && S.playing) return;
  const vals = new Float32Array(r.buf, r.off, r.meta.n);
  const A = S.gslc.mesh.geometry.getAttribute('val');
  if (S.gslc.per === 'vertex') for (let k = 0; k < vals.length; k++) A.array[k] = isNaN(vals[k]) ? NO_VAL : vals[k];
  else for (let f = 0; f < vals.length; f++) { const v = isNaN(vals[f]) ? NO_VAL : vals[f]; A.array[3 * f] = A.array[3 * f + 1] = A.array[3 * f + 2] = v; }
  A.needsUpdate = true;
  const mat = S.gslc.mesh.material;
  mat.uniforms.lut.value = lut; mat.uniforms.opacity.value = op;
  mat.transparent = op < 1; mat.depthWrite = op >= 1; occluder(S.gslc.mesh, op >= 1);
  S.gslc.meta = r.meta;
}

// ═══ volumes: smoke, fire, temperature ═════════════════════════════════════
function volumeMesh() {
  if (groups.vol.children.length) return groups.vol.children[0];
  const z3 = () => { const t = new THREE.Data3DTexture(new Uint16Array(1), 1, 1, 1); t.format = THREE.RedFormat; t.type = THREE.HalfFloatType; t.needsUpdate = true; return t; };
  const V3 = () => ({ value: new THREE.Vector3(0, 0, 0) });
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, vertexShader: VOL_VS, fragmentShader: VOL_FS,
    side: THREE.BackSide, transparent: true, depthTest: false, depthWrite: false,
    uniforms: {
      tSoot: { value: z3() }, tFire: { value: z3() }, tTemp: { value: z3() },
      useSoot: { value: false }, useFire: { value: false }, useTemp: { value: false }, useDepth: { value: true },
      sLo: V3(), sHi: V3(), sN: V3(), fLo: V3(), fHi: V3(), fN: V3(), tLo: V3(), tHi: V3(), tN: V3(),
      sootMax: { value: 0 }, kExt: { value: 8700 }, smokeScale: { value: 1 }, fireMax: { value: 1200 }, fireCut: { value: 200 },
      fireKappa: { value: Math.LN2 / 0.5 }, tempMin: { value: 20 }, tempMax: { value: 2000 }, tempLo: { value: 100 }, tempHi: { value: 1000 },
      tempKappa: { value: 3 }, ds: { value: 0.05 }, cLo: { value: 20 }, cHi: { value: 1000 }, smokeColor: { value: new THREE.Color(0.55, 0.55, 0.55) },
      boxMin: V3(), boxMax: V3(), lut: { value: lut }, tDepth: { value: null }, resolution: { value: new THREE.Vector2(1, 1) },
      invProj: { value: new THREE.Matrix4() }, invView: { value: new THREE.Matrix4() } } });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat);
  mesh.renderOrder = 10;
  mesh.frustumCulled = false;
  groups.vol.add(mesh);
  return mesh;
}
function setVolumeTexture(slot, r) {
  const U = volumeMesh().material.uniforms;
  const m = r.meta;
  const [nx, ny, nz] = m.shape;
  const tex = U[{ soot: 'tSoot', fire: 'tFire', temp: 'tTemp' }[slot]];
  const prefix = { soot: 's', fire: 'f', temp: 't' }[slot];
  const data = new Uint16Array(r.buf, r.off, nx * ny * nz);
  let t = tex.value;
  if (t.image.width !== nx || t.image.height !== ny || t.image.depth !== nz) {
    t.dispose();
    t = new THREE.Data3DTexture(new Uint16Array(nx * ny * nz), nx, ny, nz);
    t.format = THREE.RedFormat; t.type = THREE.HalfFloatType;
    t.minFilter = t.magFilter = THREE.LinearFilter;
    t.unpackAlignment = 1;
    tex.value = t;
  }
  t.image.data.set(data);
  t.needsUpdate = true;
  U[prefix + 'Lo'].value.fromArray(m.lo);
  U[prefix + 'Hi'].value.fromArray(m.hi);
  U[prefix + 'N'].value.set(nx, ny, nz);
  S.vol[slot] = m;
}
function updateVolumeBox() {
  const mesh = groups.vol.children[0];
  if (!mesh) return;
  const ms = ['soot', 'fire', 'temp'].filter(k => S.vol[k] && mesh.material.uniforms['use' + k[0].toUpperCase() + k.slice(1)].value).map(k => S.vol[k]);
  if (!ms.length) { mesh.visible = false; return; }
  const lo = [0, 1, 2].map(a => Math.min(...ms.map(m => m.lo[a]))), hi = [0, 1, 2].map(a => Math.max(...ms.map(m => m.hi[a])));
  const c = clipBox();
  const bmin = new THREE.Vector3(Math.max(lo[0], c.min.x), Math.max(lo[1], c.min.y), Math.max(lo[2], c.min.z));
  const bmax = new THREE.Vector3(Math.min(hi[0], c.max.x), Math.min(hi[1], c.max.y), Math.min(hi[2], c.max.z));
  const U = mesh.material.uniforms;
  U.boxMin.value.copy(bmin); U.boxMax.value.copy(bmax);
  mesh.position.set((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2);
  mesh.scale.set(Math.max(hi[0] - lo[0], 1e-3), Math.max(hi[1] - lo[1], 1e-3), Math.max(hi[2] - lo[2], 1e-3));
  const sp = ms.map(m => Math.min(...[0, 1, 2].map(a => (m.hi[a] - m.lo[a]) / Math.max(m.shape[a] - 1, 1)).filter(v => v > 0)));
  U.ds.value = Math.max(Math.min(...sp) * 0.5, diag() / 1500);
  mesh.visible = bmax.x > bmin.x && bmax.y > bmin.y && bmax.z > bmin.z;
}
async function updateVolumes() {
  const mesh = volumeMesh();
  const U = mesh.material.uniforms;
  const it = S.it, detail = $('svDetail').value;
  const want = { soot: $('svSootOn').checked && $('svSoot').value !== '', fire: $('svFireOn').checked && $('svFire').value !== '',
    temp: $('svTempOn').checked && $('svTemp').value !== '' };
  const sel = { soot: 'svSoot', fire: 'svFire', temp: 'svTemp' };
  await Promise.all(Object.keys(want).map(async k => {
    U['use' + k[0].toUpperCase() + k.slice(1)].value = false;
    if (!want[k]) return;
    const idx = parseInt($(sel[k]).value);
    const r = await cached(`smoke|${idx}|${it}|${detail}`, () => fetchBin('/api/sv/smoke', { index: idx, time: timeAt(it), max_voxels: parseInt(detail) }));
    if (S.it !== it && S.playing) return;
    setVolumeTexture(k, r);
    U['use' + k[0].toUpperCase() + k.slice(1)].value = true;
  }));
  const sm = M.smoke3d.find(s => String(s.index) === $('svSoot').value);
  U.kExt.value = (sm && sm.k_ext) || 8700;
  U.sootMax.value = S.vol.soot ? S.vol.soot.vmax : 0;
  U.smokeScale.value = Math.pow(10, parseFloat($('svSmokeScale').value));
  const dark = new THREE.Color($('svBg').value).getHSL({}).l < 0.5;
  U.smokeColor.value.setScalar(dark ? 0.62 : 0.18);
  U.fireMax.value = S.vol.fire ? S.vol.fire.vmax : M.hrrpuv_max;
  U.fireCut.value = parseFloat($('svFireCut').value) || 0;
  U.fireKappa.value = Math.LN2 / Math.max(parseFloat($('svFireDepth').value) || 0.5, 0.01);
  if (S.vol.temp) {
    U.tempMin.value = S.vol.temp.vmin; U.tempMax.value = S.vol.temp.vmax;
    const dmin = S.vol.temp.data_min ?? 0;          // this quantity's own range (temperature, CO2, …)
    const [lo, hi] = userRange('svTempLo', 'svTempHi', dmin + 0.1 * (S.vol.temp.vmax - dmin), S.vol.temp.vmax);
    U.tempLo.value = lo; U.tempHi.value = hi;
    U.tempKappa.value = 6 / Math.max(diag() * 0.05, 0.05);
  }
  U.lut.value = lut;
  updateVolumeBox();
}

// ═══ isosurface, particles ═════════════════════════════════════════════════
const ISO_COLORS = [0xe94560, 0xf5a623, 0x53d8fb, 0x7ed321];
async function updateIso() {
  const g = groups.iso;
  if (!$('svIsoOn').checked || $('svIso').value === '') { clearGroup(g); S.iso = null; return; }
  const it = S.it, idx = parseInt($('svIso').value), lev = $('svIsoLevel').value;
  const r = await cached(`iso|${idx}|${lev}|${it}`, () => fetchBin('/api/sv/iso', { index: idx, level: lev, time: timeAt(it) }));
  if (S.it !== it && S.playing) return;
  clearGroup(g);
  const m = r.meta;
  S.iso = m;                       // for the level legend
  if (!m.n_indices) return;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(r.buf, r.off, m.n_vertices * 3), 3));
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(r.buf, r.off + m.n_vertices * 12, m.n_indices), 1));
  geo.computeVertexNormals();
  const mats = m.groups.map((gr, i) => { geo.addGroup(gr.start, gr.count, i); return new THREE.MeshPhongMaterial({ color: ISO_COLORS[gr.level % 4], side: THREE.DoubleSide, opacity: 0.8, transparent: true, depthWrite: false }); });
  g.add(new THREE.Mesh(geo, mats));
}
async function updateParticles() {
  const g = groups.part;
  if (!$('svPartOn').checked || $('svPart').value === '') { clearGroup(g); S.partCount = null; S.partMeta = null; return; }
  const it = S.it, idx = parseInt($('svPart').value), q = $('svPartQ').value;
  const r = await cached(`part|${idx}|${q}|${it}`, () => fetchBin('/api/sv/particles', { index: idx, quantity: q, time: timeAt(it) }));
  if (S.it !== it && S.playing) return;
  clearGroup(g);
  const m = r.meta;
  S.partCount = m;                 // shown in the status line: 0 before the first droplet is inserted
  if (!m.n) return;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(r.buf, r.off, m.n * 3), 3));
  const mat = new THREE.PointsMaterial({ size: diag() * 0.003, sizeAttenuation: true, color: 0x53d8fb });
  if (m.has_values) {
    const v = new Uint16Array(r.buf, r.off + m.n * 12, m.n);
    const col = new Float32Array(m.n * 3);
    for (let i = 0; i < m.n; i++) col.set(cmapRGB($('svCmap').value, THREE.DataUtils.fromHalfFloat(v[i])), i * 3);
    geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
    mat.vertexColors = true; mat.color.set(0xffffff);
    S.partMeta = m;
  } else S.partMeta = null;
  g.add(new THREE.Points(geo, mat));
}

// ═══ shared colour ranges ══════════════════════════════════════════════════
// Layers in the same unit (temperature slices, wall temperature on obstructions, the Smoke3D temperature
// volume, all °C) share one colour range — the union of their whole-run ranges — so a colour means the same
// value in every panel and every frame. A min/max typed for slices or boundary applies to its whole unit group.
function applyRanges() {
  const items = [];
  for (const s of Object.values(S.slices)) if (s.mesh.visible) items.push({ unit: s.meta.unit, name: s.meta.quantity, lo: s.meta.vmin, hi: s.meta.vmax, user: ['svSliceMin', 'svSliceMax'],
    set: (lo, hi) => { s.mesh.material.uniforms.umin.value = lo; s.mesh.material.uniforms.umax.value = hi; } });
  if (S.bndf && S.bndf.meta) items.push({ unit: S.bndf.meta.unit, name: S.bndf.meta.quantity, lo: S.bndf.meta.vmin, hi: S.bndf.meta.vmax, user: ['svBndfMin', 'svBndfMax'],
    set: (lo, hi) => S.bndf.meshes.forEach(m => { if (m) { m.material.uniforms.umin.value = lo; m.material.uniforms.umax.value = hi; } }) });
  if (S.gslc && S.gslc.meta && !S.gslc.grid) items.push({ unit: S.gslc.meta.unit, name: S.gslc.meta.quantity, lo: S.gslc.meta.vmin, hi: S.gslc.meta.vmax, user: ['svSliceMin', 'svSliceMax'],
    set: (lo, hi) => { const U = S.gslc.mesh.material.uniforms; U.umin.value = lo; U.umax.value = hi; } });
  if (S.geom && S.geom.meta) items.push({ unit: S.geom.meta.unit, name: S.geom.meta.quantity, lo: S.geom.meta.vmin, hi: S.geom.meta.vmax, user: ['svGeomMin', 'svGeomMax'],
    set: (lo, hi) => { const U = S.geom.mesh.material.uniforms; U.umin.value = lo; U.umax.value = hi; } });
  const vol = groups.vol.children[0];
  if (vol && vol.material.uniforms.useTemp.value && S.vol.temp) items.push({ unit: S.vol.temp.unit, name: S.vol.temp.quantity, lo: S.vol.temp.data_min ?? S.vol.temp.vmin, hi: S.vol.temp.vmax, user: null,
    set: (lo, hi) => { vol.material.uniforms.cLo.value = lo; vol.material.uniforms.cHi.value = hi; } });
  const groupsByUnit = new Map();
  items.forEach((it, k) => {
    const key = it.unit || `#${k}`;              // no unit: never merged
    if (!groupsByUnit.has(key)) groupsByUnit.set(key, []);
    groupsByUnit.get(key).push(it);
  });
  S.ranges = [];
  for (const [, its] of groupsByUnit) {
    let lo = Math.min(...its.map(i => i.lo)), hi = Math.max(...its.map(i => i.hi));
    for (const i of its) {
      if (!i.user) continue;
      const a = parseFloat($(i.user[0]).value), b = parseFloat($(i.user[1]).value);
      if (isFinite(a)) lo = a;
      if (isFinite(b)) hi = b;
    }
    its.forEach(i => i.set(lo, hi));
    S.ranges.push({ unit: its[0].unit, names: [...new Set(its.map(i => i.name))], lo, hi });
  }
}

// ═══ colour bars, status ═══════════════════════════════════════════════════
// colour bars drawn at pixel scale s: sharp on HiDPI screens and in 2x / 4x pictures; an empty quantity gets
// its title only (no gradient over a 0 - 0 range)
function hiCanvas(w, h, s) {
  const c = document.createElement('canvas');
  c.width = Math.round(w * s); c.height = Math.round(h * s);
  c.style.width = w + 'px'; c.style.height = h + 'px';
  const x = c.getContext('2d');
  x.scale(s, s);
  return [c, x];
}
function bar(title, lo, hi, cmapName, custom, s = 1, empty = false) {
  const [c, x] = hiCanvas(190, empty ? 20 : 46, s);
  x.fillStyle = 'rgba(0,0,0,0.55)'; x.fillRect(0, 0, 190, empty ? 20 : 46);
  for (let i = 0; i < (empty ? 0 : 170); i++) {
    const rgb = custom ? custom(i / 169) : cmapRGB(cmapName, i / 169);
    x.fillStyle = `rgb(${rgb.map(v => Math.round(v * 255)).join(',')})`;
    x.fillRect(10 + i, 18, 1, 12);
  }
  x.fillStyle = '#eee';
  // the whole title in 170 px: a smaller font first, then the name shortened with the unit kept
  let fs = 11, label = title;
  const fits = () => { x.font = `${fs}px sans-serif`; return x.measureText(label).width <= 172; };
  while (!fits() && fs > 8) fs--;
  if (!fits()) {
    const m = title.match(/^(.*?)(\s*\([^()]*\))?$/), unit = m[2] || '';
    let name = m[1];
    while (name.length > 4 && !fits()) { name = name.slice(0, -1); label = name.trimEnd() + '…' + unit; }
  }
  x.font = `${fs}px sans-serif`;
  x.fillText(label, 10, 13);
  if (empty) return c;
  x.font = '11px sans-serif';
  const fmt = v => (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0)) ? v.toExponential(2) : (+v.toPrecision(4)).toString();
  x.fillText(fmt(lo), 10, 42);
  const t = fmt(hi);
  x.fillText(t, 180 - x.measureText(t).width, 42);
  return c;
}
// the colour bars of what is shown, at pixel scale s (screen: devicePixelRatio; saved pictures: their own)
function barCanvases(s) {
  const out = [], cm = $('svCmap').value;
  const U = groups.vol.children[0] && groups.vol.children[0].material.uniforms;
  if (U && U.useSoot.value && S.vol.soot) {
    const has = S.vol.soot.frame_max > 0;
    out.push(bar(has ? `smoke ${S.vol.soot.quantity} (${S.vol.soot.unit})` : `no ${S.vol.soot.quantity} at this time`, 0, S.vol.soot.frame_max, null,
      t => { const g = 0.62 * (1 - Math.exp(-3 * t)); return [g, g, g]; }, s, !has));
  }
  if (U && U.useFire.value && S.vol.fire) {
    const has = U.fireMax.value > U.fireCut.value;
    out.push(bar(has ? `fire HRRPUV > ${U.fireCut.value} kW/m³` : `no HRRPUV above ${U.fireCut.value} kW/m³ (file max ${+(+U.fireMax.value).toPrecision(3)})`,
      U.fireCut.value, Math.max(U.fireMax.value, U.fireCut.value), null, t => [1, 0.32 + 0.6 * t, 0.03 + 0.42 * t], s, !has));
  }
  for (const g of S.ranges || []) out.push(bar(`${g.names.join(' / ')}${g.unit ? ` (${g.unit})` : ''}`, g.lo, g.hi, cm, null, s));
  if (S.partMeta) out.push(bar(`particles ${S.partMeta.label || S.partMeta.quantity}`, S.partMeta.vmin, S.partMeta.vmax, cm, null, s));
  if (S.vec && S.vec.mode === 'speed') out.push(bar('vector speed (m/s)', 0, S.vec.vmax, cm, null, s));
  if (S.iso && S.iso.groups && S.iso.groups.length) out.push(isoLegend(S.iso, s));
  return out;
}
function updateBars() {
  const host = $('svBars');
  host.innerHTML = '';
  for (const c of barCanvases(window.devicePixelRatio || 1)) host.appendChild(c);
}
// which colour is which isosurface level (Smokeview lists the levels beside the surfaces)
function isoLegend(m, s = 1) {
  const H = 22 + 16 * m.groups.length;
  const [c, x] = hiCanvas(190, H, s);
  x.fillStyle = 'rgba(0,0,0,0.55)'; x.fillRect(0, 0, 190, H);
  x.fillStyle = '#eee'; x.font = '11px sans-serif';
  x.fillText(`isosurface ${m.quantity}${m.unit ? ` (${m.unit})` : ''}`.slice(0, 34), 10, 14);
  m.groups.forEach((g, k) => {
    x.fillStyle = '#' + ISO_COLORS[g.level % 4].toString(16).padStart(6, '0');
    x.fillRect(10, 22 + 16 * k, 22, 11);
    x.fillStyle = '#eee';
    x.fillText(String(+(+g.value).toPrecision(4)), 40, 32 + 16 * k);
  });
  return c;
}
function status(msg, err) {
  const el = $('svStatus');
  el.textContent = msg || '';
  el.style.color = err ? '#ff8a8a' : '#ddd';
}

// ═══ frame update / playback ═══════════════════════════════════════════════
let busy = null;
async function showFrame(it) {
  S.it = Math.max(0, Math.min(M.times.length - 1, it));
  $('svTime').value = S.it;
  $('svTimeV').textContent = `t = ${(+timeAt(S.it)).toFixed(2)} s`;
  buildObstructions();
  const slow = setTimeout(() => status('Loading…'), 400);     // a first read can take seconds: say so
  const jobs = [updateVolumes(), updateSlices(), updateVectors(), updateGslc(), updateBoundary(), updateGeom(), updateIso(), updateParticles()];
  const res = await Promise.allSettled(jobs);
  clearTimeout(slow);
  applyVecOnly();
  const errs = res.filter(r => r.status === 'rejected').map(r => r.reason.message);
  applyRanges();
  const parts = [];
  for (const [k, m] of Object.entries(S.vol)) if (m && groups.vol.children[0] && groups.vol.children[0].material.uniforms['use' + k[0].toUpperCase() + k.slice(1)].value) parts.push(`${k} ${m.time.toFixed(2)} s${m.block > 1 ? ` (block ${m.block})` : ''}`);
  const msg = [parts.length ? 'Smoke3D frame: ' + parts.join(', ') : '',
    S.partCount ? `particles: ${S.partCount.n.toLocaleString()} at ${(+S.partCount.time).toFixed(2)} s` : ''].filter(Boolean).join(' · ');
  status(errs.length ? errs.join(' · ') : msg, errs.length);
  updateBars();
  requestRender();
}
function refresh() {
  if (!M) return;
  if (busy) { busy.again = true; return; }
  busy = { again: false };
  showFrame(S.it).finally(() => { const again = busy.again; busy = null; if (again) refresh(); });
}
async function play() {
  S.playing = !S.playing;
  $('svPlay').innerHTML = S.playing ? '<i class="bi bi-pause-fill"></i>' : '<i class="bi bi-play-fill"></i>';
  while (S.playing) {
    const t0 = performance.now();
    const step = parseInt($('svSkip').value);
    let nxt = S.it + step;
    if (nxt >= M.times.length) {
      if (!$('svLoop').checked) { S.playing = false; break; }
      nxt = 0;
    }
    await showFrame(nxt);
    prefetch(nxt + step);
    const wait = 1000 / parseInt($('svFps').value) - (performance.now() - t0);
    if (wait > 0) await new Promise(r => setTimeout(r, wait));
  }
  $('svPlay').innerHTML = '<i class="bi bi-play-fill"></i>';
}
function prefetch(it) {
  if (it >= M.times.length) return;
  const t = timeAt(it), detail = $('svDetail').value;
  for (const [on, sel] of [['svSootOn', 'svSoot'], ['svFireOn', 'svFire'], ['svTempOn', 'svTemp']]) {
    if ($(on).checked && $(sel).value !== '') { const idx = parseInt($(sel).value); cached(`smoke|${idx}|${it}|${detail}`, () => fetchBin('/api/sv/smoke', { index: idx, time: t, max_voxels: parseInt(detail) })).catch(() => {}); }
  }
  for (const o of $('svSlices').selectedOptions) { const idx = parseInt(o.value); cached(sliceKey(idx, it), () => fetchBin('/api/sv/slice', sliceBody(idx, t))).catch(() => {}); }
  if ($('svVecOn').checked) for (const o of $('svSlices').selectedOptions) { const idx = parseInt(o.value), st = $('svVecStride').value; if (sliceInfo(idx).vectors) cached(`vec|${idx}|${it}|${st}`, () => fetchBin('/api/sv/vectors', { index: idx, time: t, stride: st })).catch(() => {}); }
  if ($('svGslcOn').checked && $('svGslc').value !== '') { const g = parseInt($('svGslc').value); cached(`gslc|${g}|${it}`, () => fetchBin('/api/sv/gslice', { index: g, time: t })).catch(() => {}); }
  if ($('svBndfOn').checked && $('svBndf').value) { const q = $('svBndf').value; cached(`bndf|${q}|${it}`, () => fetchBin('/api/sv/boundary', { quantity: q, time: t })).catch(() => {}); }
  if ($('svGeomOn').checked && !['', 'surf', 'shape'].includes($('svGeom').value)) { const g = parseInt($('svGeom').value); cached(`geom|${g}|${it}`, () => fetchBin('/api/sv/geom', { index: g, time: t })).catch(() => {}); }
}

// ═══ views, screenshot ═════════════════════════════════════════════════════
function setView(name) {
  const b = M.bounds;
  const c = new THREE.Vector3((b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2);
  const dist = diag() / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) * 1.05;
  const dir = { front: [0, -1, 0], back: [0, 1, 0], left: [-1, 0, 0], right: [1, 0, 0], top: [0, -0.0001, 1], iso: [0.75, -1, 0.6] }[name] || [0.75, -1, 0.6];
  const d = new THREE.Vector3(...dir).normalize();
  // fit the 8 box corners as projected, not the 3-D diagonal: a flat 4 km WUI terrain otherwise filled under
  // half of the view; a few rescalings of the distance converge for a perspective camera
  let D = dist;
  const corners = [];
  for (const x of [b[0], b[1]]) for (const y of [b[2], b[3]]) for (const z of [b[4], b[5]]) corners.push(new THREE.Vector3(x, y, z));
  for (let k = 0; k < 4; k++) {
    camera.position.copy(c).addScaledVector(d, D);
    camera.up.set(0, 0, 1); camera.lookAt(c);
    camera.near = D / 1000; camera.far = D * 20; camera.updateProjectionMatrix(); camera.updateMatrixWorld();
    let e = 0;
    for (const p of corners) { const q = p.clone().project(camera); e = Math.max(e, Math.abs(q.x), Math.abs(q.y)); }
    if (!(e > 0) || !isFinite(e)) break;
    D = Math.min(dist * 1.5, Math.max(dist * 0.05, D * e / 0.9));
  }
  camera.position.copy(c).addScaledVector(d, D);
  camera.near = D / 1000; camera.far = Math.max(D, dist) * 20; camera.updateProjectionMatrix();
  controls.target.copy(c);
  controls.update();
  requestRender();
}
// the view rendered again at k times the screen resolution (not an upscaled copy), with the device labels and
// the colour bars drawn at that resolution; limited by the GPU's largest drawing buffer
function capture(k = 1) {
  const host = $('svView'), w = host.clientWidth, h = host.clientHeight;
  const pr0 = renderer.getPixelRatio();
  const gl = renderer.getContext(), lim = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), gl.getParameter(gl.MAX_TEXTURE_SIZE), 16384);
  const pr = Math.max(pr0, Math.min(pr0 * k, lim / Math.max(w, h, 1)));
  try {
    if (pr !== pr0) { renderer.setPixelRatio(pr); resize(); }
    draw();
    const src = renderer.domElement;
    const out = document.createElement('canvas');
    out.width = src.width; out.height = src.height;
    const x = out.getContext('2d');
    x.drawImage(src, 0, 0);
    const sx = out.width / w, sy = out.height / h;
    // CSS2D labels (device IDs) are HTML over the canvas: draw them where they sit on screen; a label that would
    // cover one already drawn (devices a few cm apart) moves sideways, with a leader line to its point
    const v = new THREE.Vector3(), boxes = [];
    x.textAlign = 'center'; x.textBaseline = 'middle'; x.font = `${10 * sx}px sans-serif`;
    const hits = (b0, b1) => boxes.some(q => b0[0] < q[2] && b1[0] > q[0] && b0[1] < q[3] && b1[1] > q[1]);
    const labels = [];
    scene.traverse(o => {
      if (!o.isCSS2DObject) return;
      for (let p = o; p; p = p.parent) if (!p.visible) return;
      o.getWorldPosition(v).project(camera);
      if (v.z < -1 || v.z > 1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05) return;
      labels.push({ t: o.element.textContent, X: (v.x + 1) / 2 * out.width, Y: (1 - v.y) / 2 * out.height, z: v.z });
    });
    labels.sort((a, b) => a.z - b.z);                       // nearest first keeps its place
    for (const L of labels) {
      const tw = x.measureText(L.t).width + 6 * sx, th = 14 * sy;
      let cx = L.X, cy = L.Y;
      for (let k = 1; k <= 12 && hits([cx - tw / 2, cy - th / 2], [cx + tw / 2, cy + th / 2]); k++) {
        cx = L.X + (k % 2 ? 1 : -1) * (tw / 2 + 10 * sx + Math.floor((k - 1) / 2) * tw);
        cy = L.Y + Math.floor((k - 1) / 4) * th;
      }
      boxes.push([cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2]);
      Object.assign(L, { cx, cy, tw, th });
    }
    x.strokeStyle = 'rgba(255,210,122,0.7)'; x.lineWidth = sx;          // leader lines under all the labels
    for (const L of labels) if (L.cx !== undefined && (L.cx !== L.X || L.cy !== L.Y)) {
      x.beginPath(); x.moveTo(L.X, L.Y); x.lineTo(L.cx + (L.cx > L.X ? -L.tw / 2 : L.tw / 2), L.cy); x.stroke();
    }
    for (const L of labels) {
      if (L.cx === undefined) continue;
      x.fillStyle = 'rgba(0,0,0,0.55)'; x.fillRect(L.cx - L.tw / 2, L.cy - L.th / 2, L.tw, L.th);
      x.fillStyle = '#ffd27a'; x.fillText(L.t, L.cx, L.cy);
    }
    x.textAlign = 'left'; x.textBaseline = 'alphabetic';
    let y = 8 * sy;
    for (const c of barCanvases(sx)) { x.drawImage(c, out.width - c.width - 8 * sx, y); y += c.height + 6 * sy; }
    // case and time on a dark box: readable on a white background too
    const foot = `${M.chid || ''}  t = ${(+timeAt(S.it)).toFixed(2)} s`;
    x.font = `${12 * sx}px sans-serif`;
    x.fillStyle = 'rgba(0,0,0,0.55)'; x.fillRect(0, out.height - 24 * sy, x.measureText(foot).width + 16 * sx, 24 * sy);
    x.fillStyle = '#eee'; x.fillText(foot, 8 * sx, out.height - 8 * sy);
    return out;
  } finally {
    if (pr !== pr0) { renderer.setPixelRatio(pr0); resize(); }
  }
}
function screenshot() {
  const k = parseInt(($('svShotScale') || {}).value) || 1;
  const out = capture(k);
  const a = document.createElement('a');
  a.download = `${M.chid || 'smokeview'}_t${(+timeAt(S.it)).toFixed(1)}${k > 1 ? `_${out.width}x${out.height}` : ''}.png`;
  a.href = out.toDataURL('image/png');
  a.click();
}
// scripted figures (browser console or automation): smokeview.capture(4) returns a PNG data URL of the view
window.smokeview = { capture: (k = 1) => capture(k).toDataURL('image/png') };

// ═══ controls ══════════════════════════════════════════════════════════════
function fillSelect(id, items, label, onId) {
  const el = $(id);
  el.innerHTML = items.length ? items.map(o => `<option value="${o.v}">${_escapeHtml(o.t)}</option>`).join('') : '<option value="">— none in this case —</option>';
  el.disabled = !items.length;
  if (onId && !items.length) { $(onId).disabled = true; $(onId).checked = false; }
}
function buildClip() {
  const b = M.bounds;
  S.clip = { x0: b[0], x1: b[1], y0: b[2], y1: b[3], z0: b[4], z1: b[5] };
  $('svClip').innerHTML = ['x', 'y', 'z'].map((a, k) => `
    <div class="sv-row"><span class="small" style="flex:0 0 14px">${a}</span>
      <input type="range" class="form-range sv-clip" data-k="${a}0" min="${b[2 * k]}" max="${b[2 * k + 1]}" step="${(b[2 * k + 1] - b[2 * k]) / 200}" value="${b[2 * k]}">
      <input type="range" class="form-range sv-clip" data-k="${a}1" min="${b[2 * k]}" max="${b[2 * k + 1]}" step="${(b[2 * k + 1] - b[2 * k]) / 200}" value="${b[2 * k + 1]}"></div>`).join('');
  for (const el of document.querySelectorAll('.sv-clip')) el.addEventListener('input', () => { S.clip[el.dataset.k] = parseFloat(el.value); applyClip(); });
}
function bind() {
  const on = (ids, ev, fn) => ids.split(' ').forEach(id => $(id).addEventListener(ev, fn));
  on('svSootOn svFireOn svTempOn svSoot svFire svTemp svDetail svSlices svVecOn svVecOnly svVecStride svVecColor svGslcOn svGslc svBndfOn svBndf svGeomOn svGeom svIsoOn svIso svIsoLevel svPartOn svPart svPartQ', 'change', refresh);
  on('svSliceMin svSliceMax svBndfMin svBndfMax svGeomMin svGeomMax svTempLo svTempHi svFireCut svFireDepth', 'change', refresh);
  on('svSmokeScale', 'input', () => { $('svSmokeScaleV').textContent = Math.pow(10, parseFloat($('svSmokeScale').value)).toPrecision(2); refresh(); });
  on('svCutAxis', 'change', () => { setCutRange(); refresh(); });
  on('svCutPos', 'change', refresh);
  on('svCutPos', 'input', () => { $('svCutV').textContent = `${$('svCutAxis').value} = ${(+$('svCutPos').value).toFixed(3)} m …`; });
  on('svVecLen', 'input', () => { $('svVecLenV').textContent = (+$('svVecLen').value).toFixed(2); refresh(); });
  on('svSliceOpacity', 'input', () => { $('svSliceOpacityV').textContent = (+$('svSliceOpacity').value).toFixed(2); refresh(); });
  on('svObstOpacity', 'input', () => { $('svObstOpacityV').textContent = (+$('svObstOpacity').value).toFixed(2); buildObstructions(); requestRender(); });
  on('svObstOn', 'change', () => { groups.obst.visible = $('svObstOn').checked; requestRender(); });
  on('svMeshOn', 'change', () => { groups.mesh.visible = $('svMeshOn').checked; requestRender(); });
  on('svDevOn svDevLabels', 'change', () => { buildDevices(); requestRender(); });
  on('svCmap', 'change', () => { lut = makeLut($('svCmap').value); refresh(); });
  on('svBg', 'change', refresh);
  on('svClipOn', 'change', applyClip);
  on('svTime', 'input', () => { S.it = parseInt($('svTime').value); $('svTimeV').textContent = `t = ${(+timeAt(S.it)).toFixed(2)} s`; });
  on('svTime', 'change', () => { S.it = parseInt($('svTime').value); refresh(); });
  on('svPlay', 'click', play);
  on('svBack', 'click', () => { S.it = Math.max(0, S.it - parseInt($('svSkip').value)); refresh(); });
  on('svFwd', 'click', () => { S.it = Math.min(M.times.length - 1, S.it + parseInt($('svSkip').value)); refresh(); });
  on('svShot', 'click', screenshot);
  for (const b of document.querySelectorAll('[data-view]')) b.addEventListener('click', () => setView(b.dataset.view));
  $('svIso').addEventListener('change', setIsoLevels);
  $('svPart').addEventListener('change', setPartQ);
  window.addEventListener('keydown', e => {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
    if (e.key === ' ') { e.preventDefault(); play(); }
    else if (e.key === 'ArrowRight') { S.it = Math.min(M.times.length - 1, S.it + 1); refresh(); }
    else if (e.key === 'ArrowLeft') { S.it = Math.max(0, S.it - 1); refresh(); }
  });
}
function setIsoLevels() {
  const iso = M.isosurfaces.find(i => String(i.index) === $('svIso').value);
  $('svIsoLevel').innerHTML = '<option value="">all levels</option>' + ((iso && iso.levels) || []).map((v, i) => `<option value="${i}">level ${v}</option>`).join('');
}
function setPartQ() {
  const p = M.particles.find(i => String(i.index) === $('svPart').value);
  $('svPartQ').innerHTML = '<option value="">class colour</option>' + ((p && p.quantities) || []).map(q => `<option>${_escapeHtml(q)}</option>`).join('');
}

async function init() {
  if (!sim()) {
    if (typeof _noSim === 'function') _noSim();
    status('No simulation loaded — load one on the Home page.', true);
    return;
  }
  if (typeof updateNavStatus === 'function') updateNavStatus();
  lut = makeLut($('svCmap').value);
  initScene();
  try {
    if (typeof showLoading === 'function') showLoading('Reading case…');
    const r = await fetch('/api/sv/manifest?path=' + encodeURIComponent(sim()));
    M = await r.json();
    if (!r.ok || M.error) throw new Error(M.error || r.statusText);
  } catch (e) {
    status(e.message, true);
    return;
  } finally { if (typeof hideLoading === 'function') hideLoading(); }
  $('svCase').textContent = M.chid || '';
  const sm = k => M.smoke3d.filter(s => s.kind === k).map(s => ({ v: s.index, t: `${s.quantity} (${s.unit})` }));
  fillSelect('svSoot', sm('soot'), 'soot', 'svSootOn');
  fillSelect('svFire', sm('fire'), 'fire', 'svFireOn');
  fillSelect('svTemp', [...sm('temp'), ...sm('other')], 'temp', 'svTempOn');
  $('svSlices').innerHTML = M.slices.map(s => `<option value="${s.index}">${_escapeHtml(s.label)}</option>`).join('');
  $('svSlices').disabled = !M.slices.length;
  const nVec = M.slices.filter(s => s.vectors).length;
  $('svVecN').textContent = nVec ? `(${nVec} slice${nVec > 1 ? 's' : ''} with VECTOR=T)` : '(no VECTOR=T slices)';
  if (!nVec) { $('svVecOn').disabled = true; for (const id of ['svVecOnly', 'svVecStride', 'svVecColor', 'svVecLen']) $(id).disabled = true; }
  fillSelect('svGslc', (M.geomslices || []).map(g => ({ v: g.index, t: g.label })), 'gs', 'svGslcOn');
  fillSelect('svBndf', M.boundary_quantities.map(q => ({ v: q.quantity, t: `${q.quantity} (${q.unit})` })), 'b', 'svBndfOn');
  const geoms = M.geoms || [];
  // no GEOM boundary output (run stopped before its first output): the GEOM shapes in their SURF colours
  fillSelect('svGeom', geoms.length ? [{ v: 'surf', t: 'SURF colours' }, ...geoms.map(g => ({ v: g.index, t: `${g.quantity}${g.unit ? ` (${g.unit})` : ''}` }))]
    : M.geom_shapes ? [{ v: 'shape', t: 'SURF colours (no GEOM boundary output)' }] : [], 'g', 'svGeomOn');
  fillSelect('svIso', M.isosurfaces.map(i => ({ v: i.index, t: i.quantity })), 'i', 'svIsoOn');
  fillSelect('svPart', M.particles.map(p => ({ v: p.index, t: p.name })), 'p', 'svPartOn');
  setIsoLevels(); setPartQ();
  if (!M.devices.length) { $('svDevOn').disabled = $('svDevLabels').disabled = true; }
  // Smokeview's usual start: smoke and fire on
  if (!$('svSoot').disabled) $('svSootOn').checked = true;
  if (!$('svFire').disabled) $('svFireOn').checked = true;
  // boundary data on the obstructions, wall temperature first
  if (!$('svBndf').disabled) {
    const qs = M.boundary_quantities.map(q => q.quantity);
    $('svBndf').value = qs.find(q => /^WALL TEMPERATURE$/i.test(q)) || qs.find(q => /TEMPERATURE/i.test(q)) || qs[0];
    $('svBndfOn').checked = true;
  }
  // GEOM terrain on, coloured by its first boundary quantity (e.g. FIRE ARRIVAL TIME), like obstruction faces
  if (geoms.length) { $('svGeom').value = String(geoms[0].index); $('svGeomOn').checked = true; }
  else if (M.geom_shapes) { $('svGeom').value = 'shape'; $('svGeomOn').checked = true; }
  $('svTime').max = M.times.length - 1;
  buildClip();
  buildMeshes();
  buildDevices();
  bind();
  setView('iso');
  S.it = Math.floor((M.times.length - 1) / 2);
  refresh();
}
init();
