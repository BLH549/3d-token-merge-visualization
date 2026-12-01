import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const $ = id => document.getElementById(id);
const labels = { quality: "质量档", speed: "速度档" };
const colors = {
  deleted: new THREE.Color("#ff626e"), independent: new THREE.Color("#829caa"),
  dim: new THREE.Color("#62796e"), anchor: new THREE.Color("#fff1ab"),
  member: new THREE.Color("#5ce7bf"),
};
const gradient = ["#7a89ff", "#46e5b9", "#ffbf63"].map(color => new THREE.Color(color));
const cameraHome = new THREE.Vector3(2, 1, 2.3);
const state = { session: null, step: 0, layer: 0, group: null, slot: -1, branch: 0, token: null };
const number = new Intl.NumberFormat("zh-CN");
const show = (id, value) => { $(id).textContent = value; };
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(39, 1, 0.02, 100);
const meshLoader = new GLTFLoader();
const host = $("scene");
let renderer, controls, mesh, cloud, links, drawnIds = [], playback;
let generation = 0, loadGeneration = 0, manifest;
let pointerStart;

function balancedColor(rank, count) {
  const fraction = 2 * rank / Math.max(1, count - 1);
  return fraction <= 1 ? gradient[0].clone().lerp(gradient[1], fraction)
    : gradient[1].clone().lerp(gradient[2], fraction - 1);
}

function setupScene() {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.prepend(renderer.domElement);
  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.22;
  controls.maxDistance = 8;
  resetView();
  scene.add(new THREE.HemisphereLight(0xe9fff4, 0x668379, 2.25));
  const key = new THREE.DirectionalLight(0xf5fffb, 2.1);
  key.position.set(-2, 4, 3);
  scene.add(key);
  new ResizeObserver(() => {
    renderer.setSize(host.clientWidth, host.clientHeight, false);
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
  }).observe(host);
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
  renderer.domElement.addEventListener("pointerdown", e => { pointerStart = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", pickToken);
}

function resetView() {
  camera.position.copy(cameraHome);
  controls.target.set(0, 0, 0);
  controls.update();
}

function remove(object) {
  if (!object) return;
  scene.remove(object);
  object.traverse(node => {
    node.geometry?.dispose();
    node.material?.dispose();
  });
}

function setStatus(text, error = false) {
  show("status", text);
  $("status").classList.toggle("error", error);
}

async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} · ${url}`);
  if (!url.endsWith(".gz") || response.headers.get("Content-Encoding") === "gzip") return response.json();
  return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).json();
}

function unpack(encoded) {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

function option(value, text) {
  return new Option(text, value);
}

function formatWeight(value) {
  if (value === 0) return "0";
  return value < 0.001 ? value.toExponential(1) : `${(value * 100).toFixed(1)}%`;
}

function coords(session, step, token) {
  const frame = session.trace.frames[step];
  const index = step < session.trace.deletion.step ? token : session.keptIndex.get(token);
  return frame.xyz.subarray(index * 3, index * 3 + 3);
}

function distance(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function morton(xyz) {
  const q = Array.from(xyz, x => Math.trunc((Math.max(-1, Math.min(1, x)) + 1) * 1023 / 2));
  let code = 0;
  for (let bit = 0; bit < 10; bit++) {
    for (let axis = 0; axis < 3; axis++) code |= ((q[axis] >> bit) & 1) << (3 * bit + axis);
  }
  return code;
}

function prepare(trace, asset) {
  if (trace.version !== 1 || trace.frames.length !== 50 || trace.preset !== asset.id) {
    throw new Error("无法识别轨迹格式");
  }
  const { deletion, frames, layouts, width } = trace;
  const original = Array.from(deletion.scores.keys());
  const keptIndex = new Map(deletion.kept.map((id, index) => [id, index]));
  const deleted = new Set(original.filter(id => !keptIndex.has(id)));
  const session = { trace, asset, original, keptIndex, deleted, plans: new Map() };
  frames.forEach(frame => {
    frame.xyz = unpack(frame.positions);
    delete frame.positions;
    if (frame.xyz.length !== frame.rows * 3) throw new Error("轨迹坐标长度与 token 行数不符");
  });
  for (const [step, layout] of Object.entries(layouts)) {
    const groups = [];
    layout.byToken = new Map();
    for (let start = 0; start < layout.order.length; start += width) {
      const id = start / width;
      const tokens = layout.order.slice(start, start + width);
      const positions = tokens.map(token => coords(session, Number(step), token));
      const sides = [0, 1, 2].map(axis => {
        const values = positions.map(xyz => xyz[axis]);
        return Math.max(...values) - Math.min(...values);
      });
      groups.push({ id, tokens, active: id < layout.active, span: Math.hypot(...sides),
        morton: morton(positions[0]), firstToken: tokens[0] });
      tokens.forEach(token => layout.byToken.set(token, id));
    }
    layout.groups = groups;
    layout.ranked = groups.slice().sort((a, b) => a.morton - b.morton || a.firstToken - b.firstToken);
    layout.ranked.forEach((group, rank) => {
      group.rank = rank;
      group.color = balancedColor(rank, groups.length);
    });
    layout.spread = groups.slice().sort((a, b) => b.span - a.span || a.rank - b.rank);
    layout.mergeSpread = layout.spread.filter(group => group.active);
    layout.candidates = layout.ranked.filter(group => group.active);
  }
  return session;
}

function getPlan(session, origin, layer) {
  if (!session.plans.has(origin)) {
    session.plans.set(origin, fetchJSON(`${session.asset.folder}/plan-${origin}.json.gz`).catch(error => {
      session.plans.delete(origin);
      throw error;
    }));
  }
  return session.plans.get(origin).then(layers => {
    const plan = layers[layer];
    if (!plan.xyzWeights) {
      plan.xyzWeights = { down: unpack(plan.down), up: unpack(plan.up) };
      delete plan.down;
      delete plan.up;
    }
    return plan;
  });
}

function selectStep(step) {
  state.step = Math.max(0, Math.min(49, step));
  state.token = null;
  $("step").value = state.step;
  refresh();
}

function stopPlayback() {
  clearInterval(playback);
  playback = null;
  show("play", "播放");
}

function renderTrack() {
  const { trace } = state.session;
  $("track").replaceChildren(...trace.frames.map(frame => {
    const button = document.createElement("button");
    button.type = "button";
    const kind = frame.step === trace.deletion.step ? "delete"
      : Object.keys(frame.layers).length ? "merge"
        : trace.schedule.full_steps.includes(frame.step) ? "full" : "plain";
    const description = { delete: "删行生效", merge: "ToMA 合并", full: "全量剩余行", plain: "独立计算" };
    button.dataset.state = kind;
    button.title = `第 ${frame.step} 步 · ${description[kind]}`;
    button.setAttribute("aria-label", button.title);
    button.addEventListener("click", () => { stopPlayback(); selectStep(frame.step); });
    return button;
  }));
}

function selection(session) {
  const { trace } = session;
  const frame = trace.frames[state.step];
  const record = frame.layers[state.layer];
  const layout = record && trace.layouts[record[1]];
  return { frame, record, layout, group: layout?.groups[state.group] };
}

function selectedSlot(layout, plan, group) {
  if (!plan || !group?.active || state.slot < 0) return null;
  const { width } = state.session.trace;
  const localSlot = group.id * layout.slots + state.slot;
  const offset = ((state.branch * layout.active * layout.slots) + localSlot) * width;
  const anchor = layout.order[plan.anchors[localSlot]];
  const { down, up } = plan.xyzWeights;
  const members = group.tokens.map((token, index) => ({
    token, down: down[offset + index], up: up[offset + index],
  }));
  return { anchor, members };
}

function pointData(session, frame, record, layout, group, slot) {
  const { trace, original, deleted } = session;
  const displayStep = record && $("positions").value === "plan" ? record[1] : frame.step;
  const showDeleted = frame.step >= trace.deletion.step;
  const layerMode = $("points").value;
  const isolate = $("isolate").checked && layerMode !== "deleted" && group;
  const xyz = [], rgb = [], sizes = [], linePoints = [];
  const currentIds = [];
  for (const token of original) {
    const isDeleted = showDeleted && deleted.has(token);
    if ((isDeleted && layerMode === "kept") || (!isDeleted && layerMode === "deleted")
        || (isolate && !group.tokens.includes(token))) continue;
    const sourceStep = isDeleted ? trace.deletion.step - 1 : displayStep;
    const position = coords(session, sourceStep, token);
    const tokenGroup = layout?.groups[layout.byToken.get(token)];
    const member = slot?.members.find(item => item.token === token);
    const isAnchor = slot?.anchor === token;
    const sameGroup = group && tokenGroup === group;
    let color = isDeleted ? colors.deleted : tokenGroup?.active ? tokenGroup.color : colors.independent;
    let size = isDeleted ? 2.6 : 3.4;
    if (sameGroup) {
      size = 6.6;
      if (slot) {
        color = isAnchor ? colors.anchor : member.down >= 0.01 ? colors.member : colors.dim;
        size = isAnchor ? 11 : member.down >= 0.01 ? 7 : 4;
      }
    }
    if (token === state.token) size += 3;
    currentIds.push(token);
    xyz.push(...position);
    rgb.push(color.r, color.g, color.b);
    sizes.push(size);
    if (member?.down >= 0.01 && !isAnchor) linePoints.push(...position, ...coords(session, displayStep, slot.anchor));
  }
  return { xyz, rgb, sizes, linePoints, currentIds, displayStep };
}

const pointMaterial = new THREE.ShaderMaterial({
  transparent: true,
  uniforms: { pixelRatio: { value: Math.min(window.devicePixelRatio, 2) } },
  vertexShader: `
    attribute vec3 pointColor;
    attribute float pointSize;
    uniform float pixelRatio;
    varying vec3 vColor;
    void main() {
      vColor = pointColor;
      vec4 projected = modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = clamp(pointSize * pixelRatio * (2.8 / -projected.z), 2.0, 32.0);
      gl_Position = projectionMatrix * projected;
    }`,
  fragmentShader: `
    varying vec3 vColor;
    void main() {
      float radius = length(gl_PointCoord - vec2(0.5));
      if (radius > 0.5) discard;
      gl_FragColor = vec4(vColor, 1.0);
      #include <colorspace_fragment>
    }`,
});

function draw(data) {
  if (cloud) { scene.remove(cloud); cloud.geometry.dispose(); }
  remove(links);
  links = null;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(data.xyz, 3));
  geometry.setAttribute("pointColor", new THREE.Float32BufferAttribute(data.rgb, 3));
  geometry.setAttribute("pointSize", new THREE.Float32BufferAttribute(data.sizes, 1));
  cloud = new THREE.Points(geometry, pointMaterial);
  cloud.renderOrder = 2;
  drawnIds = data.currentIds;
  scene.add(cloud);
  if (data.linePoints.length) {
    const edges = new THREE.BufferGeometry();
    edges.setAttribute("position", new THREE.Float32BufferAttribute(data.linePoints, 3));
    links = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({
      color: 0xfce097, transparent: true, opacity: 0.75, depthWrite: false,
    }));
    links.renderOrder = 1;
    scene.add(links);
  }
}

function pickToken(event) {
  if (!cloud || !state.session || !pointerStart
      || Math.hypot(event.clientX - pointerStart[0], event.clientY - pointerStart[1]) > 5) return;
  const rect = renderer.domElement.getBoundingClientRect();
  const click = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1,
    1 - (event.clientY - rect.top) / rect.height * 2);
  const ray = new THREE.Raycaster();
  ray.params.Points.threshold = 0.026;
  ray.setFromCamera(click, camera);
  const hit = ray.intersectObject(cloud)[0];
  if (hit) selectToken(drawnIds[hit.index]);
}

function selectToken(token) {
  $("token-id").value = token;
  state.token = token;
  const { layout } = selection(state.session);
  if (layout?.byToken.has(token)) {
    const id = layout.byToken.get(token);
    if (id !== state.group) state.slot = -1;
    state.group = id;
  }
  refresh();
}

function fillGroups(layout) {
  const picker = $("group");
  const sort = $("sort").value;
  // Keep bypassed stripes inspectable, while always placing merged ones first.
  const sorted = sort === "spread" ? layout.spread : layout.ranked;
  const preferred = sort === "spread" ? layout.mergeSpread : layout.candidates;
  const groups = [...preferred, ...sorted.filter(group => !group.active)];
  if (!groups.some(group => group.id === state.group)) state.group = groups[0].id;
  picker.replaceChildren(...groups.map(group => option(group.id,
    `#${group.rank} · ${group.active ? "合并" : "独立"} · ${group.span.toFixed(3)}`)));
  picker.value = state.group;
  return layout.groups[state.group];
}

function fillSlots(layout, group, plan) {
  const picker = $("slot");
  const branches = Array.from({ length: plan.branches }, (_, index) =>
    option(index, plan.branches === 2 ? ["条件", "无条件"][index] : `分支 ${index}`));
  $("branch").replaceChildren(...branches);
  state.branch = Math.min(state.branch, plan.branches - 1);
  $("branch").value = state.branch;
  $("branch").disabled = plan.branches === 1 || !group.active;
  if (state.slot >= layout.slots || !group.active) state.slot = -1;
  const choices = group.active ? Array.from({ length: layout.slots }, (_, index) => {
    const token = layout.order[plan.anchors[group.id * layout.slots + index]];
    return option(index, `${index} · #${token}`);
  }) : [];
  picker.replaceChildren(option(-1, "整组"), ...choices);
  picker.disabled = !group.active;
  picker.value = state.slot;
}

function renderInspector(session, record, layout, group, slot, displayStep) {
  const detail = $("group-detail");
  detail.replaceChildren();
  if (group) {
    const summary = document.createElement("p");
    summary.className = "group-summary";
    const ratio = group.active ? `${group.tokens.length} → ${layout.slots}` : `${group.tokens.length} 行独立计算`;
    summary.textContent = `Morton #${group.rank} · ${ratio} · 包围盒对角线 ${group.span.toFixed(4)}`;
    detail.append(summary);
    if (slot) {
      const ranked = [...slot.members].sort((a, b) => b.down - a.down);
      const anchor = coords(session, record[1], slot.anchor);
      const distanceOf = token => distance(anchor, coords(session, record[1], token));
      const significant = ranked.filter(member => member.down >= 0.01);
      const max = Math.max(0, ...significant.map(member => distanceOf(member.token)));
      const note = document.createElement("p");
      note.textContent = `连线显示合并权重 ≥1% 的 ${significant.length} 行，距锚点最远 ${max.toFixed(4)}。`;
      detail.append(note);
      const container = document.createElement("div");
      container.className = "table-wrap";
      const table = document.createElement("table");
      table.innerHTML = "<thead><tr><th>Token</th><th>合并权重</th><th>展开权重</th><th>距锚点</th></tr></thead>";
      const body = table.createTBody();
      for (const member of ranked) {
        const tr = body.insertRow();
        tr.dataset.anchor = member.token === slot.anchor;
        const button = document.createElement("button");
        button.textContent = `#${member.token}`;
        button.addEventListener("click", () => selectToken(member.token));
        tr.insertCell().append(button);
        tr.insertCell().textContent = formatWeight(member.down);
        tr.insertCell().textContent = formatWeight(member.up);
        tr.insertCell().textContent = distanceOf(member.token).toFixed(4);
      }
      container.append(table);
      detail.append(container);
    } else {
      const note = document.createElement("p");
      note.textContent = "原始 token ID";
      const list = document.createElement("p");
      list.textContent = group.tokens.map(token => `#${token}`).join(" · ");
      detail.append(note, list);
    }
  }
  const token = state.token;
  const inspect = $("token-detail");
  inspect.replaceChildren();
  if (token == null) return;
  const { deletion } = session.trace;
  const wasRemoved = session.deleted.has(token);
  const removedAtStep = wasRemoved && state.step >= deletion.step;
  const position = coords(session, removedAtStep ? deletion.step - 1 : displayStep, token);
  const title = document.createElement("p");
  title.textContent = `Token #${token} · ${removedAtStep ? "已永久删除" : "在当前 DiT 序列"}`;
  const data = document.createElement("p");
  data.textContent = `XYZ (${Array.from(position, x => x.toFixed(4)).join(", ")}) · 删除判定时的高 KL 概率 ${deletion.scores[token].toFixed(4)}`;
  inspect.append(title, data);
}

async function refresh() {
  if (!state.session) return;
  const render = ++generation;
  const session = state.session;
  const { trace, deleted } = session;
  const { frame, record, layout } = selection(session);
  const removed = frame.step >= trace.deletion.step ? deleted.size : 0;
  show("step-value", `${frame.step} / 49`);
  show("input-rows", number.format(frame.rows));
  show("deleted-rows", number.format(removed));
  show("layer-rows", number.format(record?.[2] ?? frame.rows));
  show("vae-rows", number.format(trace.vae_rows));
  Array.from($("track").children).forEach((button, index) => button.setAttribute("aria-current", index === frame.step));
  $("prev").disabled = frame.step === 0;
  $("next").disabled = frame.step === 49;
  $("positions").disabled = !record;
  $("group-controls").disabled = !record;
  $("jump-merge").disabled = !trace.plan_origins.length;
  const phase = !record && trace.schedule.full_steps.includes(frame.step) ? "全量计算步"
    : !record && frame.step < trace.deletion.step ? "删行前"
      : !record ? "保留行全长计算" : `层内 ToMA · ${number.format(frame.rows)} → ${number.format(record[2])} → ${number.format(frame.rows)}`;
  show("phase", frame.step === trace.deletion.step && removed ? `删行生效 · ${phase}` : phase);
  show("group-note", record
    ? `按分组时的预测坐标计算跨度。选输出槽查看真实软合并和展开权重。`
    : "当前步此层未执行 ToMA。可点「跳到首次合并」检查分组。");
  try {
    const group = layout ? fillGroups(layout) : null;
    if (record) setStatus(`载入第 ${record[0]} 步的层计划…`);
    const plan = record ? await getPlan(session, record[0], state.layer) : null;
    if (render !== generation) return;
    if (plan) fillSlots(layout, group, plan);
    const slot = selectedSlot(layout, plan, group);
    const data = pointData(session, frame, record, layout, group, slot);
    draw(data);
    renderInspector(session, record, layout, group, slot, data.displayStep);
    const coordNote = record ? `显示第 ${data.displayStep} 步预测。分组来自第 ${record[1]} 步预测，层计划建于第 ${record[0]} 步。`
      : `显示第 ${frame.step} 步预测。`;
    setStatus(coordNote + (removed ? ` 红点标在第 ${trace.deletion.step - 1} 步的删前位置，保留阈值 p ≥ ${trace.deletion.threshold.toFixed(3)}。` : ""));
  } catch (error) {
    if (render === generation) setStatus(`读取层计划失败 · ${error.message}`, true);
  }
}

async function loadMesh(url, request) {
  if (!url) return;
  try {
    const gltf = await meshLoader.loadAsync(url);
    if (request !== loadGeneration) { remove(gltf.scene); return; }
    mesh = gltf.scene;
    mesh.traverse(node => {
      if (!node.isMesh) return;
      if (!node.geometry.hasAttribute("normal")) node.geometry.computeVertexNormals();
      node.material.dispose();
      node.material = new THREE.MeshStandardMaterial({
        color: 0x91aba4, roughness: 0.82, transparent: true, opacity: 0.34, depthWrite: false,
      });
      node.renderOrder = 0;
    });
    mesh.visible = $("mesh").checked;
    scene.add(mesh);
  } catch (error) {
    if (request === loadGeneration) {
      $("mesh").disabled = true;
      $("mesh").parentElement.title = `网格载入失败 · ${error.message}`;
    }
  }
}

async function loadPreset(id, initial = false) {
  stopPlayback();
  const request = ++loadGeneration;
  generation++;
  const asset = manifest.presets.find(preset => preset.id === id);
  state.session = null;
  remove(mesh);
  mesh = null;
  draw({ xyz: [], rgb: [], sizes: [], linePoints: [], currentIds: [] });
  $("mesh").disabled = !asset.mesh;
  $("mesh").parentElement.title = "";
  $("group-controls").disabled = true;
  show("group-detail", "");
  show("token-detail", "");
  setStatus(`正在载入${labels[id]}…`);
  const trace = await fetchJSON(`${asset.folder}/trajectory.json.gz`);
  if (request !== loadGeneration) return;
  state.session = prepare(trace, asset);
  state.group = null;
  state.slot = -1;
  $("token-id").max = state.session.original.length - 1;
  $("layer").replaceChildren(...trace.schedule.layers.map(layer => option(layer, `第 ${layer} 层`)));
  $("layer").value = state.layer;
  renderTrack();
  selectStep(initial ? trace.deletion.step : state.step);
  loadMesh(asset.mesh, request);
}

function bind() {
  $("preset").addEventListener("change", e => loadPreset(e.target.value).catch(error => setStatus(error.message, true)));
  $("layer").addEventListener("change", e => { state.layer = Number(e.target.value); refresh(); });
  $("step").addEventListener("input", e => { stopPlayback(); selectStep(Number(e.target.value)); });
  $("prev").addEventListener("click", () => { stopPlayback(); selectStep(state.step - 1); });
  $("next").addEventListener("click", () => { stopPlayback(); selectStep(state.step + 1); });
  $("play").addEventListener("click", () => {
    if (playback) { stopPlayback(); return; }
    if (!state.session) return;
    if (state.step === 49) selectStep(0);
    show("play", "暂停");
    playback = setInterval(() => {
      if (state.step === 49) stopPlayback();
      else selectStep(state.step + 1);
    }, 440);
  });
  $("jump-delete").addEventListener("click", () => {
    if (state.session) { stopPlayback(); selectStep(state.session.trace.deletion.step); }
  });
  $("jump-merge").addEventListener("click", () => {
    const step = state.session?.trace.plan_origins[0];
    if (step != null) { stopPlayback(); selectStep(step); }
  });
  $("group").addEventListener("change", e => { state.group = Number(e.target.value); state.token = null; refresh(); });
  $("slot").addEventListener("change", e => { state.slot = Number(e.target.value); refresh(); });
  $("branch").addEventListener("change", e => { state.branch = Number(e.target.value); refresh(); });
  for (const id of ["positions", "points", "sort", "isolate"]) $(id).addEventListener("change", refresh);
  $("reset").addEventListener("click", resetView);
  $("mesh").addEventListener("change", e => { if (mesh) mesh.visible = e.target.checked; });
  $("token-search").addEventListener("submit", e => {
    e.preventDefault();
    if (!state.session) return;
    const token = $("token-id").valueAsNumber;
    if (state.session.deleted.has(token) && state.step >= state.session.trace.deletion.step) {
      if ($("points").value === "kept") $("points").value = "all";
      $("isolate").checked = false;
    } else if ($("points").value === "deleted") {
      $("points").value = "all";
    }
    selectToken(token);
  });
}

try {
  setupScene();
  bind();
  manifest = await fetchJSON("./inference/manifest.json");
  if (manifest.native) $("native-link").hidden = false;
  if (manifest.image) {
    $("input").hidden = false;
    $("input").querySelector("img").src = manifest.image;
    show("case-name", manifest.name);
  }
  $("preset").replaceChildren(...manifest.presets.map(preset => option(preset.id, labels[preset.id])));
  await loadPreset(manifest.presets[0].id, true);
} catch (error) {
  setStatus(`无法开启推理回放 · ${error.message}`, true);
}
