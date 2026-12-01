import * as THREE from "three";
import { createReplayScene } from "./inference-scene.js?v=33d4436d338e";

const $ = id => document.getElementById(id);
const show = (id, value) => { $(id).textContent = value; };
const number = new Intl.NumberFormat("zh-CN");
const labels = { quality: "质量档", speed: "速度档" };
const SIGNIFICANT = 0.01;
const palette = ["#59e0be", "#f4c879", "#9ba5ff", "#fa93ba", "#94ce83",
  "#73d7ff", "#ff9f86", "#dcb2ff", "#e6e68e", "#83afd0"];
const colors = Object.fromEntries(Object.entries({
  deleted: "#ff7582", independent: "#9aaca9", dim: "#839994",
  anchor: "#ffd574", member: "#6ce9cd", selected: "#fff4c1",
}).map(([key, color]) => [key, new THREE.Color(color)]));
const gradient = [0x7a89ff, 0x46e5b9, 0xffbf63].map(color => new THREE.Color(color));

const state = {
  session: null, mode: "merge", step: 0, layer: 0, branch: 0,
  layout: null, group: null, slot: null, token: null, camera: "focus",
};
let view, current, manifest, playback, loadGeneration = 0, generation = 0;

function balancedColor(rank, count) {
  const fraction = 2 * rank / Math.max(1, count - 1);
  return fraction <= 1 ? gradient[0].clone().lerp(gradient[1], fraction)
    : gradient[1].clone().lerp(gradient[2], fraction - 1);
}

function status(text, error = false) {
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
  const percent = value * 100;
  return `${percent < 0.1 ? percent.toExponential(1) : percent.toFixed(1)}%`;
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


function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, callback, { pressed, title } = {}) {
  const node = element("button", text);
  node.type = "button";
  node.addEventListener("click", callback);
  if (pressed != null) node.setAttribute("aria-pressed", pressed);
  if (title) node.title = title;
  return node;
}

function slotColor(index) {
  return palette[index % palette.length];
}

function setPanes(left, right = null) {
  $("view-grid").dataset.split = Boolean(right);
  $("right-card").hidden = !right;
  for (const [side, card] of [["left", left], ["right", right]]) {
    if (!card) continue;
    show(side + "-index", card[0]);
    show(side + "-title", card[1]);
    show(side + "-count", number.format(card[2]));
  }
}

function setLegend(items) {
  $("legend").replaceChildren(...items.map(([color, name]) => {
    const item = element("span", name);
    const swatch = element("i", null, color.startsWith("linear") ? "gradient" : null);
    swatch.style.background = color;
    item.prepend(swatch);
    return item;
  }));
}

function selectStep(step) {
  state.step = Math.max(0, Math.min(49, step));
  state.token = null;
  refresh();
}

function stopPlayback() {
  clearInterval(playback);
  playback = null;
  show("play", "播放");
}

function switchMode(mode) {
  if (state.mode === mode) return;
  stopPlayback();
  state.mode = mode;
  state.token = null;
  state.camera = mode === "merge" ? "focus" : "reset";
  refresh();
}

function fillTrack(trace) {
  $("track").replaceChildren(...trace.frames.map(frame => {
    const kind = frame.step === trace.deletion.step ? "delete"
      : Object.keys(frame.layers).length ? "merge"
        : trace.schedule.full_steps.includes(frame.step) ? "full" : "plain";
    const description = { delete: "删行生效", merge: "ToMA 合并", full: "全量剩余行", plain: "独立计算" };
    const title = `第 ${frame.step} 步 · ${description[kind]}`;
    const node = button("", () => { stopPlayback(); selectStep(frame.step); }, { title });
    node.dataset.state = kind;
    node.setAttribute("aria-label", title);
    return node;
  }));
}

function calculateSlot(layout, plan, group, groupSlot, branch, width) {
  const globalSlot = group.id * layout.slots + groupSlot;
  const offset = (branch * layout.active * layout.slots + globalSlot) * width;
  const anchor = layout.order[plan.anchors[globalSlot]];
  const anchorPosition = group.positions[group.tokens.indexOf(anchor)];
  const { down, up } = plan.xyzWeights;
  const members = group.tokens.map((token, index) => ({
    token, down: down[offset + index], up: up[offset + index],
    distance: distance(anchorPosition, group.positions[index]),
  }));
  const effective = members.filter(member => member.down >= SIGNIFICANT);
  return {
    index: groupSlot, anchor, members, effective,
    reach: Math.max(0, ...effective.map(member => member.distance)),
  };
}

function groupAnalyses(session, layout, plan, origin) {
  plan.analyses ??= new Map();
  if (!plan.analyses.has(state.branch)) {
    const width = session.trace.width;
    const branch = state.branch;
    const analysed = new Map(layout.candidates.map(group => {
      group.positions ??= group.tokens.map(token => coords(session, origin, token));
      const slots = Array.from({ length: layout.slots }, (_, index) =>
        calculateSlot(layout, plan, group, index, branch, width));
      const ranked = [...slots].sort((a, b) => b.reach - a.reach || b.effective.length - a.effective.length);
      return [group.id, { best: ranked[0].index, reach: ranked[0].reach }];
    }));
    plan.analyses.set(branch, analysed);
  }
  return plan.analyses.get(state.branch);
}

function fillGroups(layout, analyses) {
  const sort = $("sort").value;
  const active = sort === "span" ? layout.mergeSpread : [...layout.candidates];
  if (sort === "reach") {
    active.sort((a, b) => analyses.get(b.id).reach - analyses.get(a.id).reach || a.rank - b.rank);
  }
  const independent = layout.ranked.filter(group => !group.active);
  const groups = [...active, ...independent];
  if (!layout.groups[state.group]) state.group = groups[0]?.id ?? null;
  const headings = [["本层压缩", active], ["独立计算", independent]];
  $("group").replaceChildren(...headings.filter(([, items]) => items.length).map(([title, items]) => {
    const bucket = document.createElement("optgroup");
    bucket.label = title;
    for (const group of items) {
      const measure = sort === "reach" ? analyses.get(group.id)?.reach : sort === "span" ? group.span : null;
      bucket.append(option(group.id, `#${group.rank}${measure != null ? ` · ${measure.toFixed(3)}` : ""}`));
    }
    return bucket;
  }));
  $("group").value = state.group;
  const index = groups.findIndex(group => group.id === state.group);
  $("prev-group").disabled = index <= 0;
  $("next-group").disabled = index >= groups.length - 1;
}

function selectGroup(id) {
  state.group = id;
  state.slot = null;
  state.token = null;
  state.camera = "focus";
  refresh();
}

function selectSlot(index, token = null) {
  state.slot = index;
  state.token = token;
  refresh();
}

function strongestSlot(analysis, token) {
  const index = analysis.slots[0].members.findIndex(member => member.token === token);
  return analysis.slots.reduce((best, slot) =>
    slot.members[index].down > best.members[index].down ? slot : best).index;
}

function findToken(token) {
  if (!state.session) return;
  const { session } = state;
  const { trace, deleted } = session;
  if (state.mode !== "delete" && state.step >= trace.deletion.step && deleted.has(token)) {
    switchMode("delete");
  } else if (state.mode !== "delete" && current?.layout?.byToken.has(token)) {
    const groupId = current.layout.byToken.get(token);
    if (state.mode !== "merge") switchMode("merge");
    if (state.group !== groupId) state.camera = "focus";
    state.group = groupId;
    state.slot = null;
  }
  if (state.mode === "delete" && !deleted.has(token)) $("deleted-only").checked = false;
  state.token = token;
  refresh();
}

function point(xyz, color, size, fields) {
  return { xyz, color, size, ...fields };
}

function tokenPoint(session, step, token, color, size, label = false) {
  const selected = token === state.token;
  return point(coords(session, step, token), selected ? colors.selected : color, size + (selected ? 4 : 0), {
    token, label: label || selected ? `#${token}` : null, primary: selected,
  });
}

function renderFlow(analysis, slot) {
  const flow = $("flow");
  $("slots").replaceChildren();
  flow.replaceChildren();
  $("slot-controls").hidden = !analysis;
  if (!analysis) return;
  const slotButtons = analysis.slots.map(candidate => {
    const id = candidate.index;
    const node = button(`${id}`, () => selectSlot(id), {
      pressed: id === state.slot, title: `输出槽 ${id}，锚点 #${candidate.anchor}`,
    });
    node.dataset.slot = id;
    node.setAttribute("aria-label", node.title);
    node.style.setProperty("--slot-color", slotColor(id));
    return node;
  });
  $("slots").append(...slotButtons);
  $("all-slots").setAttribute("aria-pressed", state.slot === -1);
  if (!slot) {
    flow.append(element("p", "同色指示每个输入的最大合并权重。选择一个槽可查看它收到的实际贡献。"));
    return;
  }
  const target = element("div", null, "flow-target");
  target.append(element("strong", `${slot.effective.length} 个输入 → 槽 ${slot.index}`),
    document.createElement("br"), `锚点 #${slot.anchor} · 最远有效贡献 ${slot.reach.toFixed(4)}`);
  flow.append(target, element("p", "贡献 token · 合并权重 ≥1%"));
  const list = element("div", null, "flow-members");
  const members = slot.members.filter(member => member.down >= SIGNIFICANT || member.token === state.token)
    .sort((a, b) => b.down - a.down || b.distance - a.distance);
  list.append(...members.map(member => {
    const node = button("", () => selectSlot(slot.index, member.token), {
      pressed: state.token === member.token,
      title: `Token #${member.token} · 距锚点 ${member.distance.toFixed(4)}`,
    });
    node.append(element("span", `#${member.token}`), element("strong", formatWeight(member.down)));
    return node;
  }));
  flow.append(list);
}

function renderMatrix(group, analysis) {
  const root = $("matrix");
  root.replaceChildren();
  $("matrix-panel").hidden = !analysis;
  if (!analysis || !$("matrix-panel").open) return;
  const type = $("weight-kind").value;
  const table = element("table");
  const headers = table.createTHead().insertRow();
  headers.append(element("th", "输入 token"));
  for (const slot of analysis.slots) {
    const cell = element("th");
    cell.append(button(`槽 ${slot.index}`, () => selectSlot(slot.index), {
      pressed: state.slot === slot.index, title: `锚点 #${slot.anchor}`,
    }));
    headers.append(cell);
  }
  const body = table.createTBody();
  for (const [i, token] of group.tokens.entries()) {
    const tr = body.insertRow();
    const name = element("th");
    name.scope = "row";
    name.append(button(`#${token}`, () => findToken(token), { pressed: state.token === token }));
    tr.append(name);
    for (const slot of analysis.slots) {
      const member = slot.members[i];
      const cell = tr.insertCell();
      const node = button(formatWeight(member[type]), () => selectSlot(slot.index, token), {
        pressed: state.slot === slot.index && state.token === token,
        title: `Token #${token} → 槽 ${slot.index} · 距锚点 ${member.distance.toFixed(4)}`,
      });
      node.style.backgroundColor = `rgba(45, 176, 143, ${0.66 * Math.sqrt(member[type])})`;
      cell.append(node);
    }
  }
  root.append(table);
}

function renderToken(session, displayStep, slot = null) {
  const token = state.token;
  const detail = $("token-detail");
  $("token-id").value = token ?? "";
  detail.replaceChildren();
  if (token == null) return;
  const { deletion } = session.trace;
  const removed = session.deleted.has(token) && (state.mode === "delete" || state.step >= deletion.step);
  const xyz = coords(session, removed ? deletion.step - 1 : displayStep, token);
  detail.append(element("p", `Token #${token} · ${removed ? "已永久删除" : "仍在序列"}`),
    element("p", `XYZ (${Array.from(xyz, n => n.toFixed(4)).join(", ")}) · 高 KL 概率 ${deletion.scores[token].toFixed(4)}`));
  const member = slot?.members.find(item => item.token === token);
  if (member) detail.append(element("p",
    `槽 ${slot.index} · 合并权重 ${formatWeight(member.down)} · 展开权重 ${formatWeight(member.up)} · 距锚点 ${member.distance.toFixed(4)}`));
}

function renderMerge(session, record, layout, plan, analyses) {
  fillGroups(layout, analyses);
  const group = layout.groups[state.group];
  const metrics = analyses.get(group.id);
  const analysis = metrics && {
    ...metrics,
    slots: Array.from({ length: layout.slots }, (_, index) =>
      calculateSlot(layout, plan, group, index, state.branch, session.trace.width)),
  };
  if (state.slot === null) state.slot = analysis
    ? state.token == null ? analysis.best : strongestSlot(analysis, state.token)
    : -1;
  const slot = analysis?.slots[state.slot];
  const displayStep = $("positions").value === "plan" ? record[1] : state.step;
  const base = group.tokens.map(token => tokenPoint(session, displayStep, token, colors.member, 9));
  const output = [];
  const edges = [];
  if (analysis) {
    if (slot) {
      const to = coords(session, displayStep, slot.anchor);
      for (const [index, member] of slot.members.entries()) {
        const item = base[index];
        if (member.down < SIGNIFICANT && !item.primary) {
          item.color = colors.dim;
          item.size = 5;
        } else {
          item.label = `#${member.token}`;
          item.size = item.primary ? 15 : 11;
          if (member.down > 0) edges.push({
            from: item.xyz, to, weight: member.down, emphasis: item.primary,
          });
        }
      }
    } else {
      base.forEach(item => {
        item.color = new THREE.Color(slotColor(strongestSlot(analysis, item.token)));
      });
    }
    for (const candidate of analysis.slots) {
      const selected = candidate === slot;
      const tone = selected ? colors.anchor : slot ? colors.dim : new THREE.Color(slotColor(candidate.index));
      output.push(point(coords(session, displayStep, candidate.anchor), tone, selected ? 20 : 12, {
        slot: candidate.index, ring: true, label: selected || !slot ? `槽 ${candidate.index}` : null, primary: selected,
      }));
    }
    if (slot) {
      // A selected slot must stay visible if multiple slots share an anchor.
      const [selected] = output.splice(slot.index, 1);
      output.push(selected);
    }
  }
  setPanes(["输入", "组内原始 token", group.tokens.length],
    analysis ? ["输出", "ToMA 层内计算槽", output.length] : null);
  $("focus").disabled = false;
  show("group-meta", analysis
    ? `${group.tokens.length} → ${analysis.slots.length} · 组跨度 ${group.span.toFixed(4)}`
    : `${group.tokens.length} 行独立计算 · 组跨度 ${group.span.toFixed(4)}`);
  if (slot) {
    setLegend([["#6ce9cd", "贡献 ≥1% 的输入"], ["#839994", "其他输入或槽"], ["#ffd574", "当前槽的锚点"]]);
  } else if (analysis) {
    setLegend([["linear-gradient(90deg,#59e0be,#9ba5ff,#f4c879)", "同色表示合并权重最大的槽"]]);
  } else {
    setLegend([["#6ce9cd", "此组全部独立计算"]]);
  }
  view.present(base, output, edges);
  if (state.camera === "focus") view.focus(base.map(item => item.xyz));
  renderFlow(analysis, slot);
  renderMatrix(group, analysis);
  renderToken(session, displayStep, slot);
  status(`显示第 ${displayStep} 步坐标 · 分组用第 ${record[1]} 步预测 · 计划建于第 ${record[0]} 步。${analysis ? "右侧用锚点坐标定位计算槽。" : ""}`);
}

function renderDeletion(session) {
  const { deletion } = session.trace;
  const step = deletion.step - 1;
  const right = deletion.kept.map(token => tokenPoint(session, step, token, colors.independent, 3));
  const removed = [...session.deleted].map(token => tokenPoint(session, step, token, colors.deleted, 5));
  const left = $("deleted-only").checked ? removed : [...right, ...removed];
  setPanes([`第 ${step} 步`, $("deleted-only").checked ? "被删 token" : "删行前", left.length],
    [`第 ${deletion.step} 步`, "删行后", right.length]);
  setLegend([["#ff7582", "永久删除"], ["#9aaca9", "保留"]]);
  view.present(left, right);
  renderToken(session, step);
  show("deletion-detail", `${number.format(removed.length)} 个红点在第 ${deletion.step} 步从序列中永久移除。两图使用删行前同一套坐标，可直接看出消失的位置。`);
  status(`保留阈值 p ≥ ${deletion.threshold.toFixed(3)}。点击红点查看原始 ID 和高 KL 概率。`);
}

function renderOverview(session, frame, layout) {
  const tokens = frame.step >= session.trace.deletion.step ? session.trace.deletion.kept : session.original;
  const data = tokens.map(token => {
    const group = layout?.groups[layout.byToken.get(token)];
    return tokenPoint(session, state.step, token, group?.active ? group.color : colors.independent, 5);
  });
  view.present(data);
  setPanes(["全局", "当前步的预测位置", data.length]);
  setLegend([["linear-gradient(90deg,#7a89ff,#46e5b9,#ffbf63)", "合并组 · Morton 顺序"], ["#9aaca9", "独立计算"]]);
  renderToken(session, state.step);
  status(layout ? `显示第 ${state.step} 步预测位置。组颜色来自实际使用的 Morton 布局。`
    : `第 ${state.step} 步此层逐行计算。`);
}

async function refresh() {
  if (!state.session) return;
  const render = ++generation;
  const { session, mode } = state;
  const { trace } = session;
  const step = mode === "delete" ? trace.deletion.step : state.step;
  const frame = trace.frames[step];
  const record = frame.layers[state.layer];
  const layout = record && trace.layouts[record[1]];
  current = { layout };
  for (const node of $("modes").querySelectorAll("button")) {
    node.setAttribute("aria-pressed", mode === node.dataset.mode);
  }
  for (const name of ["merge", "delete", "overview"]) $(name + "-panel").hidden = mode !== name;
  $("layer-control").hidden = mode === "delete";
  $("timeline").hidden = mode === "delete";
  $("focus").hidden = mode !== "merge";
  $("focus").disabled = true;
  $("step").value = step;
  show("step-value", `${step} / 49`);
  $("prev").disabled = step === 0;
  $("next").disabled = step === 49;
  [...$("track").children].forEach((node, index) => node.setAttribute("aria-current", index === step));
  show("input-rows", number.format(frame.rows));
  show("deleted-rows", number.format(step < trace.deletion.step ? 0 : session.deleted.size));
  show("layer-rows", mode === "delete" ? "—" : number.format(record?.[2] ?? frame.rows));
  show("vae-rows", number.format(trace.vae_rows));
  $("inspect-step").disabled = !layout;
  $("merge-empty").hidden = Boolean(layout);
  $("merge-controls").hidden = !layout;
  $("jump-merge").disabled = !trace.plan_origins.length;
  if (state.camera === "reset" || (mode === "merge" && !layout)) view.reset();

  if (mode === "delete" || !layout || mode === "overview") {
    $("matrix-panel").hidden = true;
    if (mode === "delete") renderDeletion(session);
    else renderOverview(session, frame, layout);
    state.camera = null;
    return;
  }

  try {
    status(`正在读取第 ${record[0]} 步的合并计划…`);
    const plan = await getPlan(session, record[0], state.layer);
    if (render !== generation) return;
    state.branch = Math.min(state.branch, plan.branches - 1);
    $("branch").replaceChildren(...Array.from({ length: plan.branches }, (_, index) =>
      option(index, plan.branches === 2 ? ["条件", "无条件"][index] : `分支 ${index}`)));
    $("branch").value = state.branch;
    $("branch").disabled = plan.branches === 1;
    const analyses = groupAnalyses(session, layout, plan, record[1]);
    if (state.layout !== layout) {
      if (state.token == null) { state.group = null; state.slot = null; }
      state.layout = layout;
      state.camera = "focus";
    }
    renderMerge(session, record, layout, plan, analyses);
    state.camera = null;
  } catch (error) {
    if (render === generation) status(`读取合并计划失败 · ${error.message}`, true);
  }
}

async function loadPreset(id, initial = false) {
  stopPlayback();
  const request = ++loadGeneration;
  generation++;
  const previous = state.session;
  state.session = null;
  current = null;
  state.layout = null;
  state.group = null;
  state.slot = null;
  state.token = null;
  view.present([]);
  $("merge-controls").hidden = true;
  $("matrix-panel").hidden = true;
  $("token-detail").replaceChildren();
  status(`正在读取${labels[id]}…`);
  const asset = manifest.presets.find(preset => preset.id === id);
  let trace;
  try {
    trace = await fetchJSON(`${asset.folder}/trajectory.json.gz`);
  } catch (error) {
    if (request === loadGeneration) throw error;
    return;
  }
  if (request !== loadGeneration) return;
  state.session = prepare(trace, asset);
  state.step = initial || state.step === previous?.trace.plan_origins[0]
    ? trace.plan_origins[0] ?? trace.deletion.step : state.step;
  state.camera = state.mode === "merge" ? "focus" : "reset";
  $("layer").replaceChildren(...trace.schedule.layers.map(layer => option(layer, `第 ${layer} 层`)));
  $("layer").value = state.layer;
  $("token-id").max = state.session.original.length - 1;
  fillTrack(trace);
  refresh();
  $("mesh").disabled = !asset.mesh;
  $("mesh").parentElement.title = "";
  view.setMesh(asset.mesh).catch(error => {
    if (request !== loadGeneration) return;
    $("mesh").disabled = true;
    $("mesh").parentElement.title = `网格读取失败 · ${error.message}`;
  });
}

function bind() {
  for (const node of $("modes").querySelectorAll("button")) {
    node.addEventListener("click", () => switchMode(node.dataset.mode));
  }
  $("preset").addEventListener("change", e => loadPreset(e.target.value).catch(error => status(error.message, true)));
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
    }, 550);
  });
  $("jump-merge").addEventListener("click", () => {
    const first = state.session?.trace.plan_origins[0];
    if (first != null) selectStep(first);
  });
  $("inspect-step").addEventListener("click", () => switchMode("merge"));
  $("group").addEventListener("change", e => selectGroup(Number(e.target.value)));
  for (const [id, delta] of [["prev-group", -1], ["next-group", 1]]) {
    $(id).addEventListener("click", () => {
      const menu = $("group");
      selectGroup(Number(menu.options[menu.selectedIndex + delta].value));
    });
  }
  $("all-slots").addEventListener("click", () => selectSlot(-1));
  $("branch").addEventListener("change", e => { state.branch = Number(e.target.value); refresh(); });
  for (const id of ["positions", "sort", "deleted-only", "weight-kind"]) $(id).addEventListener("change", refresh);
  $("matrix-panel").addEventListener("toggle", refresh);
  $("reset").addEventListener("click", () => view.reset());
  $("focus").addEventListener("click", () => { state.camera = "focus"; refresh(); });
  $("mesh").addEventListener("change", e => view.showMesh(e.target.checked));
  $("token-search").addEventListener("submit", e => {
    e.preventDefault();
    findToken($("token-id").valueAsNumber);
  });
}

try {
  view = createReplayScene($("view-grid"), [$("view-left"), $("view-right")], point => {
    if (point.slot != null) selectSlot(point.slot);
    else findToken(point.token);
  });
  bind();
  manifest = await fetchJSON("./inference/manifest.json");
  $("native-link").hidden = !manifest.native;
  if (manifest.image) {
    $("input").src = manifest.image;
    $("input").hidden = false;
  }
  show("case-name", manifest.name);
  $("preset").replaceChildren(...manifest.presets.map(preset => option(preset.id, labels[preset.id])));
  await loadPreset(manifest.presets[0].id, true);
} catch (error) {
  status(`无法开启推理回放 · ${error.message}`, true);
}
