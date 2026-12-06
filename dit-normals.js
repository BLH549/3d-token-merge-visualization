import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const byId = id => document.getElementById(id);
const gray = new THREE.MeshStandardMaterial({ color: 0xa8b3b8, roughness: 0.82 });
const normals = new THREE.ShaderMaterial({
  vertexShader: `
    varying vec3 viewNormal;
    void main() {
      viewNormal = normalMatrix * normal;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    varying vec3 viewNormal;
    void main() {
      vec3 n = normalize(viewNormal);
      // Undo the view rotation so the colors stay fixed while orbiting.
      vec3 worldNormal = vec3(dot(n, viewMatrix[0].xyz),
                              dot(n, viewMatrix[1].xyz),
                              dot(n, viewMatrix[2].xyz));
      gl_FragColor = vec4(worldNormal * 0.5 + 0.5, 1.0);
    }
  `,
});
const materials = { gray, normal: normals };
const loader = new GLTFLoader();
const localManager = new THREE.LoadingManager().setURLModifier(url => {
  if (/^(blob|data):/.test(url)) return url;
  throw new Error("请选用包含全部数据的独立 GLB 文件。");
});
const localLoader = new GLTFLoader(localManager);
const inputFiles = [byId("native-file"), byId("ours-file")];
const modes = Array.from(document.querySelectorAll("[data-mode]"));
const home = { azimuth: 31, elevation: 22 };
let mode = "normal";
let loadVersion = 0;
let frame = 0;
let views;

function makeView(host) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0xeaf0ed);
  host.append(renderer.domElement);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.005, 100);
  camera.position.set(2, 1, 2);
  const controls = new OrbitControls(camera, renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xf7fbff, 0xb8c0bb, 1.9));
  const light = new THREE.DirectionalLight(0xfff8ee, 2.3);
  light.position.set(-3, 4, 3);
  scene.add(light);
  const view = { host, renderer, camera, controls, scene, model: null };
  new ResizeObserver(([entry]) => {
    const { width, height } = entry.contentRect;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    draw();
  }).observe(host);
  return view;
}

function draw() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    for (const { renderer, scene, camera } of views) renderer.render(scene, camera);
  });
}

function copyCamera(source, target) {
  target.camera.position.copy(source.camera.position);
  target.camera.quaternion.copy(source.camera.quaternion);
  target.controls.target.copy(source.controls.target);
  draw();
}

function disposeOriginalMaterials(original) {
  const textures = new Set();
  for (const material of original) {
    if (Object.values(materials).includes(material)) continue;
    for (const value of Object.values(material)) {
      if (value?.isTexture) textures.add(value);
    }
    material.dispose();
  }
  for (const texture of textures) texture.dispose();
}

function disposeModel(model) {
  const original = new Set();
  const geometries = new Set();
  model.traverse(node => {
    if (node.geometry) geometries.add(node.geometry);
    if (node.material) for (const material of [node.material].flat()) original.add(material);
  });
  for (const geometry of geometries) geometry.dispose();
  disposeOriginalMaterials(original);
}

function useMaterial(model, material) {
  const original = new Set();
  model.traverse(node => {
    if (!node.isMesh) {
      if (node.isLine || node.isPoints) node.visible = false;
      return;
    }
    for (const previous of [node.material].flat()) original.add(previous);
    if (!node.geometry.hasAttribute("normal")) node.geometry.computeVertexNormals();
    node.material = material;
  });
  disposeOriginalMaterials(original);
}

function resetCamera() {
  const box = new THREE.Box3();
  for (const { model } of views) {
    if (model) box.expandByObject(model);
  }
  if (box.isEmpty()) return;
  const { center, radius } = box.getBoundingSphere(new THREE.Sphere());
  const azimuth = THREE.MathUtils.degToRad(home.azimuth);
  const elevation = THREE.MathUtils.degToRad(home.elevation);
  const direction = new THREE.Vector3(Math.sin(azimuth) * Math.cos(elevation),
                                      Math.sin(elevation),
                                      Math.cos(azimuth) * Math.cos(elevation));
  const first = views[0];
  const vertical = THREE.MathUtils.degToRad(first.camera.fov / 2);
  const aspect = Math.min(...views.map(({ camera }) => camera.aspect));
  const halfAngle = Math.min(vertical, Math.atan(Math.tan(vertical) * aspect));
  const distance = Math.max(radius, 0.01) / Math.sin(halfAngle) * 1.13;
  for (const { camera, controls } of views) {
    camera.near = distance / 1000;
    camera.far = distance * 25;
    camera.updateProjectionMatrix();
    controls.minDistance = distance * 0.12;
    controls.maxDistance = distance * 12;
  }
  first.controls.target.copy(center);
  first.camera.position.copy(center).addScaledVector(direction, distance);
  first.controls.update();
  copyCamera(first, views[1]);
}

function showPairDetails(sample, demo) {
  byId("native-title").textContent = demo ? "内置示例" : "原版 DiT";
  byId("ours-title").textContent = demo ? "同一示例" : "加速 DiT";
  for (const description of document.querySelectorAll(".method")) description.hidden = demo;
  const nativeScore = byId("native-score");
  const oursScore = byId("ours-score");
  nativeScore.hidden = !sample;
  oursScore.hidden = !sample;
  if (!sample) return;
  nativeScore.textContent = `GT F1@0.01 ${sample.native_f1.toFixed(3)}`;
  oursScore.textContent = `GT F1@0.01 ${sample.ours_f1.toFixed(3)} · DiT 加速 ${sample.dit_speedup.toFixed(2)}×`;
}

async function loadPair(requests, label, sample = null, demo = false) {
  const version = ++loadVersion;
  const status = byId("status");
  status.textContent = `正在读取${label}…`;
  const result = await Promise.allSettled(requests);
  const models = result.flatMap(item => item.status === "fulfilled" ? [item.value.scene] : []);
  if (version !== loadVersion || models.length !== 2) {
    models.forEach(disposeModel);
    if (version === loadVersion) {
      console.error("无法读取网格", result);
      status.textContent = "无法读取这组网格，请确认两份文件都是可独立打开的 GLB。";
    }
    return;
  }
  for (const [index, view] of views.entries()) {
    if (view.model) {
      view.scene.remove(view.model);
      disposeModel(view.model);
    }
    view.model = models[index];
    useMaterial(view.model, materials[mode]);
    view.scene.add(view.model);
  }
  home.azimuth = sample?.azimuth ?? 31;
  home.elevation = sample?.elevation ?? 22;
  showPairDetails(sample, demo);
  byId("reset").disabled = false;
  resetCamera();
  status.textContent = sample ? `${label} · seed ${sample.seed}`
    : demo ? "内置示例为手工构造的网格，用于查看法线着色。" : "已载入本地网格";
}

function loadDemo() {
  const plate = new THREE.Shape();
  plate.moveTo(-1.0, -.56);
  plate.lineTo(.66, -.56);
  plate.quadraticCurveTo(1.0, -.56, 1.0, -.22);
  plate.lineTo(1.0, .20);
  plate.quadraticCurveTo(1.0, .54, .66, .54);
  plate.lineTo(-.56, .54);
  plate.lineTo(-1.0, .10);
  plate.closePath();
  for (const [x, y, radius] of [[.36, -.01, .28], [-.52, -.16, .13]]) {
    const hole = new THREE.Path();
    hole.absarc(x, y, radius, 0, 2 * Math.PI, true);
    plate.holes.push(hole);
  }
  const geometry = new THREE.ExtrudeGeometry(plate, {
    depth: .32, bevelSize: .045, bevelThickness: .045, bevelSegments: 3, curveSegments: 32,
  }).center();
  const requests = [geometry, geometry.clone()].map(mesh => Promise.resolve({
    scene: new THREE.Mesh(mesh, materials[mode]),
  }));
  return loadPair(requests, "内置示例", null, true);
}

async function loadSamples() {
  const response = await fetch("./samples.json");
  if (!response.ok) throw new Error("samples.json 读取失败");
  const catalog = await response.json();
  const select = byId("samples");
  for (const sample of catalog.cases) {
    select.add(new Option(`${sample.name} · ${sample.id}`, sample.id));
  }
  const selectCase = () => {
    const sample = catalog.cases.find(item => item.id === select.value);
    inputFiles.forEach(input => { input.value = ""; });
    return loadPair([loader.loadAsync(sample.native), loader.loadAsync(sample.ours)],
                    `${sample.name} · HyBench ${sample.id}`, sample);
  };
  select.addEventListener("change", selectCase);
  byId("sample-picker").hidden = false;
  byId("import-panel").open = false;
  const citation = byId("attribution");
  citation.textContent = `样例是 Hunyuan3D 2.1 基于 ${catalog.benchmark} 生成的网格。评测记录 ${catalog.comparison_run}。`;
  citation.hidden = false;
  await selectCase();
}

async function start() {
  views = [makeView(byId("native-view")), makeView(byId("ours-view"))];
  views[0].controls.addEventListener("change", () => copyCamera(views[0], views[1]));
  views[1].controls.addEventListener("change", () => copyCamera(views[1], views[0]));
  byId("reset").addEventListener("click", resetCamera);
  modes.forEach(button => button.addEventListener("click", () => {
    mode = button.dataset.mode;
    for (const choice of modes) choice.setAttribute("aria-pressed", String(choice === button));
    byId("normal-key").hidden = mode !== "normal";
    for (const { model } of views) {
      if (model) useMaterial(model, materials[mode]);
    }
    draw();
  }));
  for (const input of inputFiles) input.addEventListener("change", () => {
    const files = inputFiles.map(picker => picker.files[0]);
    if (files.every(Boolean)) {
      const requests = files.map(async file => localLoader.parseAsync(await file.arrayBuffer(), ""));
      loadPair(requests, "本地网格");
    }
  });
  if (new URLSearchParams(location.search).has("samples")) {
    try {
      await loadSamples();
    } catch (error) {
      console.error(error);
      byId("status").textContent = "无法读取样例。也可以导入本地 GLB。";
    }
  } else {
    await loadDemo();
  }
}

start().catch(error => {
  console.error(error);
  byId("status").textContent = "无法启动三维查看器，请在支持 WebGL 的浏览器里打开。";
});
