import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const home = new THREE.Vector3(2, 1, 2.3);
const direction = home.clone().normalize();

function createPointCloud(material) {
  const points = new THREE.Points(new THREE.BufferGeometry(), material);
  points.renderOrder = 2;
  return points;
}

function updateCloud(cloud, points) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points.flatMap(point => Array.from(point.xyz)), 3));
  geometry.setAttribute("tone", new THREE.Float32BufferAttribute(points.flatMap(point => point.color.toArray()), 3));
  geometry.setAttribute("marker", new THREE.Float32BufferAttribute(points.flatMap(point => [
    point.size, point.ring ? 1 : 0,
  ]), 2));
  cloud.geometry.dispose();
  cloud.geometry = geometry;
}

function dispose(object) {
  object.traverse(node => {
    node.geometry?.dispose();
    node.material?.dispose();
  });
}

export function createReplayScene(host, panes, onPick) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  renderer.setPixelRatio(ratio);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.domElement.className = "webgl";
  const overlay = document.createElement("canvas");
  overlay.className = "overlay";
  overlay.setAttribute("aria-hidden", "true");
  host.append(renderer.domElement, overlay);
  const ink = overlay.getContext("2d");
  const world = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(39, 1, 0.008, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = 0.035;
  controls.maxDistance = 12;
  world.add(new THREE.HemisphereLight(0xeefff8, 0x68857f, 2.1));
  const key = new THREE.DirectionalLight(0xf2fffa, 2.4);
  key.position.set(-2, 4, 3);
  world.add(key);
  const pointMaterial = new THREE.ShaderMaterial({
    transparent: true,
    uniforms: { ratio: { value: ratio } },
    vertexShader: `
      attribute vec3 tone;
      attribute vec2 marker;
      uniform float ratio;
      varying vec3 vTone;
      varying float ring;
      void main() {
        vTone = tone;
        ring = marker.y;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        gl_PointSize = marker.x * ratio;
      }`,
    fragmentShader: `
      varying vec3 vTone;
      varying float ring;
      void main() {
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.49 || (ring > 0.5 && d < 0.30 && d > 0.09)) discard;
        gl_FragColor = vec4(vTone, 1.0);
        #include <colorspace_fragment>
      }`,
  });
  const clouds = panes.map(() => createPointCloud(pointMaterial));
  clouds.forEach(cloud => world.add(cloud));
  const loader = new GLTFLoader();
  let mesh = null, meshLoad = 0, meshVisible = true, input = [[], []], edges = [];
  let pointerStart, dirty = true, width = 0, height = 0;

  function reset() {
    controls.target.set(0, 0, 0);
    camera.position.copy(home);
    controls.update();
    dirty = true;
  }

  function focus(points) {
    if (!points.length) return;
    const box = new THREE.Box3().setFromPoints(points.map(xyz => new THREE.Vector3().fromArray(xyz)));
    box.getCenter(controls.target);
    const rect = panes[0].getBoundingClientRect();
    const fit = Math.max(0.46, Math.min(1, rect.width / rect.height));
    const radius = Math.max(0.30, box.getSize(new THREE.Vector3()).length() * 1.95 / fit);
    camera.position.copy(controls.target).addScaledVector(direction, radius);
    controls.update();
    dirty = true;
  }

  function panelRect(pane, hostRect) {
    const panel = pane.getBoundingClientRect();
    return { x: panel.left - hostRect.left, y: panel.top - hostRect.top, w: panel.width, h: panel.height };
  }

  function setAspect(rect) {
    camera.aspect = rect.w / rect.h;
    camera.updateProjectionMatrix();
  }

  const reusable = new THREE.Vector3();
  function project(xyz, rect) {
    reusable.fromArray(xyz).project(camera);
    return {
      x: rect.x + (1 + reusable.x) * rect.w / 2,
      y: rect.y + (1 - reusable.y) * rect.h / 2,
      valid: Math.abs(reusable.x) < 0.99 && Math.abs(reusable.y) < 0.99 && Math.abs(reusable.z) < 1,
    };
  }

  function drawOverlays(rects) {
    const marks = [];
    if (rects[1]?.w && edges.length) {
      setAspect(rects[0]);
      const sources = edges.map(edge => project(edge.from, rects[0]));
      setAspect(rects[1]);
      edges.forEach((edge, index) => {
        const from = sources[index], to = project(edge.to, rects[1]);
        if (!from.valid || !to.valid) return;
        const reach = Math.max(20, (to.x - from.x) * 0.42);
        ink.strokeStyle = edge.emphasis ? "#ffe19c" : "#a1f9df";
        ink.lineWidth = edge.emphasis ? 2.4 : 1.35;
        ink.globalAlpha = edge.emphasis ? 1 : 0.17 + 0.52 * Math.sqrt(edge.weight);
        ink.beginPath();
        ink.moveTo(from.x + 4, from.y);
        ink.bezierCurveTo(from.x + reach, from.y, to.x - reach, to.y, to.x - 10, to.y);
        ink.lineTo(to.x - 16, to.y - 4);
        ink.moveTo(to.x - 10, to.y);
        ink.lineTo(to.x - 16, to.y + 4);
        ink.stroke();
      });
      ink.globalAlpha = 1;
    }
    input.forEach((points, index) => {
      const rect = rects[index];
      if (!rect.w || !rect.h) return;
      setAspect(rect);
      for (const point of points) {
        if (point.label) marks.push({ ...project(point.xyz, rect), point, rect });
      }
    });
    const used = [];
    marks.sort((a, b) => Number(Boolean(b.point.primary)) - Number(Boolean(a.point.primary)));
    ink.font = "600 11px ui-monospace, Consolas, monospace";
    for (const mark of marks) {
      const { x, y, point, rect } = mark;
      const w = ink.measureText(point.label).width + 10, h = 16;
      if (!mark.valid || w > rect.w - 8) continue;
      const xLabel = Math.max(rect.x + 4, Math.min(x + 8, rect.x + rect.w - w - 4));
      const yLabel = Math.max(rect.y + 4, Math.min(y - 20, rect.y + rect.h - h - 4));
      if (used.some(box => xLabel < box.x + box.w && xLabel + w > box.x
          && yLabel < box.y + h && yLabel + h > box.y)) continue;
      used.push({ x: xLabel, y: yLabel, w });
      ink.fillStyle = "#132422";
      ink.fillRect(xLabel, yLabel, w, h);
      ink.fillStyle = point.primary ? "#ffe09b" : "#e1faf0";
      ink.fillText(point.label, xLabel + 5, yLabel + 11.8);
    }
  }

  function render() {
    if (!controls.update() && !dirty) return;
    dirty = false;
    const hostRect = host.getBoundingClientRect();
    const rects = panes.map(pane => panelRect(pane, hostRect));
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);
    for (const [index, rect] of rects.entries()) {
      if (!rect.w || !rect.h) continue;
      clouds.forEach((cloud, j) => { cloud.visible = j === index; });
      setAspect(rect);
      renderer.setViewport(rect.x, height - rect.y - rect.h, rect.w, rect.h);
      renderer.setScissor(rect.x, height - rect.y - rect.h, rect.w, rect.h);
      renderer.render(world, camera);
    }
    ink.clearRect(0, 0, width, height);
    drawOverlays(rects);
  }

  new ResizeObserver(() => {
    width = host.clientWidth;
    height = host.clientHeight;
    renderer.setSize(width, height, false);
    overlay.width = width * ratio;
    overlay.height = height * ratio;
    ink.setTransform(ratio, 0, 0, ratio, 0, 0);
    dirty = true;
  }).observe(host);
  controls.addEventListener("change", () => { dirty = true; });
  renderer.domElement.addEventListener("pointerdown", e => { pointerStart = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", e => {
    if (!pointerStart || Math.hypot(e.clientX - pointerStart[0], e.clientY - pointerStart[1]) > 5) return;
    const hostRect = host.getBoundingClientRect();
    const x = e.clientX - hostRect.left, y = e.clientY - hostRect.top;
    const index = panes.findIndex(pane => {
      const rect = panelRect(pane, hostRect);
      return x > rect.x && x < rect.x + rect.w && y > rect.y && y < rect.y + rect.h;
    });
    if (index < 0) return;
    const rect = panelRect(panes[index], hostRect);
    setAspect(rect);
    let nearest = null, nearestDistance = 11;
    for (const point of input[index]) {
      const projected = project(point.xyz, rect);
      if (!projected.valid) continue;
      const distance = Math.hypot(projected.x - x, projected.y - y);
      if (distance < nearestDistance || (distance === nearestDistance && point.primary)) {
        nearest = point;
        nearestDistance = distance;
      }
    }
    if (nearest) onPick(nearest);
  });
  reset();
  renderer.setAnimationLoop(render);

  return {
    reset,
    focus,
    present(left, right = [], flow = []) {
      input = [left, right];
      edges = flow;
      input.forEach((points, index) => updateCloud(clouds[index], points));
      dirty = true;
    },
    showMesh(visible) {
      meshVisible = visible;
      if (mesh) mesh.visible = visible;
      dirty = true;
    },
    async setMesh(url) {
      const request = ++meshLoad;
      if (mesh) {
        world.remove(mesh);
        dispose(mesh);
        mesh = null;
        dirty = true;
      }
      if (!url) return;
      const gltf = await loader.loadAsync(url);
      if (request !== meshLoad) { dispose(gltf.scene); return; }
      mesh = gltf.scene;
      mesh.traverse(node => {
        if (!node.isMesh) return;
        if (!node.geometry.hasAttribute("normal")) node.geometry.computeVertexNormals();
        node.material.dispose();
        node.material = new THREE.MeshStandardMaterial({
          color: 0x8cb4aa, roughness: 0.92, transparent: true, opacity: 0.23, depthWrite: false,
        });
      });
      mesh.visible = meshVisible;
      world.add(mesh);
      dirty = true;
    },
  };
}
