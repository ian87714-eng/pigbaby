import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

// ------------------------------------------------------------------ model list
// Add a model: put the .glb in models/, a square thumbnail in thumbs/, and a row here.
// The first row is shown when the page opens. Bump ?v= when you replace a file.
const MODELS = [
  {
    id: 'pig-dozer',
    name: '推土機小豬',
    desc: '毛茸茸的笑臉小豬，開著做舊的推土機',
    file: 'models/pig_dozer.glb?v=8',
    thumb: 'thumbs/pig-dozer.jpg?v=1',
    fur: true,                     // grow shell fur on the mesh named "Pig"
    cam: [1.9, 1.3, 5.4],          // camera position (model stands centred on the floor)
    target: 0.45,                  // look-at height, as a fraction of the model height
    exposure: 0.95,
    env: 0.45,
  },
  {
    id: 'buff-pig',
    name: '肌肉豬',
    desc: '肌肉發達、表情得意的健美豬',
    file: 'models/buff_pig.glb?v=1',
    thumb: 'thumbs/buff-pig.jpg?v=1',
    cam: [-3.2, 1.8, 4.2],
    target: 0.5,
    exposure: 0.85,
    env: 0.25,
  },
];

// ------------------------------------------------------------------ renderer / scene
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

const camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.05, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.0;
controls.maxDistance = 14;
controls.autoRotateSpeed = 1.0;

scene.add(new THREE.HemisphereLight(0xfff6ee, 0x221a14, 0.6));
const key = new THREE.DirectionalLight(0xfff1e2, 2.8);
key.position.set(-2.5, 5, 4.5);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.left = key.shadow.camera.bottom = -3;
key.shadow.camera.right = key.shadow.camera.top = 3;
key.shadow.bias = -0.0005;
key.shadow.normalBias = 0.02;
scene.add(key);
const fill = new THREE.DirectionalLight(0xffe2d0, 0.8);
fill.position.set(4, 2, 3);
scene.add(fill);
const rimA = new THREE.DirectionalLight(0xfff0e0, 1.8);
rimA.position.set(2, 4, -5);
scene.add(rimA);
const rimB = new THREE.DirectionalLight(0xc8d4ff, 0.7);
rimB.position.set(-4, 1.5, -3);
scene.add(rimB);

const floor = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.ShadowMaterial({ opacity: 0.5 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

// ------------------------------------------------------------------ shell fur
// Vertex-colour alpha = fur length (0 = bare skin). SHELLS stacked copies of the
// mesh are pushed out along the normal; each keeps round strand dots that taper.
const SHELLS = 28;
const FUR_LEN = 0.044;
const FUR_DENSITY = 190;

function addFur(mesh) {
  const geo = mesh.geometry;
  const colorAttr = geo.getAttribute('color');
  const n = geo.getAttribute('position').count;
  const mask = new Float32Array(n).fill(1);
  if (colorAttr && colorAttr.itemSize === 4) {
    for (let i = 0; i < n; i++) mask[i] = colorAttr.getW(i);
  }
  geo.setAttribute('furMask', new THREE.BufferAttribute(mask, 1));

  const old = mesh.material;
  mesh.material = new THREE.MeshPhysicalMaterial({
    vertexColors: true, roughness: 0.85, sheen: 1.0, sheenRoughness: 0.45, sheenColor: new THREE.Color(0xffc8dc),
  });
  old.dispose();

  const furMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 });
  furMat.onBeforeCompile = (shader) => {
    shader.uniforms.uLen = { value: FUR_LEN };
    shader.uniforms.uDensity = { value: FUR_DENSITY };
    shader.uniforms.uShells = { value: SHELLS };
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', `#include <common>
        attribute float furMask;
        uniform float uLen, uDensity, uShells;
        varying float vFurH, vFurMask;
        varying vec3 vFurP;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        float furH = (float(gl_InstanceID) + 1.0) / uShells;
        vFurH = furH;
        vFurMask = furMask;
        vFurP = position * uDensity;
        vec3 furDir = normalize(objectNormal) + vec3(0.0, -0.35, 0.0) * furH;
        transformed += furDir * furH * uLen * furMask;`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>
        varying float vFurH, vFurMask;
        varying vec3 vFurP;
        float furHash(vec3 p) {
          p = fract(p * 0.3183099 + 0.1); p *= 17.0;
          return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
        }`)
      .replace('void main() {', `void main() {
        if (vFurMask < 0.04) discard;
        vec3 cell = floor(vFurP);
        vec3 f = fract(vFurP);
        vec3 jit = 0.3 + 0.4 * vec3(furHash(cell), furHash(cell + 17.3), furHash(cell + 41.1));
        float len = 0.45 + 0.55 * furHash(cell + 7.7);
        if (vFurH > len) discard;
        if (length(f - jit) > 0.66 * (1.0 - 0.85 * vFurH / len)) discard;`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        diffuseColor.rgb = mix(diffuseColor.rgb * 0.6, mix(diffuseColor.rgb, vec3(1.0, 0.80, 0.90), 0.28) * 1.1, vFurH);`);
  };
  furMat.customProgramCacheKey = () => 'shell-fur';

  const shells = new THREE.InstancedMesh(geo, furMat, SHELLS);
  for (let i = 0; i < SHELLS; i++) shells.setMatrixAt(i, new THREE.Matrix4());
  shells.castShadow = false;
  shells.receiveShadow = true;
  shells.frustumCulled = false;
  mesh.add(shells);
}

// ------------------------------------------------------------------ loading / switching
const draco = new DRACOLoader();
draco.setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/libs/draco/gltf/');
const loader = new GLTFLoader();
loader.setDRACOLoader(draco);

const loadingEl = document.getElementById('loading');
const hint = document.getElementById('hint');
const cache = new Map();          // id -> Promise<{ root, height }>
let current = null;               // currently shown { model, root }
let request = 0;                  // ignore slow loads that were superseded

function loadModel(m) {
  if (!cache.has(m.id)) {
    cache.set(m.id, new Promise((resolve, reject) => {
      loader.load(m.file, (gltf) => {
        const root = gltf.scene;
        const furry = [];
        root.traverse((o) => {
          if (!o.isMesh) return;
          o.castShadow = true;
          o.receiveShadow = true;
          if (m.fur && o.name === 'Pig') furry.push(o);
          if (o.material && o.material.map) o.material.map.anisotropy = renderer.capabilities.getMaxAnisotropy();
        });
        furry.forEach(addFur);
        const box = new THREE.Box3().setFromObject(root);
        const c = box.getCenter(new THREE.Vector3());
        root.position.set(-c.x, -box.min.y, -c.z);
        resolve({ root, height: box.max.y - box.min.y });
      }, (xhr) => {
        if (xhr.total) loadingEl.textContent = `載入中… ${Math.round((xhr.loaded / xhr.total) * 100)}%`;
      }, reject);
    }));
  }
  return cache.get(m.id);
}

const vec = (s) => (s && s.split(',').length === 3 ? new THREE.Vector3(...s.split(',').map(Number)) : null);

async function show(id, { keepView = false } = {}) {
  const m = MODELS.find((x) => x.id === id) || MODELS[0];
  const my = ++request;
  markActive(m.id);
  document.title = `${m.name}｜3D 模型庫`;
  if (current) scene.remove(current.root);
  loadingEl.textContent = '載入中… 0%';
  loadingEl.style.display = '';
  let res;
  try {
    res = await loadModel(m);
  } catch (err) {
    console.error(err);
    cache.delete(m.id);
    if (my === request) loadingEl.textContent = '模型載入失敗：請用本機伺服器或 GitHub Pages 開啟，不要直接雙擊 HTML。';
    return;
  }
  if (my !== request) return;     // the user already picked something else
  loadingEl.style.display = 'none';
  scene.add(res.root);
  current = { model: m, root: res.root };
  renderer.toneMappingExposure = m.exposure;
  scene.environmentIntensity = m.env;
  if (!keepView) {
    controls.target.set(0, res.height * m.target, 0);
    // tall phone screens see less side to side: step back so the whole model fits
    const aspect = window.innerWidth / window.innerHeight;
    const back = aspect < 1 ? Math.min(2.2, 0.25 + 0.75 / aspect) : 1;
    const dir = new THREE.Vector3(...m.cam).sub(controls.target).multiplyScalar(back);
    camera.position.copy(controls.target).add(dir);
    controls.autoRotate = true;
  }
  controls.update();
}

// ------------------------------------------------------------------ menu
const list = document.getElementById('list');
document.getElementById('count').textContent = `${MODELS.length} 個`;
MODELS.forEach((m, i) => {
  const li = document.createElement('li');
  li.innerHTML = `<button type="button" data-id="${m.id}">
      <img src="${m.thumb}" alt="" loading="lazy" onerror="this.style.visibility='hidden'">
      <span><span class="idx">${String(i + 1).padStart(2, '0')}</span>
      <div class="name">${m.name}</div><div class="desc">${m.desc}</div></span></button>`;
  li.querySelector('button').addEventListener('click', () => {
    if (location.hash !== `#${m.id}`) location.hash = m.id;   // triggers hashchange -> show()
    else show(m.id);
    if (window.innerWidth <= 600) document.body.classList.add('collapsed');
  });
  list.appendChild(li);
});
function markActive(id) {
  list.querySelectorAll('button').forEach((b) => b.setAttribute('aria-current', String(b.dataset.id === id)));
}
document.getElementById('collapse').addEventListener('click', () => document.body.classList.add('collapsed'));
document.getElementById('open').addEventListener('click', () => document.body.classList.remove('collapsed'));
window.addEventListener('hashchange', () => show(location.hash.slice(1)));

controls.addEventListener('start', () => {
  controls.autoRotate = false;
  hint.style.opacity = '0';
});

if (window.innerWidth <= 600) document.body.classList.add('collapsed');   // phones: start with the list tucked away

// first model: #id in the URL, else the first in the list; optional ?cam=x,y,z&target=x,y,z
(async () => {
  const params = new URLSearchParams(location.search);
  await show(location.hash.slice(1) || MODELS[0].id);
  const camP = vec(params.get('cam'));
  const tgtP = vec(params.get('target'));
  if (camP) { camera.position.copy(camP); controls.autoRotate = false; }
  if (tgtP) controls.target.copy(tgtP);
  controls.update();
})();

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});

// handy for the console / making thumbnails
window.viewer = { THREE, renderer, scene, camera, controls, show, MODELS };
