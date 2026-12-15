import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.85;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);

// soft reflections without showing anything in the background
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.25;

const camera = new THREE.PerspectiveCamera(35, window.innerWidth / window.innerHeight, 0.05, 100);
camera.position.set(-3.2, 1.8, 4.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 1.2;
controls.maxDistance = 12;
controls.autoRotate = true;
controls.autoRotateSpeed = 1.2;

// lights: key + fill + two rims so muscles read against black
scene.add(new THREE.HemisphereLight(0xfff1ea, 0x1a1010, 0.45));
const key = new THREE.DirectionalLight(0xfff4ec, 2.6);
key.position.set(-3, 5, 4);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.left = key.shadow.camera.bottom = -3;
key.shadow.camera.right = key.shadow.camera.top = 3;
key.shadow.bias = -0.0005;
key.shadow.normalBias = 0.02;
scene.add(key);
const fill = new THREE.DirectionalLight(0xffd8cc, 0.6);
fill.position.set(4, 2, 3);
scene.add(fill);
const rimA = new THREE.DirectionalLight(0xffc9b8, 1.6);
rimA.position.set(3, 3, -5);
scene.add(rimA);
const rimB = new THREE.DirectionalLight(0xb8c8ff, 0.8);
rimB.position.set(-4, 1.5, -3);
scene.add(rimB);

// invisible floor that only catches the shadow
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(20, 20),
  new THREE.ShadowMaterial({ opacity: 0.45 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const draco = new DRACOLoader();
draco.setDecoderPath('https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/libs/draco/gltf/');
const loader = new GLTFLoader();
loader.setDRACOLoader(draco);

const loadingEl = document.getElementById('loading');
loader.load(
  'models/pig.glb',
  (gltf) => {
    const pig = gltf.scene;
    pig.traverse((o) => {
      if (o.isMesh) {
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
    // centre horizontally, stand on the floor
    const box = new THREE.Box3().setFromObject(pig);
    const center = box.getCenter(new THREE.Vector3());
    pig.position.x -= center.x;
    pig.position.z -= center.z;
    pig.position.y -= box.min.y;
    scene.add(pig);

    const size = box.getSize(new THREE.Vector3());
    controls.target.set(0, size.y * 0.5, 0);

    // optional shareable view: ?cam=x,y,z&target=x,y,z
    const params = new URLSearchParams(location.search);
    const vec = (s) => s && s.split(',').map(Number).length === 3 ? new THREE.Vector3(...s.split(',').map(Number)) : null;
    const camP = vec(params.get('cam'));
    const tgtP = vec(params.get('target'));
    if (camP) { camera.position.copy(camP); controls.autoRotate = false; }
    if (tgtP) controls.target.copy(tgtP);
    controls.update();
    loadingEl.remove();
  },
  (xhr) => {
    if (xhr.total) loadingEl.textContent = `載入中… ${Math.round((xhr.loaded / xhr.total) * 100)}%`;
  },
  (err) => {
    console.error(err);
    loadingEl.textContent = '模型載入失敗：請用本機伺服器或 GitHub Pages 開啟，不要直接雙擊 HTML。';
  }
);

// stop auto-rotating once the user grabs it
const hint = document.getElementById('hint');
controls.addEventListener('start', () => {
  controls.autoRotate = false;
  hint.style.opacity = '0';
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

renderer.setAnimationLoop(() => {
  controls.update();
  renderer.render(scene, camera);
});
