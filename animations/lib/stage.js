// Renderer, camera and the three.js scene: flat, unlit, no perspective.
// The 3D stage of lib/space.js is drawn first, when a scene uses it, and this one over it.
import * as THREE from "three";
import { COLORS, STAGE } from "./config.js";
import { renderSpace, resizeSpace, space } from "./space.js";

export const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(COLORS.background);
renderer.autoClear = false;
renderer.shadowMap.enabled = true;
const view = document.getElementById("view");
view.appendChild(renderer.domElement);

export const scene = new THREE.Scene();

const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
camera.position.z = 50;

/**
 * The meshes of all scenes are always on the stage, but only the current scene shows some of them. The others have
 * opacity 0. They are not drawn, and their textures are not loaded into the graphics card before they are needed.
 */
function skipInvisible() {
  scene.traverse(({ material }) => { if (material) material.visible = material.opacity > 0; });
}

function render() {
  skipInvisible();
  renderer.clear();
  if (space.visible) {
    renderSpace(renderer);
    renderer.clearDepth();
  }
  renderer.render(scene, camera);
}

function resize() {
  const { clientWidth: width, clientHeight: height } = view;
  if (!width || !height) return;
  const aspect = width / height;
  const halfHeight = Math.max(STAGE.height, STAGE.width / aspect) / 2;
  camera.top = halfHeight;
  camera.bottom = -halfHeight;
  camera.right = halfHeight * aspect;
  camera.left = -camera.right;
  camera.updateProjectionMatrix();
  resizeSpace(aspect, halfHeight);
  renderer.setSize(width, height);
  render();  // resizing clears the canvas
}
new ResizeObserver(resize).observe(view);
resize();

export function startRendering() {
  renderer.setAnimationLoop(render);
}
