// The 3D stage. It is drawn behind the flat one, so titles stay flat and in front.
//
// y points up and the floor is at y = 0. The camera looks at a point from a direction:
//   azimuth    degrees around the point, 0 = from the front (+z)
//   elevation  degrees above the horizon
//   distance   the size on screen; at STAGE_DISTANCE one unit is as large as on the flat stage
import * as THREE from "three";
import { COLORS, STAGE } from "./config.js";

const FOV = 35;
const HALF_VIEW = Math.tan(THREE.MathUtils.degToRad(FOV / 2));  // half the visible height at distance 1
export const STAGE_DISTANCE = STAGE.height / 2 / HALF_VIEW;

export const space = new THREE.Scene();
space.visible = false;  // a scene that uses it switches it on
space.fog = new THREE.Fog(COLORS.background);

const camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 900);  // the whole model of scene 68 is very long
// zoom is the logarithm of the distance, so that long camera moves look even
const view = { azimuth: 0, elevation: 0, zoom: Math.log(STAGE_DISTANCE), x: 0, y: 0, z: 0 };

const sun = new THREE.DirectionalLight(0xffffff, 2.1);
sun.position.set(-7, 16, 9);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -11, right: 11, top: 11, bottom: -11, near: 1, far: 45 });
sun.shadow.radius = 5;
sun.shadow.normalBias = 0.03;
space.add(sun, new THREE.HemisphereLight(0xffffff, 0xb0a090, 1.75));
/** Shadows reach only 11 units around the origin. Fade them out before the camera shows more. */
export const shadows = sun.shadow;

// The floor is invisible, only the shadows on it are drawn
const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.ShadowMaterial({ opacity: 0.5 }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
space.add(floor);

const toView = ({ distance, ...rest }) => (distance ? { ...rest, zoom: Math.log(distance) } : rest);

/** Move the camera. to: any of { azimuth, elevation, distance, x, y, z }. */
export function aim(tl, to, at, duration) {
  tl.to(view, { ...toView(to), duration }, at);
}

/** Where the camera is for these values, as { position, right, up, forward }. */
function cameraPose({ azimuth, elevation, zoom, x, y, z }) {
  const a = THREE.MathUtils.degToRad(azimuth), e = THREE.MathUtils.degToRad(elevation);
  const forward = new THREE.Vector3(-Math.sin(a) * Math.cos(e), -Math.sin(e), -Math.cos(a) * Math.cos(e));
  const right = new THREE.Vector3(Math.cos(a), 0, -Math.sin(a));
  const up = new THREE.Vector3().crossVectors(right, forward);
  return { position: new THREE.Vector3(x, y, z).addScaledVector(forward, -Math.exp(zoom)), right, up, forward };
}

/**
 * For things that stand upright in front of a camera, like on the flat stage.
 * Returns { scale, at(x, y) }: the size of one stage unit, and the place of a stage position.
 */
export function screenPlane(cameraValues, depth) {
  const { position, right, up, forward } = cameraPose(toView(cameraValues));
  const scale = depth / STAGE_DISTANCE;
  return {
    scale,
    at: (x, y) => position.clone().addScaledVector(forward, depth)
      .addScaledVector(right, x * scale).addScaledVector(up, y * scale),
  };
}

/** Where a point { x, y, z } is on the flat stage, seen with these camera values. */
export function toStage(cameraValues, { x, y, z }) {
  const { position, right, up, forward } = cameraPose(toView(cameraValues));
  const offset = new THREE.Vector3(x, y, z).sub(position);
  const scale = STAGE_DISTANCE / offset.dot(forward);
  return { x: offset.dot(right) * scale, y: offset.dot(up) * scale };
}

export function resizeSpace(aspect, halfHeight) {
  camera.aspect = aspect;
  camera.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(halfHeight / STAGE_DISTANCE));
  camera.updateProjectionMatrix();
}

export function renderSpace(renderer) {
  const { position } = cameraPose(view);
  camera.position.copy(position);
  camera.lookAt(view.x, view.y, view.z);
  const distance = Math.exp(view.zoom);
  space.fog.near = distance;
  space.fog.far = distance * 2.4;
  renderer.render(space, camera);
}
