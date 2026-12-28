// Building blocks for the scene timelines. All times are in seconds from the start of the scene.
import { gsap } from "gsap";

export function createTimeline() {
  return gsap.timeline({ defaults: { ease: "power2.inOut", duration: 0.6 } });
}

export function fade(tl, mesh, opacity, duration, at) {
  tl.to(mesh.material, { opacity, duration, ease: "none" }, at);
}

export function popIn(tl, mesh, at, opacity = 1) {
  const { x, y } = mesh.scale;
  mesh.userData.fullScale = { x, y };  // the tween below changes mesh.scale at once
  fade(tl, mesh, opacity, 0.15, at);
  tl.fromTo(mesh.scale, { x: x * 0.4, y: y * 0.4 }, { x, y, duration: 0.4, ease: "back.out(2)" }, at);
}

/** A mesh that came in with popIn() grows for a moment, to draw attention to it again. */
export function pulse(tl, mesh, at) {
  const { x, y } = mesh.userData.fullScale;
  tl.to(mesh.scale, { x: x * 1.3, y: y * 1.3, duration: 0.18, ease: "power2.out", yoyo: true, repeat: 1 }, at);
}

/** One mesh takes the place of another, for example when a value changes. */
export function swap(tl, oldMesh, newMesh, at, opacity = 1) {
  fade(tl, oldMesh, 0, 0.15, at);
  fade(tl, newMesh, opacity, 0.2, at + 0.1);
}

/** Keep the last frame of a scene on screen. */
export function hold(tl, duration) {
  tl.to({}, { duration });
}
