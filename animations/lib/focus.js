// What the scenes about the training of the small deep network have in common (scenes 80 to 85).
import * as THREE from "three";
import { COLORS } from "./config.js";
import { createText } from "./shapes.js";
import { fade } from "./timeline.js";
import { PART_COLORS, showAll } from "./training.js";
import { createLight, flash } from "../scenes/69-single-neuron.js";

const DARK = 0.18;  // how much is left of the parts that are not in focus

/** Only some parts of the network stay bright. parts: from scene 79, keep: the meshes that stay, or nothing for all of them. */
export function focusOn(tl, parts, keep, at) {
  const bright = keep && new Set([keep].flat(Infinity));
  for (const { mesh, opacity } of parts) fade(tl, mesh, !bright || bright.has(mesh) ? opacity : opacity * DARK, 0.4, at);
}

/** Meshes get another colour, like the border of a circle or an arrow. */
export function recolor(tl, meshes, color, at, duration = 0.3) {
  const { r, g, b } = new THREE.Color(color);
  for (const mesh of [meshes].flat(Infinity)) tl.to(mesh.material.color, { r, g, b, duration, ease: "none" }, at);
}
/** The colour of the arrows of scene 79, and that of the borders. */
export const ARROW_COLOR = COLORS.mutedText, BORDER_COLOR = COLORS.text;
export const borderOf = ({ circle }) => circle[1].mesh;

/** Lights for all arrows between two layers. They are a little smaller than the one of the single neuron. */
export const createLights = (network, count, color) => Array.from({ length: count }, () => {
  const light = createLight(network, color);
  light.scale.setScalar(0.8);
  return light;
});

/** New meshes come, and are parts of the network from now on. */
export function addParts(tl, parts, meshes, at) {
  showAll(tl, meshes, at);
  parts.push(...[meshes].flat(Infinity).map((mesh) => ({ mesh, opacity: 1 })));
}
/** Parts leave, and focusOn() does not bring them back. */
export function removeParts(tl, parts, meshes, at) {
  const old = new Set([meshes].flat(Infinity));
  showAll(tl, meshes, at, 0);
  parts.splice(0, parts.length, ...parts.filter(({ mesh }) => !old.has(mesh)));
}

/** A neuron has its error now. */
export function mark(tl, neuron, at) {
  flash(tl, neuron.circle, at);
  recolor(tl, borderOf(neuron), PART_COLORS.gradient, at);
}
const THICK = 3;
/** The arrow of a weight that changes gets thicker for a moment, in the colour of the gradient. */
export function changeWeight(tl, { meshes }, at) {
  recolor(tl, meshes, PART_COLORS.gradient, at, 0.25);
  recolor(tl, meshes, ARROW_COLOR, at + 0.8, 0.5);
  tl.to(meshes[0].scale, { y: `*=${THICK}`, duration: 0.3, ease: "power2.out", yoyo: true, repeat: 1, repeatDelay: 0.3 }, at);
}

const WEIGHT = { size: 0.42, away: 0.27 };
/** The number of a weight next to its arrow. t: where, from 0 to 1. side: 1 above the arrow, -1 below it. */
export function createWeightNumber(network, { from, to }, value, t, side = 1) {
  const x = to.x - from.x, y = to.y - from.y, length = Math.hypot(x, y), mesh = createText(value, { size: WEIGHT.size, color: COLORS.text, weight: 600 });
  const away = side * WEIGHT.away * (1 + 0.6 * Math.abs(y) / length) / length;  // the ends of a text come near to a steep arrow
  mesh.position.set(from.x + x * t - y * away, from.y + y * t + x * away, 0.04);
  network.add(mesh);
  return mesh;
}
