// What the scenes about the training of the single neuron have in common (scenes 71 to 78).
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "./config.js";
import { createText } from "./shapes.js";
import { fade } from "./timeline.js";
import { PLANES } from "../scenes/31-batch-norm.js";
import { TITLE } from "../scenes/52-policy-planes.js";

const css = (color) => `#${new THREE.Color(color).getHexString()}`;
/** loss, tanh, input: the three parts of the chain rule. gradient: what comes out of it. sum: as in scene 70. */
export const PART_COLORS = {
  loss: css(GROUP_COLORS.red), tanh: css(GROUP_COLORS.purple), input: css(GROUP_COLORS.blue), gradient: css(GROUP_COLORS.orange), sum: css(GROUP_COLORS.green),
};

/** A derivative like dE/dw, for createFormula(). */
export const derivative = (top, bottom, color) => ({ fraction: [["d", top], ["d", bottom]], color });
export const WEIGHT = { text: "w", index: "i" };

/** The two lines at the top. */
export const createTitle = (group, value, note) => [[value, TITLE.size, PLANES.titleY, 600], [note, TITLE.noteSize, PLANES.sizeY, 400]].map(([line, size, y, weight]) => {
  const mesh = createText(line, { size, color: COLORS.text, weight });
  mesh.position.set(0, y, 0.02);
  group.add(mesh);
  return mesh;
});

export const showAll = (tl, meshes, at, opacity = 1) => { for (const mesh of [meshes].flat(Infinity)) fade(tl, mesh, opacity, 0.3, at); };
/** The new title takes the place of the old one. */
export function changeTitle(tl, old, [title, note], at) {
  showAll(tl, old, at, 0);
  fade(tl, title, 1, 0.3, at + 0.3);
  fade(tl, note, 0.5, 0.3, at + 0.5);
}
/** An arrow { from, to } the other way round, for the light of the backward pass. */
export const back = ({ from, to }) => ({ from: to, to: from });

const GROW = 1.2;
/** Letters or numbers of the neuron get larger for a moment, in the colour of the gradient. */
export function highlight(tl, meshes, at) {
  for (const mesh of [meshes].flat()) {
    const { x, y } = mesh.scale, { r, g, b } = new THREE.Color(PART_COLORS.gradient);
    tl.to(mesh.scale, { x: x * GROW, y: y * GROW, duration: 0.3, ease: "power2.out", yoyo: true, repeat: 1 }, at);
    tl.to(mesh.material.color, { r, g, b, duration: 0.3, ease: "none", yoyo: true, repeat: 1, repeatDelay: 0.3 }, at);
  }
}
