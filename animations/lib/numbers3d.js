// For the scenes that show the trained network on the 3D stage: how a number looks, lines with lights that travel
// along them, and the flat texts in front. A number is larger when it is further from 0. Positive is yellow,
// negative is blue.
import * as THREE from "three";
import { COLORS, STAGE } from "./config.js";
import { canvasTexture, createFlat, createText } from "./shapes.js";
import { fade } from "./timeline.js";

export const COLOR = {
  positive: new THREE.Color(COLORS.highlight), negative: new THREE.Color(0x4a9bf5), zero: new THREE.Color(0x44444a),
};
/** The radius of a neuron: from `min` for 0 to `max` for its full strength. */
export const NEURON = { min: 0.022, max: 0.165 };

const TITLE = { y: 4.18, size: 0.45, lineY: 3.68, lineSize: 0.36 };
const SHADE = { solid: 1.25, soft: 0.8, outside: 3 };  // the background colour behind the texts, over the network

const { clamp } = THREE.MathUtils;
const smooth = (t) => t * t * (3 - 2 * t);
/** How much of a part is done, from 0 to 1. It starts at `start`. */
export const part = (value, start, length) => smooth(clamp((value - start) / length, 0, 1));
export const format = (value) => value.toFixed(2).replace(/^-0\.00$/, "0.00").replace("-", "\u2212");

/** From 0 to 1, for a number from 0 to `full` and more. */
export const strengthOf = (value, full) => Math.min(Math.abs(value) / full, 1) ** 0.7;
export const signColor = (value) => (value < 0 ? COLOR.negative : COLOR.positive);

/** Numbers that a timeline can move. `draw` runs after each change, so every moment can be reached directly. */
export function createState(values, draw) {
  const state = {};
  for (const name of Object.keys(values)) {
    Object.defineProperty(state, name, {
      get: () => values[name],
      set: (value) => { values[name] = value; draw(values); },
    });
  }
  draw(values);
  return state;
}

/** Where a filter is for a square with a fraction: it rests on a square and then goes on to the next one. */
export function squareAt(square) {
  const { lerp } = THREE.MathUtils;
  const i = Math.min(Math.floor(square), 63), next = Math.min(i + 1, 63), t = part(square - i, 0.55, 0.45);
  return { i, row: lerp(Math.floor(i / 8), Math.floor(next / 8), t), col: lerp(i % 8, next % 8, t) };
}

/** A soft round light, for the numbers that travel along the lines. */
function glowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  for (const [stop, alpha] of [[0, 1], [0.25, 0.85], [0.45, 0.25], [1, 0]]) gradient.addColorStop(stop, `rgba(255, 255, 255, ${alpha})`);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  return canvasTexture(canvas);
}

/**
 * Lines or lights that add to the colours behind them. A black one cannot be seen. Returns the functions
 * createLines(count) and createLights(count, size). Both return { mesh, set(i, place, tint, strength), update() },
 * a line has two places, i * 2 and i * 2 + 1. soft: many lines over each other do not become white.
 */
export function createGlow(group, { soft = false } = {}) {
  const glowing = { transparent: true, opacity: 0, vertexColors: true, depthWrite: false, fog: false, blending: soft ? THREE.NormalBlending : THREE.AdditiveBlending };
  const create = (Type, material, count) => {
    const geometry = new THREE.BufferGeometry();
    for (const [name, size] of [["position", 3], ["color", soft ? 4 : 3]]) {
      geometry.setAttribute(name, new THREE.BufferAttribute(new Float32Array(count * size), size));
    }
    const mesh = new Type(geometry, material);
    mesh.frustumCulled = false;
    group.add(mesh);
    const { position, color: colors } = geometry.attributes;
    return {
      mesh,
      set(i, { x, y, z }, tint, strength) {
        position.setXYZ(i, x, y, z);
        if (soft) colors.setXYZW(i, tint.r, tint.g, tint.b, strength);
        else colors.setXYZ(i, tint.r * strength, tint.g * strength, tint.b * strength);
      },
      update() { position.needsUpdate = colors.needsUpdate = true; },
    };
  };
  const lightTexture = glowTexture();
  return {
    createLines: (count) => create(THREE.LineSegments, new THREE.LineBasicMaterial(glowing), count * 2),
    createLights: (count, size) => create(THREE.Points, new THREE.PointsMaterial({ ...glowing, map: lightTexture, size }), count),
  };
}

/**
 * The flat texts of a scene, in `scene`. Returns { flat, shade, showTitle(tl, title, line, at) }.
 * shade: it hides the network behind the texts at the top.
 */
export function createCaptions(scene) {
  const flat = new THREE.Group();
  scene.add(flat);
  const flatText = (value, options, x, y) => {
    const text = createText(value, { color: COLORS.text, ...options });
    text.position.set(x, y, 0);
    flat.add(text);
    return text;
  };
  const shadeHeight = SHADE.outside + SHADE.solid + SHADE.soft;  // the window can be taller than the stage
  const canvas = document.createElement("canvas");
  canvas.width = 1;
  canvas.height = 128;
  const ctx = canvas.getContext("2d"), gradient = ctx.createLinearGradient(0, 0, 0, 128);
  gradient.addColorStop((SHADE.outside + SHADE.solid) / shadeHeight, "rgba(255, 255, 255, 1)");
  gradient.addColorStop(1, "rgba(255, 255, 255, 0)");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 1, 128);
  const shade = createFlat(new THREE.PlaneGeometry(80, shadeHeight), COLORS.background);
  shade.material.map = canvasTexture(canvas);
  shade.position.set(0, STAGE.height / 2 + SHADE.outside - shadeHeight / 2, -0.5);
  flat.add(shade);

  let shown = [];
  const showTitle = (tl, title, line, at) => {
    for (const mesh of shown) fade(tl, mesh, 0, 0.3, at);
    shown = [flatText(title, { size: TITLE.size, weight: 600 }, 0, TITLE.y), ...(line ? [flatText(line, { size: TITLE.lineSize }, 0, TITLE.lineY)] : [])];
    shown.forEach((mesh, i) => fade(tl, mesh, [1, 0.5][i], 0.4, at + 0.3));
  };
  return { flat, shade, showTitle };
}
