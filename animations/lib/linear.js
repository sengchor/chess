// For the linear layers of the value head: the numbers are a column of thin rows, and a fan of fine lines goes from every
// number to a neuron. Each line is a weight: yellow above 0, blue below 0, and brighter when it is further from 0.
import * as THREE from "three";
import { COLORS } from "./config.js";
import { createState, signColor, strengthOf } from "./numbers3d.js";

export const COLUMN = { top: 3.1, height: 6.6, width: 0.4 };
/** The y of number i in a column of `count` numbers. */
export const rowAt = (i, count) => COLUMN.top - (i + 0.5) * COLUMN.height / count;

export const FULL = { weight: 0.2, hidden: 4 };  // the numbers with the strongest colour
const EMPTY = new THREE.Color(COLORS.emptySlot);
/** The colour of a number that can be below 0, on a dark cell. */
export const signedColor = (value, full, color = new THREE.Color()) => color.copy(EMPTY).lerp(signColor(value), strengthOf(value, full));

const SEGMENTS = 40;
const LINE = { weak: 0.03, strong: 0.5, light: 0.9, lightLength: 0.12 };  // how much of a line can be seen
const { lerp, clamp, smoothstep } = THREE.MathUtils;

function createLines(group, count) {
  const geometry = new THREE.BufferGeometry(), size = count * SEGMENTS * 2;
  const places = new THREE.BufferAttribute(new Float32Array(size * 3), 3), colors = new THREE.BufferAttribute(new Float32Array(size * 4), 4);
  geometry.setAttribute("position", places);
  geometry.setAttribute("color", colors);
  const mesh = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0, depthWrite: false }));
  mesh.frustumCulled = false;
  mesh.position.z = -0.1;
  group.add(mesh);
  /** place, look: (line, t) -> { x, y } and { color, alpha }, t: from 0 to 1 along the line. */
  const draw = (place, look) => {
    for (let line = 0, v = 0; line < count; line++) {
      for (let s = 0; s < SEGMENTS; s++) {
        for (const t of [s / SEGMENTS, (s + 1) / SEGMENTS]) {
          const { x, y } = place(line, t), { color, alpha } = look(line, t);
          places.setXYZ(v, x, y, 0);
          colors.setXYZW(v, color.r, color.g, color.b, alpha);
          v++;
        }
      }
    }
    places.needsUpdate = colors.needsUpdate = true;
  };
  return { mesh, draw };
}

/** From the column at from.x to a place. It starts and ends level, like silk. */
const along = (from, to, t) => ({ x: lerp(from.x, to.x, t), y: lerp(from.y, to.y, smoothstep(t, 0, 1)) });

/**
 * The lines from a column at x to one neuron after the other. inputs: the numbers of the column, weights: for each neuron.
 * target: n -> { x, y } of neuron n. Returns { mesh, state }. state: neuron, with a fraction the fan is on its way to the
 * next one. full: the weight with the brightest line. reach: from 0 to 1, how far the lines are. light: from 0 to 1, a light that takes the numbers along the lines.
 */
export function createFan(group, { x, inputs, brightest, weights, target, full = FULL.weight }) {
  const { mesh, draw } = createLines(group, inputs.length), color = new THREE.Color();
  const starts = inputs.map((_, i) => ({ x, y: rowAt(i, inputs.length) })), power = inputs.map((value) => Math.min(value / brightest, 1));
  const state = createState({ neuron: 0, reach: 0, light: -1 }, ({ neuron, reach, light }) => {
    const first = Math.floor(neuron), second = Math.min(first + 1, weights.length - 1), way = neuron - first;
    const [a, b] = [first, second].map(target), end = { x: lerp(a.x, b.x, way), y: lerp(a.y, b.y, way) };
    const now = inputs.map((_, i) => {
      const weight = lerp(weights[first][i], weights[second][i], way);
      return { color: signColor(weight), strength: strengthOf(weight, full) };
    });
    draw((i, t) => along(starts[i], end, Math.min(t, reach)), (i, t) => {
      const near = clamp(1 - Math.abs(t - light) / LINE.lightLength, 0, 1);
      return { color: color.copy(now[i].color), alpha: t > reach ? 0 : LINE.weak + LINE.strong * now[i].strength + LINE.light * near * power[i] };
    });
  });
  return { mesh, state };
}

/** The strongest weights of all neurons at once, `each` for one neuron. They do not move. Returns their mesh. */
export function createSilk(group, { x, count, weights, target, each }) {
  const lines = weights.flatMap((row, n) => row.map((weight, i) => ({ weight, i, n })).sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, each));
  const { mesh, draw } = createLines(group, lines.length);
  draw((line, t) => along({ x, y: rowAt(lines[line].i, count) }, target(lines[line].n), t),
    (line) => ({ color: signColor(lines[line].weight), alpha: LINE.strong * strengthOf(lines[line].weight, FULL.weight) }));
  return mesh;
}
