// What the 3D scenes of the tower and the two heads have in common: how the numbers go from one wall through the filters
// of a convolution to the next wall (lib/tower3d.js).
import * as THREE from "three";
import { createRandom } from "./boxes.js";
import { COLORS, GROUP_COLORS } from "./config.js";
import { COLOR, createGlow, createState, signColor, squareAt, strengthOf } from "./numbers3d.js";
import { createText } from "./shapes.js";
import { fade } from "./timeline.js";
import { CELL, FILTER_LENGTH, MAPS, neuronAt } from "./tower3d.js";

const MARK = new THREE.Color(GROUP_COLORS.orange);  // the patches and the neuron that they give
const COUNT = 64;  // the maps that go into a convolution
const PULSE = { before: 5, after: 17.4 };  // the light starts before the wall and ends after the new one

const { lerp, clamp } = THREE.MathUtils;
const between = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), z: lerp(a.z, b.z, t) });

function drawFrame(lines, i, { x, y, z }, size) {
  const corners = [[-1, -1], [-1, 1], [1, 1], [1, -1]].map(([a, b]) => ({ x, y: y + a * size / 2, z: z + b * size / 2 }));
  corners.forEach((corner, n) => {
    lines.set((i * 4 + n) * 2, corner, MARK, 1);
    lines.set((i * 4 + n) * 2 + 1, corners[(n + 1) % 4], MARK, 1);
  });
}

/**
 * A frame at the same place on all 64 maps, around the numbers that a filter sees. cells: 3 for a 3 x 3 filter.
 * Returns { mesh, state }. state: square, and start, the x of the wall with the maps.
 */
export function createPatches(group, { square, start = 0, cells = 3 }) {
  const lines = createGlow(group, { soft: true }).createLines(COUNT * 4);
  const state = createState({ square, start }, ({ square, start }) => {
    const { row, col } = squareAt(square);
    for (let k = 0; k < COUNT; k++) drawFrame(lines, k, { x: start - 0.1, ...neuronAt(k, row, col) }, cells * CELL);
    lines.update();
  });
  return { mesh: lines.mesh, state };
}

/** A frame around one neuron at { x, y, z }. wide: how much wider than normal its map is. */
export function createTarget(group, { x, y, z }, wide) {
  const lines = createGlow(group, { soft: true }).createLines(4);
  drawFrame(lines, 0, { x: x - 0.4, y, z }, wide * CELL);
  return lines;
}

/**
 * One filter at work: a line from each input to its weight, and on to the neuron. links: for each weight { p, tint, strength, from,
 * through }, p: its map, strength: of input x weight. A line from an input of 0 is almost dark. Returns { lines, lights, state }: the
 * two meshes. state: reach, 0 to 2, how far the lines go. flow: 0 to 1, the numbers go to the neuron.
 */
export function createLinks(group, links, neuron) {
  const lines = createGlow(group, { soft: true }).createLines(links.length * 2), lights = createGlow(group).createLights(links.length, 0.9);
  const state = createState({ reach: 0, flow: 0 }, ({ reach, flow }) => {
    links.forEach(({ p, tint, strength, from, through }, j) => {
      const light = 0.05 + 0.6 * strength;
      lines.set(j * 4, from, tint, light);
      lines.set(j * 4 + 1, between(from, through, clamp(reach, 0, 1)), tint, light);
      lines.set(j * 4 + 2, through, tint, light);
      lines.set(j * 4 + 3, between(through, neuron, clamp(reach - 1, 0, 1)), tint, light);
      const t = clamp((flow - 0.3 * p / COUNT) / 0.7, 0, 1) * 2, moving = t > 0 && t < 2;
      lights.set(j, t < 1 ? between(from, through, t) : between(through, neuron, t - 1), t < 1 ? COLOR.positive : tint, moving ? 0.35 * strength : 0);
    });
    lines.update();
    lights.update();
  });
  return { lines: lines.mesh, lights: lights.mesh, state };
}

/**
 * All filters at work: each one gets numbers from all 64 maps. Only some of these lines are drawn. start, filters, end: the x of
 * the wall, the filters and the new wall. outputs: the new maps, full: the number with the brightest line, layout: how
 * the new maps are arranged, each: the lines to one filter. inputs: how many maps go in, from(map, row, col): the place of their neurons. Returns { lines, lights, state }: the two meshes. state: square, and flow, how often the lights went
 * through the filters.
 */
export function createWays(group, { start, filters, end, outputs, full, layout = MAPS, each = 3, inputs = COUNT, from = (map, row, col) => ({ x: start, ...neuronAt(map, row, col) }) }) {
  const { count } = layout, WAYS = count * each, random = createRandom(8);
  const lines = createGlow(group, { soft: true }).createLines(WAYS + count), lights = createGlow(group).createLights(WAYS, 0.9);
  const ways = Array.from({ length: WAYS }, (_, n) => ({ map: Math.floor(random() * inputs), filter: n % count, delay: random() }));
  const state = createState({ square: 0, flow: 0 }, ({ square, flow }) => {
    const { i, row, col } = squareAt(square);
    ways.forEach(({ map, filter, delay }, n) => {
      const tile = layout.tileAt(filter), value = outputs[filter][i], tint = signColor(value);
      const points = [
        from(map, row, col), { x: filters - 0.1, ...tile },
        { x: filters + FILTER_LENGTH + 0.1, ...tile }, { x: end, ...neuronAt(filter, row, col, 1, layout) },
      ];
      lines.set(n * 2, points[0], COLOR.positive, 0.22);
      lines.set(n * 2 + 1, points[1], COLOR.positive, 0.22);
      if (n < count) {
        const strength = 0.3 + 0.7 * strengthOf(value, full);
        lines.set((WAYS + n) * 2, points[2], tint, strength);
        lines.set((WAYS + n) * 2 + 1, points[3], tint, strength);
      }
      const t = ((flow + delay) % 1) * 3, s = Math.floor(t);
      lights.set(n, between(points[s], points[s + 1], t - s), s === 0 ? COLOR.positive : tint, 0.8);
    });
    lines.update();
    lights.update();
  });
  return { lines: lines.mesh, lights: lights.mesh, state };
}

/** A light goes through the layers, from one x to another. */
export function sendPulse(tl, items, from, to, at, duration) {
  const states = items.map(({ state }) => state);
  tl.set(states, { pulse: from }, at);
  tl.to(states, { pulse: to, duration, ease: "none" }, at);
  tl.set(states, { pulse: -1000 }, at + duration);
}

/**
 * The filters go over all 64 squares, and the new wall gets its numbers. walls: the wall before, the filters and the new wall.
 * start: the x of the wall before. Returns when it is done.
 */
export function convolve(tl, { patches, ways, walls, start }, at, duration) {
  const shown = [[patches.mesh, 0.9], [ways.lines, 0.8], [ways.lights, 1]], times = Math.round(duration / 2);
  tl.set(patches.state, { square: 0, start }, at);
  tl.set(ways.state, { square: 0, flow: 0 }, at);
  for (const [mesh, opacity] of shown) fade(tl, mesh, opacity, 0.4, at);
  tl.to([patches.state, ways.state], { square: 63.5, duration, ease: "none" }, at + 0.4);
  tl.to(ways.state, { flow: times, duration: duration + 0.8, ease: "none" }, at);
  tl.to(walls.at(-1).state, { done: 64, duration: duration + 0.05, ease: "none" }, at + 0.4);
  for (let n = 0; n < times; n++) sendPulse(tl, walls, start - PULSE.before, start + PULSE.after, at + 0.4 + n * duration / times, duration / times);
  for (const [mesh] of shown) fade(tl, mesh, 0, 0.4, at + duration + 0.4);
  return at + duration + 0.8;
}

/** The name of a layer or a block. It always looks at the camera. */
export function createLabel(group, value, size, x, y, z = 0) {
  const label = createText(value, { size, color: COLORS.text, weight: 600 });
  Object.assign(label.material, { fog: false, depthTest: false });
  label.position.set(x, y, z);
  label.renderOrder = 2000;
  label.onBeforeRender = (renderer, scene, camera) => {
    label.quaternion.copy(camera.quaternion);
    label.updateMatrixWorld();
  };
  group.add(label);
  return label;
}
