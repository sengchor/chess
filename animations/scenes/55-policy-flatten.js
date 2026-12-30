// Scene 55: Flatten. The 73 planes of 8x8 scores become one list of 4672 numbers. The numbers do not change, only their
// places: first the 64 squares of plane a1, from a1 to h8, then those of plane b1, and so on. The last ones are the 9 planes
// for underpromotions. First plane a1 is large, and its squares have their index. Then the list gets longer, while the
// view zooms out faster and faster. It is slow again for the planes for underpromotions.
//
// This is .flatten(1) in forward() of ChessNet in ml/model.py. Row 0 of a plane is the 1st rank there, so square a1 is the
// first one, and the index is plane * 64 + square.
//
// Uses:  policyPlanes, policyFilter, policyOutput
// Adds:  policyFlatten  { group, list, planes }, list: the mesh with all numbers, planes: those of scene 54
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BEHIND, mapTexture, RESULT_CELLS } from "../lib/convolution.js";
import { rectify } from "../lib/layers.js";
import { createState, part } from "../lib/numbers3d.js";
import { createCounter, createFlat, createGlyph, createText, outlineGeometry, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { PLANE, STEP, TITLE } from "./52-policy-planes.js";
import { BRIGHTEST, cellColor } from "./53-policy-filter.js";

export const COUNT = 73 * 64;
const GRID = { x: -4.2, y: 2.55, step: 0.5 };  // the 73 planes. x: the centre, y: of the first row
const SMALLER = GRID.step / STEP, SIZE = PLANE.size * SMALLER;  // of a plane
const LARGE = { x: 3.2, y: 0.3, size: 4.2 };  // plane a1
export const LIST = { x: -7.2, width: 14.4, y: -3.3, height: 0.36, nameY: -2.82, lineY: -3.05, indexY: -3.72, thinnest: 0.011 };
const INDEX = { large: 0.3, small: 0.19 };  // the numbers in the squares
const RIGHT = { countY: 0.95, countSize: 1.1, noteY: 0.15, ruleY: -0.45, size: 0.38 };
const MARK = { color: GROUP_COLORS.blue, width: 0.03, z: 0.8 };

const MOVE_TIME = 1.1;
/** The parts of the list: plane a1, plane b1, the others up to h8, and the 9 for underpromotions. from: the first number. wave: how long one number flies, as a part of the time. */
const PARTS = [{ from: 0, to: 64, time: 4, wave: 0.15 }, { from: 64, to: 128, time: 2, wave: 0.3 }, { from: 128, to: 4096, time: 5.5, wave: 0.2 }, { from: 4096, to: COUNT, time: 4, wave: 0.25 }];

const { lerp, clamp, smoothstep } = THREE.MathUtils;
/** The place of a plane in the grid of scene 54: like a board, and the 9 others below it. */
const planeAt = (k) => ({ x: GRID.x + (k % 8 - 3.5) * GRID.step, y: GRID.y - (k < 64 ? 7 - Math.floor(k / 8) : Math.floor(k / 8)) * GRID.step });
/** The place of a square in a plane. square: from a1, as in the network. */
export const squareIn = ({ x, y }, size, square) => ({ x: x + (square % 8 - 3.5) * size / 8, y: y + (Math.floor(square / 8) - 3.5) * size / 8 });

/** Number i of the list. values: the 73 planes, each one from the top left. */
export const numberAt = (values, i) => values[Math.floor(i / 64)][(7 - Math.floor(i % 64 / 8)) * 8 + i % 8];

export function policyFlattenScene(world) {
  const { values } = world.policyFilter, { planes, title } = world.policyOutput;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text } = {}) => add(createText(value, { size, color, weight }), x, y);
  const heading = (name, note) => [text(name, TITLE.size, LARGE.x, PLANES.titleY, { weight: 600 }), text(note, TITLE.noteSize, LARGE.x, PLANES.sizeY)];
  const planeTitle = heading("Plane a1", "8×8"), listTitle = heading("Flatten", "one long list");

  // Plane a1, large
  const start = planeAt(0), large = {
    edge: add(createFlat(outlineGeometry(1, 1, 0.05), BEHIND.color), start.x, start.y, 0.1),
    picture: add(createGlyph(mapTexture(rectify([values[0]])[0], { size: 1024, max: BRIGHTEST.output })), start.x, start.y, 0.11),
  };
  large.edge.scale.setScalar(SIZE * PLANE.edge);
  large.picture.scale.setScalar(SIZE);

  // All numbers of the list. A number is values[plane][square], there from the top left. The bright ones are drawn last,
  // because at the end the numbers are thinner than a pixel, and lie over each other
  const numbers = Array.from({ length: COUNT }, (_, i) => {
    const plane = Math.floor(i / 64), square = i % 64, value = numberAt(values, i);
    const p = PARTS.findIndex(({ to }) => i < to), { from, to } = PARTS[p];
    return {
      i, p, value,
      order: p === 2 ? Math.log(i / from) / Math.log(to / from) : (i - from) / (to - from),  // when it flies, from 0 to 1
      from: p === 0 ? squareIn(LARGE, LARGE.size, square) : squareIn(planeAt(plane), SIZE, square), size: (p === 0 ? LARGE.size : SIZE) / 8,
    };
  }).sort((a, b) => a.value - b.value);
  const list = add(new THREE.InstancedMesh(unitPlane, createFlat(unitPlane, 0xffffff).material, COUNT), 0, 0);
  list.frustumCulled = false;
  const color = new THREE.Color();
  numbers.forEach(({ value }, slot) => list.setColorAt(slot, color.set(cellColor(value, BRIGHTEST.output))));

  // The index of each number of plane a1. It flies with the number
  const indexes = Array.from({ length: 64 }, (_, i) => {
    const { x, y } = squareIn(LARGE, LARGE.size, i), { value } = numbers.find((number) => number.i === i);
    const { text: textColor } = RESULT_CELLS.find(({ fill }) => fill === cellColor(value, BRIGHTEST.output));
    const mesh = text(String(i), INDEX.large, x, y, { weight: 600, color: textColor === RESULT_CELLS[0].text ? "#a8a8a8" : textColor });
    mesh.position.z = 0.6;
    return { mesh, full: mesh.scale.clone() };
  });

  const mark = add(createFlat(outlineGeometry(GRID.step, GRID.step, MARK.width), MARK.color), start.x, start.y, MARK.z);
  const counter = (size, x, y, digits) => {
    const { mesh, set } = createCounter({ size, digits, color: COLORS.text, weight: 600 });
    return { mesh: add(mesh, x, y), set };
  };
  const count = counter(RIGHT.countSize, LARGE.x, RIGHT.countY, 4), lastIndex = counter(TITLE.noteSize, LIST.x + LIST.width, LIST.indexY, 4);
  const firstIndex = text("0", TITLE.noteSize, LIST.x, LIST.indexY, { weight: 600 });
  const note = text("73 planes × 64 squares", RIGHT.size, LARGE.x, RIGHT.noteY), rule = text("index = plane × 64 + square", RIGHT.size, LARGE.x, RIGHT.ruleY);
  const names = ["Plane a1", "Plane b1"].map((name, i) => text(name, TITLE.noteSize, LIST.x + (i + 0.5) * LIST.width / 2, LIST.nameY));
  const lastName = text("9 underpromotion planes", TITLE.noteSize, 0, LIST.nameY);
  lastName.position.x = LIST.x + LIST.width - textWidth(lastName) / 2;
  const lastWidth = LIST.width * (COUNT - PARTS[3].from) / COUNT;  // the line above their part of the list
  const lastLine = add(createFlat(unitPlane, COLORS.text), LIST.x + LIST.width - lastWidth / 2, LIST.lineY);
  lastLine.scale.set(lastWidth, 0.025, 1);
  names[0].position.x = LIST.x + LIST.width / 2;  // at first it is the whole list

  const matrix = new THREE.Matrix4();
  /** done: how much of each part is in the list, from 0 to 1. */
  const work = createState({ a: 0, b: 0, c: 0, d: 0 }, ({ a, b, c, d }) => {
    const done = [a, b, c, d];
    // How many numbers fit into the list. It zooms out when the numbers of the part come
    const { from: start, to: stop, wave: fast } = PARTS[2], zoom = clamp(c * (1 + fast) - fast, 0, 1);
    const fits = d > 0 ? lerp(stop, COUNT, part(d, 0, 1)) : c > 0 ? start * (stop / start) ** zoom : lerp(64, start, part(b, 0, 1)), step = LIST.width / fits;
    const width = Math.max(step * (1 - 0.14 * smoothstep(step, 0.01, 0.1)), LIST.thinnest), end = LIST.x + LIST.width;
    numbers.forEach(({ i, p, order, from, size }, slot) => {
      const { wave } = PARTS[p], way = part(done[p] * (1 + wave), order, wave);
      const x = lerp(from.x, Math.min(LIST.x + (i + 0.5) * step, end - width / 2), way), y = lerp(from.y, LIST.y, way);
      const w = way === 0 ? 0 : lerp(size, width, way), h = way === 0 ? 0 : lerp(size, LIST.height, way);
      matrix.makeScale(w, h, 1).setPosition(x, y, way === 1 ? 0.2 : 0.5);
      list.setMatrixAt(slot, matrix);
      if (p > 0) return;
      const { mesh, full } = indexes[i], small = lerp(1, INDEX.small / INDEX.large, way);
      mesh.position.set(x, y, 0.6);
      mesh.scale.set(full.x * small, full.y * small, 1);
    });
    list.instanceMatrix.needsUpdate = true;
    const inList = Math.round(b === 0 ? 64 : fits);
    count.set(inList);
    lastIndex.set(inList - 1);
    const { x, y } = planeAt(b === 0 ? 0 : Math.min(Math.floor((inList - 1) / 64), planes.length - 1));
    Object.assign(mark.position, { x, y });
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };
  const showTitle = ([name, line], at) => {
    fade(tl, name, 1, 0.3, at);
    fade(tl, line, 0.5, 0.3, at + 0.1);
  };

  // 1. Only the 73 planes stay. They go to the left
  const kept = new Set([...planes.flat(), ...title]);
  for (const { group: last } of [world.policyPlanes, world.policyFilter, world.policyOutput]) {
    last.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  }
  let at = 0.4;
  planes.forEach(([edge, ...pictures], k) => {
    tl.to([edge, ...pictures].map(({ position }) => position), { ...planeAt(k), duration: MOVE_TIME }, at);
    tl.to(pictures.map(({ scale }) => scale), { x: SIZE, y: SIZE, duration: MOVE_TIME }, at);
    tl.to(edge.scale, { x: SIZE * PLANE.edge, y: SIZE * PLANE.edge, duration: MOVE_TIME }, at);
  });
  tl.to(title.map(({ position }) => position), { x: GRID.x, duration: MOVE_TIME }, at);
  at += MOVE_TIME + 0.4;

  // 2. The first plane
  fade(tl, mark, 1, 0.3, at);
  at += 0.7;
  tl.set([large.edge.material, large.picture.material], { opacity: 1 }, at);
  tl.to([large.edge.position, large.picture.position], { x: LARGE.x, y: LARGE.y, duration: 1 }, at);
  tl.to(large.picture.scale, { x: LARGE.size, y: LARGE.size, duration: 1 }, at);
  tl.to(large.edge.scale, { x: LARGE.size * 1.01, y: LARGE.size * 1.01, duration: 1 }, at);
  showTitle(planeTitle, at + 0.8);
  at += 1.4;
  indexes.forEach(({ mesh }, i) => fade(tl, mesh, 1, 0.15, at + i * 0.025));  // from a1 to h8
  at += 64 * 0.025 + 0.9;

  // 3. Its 64 numbers are the start of the list
  tl.set(list.material, { opacity: 1 }, at);
  tl.to(work, { a: 1, duration: PARTS[0].time, ease: "none" }, at);
  at += PARTS[0].time + 0.2;
  fade(tl, names[0], 0.7, 0.3, at);
  at += 1.3;

  // 4. The next plane
  showAll([...Object.values(large), ...planeTitle, ...indexes.map(({ mesh }) => mesh)], 0, at);
  showTitle(listTitle, at + 0.3);
  showAll([count.mesh, firstIndex, lastIndex.mesh], 1, at + 0.3);
  at += 0.9;
  tl.to(names[0].position, { x: LIST.x + LIST.width / 4, duration: PARTS[1].time, ease: "power1.inOut" }, at);
  tl.to(work, { b: 1, duration: PARTS[1].time, ease: "none" }, at);
  at += PARTS[1].time;
  fade(tl, names[1], 0.7, 0.3, at);
  at += 1.5;

  // 5. All others up to h8
  showAll(names, 0, at);
  tl.to(work, { c: 1, duration: PARTS[2].time, ease: "none" }, at);
  at += PARTS[2].time + 0.6;

  // 6. The planes for underpromotions
  tl.to(work, { d: 1, duration: PARTS[3].time, ease: "none" }, at);
  at += PARTS[3].time + 0.2;
  showAll([lastName, lastLine], 0.7, at);
  fade(tl, mark, 0, 0.3, at);
  fade(tl, note, 1, 0.3, at + 0.2);
  fade(tl, rule, 0.6, 0.3, at + 1);

  world.policyFlatten = { group, list, planes };
  hold(tl, 5);
  return tl;
}
