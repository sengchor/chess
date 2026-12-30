// Scene 61: Flatten in the value head. The 8 maps become one list of 512 numbers, as in scene 55: the numbers do not change, only
// their places. There are only 8 maps, so all of them are in one row, as wide as the list. Each map is above its 64 numbers.
//
// This is nn.Flatten() in self.value_head of ChessNet in ml/model.py. Row 0 of a map is the 1st rank there, so square a1 is the
// first one, and the index is map * 64 + square.
//
// Uses:  networkStructure, valueConvolution
// Adds:  valueFlatten  { group, numbers, list, title }, numbers: the 512 numbers, list: their mesh, title: the texts below it
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { createState, part } from "../lib/numbers3d.js";
import { createCounter, createFlat, createText, outlineGeometry, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { TITLE } from "./52-policy-planes.js";
import { cellColor } from "./53-policy-filter.js";
import { LIST as LONG_LIST, numberAt, squareIn } from "./55-policy-flatten.js";
import { BRIGHTEST } from "./60-value-convolution.js";

const MAPS = 8, COUNT = MAPS * 64;
export const LIST = { x: LONG_LIST.x, width: LONG_LIST.width, y: -1.25, height: 0.5, indexY: -1.78, fill: 0.86 };  // fill: of the width of a number
const STEP = LIST.width / COUNT;
const ROW = { y: 1.75, step: LIST.width / MAPS, size: 1.55 };  // the 8 maps
const NAME = { y: -2.55, countY: -3.05 };
const MARK = { color: GROUP_COLORS.blue, width: 0.03, z: 0.8 };

const MOVE_TIME = 1.2;
const FIRST_TIME = 2.6, TIME = 0.95;  // of the first map, and of each one after it
const WAVE = 0.35;  // how long one number flies, as a part of the time of its map

const { lerp } = THREE.MathUtils;
const mapAt = (k) => ({ x: (k - (MAPS - 1) / 2) * ROW.step, y: ROW.y });

export function valueFlattenScene(world) {
  const { group: before, values, maps, title: mapsTitle } = world.valueConvolution, [first] = world.networkStructure.heads.value.steps;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);

  const list = add(new THREE.InstancedMesh(unitPlane, createFlat(unitPlane, 0xffffff).material, COUNT), 0, 0);
  list.frustumCulled = false;
  const numbers = Array.from({ length: COUNT }, (_, i) => numberAt(values, i)), color = new THREE.Color();
  numbers.forEach((value, i) => list.setColorAt(i, color.set(cellColor(value, BRIGHTEST))));

  const mark = add(createFlat(outlineGeometry(ROW.size + 0.08, ROW.size + 0.08, MARK.width), MARK.color), mapAt(0).x, ROW.y, MARK.z);
  const name = text("Flatten", TITLE.size, 0, NAME.y, 600);
  const { mesh: count, set: setCount } = createCounter({ size: TITLE.noteSize, digits: 3, color: COLORS.text });
  add(count, 0, NAME.countY);
  const ends = [0, COUNT - 1].map((index) => text(String(index), TITLE.noteSize, 0, LIST.indexY));
  ends.forEach((mesh, i) => { mesh.position.x = [LIST.x, LIST.x + LIST.width][i] + [1, -1][i] * textWidth(mesh) / 2; });

  const matrix = new THREE.Matrix4();
  /** done: how many maps are in the list, from 0 to 8, with a fraction. */
  const work = createState({ done: 0 }, ({ done }) => {
    let arrived = 0;
    for (let i = 0; i < COUNT; i++) {
      const k = Math.floor(i / 64), square = i % 64, way = part((done - k) * (1 + WAVE), square / 64, WAVE);
      const from = squareIn(mapAt(k), ROW.size, square), size = ROW.size / 8;
      if (way === 1) arrived++;
      // Not yet on its way: nothing to see
      const shown = way === 0 ? 0 : 1;
      matrix.makeScale(shown * lerp(size, STEP * LIST.fill, way), shown * lerp(size, LIST.height, way), 1);
      matrix.setPosition(lerp(from.x, LIST.x + (i + 0.5) * STEP, way), lerp(from.y, LIST.y, way), way === 1 ? 0.4 : 0.5);
      list.setMatrixAt(i, matrix);
    }
    list.instanceMatrix.needsUpdate = true;
    setCount(arrived);
    mark.position.x = mapAt(Math.min(Math.floor(done), MAPS - 1)).x;
  });

  const tl = createTimeline();

  // 1. Only the 8 maps stay, in one row
  const kept = new Set(mapsTitle);
  for (const { picture } of maps) picture.traverse((mesh) => kept.add(mesh));
  before.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  for (const mesh of first.texts) {
    fade(tl, mesh, 0, 0.4, 0);
    tl.set(mesh.position, { x: mesh.position.x, y: mesh.position.y }, 0.45);  // scene 60 has moved them
  }
  let at = 0.4;
  maps.forEach(({ picture }, k) => {
    tl.to(picture.position, { ...mapAt(k), duration: MOVE_TIME }, at);
    tl.to(picture.scale, { x: ROW.size, y: ROW.size, duration: MOVE_TIME }, at);
  });
  tl.to(mapsTitle.map(({ position }) => position), { x: 0, duration: MOVE_TIME }, at);
  at += MOVE_TIME + 0.4;

  // 2. One map after the other goes into the list
  fade(tl, mark, 1, 0.3, at);
  for (const [mesh, opacity] of [[name, 1], [count, 0.5], [ends[0], 0.5]]) fade(tl, mesh, opacity, 0.3, at);
  at += 0.7;
  tl.set(list.material, { opacity: 1 }, at);
  for (let k = 0; k < MAPS; k++) {
    const duration = k === 0 ? FIRST_TIME : TIME;
    tl.to(work, { done: k + 1, duration, ease: "none" }, at);
    at += duration;
  }
  fade(tl, ends[1], 0.5, 0.3, at);
  fade(tl, mark, 0, 0.3, at + 0.2);

  world.valueFlatten = { group, numbers, list, title: [name, count] };
  hold(tl, 4);
  return tl;
}
