// Scene 63: the whole first linear layer of the value head with its ReLU. One neuron after the other gets all 512 numbers with
// its own 512 weights, and gives one number. The fan of lines goes down the column of the 128 neurons. Then ReLU: the numbers
// below 0 (blue) become 0.
//
// These are nn.Linear(config.value_channels * 64, config.value_hidden) and nn.ReLU() in self.value_head of ChessNet in ml/model.py.
//
// Uses:  valueFlatten, valueNeuron
// Adds:  valueLinear  { group, numbers, column, title, silk }, numbers: the 128 numbers after ReLU, column: their mesh, title: the
//        texts above it, silk: the lines between the first two columns
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { COLUMN, createFan, createSilk, FULL, rowAt, signedColor } from "../lib/linear.js";
import { createState, part } from "../lib/numbers3d.js";
import { createCounter, createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { valueHidden } from "../lib/value.js";
import { PLANES } from "./31-batch-norm.js";
import { TITLE } from "./52-policy-planes.js";
import { cellColor } from "./53-policy-filter.js";
import { BRIGHTEST } from "./60-value-convolution.js";
import { LIST_X } from "./62-value-neuron.js";

const COUNT = 128;
const LINEAR_X = 2.6;
export const RELU_X = 6.9;
const STEP = COLUMN.height / COUNT, FILL = 0.86;  // FILL: of the height of a row
const CAPTION = { y: -4.05, size: 0.38, opacity: 0.7 };
const SILK = { each: 10, opacity: 0.45 };

const SLOW = [1.1, 0.8, 0.6], FAST = 7;  // from one neuron to the next, and all others together
const RELU_TIME = 2.6, WAVE = 0.35;  // WAVE: how long one number flies, as a part of the time

const { lerp } = THREE.MathUtils;

export function valueLinearScene(world) {
  const { numbers: inputs } = world.valueFlatten, { group: before, outputs } = world.valueNeuron, { weights } = valueHidden;
  const results = outputs.map((value) => Math.max(value, 0));

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  const counterAt = (x) => {
    const { mesh, set } = createCounter({ size: TITLE.noteSize, digits: 3, color: COLORS.text });
    return { mesh: add(mesh, x, PLANES.sizeY), set };
  };
  const linearTitle = text("Linear", TITLE.size, LINEAR_X, PLANES.titleY, 600), linearCount = counterAt(LINEAR_X);
  const reluTitle = text("ReLU", TITLE.size, RELU_X, PLANES.titleY, 600), reluSize = text(String(COUNT), TITLE.noteSize, RELU_X, PLANES.sizeY);
  const captions = ["512 × 128 = 65,536 weights", "Numbers below 0 become 0"].map((value) => text(value, CAPTION.size, 0, CAPTION.y));

  // The columns. An empty row is dark
  const matrix = new THREE.Matrix4(), color = new THREE.Color(), empty = new THREE.Color(COLORS.emptySlot);
  const createColumn = (x, z) => {
    const mesh = add(new THREE.InstancedMesh(unitPlane, createFlat(unitPlane, 0xffffff).material, COUNT), 0, 0, z);
    mesh.frustumCulled = false;
    for (let n = 0; n < COUNT; n++) {
      mesh.setMatrixAt(n, matrix.makeScale(COLUMN.width, STEP * FILL, 1).setPosition(x, rowAt(n, COUNT), 0));
      mesh.setColorAt(n, empty);
    }
    return mesh;
  };
  const linear = createColumn(LINEAR_X, 0), slots = createColumn(RELU_X, 0), column = createColumn(LINEAR_X, 0.1);

  const target = (n) => ({ x: LINEAR_X - COLUMN.width / 2, y: rowAt(n, COUNT) }), fromX = LIST_X + COLUMN.width / 2;
  const fan = createFan(group, { x: fromX, inputs, brightest: BRIGHTEST, weights, target });
  const silk = createSilk(group, { x: fromX, count: inputs.length, weights, target, each: SILK.each });

  /** done: how many neurons have their number. */
  const work = createState({ done: 0 }, ({ done }) => {
    const ready = Math.floor(done + 0.001);
    outputs.forEach((value, n) => linear.setColorAt(n, n < ready ? signedColor(value, FULL.hidden, color) : empty));
    linear.instanceColor.needsUpdate = true;
    linearCount.set(ready);
  });
  /** done: from 0 to 1, the numbers go to the last column, and those below 0 become 0. */
  const relu = createState({ done: 0 }, ({ done }) => {
    outputs.forEach((value, n) => {
      const way = part(done * (1 + WAVE), n / COUNT, WAVE);
      const height = way === 0 ? 0 : STEP * FILL;
      column.setMatrixAt(n, matrix.makeScale(COLUMN.width, height, 1).setPosition(lerp(LINEAR_X, RELU_X, way), rowAt(n, COUNT), 0));
      const end = new THREE.Color(cellColor(results[n], FULL.hidden / 2));
      column.setColorAt(n, signedColor(value, FULL.hidden, color).lerp(end, part(way, 0.35, 0.4)));
    });
    column.instanceMatrix.needsUpdate = column.instanceColor.needsUpdate = true;
  });

  const tl = createTimeline();

  // 1. The calculation leaves, and the column of the 128 neurons comes
  before.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.5;
  for (const [mesh, opacity] of [[linear, 1], [linearTitle, 1], [linearCount.mesh, 0.5]]) fade(tl, mesh, opacity, 0.4, at);
  at += 0.8;

  // 2. One neuron after the other
  tl.set(fan.mesh.material, { opacity: 1 }, at);
  tl.to(fan.state, { reach: 1, duration: 1.2 }, at);
  at += 1.2;
  tl.set(work, { done: 1 }, at);
  at += 0.5;
  SLOW.forEach((duration, i) => {
    tl.to(fan.state, { neuron: i + 1, duration: duration * 0.7 }, at);
    at += duration * 0.7;
    tl.set(work, { done: i + 2 }, at);
    at += duration * 0.3;
  });
  tl.to(fan.state, { neuron: COUNT - 1, duration: FAST, ease: "sine.in" }, at);
  tl.to(work, { done: COUNT, duration: FAST, ease: "sine.in" }, at);
  at += FAST + 0.3;

  // 3. All of them together. Only the strongest weights are drawn
  fade(tl, fan.mesh, 0, 0.8, at);
  fade(tl, silk, SILK.opacity, 0.8, at);
  fade(tl, captions[0], CAPTION.opacity, 0.3, at + 0.4);
  at += 3.2;

  // 4. ReLU
  fade(tl, captions[0], 0, 0.3, at);
  for (const [mesh, opacity] of [[slots, 1], [reluTitle, 1], [reluSize, 0.5]]) fade(tl, mesh, opacity, 0.4, at);
  fade(tl, captions[1], CAPTION.opacity, 0.3, at + 0.3);
  at += 0.9;
  tl.set(column.material, { opacity: 1 }, at);
  tl.to(relu, { done: 1, duration: RELU_TIME, ease: "none" }, at);

  world.valueLinear = { group, numbers: results, column, title: [reluTitle, reluSize], silk };
  hold(tl, 4);
  return tl;
}
