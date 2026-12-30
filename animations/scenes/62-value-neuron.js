// Scene 62: one neuron of the first linear layer of the value head. The list of 512 numbers stands on the left. A neuron is
// connected to all of them, and each line has its own weight. Then the calculation: every number times its weight, the sum
// of all 512 and a bias, and ReLU. Neuron 0 is below 0, so ReLU makes it 0. Neuron 19 is the first one above 0, it stays.
//
// These are nn.Linear(config.value_channels * 64, config.value_hidden) and nn.ReLU() in self.value_head of ChessNet in
// ml/model.py. The numbers are those of the trained network for the position of the last scenes (lib/value.js).
//
// Uses:  valueConvolution, valueFlatten
// Adds:  valueNeuron  { group, outputs }, outputs: the 128 numbers of the layer before ReLU
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { RESULT_CELLS } from "../lib/convolution.js";
import { growArrow } from "../lib/diagram.js";
import { COLUMN, createFan, FULL, rowAt, signedColor } from "../lib/linear.js";
import { format, strengthOf } from "../lib/numbers3d.js";
import { createFlat, createText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { runValueHidden, valueHidden } from "../lib/value.js";
import { PLANES } from "./31-batch-norm.js";
import { createDots } from "./35-stem-output.js";
import { popSum } from "./36-block-convolution.js";
import { TITLE } from "./52-policy-planes.js";
import { cellColor } from "./53-policy-filter.js";
import { BRIGHTEST } from "./60-value-convolution.js";
import { LIST } from "./61-value-flatten.js";

export const LIST_X = -6.9;
const NEURONS = [0, 19];  // below 0, and the first one above 0
/** The numbers of the list that are shown. ROWS: the row of each one. */
const SHOWN = [0, 1, 511];
const ROWS = { y: [2.15, 1, -1.3], dots: -0.15, biasY: -2.5 };
/** The columns of the calculation. */
const X = { label: -5.05, input: -3.6, times: -2.9, weight: -2.2, equals: -1.5, product: -0.75, arrow: -0.2, title: 0 };
const HEAD_Y = 2.85, TILE = 0.74, SIZE = 0.36, NUMBER = 0.32, NOTE = 0.3;
const SUM = { x: 1.05, y: -0.15, radius: 0.33, arm: 0.13, thick: 0.045, totalX: 2.35, totalSize: 0.5, note: NOTE };
const ACTIVATION = { from: 3.5, to: 5.2 };
const NEURON = { x: 5.95, y: SUM.y, radius: 0.62, border: 0.03 };

export const MOVE_TIME = 1.2;

export function valueNeuronScene(world) {
  const { numbers, list, title: listTitle, group: before } = world.valueFlatten, { group: mapsGroup } = world.valueConvolution;

  const group = new THREE.Group();
  world.scene.add(group);

  const tl = createTimeline();

  // 1. Only the list stays. It turns, and stands on the left
  const kept = new Set([list, ...listTitle]);
  for (const old of [before, mapsGroup]) old.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.4;
  const thick = COLUMN.width / LIST.height;
  tl.to(list.rotation, { z: -Math.PI / 2, duration: MOVE_TIME }, at);
  tl.to(list.scale, { x: COLUMN.height / LIST.width, y: thick, duration: MOVE_TIME * 0.7, ease: "power2.out" }, at);  // first, so that it does not leave the stage
  tl.to(list.position, { x: LIST_X - LIST.y * thick, y: COLUMN.top - COLUMN.height / 2, duration: MOVE_TIME }, at);
  listTitle.forEach((mesh, i) => {  // the list would turn through the texts, so they come back at the new place
    fade(tl, mesh, 0, 0.3, 0);
    tl.set(mesh.position, { x: LIST_X, y: [PLANES.titleY, PLANES.sizeY][i] }, at);
    fade(tl, mesh, [1, 0.5][i], 0.3, at + MOVE_TIME);
  });
  at += MOVE_TIME + 0.4;

  // 2. The neurons
  at = showNeurons(tl, group, at, {
    inputs: numbers, brightest: BRIGHTEST, shown: SHOWN, layer: valueHidden, full: FULL.weight,
    neurons: NEURONS.map((n) => ({ n, title: `Neuron ${n}` })),
    activation: { name: "ReLU", run: (sum) => Math.max(sum, 0), formula: (sum) => `max(0, ${sum})`, brightest: FULL.hidden / 2 },
  });

  world.valueNeuron = { group, outputs: runValueHidden(numbers) };
  tl.to({}, { duration: 0.01 }, at);
  hold(tl, 3.5);
  return tl;
}

/**
 * How a neuron makes its number from a column at LIST_X. inputs: the numbers of the column, brightest: the one with the brightest
 * colour, shown: the three that are calculated on the stage. layer: { weights, bias } of the linear layer, full: the weight
 * with the strongest colour. neurons: one or two of the layer [{ n, title }], the second one follows the first.
 * activation: { name, run, formula, brightest }: the function after the sum, its text, and its number with the brightest colour.
 * Returns when it is over.
 */
export function showNeurons(tl, group, start, { inputs, brightest, shown, layer: { weights, bias }, full, neurons, activation }) {
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text, z = 0 } = {}) => add(createText(value, { size, color, weight }), x, y, z);
  const tile = (color, x, y) => {
    const mesh = add(createFlat(unitPlane, color), x, y);
    mesh.scale.setScalar(TILE);
    return mesh;
  };

  const fan = createFan(group, { x: LIST_X + COLUMN.width / 2, inputs, brightest, full, weights: [weights[neurons[0].n]], target: () => ({ x: NEURON.x - NEURON.radius, y: NEURON.y }) });
  const inside = add(createFlat(new THREE.CircleGeometry(NEURON.radius, 64), COLORS.emptySlot), NEURON.x, NEURON.y, 0.01);
  const ring = add(createFlat(new THREE.RingGeometry(NEURON.radius - NEURON.border, NEURON.radius, 64), COLORS.text), NEURON.x, NEURON.y, 0.03);

  // The inputs are the same for every neuron
  const rows = shown.map((i, r) => {
    const y = ROWS.y[r], fill = cellColor(inputs[i], brightest), { text: color } = RESULT_CELLS.find((cell) => cell.fill === fill);
    const label = text(`Number ${i}`, SIZE, 0, y);
    label.position.x = X.label + 0.75 - textWidth(label) / 2;  // they end at the same x
    return {
      i, y, label, input: tile(fill, X.input, y), value: text(format(inputs[i]), NUMBER, X.input, y, { weight: 600, color, z: 0.01 }),
      times: text("×", SIZE, X.times, y), equals: text("=", SIZE, X.equals, y),
    };
  });
  const heads = [["Input", X.input], ["Weight", X.weight]].map(([value, x]) => text(value, NOTE, x, HEAD_Y));
  const dots = [X.input, X.weight, X.product].map((x) => createDots(group, x, ROWS.dots));
  const biasLabel = text("Bias", SIZE, 0, ROWS.biasY);
  biasLabel.position.x = X.label + 0.75 - textWidth(biasLabel) / 2;

  // What is different for each neuron
  const [first, second] = neurons.map(({ n, title }) => {
    const output = inputs.reduce((sum, value, i) => sum + value * weights[n][i], bias[n]), after = activation.run(output), fill = cellColor(after, activation.brightest);
    const { text: color } = RESULT_CELLS.find((cell) => cell.fill === fill);
    return {
      title: text(title, TITLE.size, X.title, PLANES.titleY, { weight: 600 }),
      weights: rows.map(({ i, y }) => {
        const weight = weights[n][i], isBright = strengthOf(weight, full) > (weight > 0 ? 0.15 : 0.6);
        return [tile(signedColor(weight, full), X.weight, y), text(format(weight), NUMBER, X.weight, y, { weight: 600, color: isBright ? "#262626" : COLORS.text, z: 0.01 })];
      }),
      products: rows.map(({ i, y }) => text(format(inputs[i] * weights[n][i]), SIZE, X.product, y, { weight: 600 })),
      bias: text(format(bias[n]), SIZE, X.product, ROWS.biasY, { weight: 600 }),
      total: text(format(output), SUM.totalSize, SUM.totalX, SUM.y, { weight: 600 }),
      formula: text(activation.formula(format(output)), NOTE, (ACTIVATION.from + ACTIVATION.to) / 2 + 0.05, SUM.y - 0.35),
      fill: add(createFlat(inside.geometry, fill), NEURON.x, NEURON.y, 0.02),
      result: text(format(after), 0.42, NEURON.x, NEURON.y, { weight: 600, color: color === RESULT_CELLS[0].text ? COLORS.text : color, z: 0.04 }),
    };
  });
  const note = text("one weight for each number", TITLE.noteSize, X.title, PLANES.sizeY);
  const name = text(activation.name, SIZE, (ACTIVATION.from + ACTIVATION.to) / 2, SUM.y + 0.32, { weight: 600 });

  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes.flat()) fade(tl, mesh, opacity, duration, at); };

  let at = start;

  // 1. The neuron gets all numbers. Each line is a weight
  popIn(tl, inside, at);
  popIn(tl, ring, at);
  fade(tl, first.title, 1, 0.3, at);
  at += 0.7;
  tl.set(fan.mesh.material, { opacity: 1 }, at);
  tl.to(fan.state, { reach: 1, duration: 1.6 }, at);
  fade(tl, note, 0.5, 0.3, at + 0.8);
  at += 2;
  for (let n = 0; n < 2; n++) {  // the numbers go along the lines
    tl.fromTo(fan.state, { light: -0.15 }, { light: 1.15, duration: 1.4, ease: "none", immediateRender: false }, at);
    at += 1.5;
  }
  at += 0.3;

  // 2. Every number times its weight
  fade(tl, fan.mesh, 0, 0.5, at);
  at += 0.6;
  fade(tl, heads[0], 0.5, 0.3, at + 0.4);
  rows.forEach(({ i, y, label, input, value }, r) => {  // they come out of the list
    const start = at + 0.25 * r;
    fade(tl, input, 1, 0.15, start);
    tl.fromTo(input.position, { x: LIST_X, y: rowAt(i, inputs.length) }, { x: X.input, y, duration: 0.8 }, start);
    tl.fromTo(input.scale, { x: COLUMN.width, y: 0.02 }, { x: TILE, y: TILE, duration: 0.8 }, start);
    showAll([value, label], 1, start + 0.7);
  });
  showAll([dots[0]], 1, at + 1.1);
  at += 2;
  fade(tl, heads[1], 0.5, 0.3, at);
  rows.forEach(({ times }, r) => {
    fade(tl, times, 1, 0.2, at + 0.25 * r);
    popIn(tl, first.weights[r][0], at + 0.25 * r);
    fade(tl, first.weights[r][1], 1, 0.2, at + 0.25 * r + 0.1);
  });
  showAll([dots[1]], 1, at + 0.7);
  at += 1.7;
  rows.forEach(({ equals }, r) => showAll([equals, first.products[r]], 1, at + 0.4 * r, 0.2));
  showAll([dots[2]], 1, at + 1);
  at += 1.8;

  // 3. The sum of all of them, and the bias
  showAll([biasLabel, first.bias], 1, at);
  at += 0.9;
  popSum(tl, group, [...ROWS.y, ROWS.biasY], at, { fromX: X.arrow, sum: SUM, note: `sum of all ${inputs.length} + bias` });
  at += 1.1;
  fade(tl, first.total, 1, 0.3, at);
  at += 1.4;

  // 4. ReLU or tanh
  growArrow(tl, group, { x: ACTIVATION.from, y: SUM.y }, { x: ACTIVATION.to, y: SUM.y }, at, { duration: 0.5 });
  fade(tl, name, 1, 0.3, at);
  fade(tl, first.formula, 0.5, 0.3, at + 0.3);
  at += 1.1;
  showAll([first.fill, first.result], 1, at);
  if (!second) return at + 0.3;
  at += 2.4;

  // 5. Another neuron has other weights for the same numbers
  const change = (part, start) => {
    showAll([first[part]].flat(), 0, start, 0.2);
    showAll([second[part]].flat(), part === "formula" ? 0.5 : 1, start + 0.2, 0.2);
  };
  ["title", "weights", "products", "bias", "total", "formula"].forEach((part, i) => change(part, at + [0, 0.5, 1.3, 1.3, 2, 2.6][i]));
  change("fill", at + 3.2);
  change("result", at + 3.2);
  return at + 3.7;
}
