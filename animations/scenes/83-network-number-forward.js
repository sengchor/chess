// Scene 83: the forward pass of scene 80 and the loss, with real numbers. The calculation of the first neuron and that of the output neuron are
// shown with their weights, and the others only with their result. The output of a neuron takes the place of the signs in its circle.
//
// Uses:  smallNetwork, networkBackward, networkUpdate
// Adds:  networkNumbers  { group, title, formulas, state, outputs, meshes, passes, lossParts }, title: the texts at the top. formulas: the line that is still there.
//        state: the numbers for a timeline, with the names of outputNames(), y and loss. outputs: the texts in the circles, as [layer][neuron].
//        meshes: { y, loss }. passes: from trainNetwork(). lossParts: all meshes at y and the loss.
//        The parts of smallNetwork have these numbers instead of the letters and signs
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { addParts, ARROW_COLOR, BORDER_COLOR, createLights, createWeightNumber, focusOn, recolor, removeParts } from "../lib/focus.js";
import { fly, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { EXAMPLE, inside, short } from "../lib/neuron.js";
import { createState } from "../lib/numbers3d.js";
import { createCounter, createText, textWidth } from "../lib/shapes.js";
import { trainNetwork } from "../lib/small-network.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, PART_COLORS, showAll } from "../lib/training.js";
import { flash, LETTER, LIGHT_TIME, sendLight } from "./69-single-neuron.js";

export const STEPS = 12;  // of the training in scene 85
const OUTPUT_SIZE = 0.46;  // of the numbers in the circles
const NUMBER = 0.52, BIAS = { size: 0.4, right: 0.3 };  // right: from the middle of the b to the start of its number
const SIDE = { y: 0.25, loss: 0.75 };  // y and the loss are a little to the right, because of the arrow and the line
const FORMULA = { size: 0.6, sum: -3, output: -3.9, loss: -3.4 };

/** The numbers in the circles for `state`, from one pass. */
export const outputNames = ({ layers }) => Object.fromEntries(layers.flatMap(({ outputs }, l) => outputs.map((value, i) => [`output${l}${i}`, value])));
/** The number of the bias of a neuron, next to its b. */
export function createBiasNumber(network, { bias }, value) {
  const mesh = createText(value, { size: BIAS.size, color: COLORS.text, weight: 600 }), { x, y } = bias.circle[0].mesh.position;
  mesh.position.set(x + BIAS.right + textWidth(mesh) / 2, y, 0.04);
  network.add(mesh);
  return mesh;
}

export function networkNumberForwardScene(world) {
  const { network, inputs, layers, output, parts } = world.smallNetwork, { target, lossLetter, lossMeshes, fromLoss } = world.networkBackward;
  const { title: oldTitle, formulas: old } = world.networkUpdate, passes = trainNetwork(STEPS), [first] = passes, { x, target: answer } = EXAMPLE;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Forward", "now with numbers"), reluTitle = createTitle(group, "Forward", "ReLU: a sum below 0 becomes 0");
  const outputTitle = createTitle(group, "Forward", "the output neuron uses tanh"), lossTitle = createTitle(group, "Loss", "how far is y from the right answer?");

  const place = (mesh, { x, y }) => {
    mesh.position.set(x, y, 0.03);
    network.add(mesh);
    return mesh;
  };
  const fixed = (value, size, at) => place(createText(short(value), { size, color: COLORS.text, weight: 600 }), at);
  const inputNumbers = inputs.map((input, i) => fixed(x[i], LETTER * 0.9, input.place)), targetNumber = fixed(answer, NUMBER, target[0][0].position);
  const counters = {};
  const counter = (name, size, at, color = COLORS.text) => {
    counters[name] = createCounter({ size, color, digits: 5, weight: 600 });
    return place(counters[name].mesh, at);
  };
  const outputs = layers.map((neurons, l) => neurons.map((neuron, i) => counter(`output${l}${i}`, OUTPUT_SIZE, neuron.place)));
  const meshes = {
    y: counter("y", NUMBER, { x: output.position.x + SIDE.y, y: output.position.y }),
    loss: counter("loss", NUMBER, { x: output.position.x + SIDE.loss, y: (fromLoss.from.y + fromLoss.to.y) / 2 }, PART_COLORS.loss),
  };
  const state = createState({ ...outputNames(first), y: first.y, loss: first.loss }, (values) => {
    for (const [name, value] of Object.entries(values)) counters[name].set(short(value));
  });

  /** The calculation of one neuron in two lines. products: the parts of each input x weight, end: the bias, and then the result. */
  const calculation = (l, i, name, activation) => {
    const { w, b, inputs: before, sums, outputs: after } = first.layers[l], sum = { text: short(sums[i]), color: PART_COLORS.sum };
    const line = (parts, y) => createFormula(group, parts, { size: FORMULA.size, y });
    const top = line([
      { text: "Σ", color: PART_COLORS.sum }, "=", ...before.flatMap((value, j) => [...(j ? ["+"] : []), { text: j ? inside(value) : short(value), color: PART_COLORS.input }, "×", inside(w[i][j])]),
      "+", inside(b[i]), "=", sum,
    ], FORMULA.sum);
    const bottom = line([name, "=", `${activation}(`, sum, ")", "=", short(after[i])], FORMULA.output), end = 1 + 4 * before.length;
    return { top, bottom, start: top.slice(0, 2), products: before.map((_, j) => top.slice(j ? 1 + 4 * j : 2, 5 + 4 * j)), bias: top.slice(end, end + 2), sum: top.slice(end + 2) };
  };
  const firstLines = calculation(0, 0, "output", "ReLU"), lastLines = calculation(2, 0, "y", "tanh");
  const lossLine = createFormula(group, [
    { text: "E", color: PART_COLORS.loss }, "=", { fraction: [["1"], ["2"]] }, "(", short(answer), "−", inside(first.y), { text: ")", power: "2" }, "=", { text: short(first.loss), color: PART_COLORS.loss },
  ], { size: 0.72, y: FORMULA.loss });

  const tl = createTimeline();
  const lights = createLights(network, 9), biasLights = createLights(network, 3);
  let at = 1.2;
  /** The output of a neuron takes the place of its signs. */
  const setOutput = (l, i) => {
    const neuron = layers[l][i];
    flash(tl, neuron.circle, at);
    removeParts(tl, parts, [neuron.divider, neuron.signs], at);
    addParts(tl, parts, outputs[l][i], at + 0.25);
    neuron.own.push(outputs[l][i]);
  };
  /** The calculation of one neuron, with the numbers of its weights. They fly into the formula, and the result flies back. sides: of these numbers, 1 above the arrow. */
  const calculate = (l, i, lines, t, sides) => {
    const neuron = layers[l][i], ways = neuron.connections, arrows = ways.map(({ meshes: arrow }) => arrow), { w, b } = first.layers[l];
    const numbers = [...ways.map((way, j) => createWeightNumber(network, way, short(w[i][j]), t, sides[j])), createBiasNumber(network, neuron, short(b[i]))];
    recolor(tl, arrows, BORDER_COLOR, at);
    showAll(tl, numbers, at + 0.4);
    at += 1.6;
    showAll(tl, lines.start, at);
    const before = l ? outputs[l - 1] : inputNumbers;
    ways.forEach((way, j) => {
      sendLight(tl, lights[j], way, at);
      at += LIGHT_TIME;
      flash(tl, neuron.circle, at);
      const product = lines.products[j], [value, sign, weight] = product.slice(-3);
      showAll(tl, [product.slice(0, -3), sign], at + 0.4);
      at = flyAll(tl, [[before[j], value], [numbers[j], weight]], at) + 0.2;
    });
    sendLight(tl, biasLights[0], neuron.toBias, at, LIGHT_TIME / 2);
    at += LIGHT_TIME / 2;
    showAll(tl, lines.bias[0], at + 0.4);
    at = fly(tl, numbers.at(-1), lines.bias[1], at) + 0.4;
    showAll(tl, lines.sum, at);
    at += 1.4;
    showAll(tl, [lines.bottom.slice(0, 3), lines.bottom[4]], at);
    at = fly(tl, lines.sum[1], lines.bottom[3], at + 0.2) + 0.4;
    showAll(tl, lines.bottom.slice(5), at);
    at = fly(tl, lines.bottom[6], outputs[l][i], at + 0.7, { show: false }) - 0.25;
    setOutput(l, i);
    at += 1.8;
    showAll(tl, [numbers, lines.top, lines.bottom], at, 0);
    recolor(tl, arrows, ARROW_COLOR, at);
  };
  /** The other neurons of a layer, only with their results. */
  const calculateAll = (l, neurons) => {
    const ones = neurons.map((i) => layers[l][i]);
    ones.flatMap(({ connections }) => connections).forEach((way, j) => sendLight(tl, lights[j], way, at));
    ones.forEach(({ toBias }, j) => sendLight(tl, biasLights[j], toBias, at + LIGHT_TIME / 2, LIGHT_TIME / 2));
    at += LIGHT_TIME;
    for (const i of neurons) setOutput(l, i);
  };
  const ownOf = (items) => items.map(({ own }) => own), arrowsOf = (neurons) => neurons.flatMap(({ connections }) => connections.map(({ meshes: arrow }) => arrow));

  // 1. The numbers of the inputs and the right answer. y and the loss are not known yet
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  removeParts(tl, parts, [output, lossLetter], 0.2);
  inputs.forEach((input, i) => {
    removeParts(tl, parts, input.name, at + 0.3 * i);
    addParts(tl, parts, inputNumbers[i], at + 0.3 * i + 0.25);
    input.own.push(inputNumbers[i]);
  });
  removeParts(tl, parts, target, at + 0.9);
  addParts(tl, parts, targetNumber, at + 1.15);
  at += 2.4;

  // 2. The first neuron
  focusOn(tl, parts, [ownOf(inputs), layers[0][0].own, arrowsOf([layers[0][0]])], at);
  calculate(0, 0, firstLines, 0.42, [1, -1]);

  // 3. The other neurons of this layer. The last one has a sum below 0
  changeTitle(tl, title, reluTitle, at);
  focusOn(tl, parts, [ownOf(inputs), ownOf(layers[0]), arrowsOf(layers[0])], at);
  at += 1;
  calculateAll(0, [1, 2]);
  at += 2.4;

  // 4. The next layer
  focusOn(tl, parts, [ownOf(layers[0]), ownOf(layers[1]), arrowsOf(layers[1])], at);
  at += 0.8;
  calculateAll(1, [0, 1, 2]);
  at += 2;

  // 5. The output neuron
  changeTitle(tl, reluTitle, outputTitle, at);
  focusOn(tl, parts, [ownOf(layers[1]), layers[2][0].own, arrowsOf(layers[2])], at);
  calculate(2, 0, lastLines, 0.42, [1, 1, -1]);
  focusOn(tl, parts, null, at);
  at += 0.4;
  at = fly(tl, outputs[2][0], meshes.y, at, { show: false, time: LIGHT_TIME });
  addParts(tl, parts, meshes.y, at);
  at += 1;

  // 6. The loss
  changeTitle(tl, outputTitle, lossTitle, at);
  at += 0.9;
  showAll(tl, [lossLine.slice(0, 4), lossLine[5], lossLine[7]], at);
  at = flyAll(tl, [[targetNumber, lossLine[4]], [meshes.y, lossLine[6]]], at + 0.4) + 0.7;
  showAll(tl, lossLine.slice(8), at);
  at = fly(tl, lossLine[9], meshes.loss, at + 0.6, { show: false });
  addParts(tl, parts, meshes.loss, at);
  at += 0.5;

  world.networkNumbers = { group, title: lossTitle, formulas: lossLine, state, outputs, meshes, passes, lossParts: [...lossMeshes, targetNumber, meshes.y, meshes.loss] };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
