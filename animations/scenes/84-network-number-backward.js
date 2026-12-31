// Scene 84: the backward pass of scene 81 and the update of scene 82, with the numbers of scene 83. The error of a neuron stands in its circle, below
// its output. The slope of ReLU is 1 for a sum above 0 and 0 below it, so the neuron that is off has no error, and its weights do not change.
//
// Uses:  smallNetwork, networkBackward, networkNumbers
// Adds:  networkNumberUpdate  { group, title, formulas }, title: the texts at the top. formulas: those of the weight and the bias.
//        The outputs in the circles are still those before the update
import * as THREE from "three";
import { addParts, ARROW_COLOR, BORDER_COLOR, borderOf, changeWeight, createLights, createWeightNumber, focusOn, mark, recolor, removeParts } from "../lib/focus.js";
import { fly, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { EXAMPLE, inside, short } from "../lib/neuron.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { flash, LIGHT_TIME, sendLight } from "./69-single-neuron.js";
import { createBiasNumber } from "./83-network-number-forward.js";

const TWO = { up: 0.2, down: 0.22, size: 0.38, small: 0.82 };  // the output and the error in one circle. small: the output, compared with scene 83
const FORMULA = { size: 0.62, y: -3.25 }, UPDATE = { size: 0.62, y: [-3, -3.9] };

export function networkNumberBackwardScene(world) {
  const { network, layers, toOutput, parts } = world.smallNetwork, { fromLoss } = world.networkBackward;
  const { title: oldTitle, formulas: old, outputs, passes, lossParts } = world.networkNumbers, [now, next] = passes, { rate } = EXAMPLE;
  const { loss, tanh, input, gradient } = PART_COLORS, [first, second, [last]] = layers;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Backward", "the error of the output neuron comes from the loss");
  const hiddenTitle = createTitle(group, "Backward", "the slope f' of ReLU is 1 above 0, and 0 below 0");
  const updateTitle = createTitle(group, "Update", `learning rate η = ${rate}`), allTitle = createTitle(group, "Update", "all weights and biases change together");

  const errors = layers.map((neurons, l) => neurons.map(({ place }, i) => {
    const mesh = createText(short(now.layers[l].errors[i]), { size: TWO.size, color: gradient, weight: 600 });
    mesh.position.set(place.x, place.y - TWO.down, 0.03);
    network.add(mesh);
    return mesh;
  }));

  const error = { text: "error", color: gradient }, errorOf = (l, i) => now.layers[l].errors[i], line = (formula) => createFormula(group, formula, FORMULA);
  const colored = (value, color) => ({ text: value, color });
  const lastLine = line([
    error, "=", colored("(y − t)", loss), "×", colored("f'", tanh), "=", colored(short(now.difference), loss), "×", colored(short(now.layers[2].slopes[0]), tanh), "=", colored(short(errorOf(2, 0)), gradient),
  ]);
  const secondLine = line([
    error, "=", colored(short(errorOf(2, 0)), gradient), "×", inside(now.layers[2].w[0][0]), "×", colored(short(now.layers[1].slopes[0]), tanh), "=", colored(short(errorOf(1, 0)), gradient),
  ]);
  const firstLine = line([
    error, "=", "(", ...second.flatMap((_, k) => [...(k ? ["+"] : []), colored(k ? inside(errorOf(1, k)) : short(errorOf(1, k)), gradient), "×", inside(now.layers[1].w[k][0])]), ")",
    "×", colored(short(now.layers[0].slopes[0]), tanh), "=", colored(short(errorOf(0, 0)), gradient),
  ]);

  // The update of the weight between the first neurons of both hidden layers, and of the bias after it
  const before = first[0], after = second[0], way = after.connections[0], { w, b } = now.layers[1], { w: newW, b: newB } = next.layers[1];
  const updates = [
    [{ text: "w", power: "new" }, "=", short(w[0][0]), "−", short(rate), "×", colored(inside(errorOf(1, 0)), gradient), "×", colored(inside(now.layers[0].outputs[0]), input), "=", short(newW[0][0])],
    [{ text: "b", power: "new" }, "=", short(b[0]), "−", short(rate), "×", colored(inside(errorOf(1, 0)), gradient), "=", short(newB[0])],
  ].map((formula, i) => createFormula(group, formula, { size: UPDATE.size, y: UPDATE.y[i] }));
  const move = updates[0][1][0].position.x - updates[1][1][0].position.x;  // both lines have their = below each other
  for (const mesh of updates[1].flat()) mesh.position.x += move;
  const [oldWeight, newWeight] = [w, newW].map((value) => createWeightNumber(network, way, short(value[0][0]), 0.5));
  const [oldBias, newBias] = [b, newB].map((value) => createBiasNumber(network, after, short(value[0])));

  const tl = createTimeline();
  const lights = createLights(network, 9, gradient), [inputLight] = createLights(network, 1, input);
  const ownOf = (items) => items.map(({ own }) => own), arrowsOf = (ways) => ways.map(({ meshes }) => meshes), waysOf = (i) => second.map(({ connections }) => connections[i]);
  const setError = (l, i, at) => {
    const neuron = layers[l][i];
    if (errorOf(l, i)) mark(tl, neuron, at);
    else flash(tl, neuron.circle, at);
    addParts(tl, parts, errors[l][i], at);
    neuron.own.push(errors[l][i]);
  };

  /** The last number of a formula flies into the circle of its neuron. */
  const returnError = (formula, l, i, at) => {
    const end = fly(tl, formula.at(-1), errors[l][i], at, { show: false });
    setError(l, i, end);
    return end;
  };

  // 1. The outputs make room for the errors
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  for (const mesh of outputs.flat()) {
    tl.to(mesh.position, { y: `+=${TWO.up}`, duration: 0.5 }, 0.4);
    tl.to(mesh.scale, { x: `*=${TWO.small}`, y: `*=${TWO.small}`, duration: 0.5 }, 0.4);
  }
  let at = 1.3;

  // 2. The error of the output neuron
  focusOn(tl, parts, [last.own, toOutput.meshes, lossParts], at);
  at += 0.7;
  showAll(tl, lastLine.slice(0, 6), at);
  at += 1.2;
  sendLight(tl, lights[0], fromLoss, at);
  at += LIGHT_TIME;
  showAll(tl, lastLine[6], at);
  at += 0.5;
  sendLight(tl, lights[0], back(toOutput), at);
  at += LIGHT_TIME;
  flash(tl, last.circle, at);
  showAll(tl, lastLine.slice(7, 9), at);
  at += 1;
  showAll(tl, lastLine.slice(9), at);
  at = returnError(lastLine, 2, 0, at + 0.7) + 1.6;

  // 3. One neuron of the layer before it, and then the others
  const toLast = last.connections, number = createWeightNumber(network, toLast[0], short(now.layers[2].w[0][0]), 0.5);
  showAll(tl, lastLine, at, 0);
  changeTitle(tl, title, hiddenTitle, at);
  focusOn(tl, parts, [last.own, after.own, toLast[0].meshes], at);
  recolor(tl, toLast[0].meshes, gradient, at + 0.4);
  showAll(tl, number, at + 0.6);
  at += 1.6;
  sendLight(tl, lights[0], back(toLast[0]), at);
  showAll(tl, secondLine.slice(0, 2), at);
  showAll(tl, secondLine[3], at + 0.9);
  at = flyAll(tl, [[errors[2][0], secondLine[2]], [number, secondLine[4]]], at + 0.3) + 0.4;
  showAll(tl, secondLine.slice(5, 7), at);
  at += 1.2;
  showAll(tl, secondLine.slice(7), at);
  at = returnError(secondLine, 1, 0, at + 0.7) + 1.4;
  showAll(tl, [secondLine, number], at, 0);
  recolor(tl, toLast[0].meshes, ARROW_COLOR, at);
  focusOn(tl, parts, [last.own, ownOf(second), arrowsOf(toLast)], at);
  at += 0.7;
  toLast.slice(1).forEach((one, i) => sendLight(tl, lights[i], back(one), at));
  at += LIGHT_TIME;
  for (const i of [1, 2]) setError(1, i, at);
  at += 1.8;

  // 4. A neuron of the first hidden layer adds up three errors, and then the others
  const ways = waysOf(0), numbers = ways.map((one, k) => createWeightNumber(network, one, short(now.layers[1].w[k][0]), k ? 0.7 : 0.6));
  focusOn(tl, parts, [ownOf(second), before.own, arrowsOf(ways)], at);
  recolor(tl, arrowsOf(ways), gradient, at + 0.2);
  showAll(tl, numbers, at + 0.5);
  at += 1.6;
  showAll(tl, firstLine.slice(0, 3), at);
  ways.forEach((one, k) => {
    sendLight(tl, lights[k], back(one), at);
    flash(tl, before.circle, at + LIGHT_TIME);
    const place = 3 + 4 * k;  // of this error in the formula
    showAll(tl, [k ? firstLine[place - 1] : [], firstLine[place + 1]], at + 0.7);
    at = flyAll(tl, [[errors[1][k], firstLine[place]], [numbers[k], firstLine[place + 2]]], at + 0.2) + 0.3;
  });
  showAll(tl, firstLine[14], at);
  at += 0.6;
  showAll(tl, firstLine.slice(15, 17), at);
  at += 1.2;
  showAll(tl, firstLine.slice(17), at);
  at = returnError(firstLine, 0, 0, at + 0.7) + 1.6;
  showAll(tl, [firstLine, numbers], at, 0);
  recolor(tl, arrowsOf(ways), ARROW_COLOR, at);
  focusOn(tl, parts, [ownOf(second), ownOf(first), arrowsOf(second.flatMap(({ connections }) => connections))], at);
  at += 0.7;
  [...waysOf(1), ...waysOf(2)].forEach((one, i) => sendLight(tl, lights[i], back(one), at));
  at += LIGHT_TIME;
  for (const i of [1, 2]) setError(0, i, at);
  at += 2.4;

  // 5. The update of one weight: the error of the neuron after it, and the output of the neuron before it
  changeTitle(tl, hiddenTitle, updateTitle, at);
  focusOn(tl, parts, [before.own, after.own, way.meshes], at);
  showAll(tl, [oldWeight, oldBias], at + 0.6);
  at += 1.5;
  const middle = { x: (way.from.x + way.to.x) / 2, y: (way.from.y + way.to.y) / 2 };
  showAll(tl, updates[0].slice(0, 2), at);
  at = fly(tl, oldWeight, updates[0][2], at + 0.2);
  showAll(tl, updates[0].slice(3, 5), at);
  at += 0.6;
  sendLight(tl, lights[0], { from: way.to, to: middle }, at);
  showAll(tl, updates[0][5], at + 0.6);
  fly(tl, errors[1][0], updates[0][6], at + 0.2);
  at += LIGHT_TIME + 0.4;
  sendLight(tl, inputLight, { from: way.from, to: middle }, at);
  showAll(tl, updates[0][7], at + 0.6);
  fly(tl, outputs[0][0], updates[0][8], at + 0.2);
  at += LIGHT_TIME + 0.3;
  /** The new number flies to the place of the old one. */
  const change = (oldNumber, newNumber, line, from) => {
    showAll(tl, line.slice(from), at);
    at = fly(tl, line.at(-1), newNumber, at + 0.6, { show: false }) - 0.25;
    showAll(tl, oldNumber, at, 0);
    showAll(tl, newNumber, at + 0.25);
    highlight(tl, newNumber, at + 0.25);
    at += 1.6;
  };
  changeWeight(tl, way, at + 1.2);
  change(oldWeight, newWeight, updates[0], 9);
  showAll(tl, updates[1].slice(0, 2), at);
  at = fly(tl, oldBias, updates[1][2], at + 0.2);
  showAll(tl, updates[1].slice(3, 6), at);
  at = fly(tl, errors[1][0], updates[1][6], at + 0.2) + 0.4;
  change(oldBias, newBias, updates[1], 7);
  at += 0.6;

  // 6. All of them. The errors are used
  changeTitle(tl, updateTitle, allTitle, at);
  showAll(tl, [newWeight, newBias], at, 0);
  focusOn(tl, parts, null, at);
  at += 1.2;
  recolor(tl, layers.flat().map(borderOf), BORDER_COLOR, at + 0.8, 0.5);
  for (const { connections, bias } of layers.flat()) {
    for (const one of connections) changeWeight(tl, one, at);
    highlight(tl, bias.name, at);
  }
  removeParts(tl, parts, errors, at + 0.8);
  for (const mesh of outputs.flat()) {
    tl.to(mesh.position, { y: `-=${TWO.up}`, duration: 0.5 }, at + 1);
    tl.to(mesh.scale, { x: `*=${1 / TWO.small}`, y: `*=${1 / TWO.small}`, duration: 0.5 }, at + 1);
  }
  at += 1.6;

  world.networkNumberUpdate = { group, title: allTitle, formulas: updates };
  hold(tl, at - tl.duration() + 2.5);
  return tl;
}
