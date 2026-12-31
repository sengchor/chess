// Scene 76: the neuron gets real numbers, and does the forward pass of scene 70 and the loss of scene 71 with them. The numbers take the
// places of the letters. The output is still far from the right answer.
//
// Uses:  singleNeuron, loss, update
// Adds:  numbers  { group, title, formulas, state, meshes, passes, inputNumbers }, title: the texts at the top. formulas: the meshes of the line that is still there.
//        inputNumbers: the texts of x1 and x2. state: { w1, w2, b, sum, y, loss }, the numbers at the neuron, for a timeline. meshes: the texts of them. passes: from train()
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { fly, FLY_TIME, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { EXAMPLE, inside, short, train } from "../lib/neuron.js";
import { createState } from "../lib/numbers3d.js";
import { createCounter, createText } from "../lib/shapes.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, PART_COLORS, showAll } from "../lib/training.js";
import { createLight, flash, LETTER, LIGHT_TIME, RADIUS, sendLight } from "./69-single-neuron.js";

const NUMBER = { size: 0.52, weight: 0.56, bias: 0.46 };
const SIDE = { y: 0.25, loss: 0.72 };  // y and the loss are a little to the right, because of the arrow and the line
const FORMULA = { size: 0.62, sum: -3.1, output: -3.95, loss: -3.45 };
export const STEPS = 12;  // of the training in scene 78

export function numberForwardScene(world) {
  const { group: neuron, circles, connections, toSum, toActivation, toOutput, output, inputs, outputLetter, biasLetter, bias } = world.singleNeuron;
  const { target, lossLetter, way: lossWay } = world.loss, { title: oldTitle, formulas: old } = world.update;
  const passes = train(STEPS), first = passes[0], { x, target: answer } = EXAMPLE;

  const group = new THREE.Group();
  group.position.z = 0.4;
  world.scene.add(group);
  const title = createTitle(group, "Forward", "now with numbers"), lossTitle = createTitle(group, "Loss", "how far is y from the right answer?");

  // The numbers at the neuron. Those of the inputs and the right answer never change
  const place = (mesh, { x, y }) => {
    mesh.position.set(x, y, 0.03);
    neuron.add(mesh);
    return mesh;
  };
  const fixed = (value, size, at) => place(createText(short(value), { size, color: COLORS.text, weight: 600 }), at);
  const inputNumbers = inputs.map(({ place: at }, i) => fixed(x[i], LETTER, at)), targetNumber = fixed(answer, NUMBER.size, target[0][0].position);
  const lossMiddle = (lossWay.from.y + lossWay.to.y) / 2, sumPlace = circles.sum[0].mesh.position;
  const counters = Object.fromEntries([
    ["w1", NUMBER.weight, connections[0].middle], ["w2", NUMBER.weight, connections[1].middle], ["b", NUMBER.bias, bias],
    ["sum", NUMBER.size, { x: sumPlace.x, y: sumPlace.y + RADIUS + 0.4 }, PART_COLORS.sum],
    ["y", NUMBER.size, { x: output.x + SIDE.y, y: output.y }], ["loss", NUMBER.size, { x: output.x + SIDE.loss, y: lossMiddle }, PART_COLORS.loss],
  ].map(([name, size, at, color = COLORS.text]) => {
    const counter = createCounter({ size, color, digits: 5, weight: 600 });
    place(counter.mesh, at);
    return [name, counter];
  }));
  const meshes = Object.fromEntries(Object.entries(counters).map(([name, { mesh }]) => [name, mesh]));
  const state = createState({ w1: first.w[0], w2: first.w[1], b: first.b, sum: first.sum, y: first.y, loss: first.loss }, (values) => {
    for (const [name, value] of Object.entries(values)) counters[name].set(short(value));
  });

  const sigma = { text: "Σ", color: PART_COLORS.sum }, sumNumber = { text: short(first.sum), color: PART_COLORS.sum };
  const line = (parts, y) => createFormula(group, parts, { size: FORMULA.size, y });
  const sumLine = line([sigma, "=", inside(x[0]), "·", inside(first.w[0]), "+", inside(x[1]), "·", inside(first.w[1]), "+", inside(first.b), "=", sumNumber], FORMULA.sum);
  const outputLine = line(["y", "=", "tanh(", sumNumber, ")", "=", short(first.y)], FORMULA.output);
  const lossLine = line([
    { text: "E", color: PART_COLORS.loss }, "=", { fraction: [["1"], ["2"]] }, "(", short(answer), "−", inside(first.y), { text: ")", power: "2" }, "=", { text: short(first.loss), color: PART_COLORS.loss },
  ], FORMULA.loss);

  const tl = createTimeline();
  const lights = [0, 1, 2].map(() => createLight(neuron));
  const replace = (letters, numbers, at) => {
    showAll(tl, letters, at, 0);
    showAll(tl, numbers, at + 0.25);
  };

  // 1. Numbers take the places of the letters. What the neuron calculates is not known yet
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  showAll(tl, [outputLetter, lossLetter], 0.2, 0);
  let at = 1.2;
  inputs.forEach(({ name }, i) => replace(name, inputNumbers[i], at + 0.3 * i));
  at += 1.1;
  connections.forEach(({ name }, i) => replace(name, meshes[`w${i + 1}`], at + 0.3 * i));
  at += 1.1;
  replace(biasLetter, meshes.b, at);
  at += 0.9;
  replace(target, targetNumber, at);
  at += 1.6;

  // 2. The sum. When a number is at the sum, it flies into the formula with its weight
  showAll(tl, sumLine.slice(0, 2), at);
  at += 0.4;
  [
    [[sumLine[3]], [[inputNumbers[0], sumLine[2]], [meshes.w1, sumLine[4]]], connections[0]],
    [[sumLine[5], sumLine[7]], [[inputNumbers[1], sumLine[6]], [meshes.w2, sumLine[8]]], connections[1]], [[sumLine[9]], [[meshes.b, sumLine[10]]], toSum],
  ].forEach(([signs, numbers, way], i) => {
    sendLight(tl, lights[i], way, at);
    at += LIGHT_TIME;
    flash(tl, circles.sum, at);
    showAll(tl, signs, at + 0.4);
    at = flyAll(tl, numbers, at) + 0.3;
  });
  at += 0.3;
  showAll(tl, sumLine.slice(11), at);
  at = fly(tl, sumLine[12], meshes.sum, at + 0.6) + 0.8;

  // 3. The output
  showAll(tl, outputLine.slice(0, 2), at);
  sendLight(tl, lights[0], toActivation, at);
  at += LIGHT_TIME;
  flash(tl, circles.activation, at);
  showAll(tl, [outputLine[2], outputLine[4]], at);
  at = fly(tl, sumLine[12], outputLine[3], at) + 0.5;
  showAll(tl, outputLine.slice(5), at);
  at += 0.6;
  sendLight(tl, lights[0], toOutput, at);
  at = fly(tl, outputLine[6], meshes.y, at + LIGHT_TIME - FLY_TIME) + 2;

  // 4. The loss
  showAll(tl, [sumLine, outputLine], at, 0);
  changeTitle(tl, title, lossTitle, at);
  at += 1.2;
  showAll(tl, [lossLine.slice(0, 4), lossLine[5], lossLine[7]], at);
  at = flyAll(tl, [[targetNumber, lossLine[4]], [meshes.y, lossLine[6]]], at + 0.4) + 0.7;
  showAll(tl, lossLine.slice(8), at);
  at = fly(tl, lossLine[9], meshes.loss, at + 0.6) + 0.3;

  world.numbers = { group, title: lossTitle, formulas: lossLine, state, meshes, passes, inputNumbers };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
