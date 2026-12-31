// Scene 80: the forward pass of the small deep network. One neuron is shown alone first: its inputs times its weights and its bias make the sum,
// and f makes the output from it. All other neurons do the same, one layer after the other.
//
// Uses:  smallNetwork
// Adds:  networkForward  { group, title, formula }, title: the texts at the top.
//        The network is smaller and higher after this scene, and the names of its layers are off.
import * as THREE from "three";
import { flyAll, spot } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { ARROW_COLOR, BORDER_COLOR, createLights, focusOn, recolor } from "../lib/focus.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, PART_COLORS, showAll } from "../lib/training.js";
import { flash, LIGHT_TIME, sendLight } from "./69-single-neuron.js";

const SMALL = { scale: 0.82, y: 0.52 };  // the network, to make room for the formulas
const FORMULA = { size: 0.72, y: -3.25 };

export function networkForwardScene(world) {
  const { network, title: oldTitle, inputs, layers, toOutput, names, parts } = world.smallNetwork;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Forward", "each neuron does the same calculation");
  const allTitle = createTitle(group, "Forward", "the outputs of one layer are the inputs of the next one");
  const formula = createFormula(group, ["output", "=", "f(", { text: "inputs", color: PART_COLORS.input }, "×", "weights", "+", "b", ")"], FORMULA);

  const tl = createTimeline();
  const lights = createLights(network, 9), biasLights = createLights(network, 3);

  // 1. The network makes room, and one neuron is in focus
  showAll(tl, names, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  tl.to(network.scale, { x: SMALL.scale, y: SMALL.scale, duration: 0.9 }, 0.2);
  tl.to(network.position, { y: SMALL.y, duration: 0.9 }, 0.2);
  let at = 1.5;
  const [neuron] = layers[0], ways = neuron.connections, arrows = ways.map(({ meshes }) => meshes);
  focusOn(tl, parts, [neuron.own, arrows, inputs.map(({ own }) => own)], at);
  recolor(tl, arrows, BORDER_COLOR, at);
  at += 1.2;

  // 2. Its calculation. When the numbers are at the neuron, the words fly from their places into the formula
  ways.forEach((way, i) => sendLight(tl, lights[i], way, at));
  at += LIGHT_TIME;
  flash(tl, neuron.circle, at);
  const middles = ways.map(({ from, to }) => spot(network, { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 }));
  showAll(tl, formula[4], at + 0.6);
  at = flyAll(tl, [...inputs.map(({ place }) => [spot(network, place), formula[3]]), ...middles.map((middle) => [middle, formula[5]])], at) + 0.6;
  sendLight(tl, biasLights[0], neuron.toBias, at, LIGHT_TIME / 2);
  at += LIGHT_TIME / 2;
  flash(tl, neuron.circle, at);
  showAll(tl, formula[6], at + 0.4);
  at = flyAll(tl, [[neuron.bias.name, formula[7]]], at) + 0.6;
  flash(tl, neuron.circle, at);
  showAll(tl, [formula[2], formula[8]], at);
  at += 1;

  // 3. The output goes to all neurons of the next layer
  const next = layers[1].map(({ connections }) => connections[0]), nextArrows = next.map(({ meshes }) => meshes);
  showAll(tl, nextArrows, at);
  recolor(tl, nextArrows, BORDER_COLOR, at);
  at += 0.4;
  next.forEach((way, i) => sendLight(tl, lights[i], way, at));
  showAll(tl, formula[1], at + 0.6);
  flyAll(tl, [[spot(network, neuron.place), formula[0]]], at);
  at += LIGHT_TIME + 1;

  // 4. The whole network
  focusOn(tl, parts, null, at);
  recolor(tl, [arrows, nextArrows], ARROW_COLOR, at);
  changeTitle(tl, title, allTitle, at);
  at += 1.4;
  for (const neurons of layers) {
    neurons.flatMap(({ connections }) => connections).forEach((way, i) => sendLight(tl, lights[i], way, at));
    neurons.forEach(({ toBias }, i) => sendLight(tl, biasLights[i], toBias, at + LIGHT_TIME / 2, LIGHT_TIME / 2));
    at += LIGHT_TIME;
    for (const { circle } of neurons) flash(tl, circle, at);
    at += 0.5;
  }
  sendLight(tl, lights[0], toOutput, at);
  at += LIGHT_TIME;

  world.networkForward = { group, title: allTitle, formula };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
