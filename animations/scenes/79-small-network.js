// Scene 79: a small deep neural network. It is made of neurons like the one of scene 69: 2 inputs, 2 hidden layers with 3 neurons each, and
// 1 output. Each neuron adds up all numbers of the layer before it with their weights and its own bias, and then uses its activation
// function: ReLU in the hidden layers and tanh at the output. Both steps are now in one circle.
//
// Uses:  singleNeuron, numberTraining
// Adds:  smallNetwork  { group, network, title, inputs, layers, toOutput, output, names, parts }, network: the group of all but the title,
//        title: the texts at the top. inputs: { place, circle, own } for each one. layers: the neurons of each layer, the last one has only the
//        output neuron. A neuron is { place, circle, connections, toBias, own }, connections: the arrows { from, to, meshes } from each neuron before
//        it, toBias: that of its bias, own: all meshes of the neuron and its bias. toOutput: the arrow to y. output: the mesh of y.
//        names: the texts below the layers. parts: { mesh, opacity } of all but the names, for focusOn().
//        The single neuron is off after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { createFormula } from "../lib/formula.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { changeTitle, createTitle, showAll } from "../lib/training.js";
import { createLight, createStroke, drawCircle, flash, LETTER, LIGHT_TIME, sendLight, sigmaPoints, tanhPoints } from "./69-single-neuron.js";

const RADIUS = 0.64, GAP = 0.08;
const ROWS = { y: 0.25, step: 2.2 };  // y: the middle of all layers
const INPUTS = { x: -6.6, count: 2 };
const LAYERS = [
  { x: -2.9, count: 3, tint: GROUP_COLORS.green, activation: "ReLU", name: "Hidden layer 1" },
  { x: 0.9, count: 3, tint: GROUP_COLORS.green, activation: "ReLU", name: "Hidden layer 2" },
  { x: 4.5, count: 1, tint: GROUP_COLORS.purple, activation: "tanh", name: "Output layer" },
];
const OUTPUT = { x: 6.95, gap: 0.4 };
const INSIDE = { x: 0.275, scale: 0.47, width: 0.042, divider: 0.02 };  // the sum at the left and the activation function at the right
const BIAS = { down: 1.14, radius: 0.21, size: 0.34 };
const ARROW = { color: COLORS.mutedText, width: 0.025, head: { length: 0.16, width: 0.16 }, duration: 0.6 };
const NAME = { size: 0.4, y: -3.72, activation: -4.18 };

const reluPoints = (scale) => [[-0.45, -0.24], [0, -0.24], [0.42, 0.32]].map(([x, y]) => new THREE.Vector2(x * scale, y * scale));
const rowsOf = ({ x, count }) => Array.from({ length: count }, (_, i) => ({ x, y: ROWS.y + ((count - 1) / 2 - i) * ROWS.step }));

/** The arrow from one circle to another one, from border to border. */
function wayBetween(from, to) {
  const length = Math.hypot(to.x - from.x, to.y - from.y), away = (RADIUS + GAP) / length;
  const at = (t) => ({ x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t });
  return { from: at(away), to: at(1 - away) };
}

export function smallNetworkScene(world) {
  const { group: neuron } = world.singleNeuron, { group: graph, title: oldTitle } = world.numberTraining;

  const group = new THREE.Group(), network = new THREE.Group();
  group.add(network);
  world.scene.add(group);
  const add = (mesh, x, y, z = 0.02) => {
    mesh.position.set(x, y, z);
    network.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, color = COLORS.text) => add(createText(value, { size, color }), x, y);
  const title = createTitle(group, "A small deep neural network", "2 inputs, 2 hidden layers with 3 neurons, 1 output");

  const inputs = rowsOf(INPUTS).map((place, i) => ({
    place, circle: drawCircle(network, place, RADIUS), name: createFormula(network, [{ text: "x", index: `${i + 1}` }], { size: LETTER * 0.9, ...place }).flat(),
  }));
  let before = inputs;
  const layers = LAYERS.map((layer) => {
    const neurons = rowsOf(layer).map((place) => {
      const { x, y } = place, points = layer.activation === "tanh" ? tanhPoints(INSIDE.scale) : reluPoints(INSIDE.scale);
      const circle = drawCircle(network, place, RADIUS, layer.tint), divider = add(createFlat(unitPlane, COLORS.text), x, y);
      divider.scale.set(INSIDE.divider, 2 * RADIUS - 0.04, 1);
      const signs = [[sigmaPoints(INSIDE.scale), -1], [points, 1]].map(([line, side]) => add(createStroke(line, INSIDE.width, COLORS.text), x + side * INSIDE.x, y));
      const biasPlace = { x, y: y - BIAS.down };
      return {
        place, circle, divider, signs, connections: before.map(({ place: from }) => wayBetween(from, place)),
        toBias: { from: { x, y: biasPlace.y + BIAS.radius + 0.03 }, to: { x, y: y - RADIUS - 0.04 } },
        bias: { circle: drawCircle(network, biasPlace, BIAS.radius), name: createFormula(network, ["b"], { size: BIAS.size, ...biasPlace }).flat() },
      };
    });
    before = neurons;
    return neurons;
  });
  const [last] = layers.at(-1), toOutput = { from: { x: last.place.x + RADIUS + GAP, y: ROWS.y }, to: { x: OUTPUT.x - OUTPUT.gap, y: ROWS.y } };
  const [output] = createFormula(network, ["y"], { size: LETTER, x: OUTPUT.x, y: ROWS.y }).flat();
  const inputsName = text("Inputs", NAME.size, INPUTS.x, NAME.y);
  const names = LAYERS.map(({ x, name, activation }) => [text(name, NAME.size, x, NAME.y), text(activation, NAME.size, x, NAME.activation, COLORS.mutedText)]);

  const tl = createTimeline();
  const pop = (circle, at) => { for (const { mesh, opacity } of circle) popIn(tl, mesh, at, opacity); };
  const grow = (way, at, options) => { way.meshes = growArrow(tl, network, way.from, way.to, at, { ...ARROW, ...options }); };

  // 1. The single neuron and its graph leave
  for (const old of [neuron, graph]) old.traverse((mesh) => { if (mesh.material && !oldTitle.includes(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  tl.set([neuron, graph], { visible: false }, 0.6);
  changeTitle(tl, oldTitle, title, 0);
  let at = 1.4;

  // 2. The inputs, and then one layer after the other
  inputs.forEach(({ circle, name }, i) => {
    pop(circle, at + 0.2 * i);
    showAll(tl, name, at + 0.2 * i + 0.1);
  });
  showAll(tl, inputsName, at + 0.5);
  at += 1.5;
  layers.forEach((neurons, l) => {
    neurons.forEach(({ circle, divider, signs, connections, toBias, bias }, i) => {
      const start = at + 0.2 * i;
      pop(circle, start);
      showAll(tl, [divider, signs], start + 0.15);
      connections.forEach((way) => grow(way, start + 0.5));
      pop(bias.circle, at + 1.5 + 0.1 * i);
      showAll(tl, bias.name, at + 1.6 + 0.1 * i);
      grow(toBias, at + 1.7 + 0.1 * i, { head: { length: 0.1, width: 0.12 }, duration: 0.3 });
    });
    showAll(tl, names[l][0], at + 0.6);
    showAll(tl, names[l][1], at + 1);
    at += 3.2;
  });
  grow(toOutput, at - 0.6, { color: COLORS.text });
  showAll(tl, output, at);
  at += 1.8;

  // 3. The numbers go through it, once
  const lights = Array.from({ length: 9 }, () => createLight(network)), biasLights = [0, 1, 2].map(() => createLight(network));
  for (const light of [...lights, ...biasLights]) light.scale.setScalar(0.7);
  for (const neurons of layers) {
    neurons.flatMap(({ connections }) => connections).forEach((way, i) => sendLight(tl, lights[i], way, at));
    neurons.forEach(({ toBias }, i) => sendLight(tl, biasLights[i], toBias, at + LIGHT_TIME / 2, LIGHT_TIME / 2));
    at += LIGHT_TIME;
    for (const { circle } of neurons) flash(tl, circle, at);
    at += 0.45;
  }
  sendLight(tl, lights[0], toOutput, at);
  at += LIGHT_TIME;

  for (const input of inputs) input.own = [...input.circle.map(({ mesh }) => mesh), ...input.name];
  for (const one of layers.flat()) {
    one.own = [...[...one.circle, ...one.bias.circle].map(({ mesh }) => mesh), one.divider, ...one.signs, ...one.bias.name, ...one.toBias.meshes];
  }
  const neurons = layers.flat(), circles = [...inputs, ...neurons, ...neurons.map(({ bias }) => bias)].flatMap(({ circle }) => circle);
  const tints = new Map(circles.map(({ mesh, opacity }) => [mesh, opacity]));  // all other parts have the opacity 1
  const parts = [...[...inputs, ...neurons].flatMap(({ own }) => own), ...neurons.flatMap(({ connections }) => connections).flatMap(({ meshes }) => meshes), ...toOutput.meshes, output]
    .map((mesh) => ({ mesh, opacity: tints.get(mesh) ?? 1 }));
  world.smallNetwork = { group, network, title, inputs, layers, toOutput, output, names: [inputsName, ...names.flat()], parts };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
