// Scene 70: the calculation of the neuron of scene 69. First the whole formula, then its two steps, the forward pass: the weighted
// sum with the bias, and the activation function, which is tanh here.
//
// Uses:  singleNeuron
// Adds:  forward  { group, title, formulas }, title: the texts at the top. formulas: [sum, output], the meshes of each part.
//        The group of the neuron is UP higher after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { fly, FLY_TIME, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { TITLE } from "./52-policy-planes.js";
import { createLight, flash, LIGHT_TIME, NAME, RADIUS, sendLight } from "./69-single-neuron.js";

const UP = 0.65;  // to make room for the formulas
const FORMULA = { size: 0.66, whole: -3.5, sum: -3.1, output: -3.95 };
const SIGMA = { text: "Σ", color: `#${new THREE.Color(GROUP_COLORS.green).getHexString()}` };  // the same in both steps
const PRODUCTS = [{ text: "x", index: "1" }, { text: "w", index: "1" }, "+", { text: "x", index: "2" }, { text: "w", index: "2" }, "+", "b"];

export function forwardScene(world) {
  const { group: neuron, title: oldTitle, names, circles, inputs, connections, biasLetter, toSum, toActivation, toOutput, activation } = world.singleNeuron;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, { weight = 400, parent = group } = {}) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0.02);
    parent.add(mesh);
    return mesh;
  };

  const title = [text("Forward", TITLE.size, 0, PLANES.titleY, { weight: 600 }), text("from the inputs to the output", TITLE.noteSize, 0, PLANES.sizeY)];

  const tanh = text("tanh", NAME, activation.x, activation.y - RADIUS - 0.4, { parent: neuron });

  const line = (parts, y) => createFormula(group, parts, { size: FORMULA.size, y });
  const whole = line(["y", "=", "f(", ...PRODUCTS, ")"], FORMULA.whole);
  const sumLine = line([SIGMA, "=", ...PRODUCTS], FORMULA.sum), outputLine = line(["y", "=", "f(", SIGMA, ")", "=", "tanh(", SIGMA, ")"], FORMULA.output);

  const tl = createTimeline();
  const showAll = (parts, at, opacity = 1) => { for (const mesh of parts.flat()) fade(tl, mesh, opacity, 0.3, at); };
  const lights = [0, 1, 2].map(() => createLight(neuron));

  // 1. The names leave, the neuron makes room, and the whole calculation comes in one line
  showAll(names, 0, 0);
  tl.to(neuron.position, { y: UP, duration: 0.9 }, 0.2);
  for (const mesh of oldTitle) tl.to(mesh.position, { y: mesh.position.y - UP, duration: 0.9 }, 0.2);  // it is in the same group, but stays
  let at = 1.3;
  showAll(whole, at);
  at += 4;

  // 2. Its first step. When a number is at the sum, its letters fly into the formula
  showAll(whole, at, 0);
  showAll(oldTitle, at, 0);
  fade(tl, title[0], 1, 0.3, at + 0.3);
  fade(tl, title[1], 0.5, 0.3, at + 0.5);
  at += 1.4;
  showAll(sumLine.slice(0, 2), at);
  at += 0.6;
  // [the signs, the letters that fly, the way of the number]
  const steps = [
    [[], [[inputs[0].name, sumLine[2]], [connections[0].name, sumLine[3]]], connections[0]],
    [[sumLine[4]], [[inputs[1].name, sumLine[5]], [connections[1].name, sumLine[6]]], connections[1]], [[sumLine[7]], [[biasLetter, sumLine[8]]], toSum],
  ];
  steps.forEach(([signs, letters, way], i) => {
    sendLight(tl, lights[i], way, at);
    at += LIGHT_TIME;
    flash(tl, circles.sum, at);
    showAll(signs, at + 0.4);
    at = flyAll(tl, letters, at) + 0.3;
  });
  at += 0.9;

  // 3. The second step: f is tanh
  showAll(outputLine.slice(0, 2), at);
  showAll([outputLine[2], outputLine[4]], at + 0.4);
  fly(tl, sumLine[0], outputLine[3], at + 0.4);
  sendLight(tl, lights[0], toActivation, at + 0.4);
  at += 0.4 + LIGHT_TIME;
  flash(tl, circles.activation, at);
  showAll([tanh], at);
  showAll([outputLine[5], outputLine[6], outputLine[8]], at + 0.4);
  fly(tl, outputLine[3], outputLine[7], at + 0.4);
  at += 1 + FLY_TIME;
  sendLight(tl, lights[0], toOutput, at);
  at += LIGHT_TIME + 0.2;

  world.forward = { group, title, formulas: [sumLine, outputLine] };
  tl.to({}, { duration: 0.01 }, at);
  hold(tl, 4);
  return tl;
}
