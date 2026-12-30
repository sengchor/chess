// Scene 64: the last layer of the value head, a linear layer with only one neuron. It is shown as in scene 62: the 128 numbers go
// to the neuron, each one with its own weight. The sum of all products and the bias goes through tanh, not ReLU. What tanh
// does is in scene 65.
//
// These are nn.Linear(config.value_hidden, 1) in self.value_head and torch.tanh() in forward() of ChessNet in ml/model.py. The
// numbers are those of the trained network (lib/value.js). Most of the 128 numbers are 0 after ReLU, so number 19 of scene 62
// and number 125 are shown.
//
// Uses:  valueFlatten, valueLinear
// Adds:  valueOutput  { group, sum }, sum: the number before the tanh
import * as THREE from "three";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { FULL } from "../lib/linear.js";
import { runValueOutput, valueOutput } from "../lib/value.js";
import { LIST_X, MOVE_TIME, showNeurons } from "./62-value-neuron.js";
import { RELU_X } from "./63-value-linear.js";

const SHOWN = [0, 19, 125];
const FULL_WEIGHT = 0.12;  // the weights are smaller than those of the first layer

export function valueOutputScene(world) {
  const { group: before, numbers, column, title } = world.valueLinear;

  const group = new THREE.Group();
  world.scene.add(group);

  const tl = createTimeline();

  // 1. Only the 128 numbers after ReLU stay. They go to the left
  const kept = new Set([column, ...title]);
  for (const old of [before, world.valueFlatten.group]) old.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.4;
  tl.to(column.position, { x: LIST_X - RELU_X, duration: MOVE_TIME }, at);  // its rows are at RELU_X
  tl.to(title.map(({ position }) => position), { x: LIST_X, duration: MOVE_TIME }, at);
  at += MOVE_TIME + 0.4;

  // 2. The neuron
  at = showNeurons(tl, group, at, {
    inputs: numbers, brightest: FULL.hidden / 2, shown: SHOWN, layer: valueOutput, full: FULL_WEIGHT,
    neurons: [{ n: 0, title: "Only one neuron" }],
    activation: { name: "tanh", run: Math.tanh, formula: (sum) => `tanh(${sum})`, brightest: 1 },
  });

  world.valueOutput = { group, sum: runValueOutput(numbers) };
  tl.to({}, { duration: 0.01 }, at);
  hold(tl, 3);
  return tl;
}
