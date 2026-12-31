// Scene 77: the way back of scene 74 and the update of scene 75, with the numbers of scene 76. All gradients have the part (y − t)(1 − y²), so it
// is calculated once. A gradient below 0 makes its weight larger, and one above 0 makes it smaller.
//
// Uses:  singleNeuron, loss, numbers
// Adds:  numberUpdate  { group, title, formulas }, title: the texts at the top. formulas: the meshes of the three updates.
//        The numbers of the weights and the bias are the new ones after this scene, but not those of the sum, the output and the loss
import * as THREE from "three";
import { fly, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { EXAMPLE, inside, short } from "../lib/neuron.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, derivative, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { createLight, flash, LIGHT_TIME, sendLight } from "./69-single-neuron.js";

const SHARED = { size: 0.56, y: -2.85 };
const GRADIENTS = { size: 0.52, y: -3.95, x: [-4.9, 0.8, 5.55] };
const UPDATES = { size: 0.54, y: -2.9, step: 0.66 };

export function numberBackwardScene(world) {
  const { group: neuron, circles, connections, toSum, toActivation, toOutput } = world.singleNeuron, { way: fromLoss } = world.loss;
  const { title: oldTitle, formulas: old, state, meshes, passes, inputNumbers } = world.numbers;
  const [now, next] = passes, { x, rate } = EXAMPLE;

  const group = new THREE.Group();
  group.position.z = 0.4;
  world.scene.add(group);
  const title = createTitle(group, "Backward", "which way does each number have to change?"), updateTitle = createTitle(group, "Update", `learning rate η = ${rate}`);

  const { loss, tanh, input, gradient } = PART_COLORS;
  const shared = createFormula(group, [
    { text: "(y − t)", color: loss }, "·", { text: "(1 −", color: tanh }, { text: " y", power: "2", color: tanh }, { text: ")", color: tanh },
    "=", { text: short(now.error), color: loss }, "·", { text: short(now.slope), color: tanh }, "=", short(now.delta),
  ], SHARED);
  /** The two weights and the bias. key: its number in `state`. */
  const items = [
    ...connections.map((way, i) => ({ key: `w${i + 1}`, letter: { text: "w", index: `${i + 1}` }, way, input: x[i], old: now.w[i], gradient: now.gradients.w[i], new: next.w[i] })),
    { key: "b", letter: { text: "b" }, way: toSum, old: now.b, gradient: now.gradients.b, new: next.b },
  ];
  const gradients = items.map((item, i) => createFormula(group, [
    derivative("E", item.letter, gradient), "=", ...(item.input === undefined ? [] : [short(now.delta), "·", { text: inside(item.input), color: input }, "="]), { text: short(item.gradient), color: gradient },
  ], { size: GRADIENTS.size, x: GRADIENTS.x[i], y: GRADIENTS.y }));
  const updates = items.map((item, i) => createFormula(group, [
    { ...item.letter, power: "new" }, "=", short(item.old), "−", short(rate), "·", { text: inside(item.gradient), color: gradient }, "=", short(item.new),
  ], { size: UPDATES.size, y: UPDATES.y - i * UPDATES.step }));
  // The three lines have their first = below each other
  for (const line of updates) {
    const move = updates[0][1][0].position.x - line[1][0].position.x;
    for (const mesh of line.flat()) mesh.position.x += move;
  }

  const tl = createTimeline();
  const lights = [0, 1, 2].map(() => createLight(neuron, gradient));

  // 1. The part that all gradients have. Each number comes when the light was there
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  let at = 1.2;
  showAll(tl, shared.slice(0, 6), at);
  at += 1.4;
  sendLight(tl, lights[0], fromLoss, at);
  at += LIGHT_TIME;
  showAll(tl, shared[6], at);
  at += 0.7;
  sendLight(tl, lights[0], back(toOutput), at);
  at += LIGHT_TIME;
  flash(tl, circles.activation, at);
  showAll(tl, shared.slice(7, 9), at);
  at += 0.8;
  showAll(tl, shared.slice(9), at);
  at += 0.8;
  sendLight(tl, lights[0], back(toActivation), at);
  at += LIGHT_TIME;
  flash(tl, circles.sum, at);
  at += 0.4;

  // 2. The gradients, one after the other. The shared part and the input fly into each of them
  items.forEach(({ way }, i) => {
    sendLight(tl, lights[i], back(way), at);
    at += LIGHT_TIME;
    const line = gradients[i];
    showAll(tl, line.slice(0, 2), at);
    if (i < inputNumbers.length) {
      showAll(tl, line[3], at + 0.5);
      at = flyAll(tl, [[shared[10], line[2]], [inputNumbers[i], line[4]]], at + 0.2) + 0.4;
      showAll(tl, line.slice(5), at);
      at += 0.9;
    } else at = fly(tl, shared[10], line[2], at + 0.2) + 0.6;
  });
  at += 1.8;

  // 3. The update. The gradients fly to their new places, and the old numbers come from the neuron. The new ones fly back to it
  showAll(tl, [shared, gradients], at, 0);
  changeTitle(tl, title, updateTitle, at);
  items.forEach((_, i) => fly(tl, gradients[i].at(-1), updates[i][6], at, { time: 1 }));
  at += 1.6;
  items.forEach((item, i) => {
    const line = updates[i];
    showAll(tl, line.slice(0, 2), at);
    at = fly(tl, meshes[item.key], line[2], at + 0.2);
    showAll(tl, line.slice(3, 6), at);
    at += 0.8;
    showAll(tl, line.slice(7), at);
    at = fly(tl, line[8], meshes[item.key], at + 0.6, { show: false, result: true });
    tl.set(state, { [item.key]: item.new }, at);
    highlight(tl, meshes[item.key], at + 0.3);
    at += 1.2;
  });

  world.numberUpdate = { group, title: updateTitle, formulas: updates };
  hold(tl, at - tl.duration() + 3);
  return tl;
}
