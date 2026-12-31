// Scene 74: the way back, with the chain rule of scene 73. How much does the loss change when a weight changes? Three questions one after the other: how the loss
// changes with y, how y changes with the sum, and how the sum changes with the weight. Their product is the answer. A light goes from the loss
// back through the neuron, and each part has its own colour. The bias is the same, but without an input.
//
// Uses:  singleNeuron, loss, tanhSlope, chainRule
// Adds:  backward  { group, title, formulas }, title: the texts at the top. formulas: the meshes of all lines
import * as THREE from "three";
import { fly, flyAll, FLY_TIME } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, derivative, PART_COLORS, showAll, WEIGHT } from "../lib/training.js";
import { createLight, flash, LIGHT_TIME, sendLight } from "./69-single-neuron.js";

const SIZE = 0.54, LINES = [-2.9, -4.06];
const INDEX = { size: 0.36, x: 5.7, opacity: 0.6 };  // what i is

export function backwardScene(world) {
  const { group: neuron, circles, connections, toSum, toActivation, toOutput } = world.singleNeuron, { way: fromLoss } = world.loss;
  const { cover } = world.tanhSlope, { group: chain, title: oldTitle } = world.chainRule;

  const group = new THREE.Group();
  group.position.z = 0.4;  // in front of the cover of scene 72
  world.scene.add(group);
  const title = createTitle(group, "Backward", "chain rule: from the loss back to the weights and the bias");

  const { loss, tanh, input, gradient } = PART_COLORS;
  const slopes = [{ text: "(y − t)", color: loss }, { text: "(1 −", color: tanh }, { text: " y", power: "2", color: tanh }, { text: ")", color: tanh }];
  const weightLine = createFormula(group, [
    derivative("E", WEIGHT, gradient), "=", derivative("E", "y", loss), "·", derivative("y", "Σ", tanh), "·", derivative("Σ", WEIGHT, input),
    "=", ...slopes, { text: "x", index: "i", color: input },
  ], { size: SIZE, y: LINES[0] });
  const biasLine = createFormula(group, [derivative("E", "b", gradient), "=", ...slopes], { size: SIZE, y: LINES[1] });

  const index = createFormula(group, ["i", "=", "1, 2"], { size: INDEX.size, x: INDEX.x, y: LINES[0], weight: 400 });

  const tl = createTimeline();
  const lights = [0, 1].map(() => createLight(neuron, gradient));

  // 1. The neuron comes back
  chain.traverse((mesh) => { if (mesh.material && !oldTitle.includes(mesh)) fade(tl, mesh, 0, 0.3, 0); });
  fade(tl, cover, 0, 0.5, 0.2);
  changeTitle(tl, oldTitle, title, 0);
  let at = 1.6;
  showAll(tl, weightLine.slice(0, 2), at);
  showAll(tl, index, at + 0.3, INDEX.opacity);
  at += 1.2;

  // 2. From the loss to the weights. Each part comes when the light was there
  sendLight(tl, lights[0], fromLoss, at);
  at += LIGHT_TIME;
  showAll(tl, weightLine[2], at);
  at += 0.9;
  sendLight(tl, lights[0], back(toOutput), at);
  at += LIGHT_TIME;
  flash(tl, circles.activation, at);
  showAll(tl, weightLine.slice(3, 5), at);
  at += 0.9;
  sendLight(tl, lights[0], back(toActivation), at);
  at += LIGHT_TIME;
  flash(tl, circles.sum, at);
  at += 0.3;
  connections.forEach((way, i) => sendLight(tl, lights[i], back(way), at));
  at += LIGHT_TIME;
  showAll(tl, weightLine.slice(5, 7), at);
  at += 1.6;

  // 3. What each part is. It comes out of its fraction
  showAll(tl, weightLine[7], at);
  at += 0.3;
  for (const [fraction, slope] of [[weightLine[2], weightLine[8]], [weightLine[4], weightLine.slice(9, 12)], [weightLine[6], weightLine[12]]]) at = fly(tl, fraction, slope, at) + 0.4;
  at += 1.3;

  // 4. The bias
  sendLight(tl, lights[0], back(toSum), at);
  at += LIGHT_TIME;
  showAll(tl, biasLine.slice(0, 2), at);
  flyAll(tl, [[weightLine[8], biasLine[2]], [weightLine.slice(9, 12), biasLine.slice(3)]], at + 0.6);
  at += 1.1 + FLY_TIME;

  world.backward = { group, title, formulas: [weightLine, biasLine, index] };
  hold(tl, at - tl.duration() + 4.5);
  return tl;
}
