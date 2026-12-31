// Scene 71: the loss. The right answer t stands below the output y of the neuron. The loss E tells how far y is from t: it is 0 when
// both are the same, and it grows with the square of the difference.
//
// Uses:  singleNeuron, forward
// Adds:  loss  { group, title, formula, way, target, lossLetter }, title: the texts at the top. way: { from, to }, from E back to y, for a light.
//        target, lossLetter: the meshes of t and E, which are in the group of the neuron.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { fly, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, PART_COLORS, showAll } from "../lib/training.js";
import { LETTER, NAME } from "./69-single-neuron.js";

export const TARGET = { down: 1.9, nameDown: 0.62 };  // below y
export const LINK = { from: 0.5, to: 1.5, width: 0.05, nameX: 0.42 };
const FORMULA = { size: 0.72, y: -3.45 };

export function lossScene(world) {
  const { group: neuron, output, outputLetter } = world.singleNeuron, { title: oldTitle, formulas } = world.forward;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Loss", "how far is y from the right answer t?");

  const y = output.y - TARGET.down;
  const target = createFormula(neuron, ["t"], { size: LETTER, x: output.x, y });
  const name = createText("Right answer", { size: NAME, color: COLORS.text });
  name.position.set(output.x, y - TARGET.nameDown, 0.02);
  neuron.add(name);
  const loss = createFormula(neuron, [{ text: "E", color: PART_COLORS.loss }], { size: LETTER * 0.85, x: output.x + LINK.nameX, y: output.y - (LINK.from + LINK.to) / 2 });
  const formula = createFormula(group, [
    { text: "E", color: PART_COLORS.loss }, "=", { fraction: [["1"], ["2"]] }, "(", "t", "−", "y", { text: ")", power: "2" },
  ], FORMULA);

  const tl = createTimeline();

  // 1. The formulas leave, and the right answer comes
  showAll(tl, formulas, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  let at = 1.4;
  showAll(tl, [target, name], at);
  at += 1.6;

  // 2. The loss is the difference between both
  growArrow(tl, neuron, { x: output.x, y: output.y - LINK.to }, { x: output.x, y: output.y - LINK.from }, at, { color: PART_COLORS.loss, width: LINK.width, head: null, duration: 0.5 });
  showAll(tl, loss, at + 0.4);
  at += 1.4;
  fly(tl, loss, formula[0], at);
  showAll(tl, formula[1], at + 0.7);
  at += 1.3;
  showAll(tl, [formula[3], formula[5], formula[7]], at);
  at = flyAll(tl, [[target, formula[4]], [outputLetter, formula[6]]], at) + 0.6;
  showAll(tl, formula[2], at);
  at += 0.5;

  world.loss = { group, title, formula, target, lossLetter: loss, way: { from: { x: output.x, y: output.y - LINK.to }, to: { x: output.x, y: output.y - LINK.from } } };
  hold(tl, at - tl.duration() + 4);
  return tl;
}
