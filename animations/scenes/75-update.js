// Scene 75: the update. Each weight and the bias take a small step against their gradient of scene 74, so that the loss gets smaller. The learning
// rate η is the size of this step.
//
// Uses:  singleNeuron, backward
// Adds:  update  { group, title, formulas }, title: the texts at the top. formulas: the meshes of both, for the weights and the bias
import * as THREE from "three";
import { fly, flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, derivative, highlight, PART_COLORS, showAll, WEIGHT } from "../lib/training.js";

const FORMULA = { size: 0.72, y: -3.45, x: [-3.3, 3.3] };

export function updateScene(world) {
  const { connections, biasLetter } = world.singleNeuron, { title: oldTitle, formulas: old } = world.backward;

  const group = new THREE.Group();
  group.position.z = 0.4;
  world.scene.add(group);
  const title = createTitle(group, "Update", "η is the learning rate: the size of each step");

  const { gradient } = PART_COLORS;
  const formulas = [WEIGHT, { text: "b" }].map((letter, i) => createFormula(group, [
    { ...letter, power: "new" }, "=", letter, "−", "η", derivative("E", letter, gradient),
  ], { size: FORMULA.size, x: FORMULA.x[i], y: FORMULA.y }));

  const tl = createTimeline();

  // 1. The new formulas take the place of the old ones. The gradient of the weights stays and flies to its new place
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  fly(tl, old[0][0], formulas[0][5], 0);
  let at = 1.4;
  /** letters: the ones at the neuron that fly into the formula. */
  const write = (formula, letters, end) => {
    showAll(tl, formula.slice(0, 2), at);
    flyAll(tl, letters.map((letter) => [letter, formula[2]]), at + 0.4);
    showAll(tl, formula.slice(3, end), at + 1.4);
    at += 2.2;
  };

  // 2. First the weights, then the bias
  write(formulas[0], connections.map(({ name }) => name), 5);
  connections.forEach(({ name }, i) => highlight(tl, name, at + 0.35 * i));
  at += 1.8;
  write(formulas[1], [biasLetter], 6);
  highlight(tl, biasLetter, at);
  at += 1;

  world.update = { group, title, formulas };
  hold(tl, at - tl.duration() + 4.5);
  return tl;
}
