// Scene 81: the backward pass of the small deep network. Each neuron gets its own error. That of the output neuron comes from the loss, as for the
// single neuron. A hidden neuron has no right answer, so it takes the errors of the neurons after it, each one times the weight between them.
// f' is the slope of the activation function. A neuron with an error has an orange border.
//
// Uses:  smallNetwork, networkForward
// Adds:  networkBackward  { group, title, formula, target, lossLetter, lossMeshes, fromLoss }, title: the texts at the top. target, lossLetter: the meshes of t
//        and E, lossMeshes: "Right answer" and the red line, fromLoss: the way from t to y, for a light. The borders are still orange after this scene.
//        The right answer and the loss are now in the parts of smallNetwork
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { fly, flyAll, spot } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { ARROW_COLOR, createLights, focusOn, mark, recolor } from "../lib/focus.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { flash, LETTER, LIGHT_TIME, NAME, sendLight } from "./69-single-neuron.js";
import { LINK, TARGET } from "./71-loss.js";

const FORMULA = { size: 0.72, y: -3.25 };

export function networkBackwardScene(world) {
  const { network, layers, toOutput, output, parts } = world.smallNetwork, { title: oldTitle, formula: oldFormula } = world.networkForward;
  const [first, second, [last]] = layers, { x, y } = output.position;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Backward", "the error of the output neuron comes from the loss");
  const hiddenTitle = createTitle(group, "Backward", "the error of a hidden neuron comes from the next layer");

  // The right answer and the loss, as in scene 71
  const target = createFormula(network, ["t"], { size: LETTER, x, y: y - TARGET.down });
  const name = createText("Right answer", { size: NAME, color: COLORS.text });
  name.position.set(x, y - TARGET.down - TARGET.nameDown, 0.02);
  network.add(name);
  const loss = createFormula(network, [{ text: "E", color: PART_COLORS.loss }], { size: LETTER * 0.85, x: x + LINK.nameX, y: y - (LINK.from + LINK.to) / 2 });
  const fromLoss = { from: { x, y: y - LINK.to }, to: { x, y: y - LINK.from } };

  const error = { text: "error", color: PART_COLORS.gradient }, slope = { text: "f'", color: PART_COLORS.tanh };
  const lastFormula = createFormula(group, [error, "=", { text: "(y − t)", color: PART_COLORS.loss }, "×", slope], FORMULA);
  const formula = createFormula(group, [error, "=", "sum of (", { text: "next error", color: PART_COLORS.gradient }, "×", "weight", ")", "×", slope], FORMULA);

  const tl = createTimeline();
  const lights = createLights(network, 9, PART_COLORS.gradient);

  const middleOf = ({ from, to }) => spot(network, { x: (from.x + to.x) / 2, y: (from.y + to.y) / 2 }), errorOf = ({ place }) => spot(network, place);
  const slopeOf = ({ signs: [, line] }) => spot(network, line.position);  // the curve of the activation function

  // 1. The right answer
  showAll(tl, oldFormula, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  let at = 1.2;
  showAll(tl, [target, name], at);
  const link = growArrow(tl, network, fromLoss.from, fromLoss.to, at + 0.6, { color: PART_COLORS.loss, width: LINK.width, head: null, duration: 0.5 });
  showAll(tl, loss, at + 1);
  at += 2;

  // 2. The error of the output neuron
  focusOn(tl, parts, [last.own, toOutput.meshes, output], at);
  at += 0.7;
  sendLight(tl, lights[0], fromLoss, at);
  at += LIGHT_TIME;
  at = fly(tl, loss, lastFormula[2], at) + 0.3;
  sendLight(tl, lights[0], back(toOutput), at);
  at += LIGHT_TIME;
  flash(tl, last.circle, at);
  showAll(tl, lastFormula[3], at + 0.4);
  at = fly(tl, slopeOf(last), lastFormula[4], at) + 0.5;
  mark(tl, last, at);
  showAll(tl, lastFormula.slice(0, 2), at);
  at += 2.8;

  // 3. One hidden neuron of the layer before it. Only one error comes to it, because there is only one output neuron
  parts.push(...[target, name, loss, link].flat(Infinity).map((mesh) => ({ mesh, opacity: 1 })));  // from here on, the loss is not in focus
  const one = second[0], [toLast] = last.connections;
  showAll(tl, lastFormula, at, 0);
  changeTitle(tl, title, hiddenTitle, at);
  focusOn(tl, parts, [last.own, one.own, toLast.meshes], at);
  recolor(tl, toLast.meshes, PART_COLORS.gradient, at + 0.4);
  at += 1.4;
  sendLight(tl, lights[0], back(toLast), at);
  flash(tl, one.circle, at + LIGHT_TIME);
  showAll(tl, formula[4], at + 0.9);
  at = flyAll(tl, [[errorOf(last), formula[3]], [middleOf(toLast), formula[5]]], at + 0.3) + 0.6;
  showAll(tl, [formula[2], formula[6]], at);
  at += 0.8;
  showAll(tl, formula[7], at);
  at = fly(tl, slopeOf(one), formula[8], at) + 0.5;
  mark(tl, one, at);
  showAll(tl, formula.slice(0, 2), at);
  at += 2.6;

  // 4. The rest of this layer
  const others = second.slice(1);
  recolor(tl, toLast.meshes, ARROW_COLOR, at);
  focusOn(tl, parts, [last.own, second.map(({ own }) => own), last.connections.map(({ meshes }) => meshes)], at);
  at += 0.6;
  others.forEach((_, i) => sendLight(tl, lights[i], back(last.connections[i + 1]), at));
  at += LIGHT_TIME;
  for (const neuron of others) mark(tl, neuron, at);
  at += 1.3;

  // 5. A neuron of the first hidden layer gets the errors of three neurons, and adds them up
  const waysOf = (i) => second.map(({ connections }) => connections[i]), ways = waysOf(0), arrows = ways.map(({ meshes }) => meshes);
  focusOn(tl, parts, [second.map(({ own }) => own), first[0].own, arrows], at);
  recolor(tl, arrows, PART_COLORS.gradient, at + 0.2);
  at += 1;
  ways.forEach((way, i) => sendLight(tl, lights[i], back(way), at));
  showAll(tl, [formula[3], formula[5]], at, 0);  // they come again, now from three neurons
  flyAll(tl, [...second.map((neuron) => [errorOf(neuron), formula[3]]), ...ways.map((way) => [middleOf(way), formula[5]])], at);
  at += LIGHT_TIME;
  mark(tl, first[0], at);
  highlight(tl, [formula[2], formula[6]].flat(), at);
  at += 2;

  // 6. All others
  focusOn(tl, parts, null, at);
  recolor(tl, arrows, ARROW_COLOR, at);
  at += 0.7;
  [...waysOf(1), ...waysOf(2)].forEach((way, i) => sendLight(tl, lights[i], back(way), at));
  at += LIGHT_TIME;
  for (const neuron of first.slice(1)) mark(tl, neuron, at);
  at += 0.6;

  world.networkBackward = { group, title: hiddenTitle, formula, target, lossLetter: loss, lossMeshes: [name, ...link], fromLoss };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
