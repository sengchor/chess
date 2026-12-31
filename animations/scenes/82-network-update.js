// Scene 82: the update of the small deep network. A weight is between two neurons: its input comes from the one before it, and the error is that of
// the one after it. With both it takes a small step. A bias has no input, so its error is enough. Then all weights and biases change together.
//
// Uses:  smallNetwork, networkBackward
// Adds:  networkUpdate  { group, title, formulas }, title: the texts at the top. formulas: that of the weight and that of the bias
import * as THREE from "three";
import { fly, spot } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { BORDER_COLOR, borderOf, changeWeight, createLights, focusOn, recolor } from "../lib/focus.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { LIGHT_TIME, sendLight } from "./69-single-neuron.js";

const FORMULA = { size: 0.66, y: [-3, -3.9] };
const NAME = { size: 0.5, up: 0.42 };  // the letter at the weight

export function networkUpdateScene(world) {
  const { network, layers, parts } = world.smallNetwork, { title: oldTitle, formula: oldFormula } = world.networkBackward;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Update", "each weight takes a small step"), allTitle = createTitle(group, "Update", "all weights and biases change together");

  const { gradient, input } = PART_COLORS, error = { text: "error", color: gradient };
  const formulas = [["w", ["×", { text: "input", color: input }]], ["b", []]].map(([letter, end], i) => createFormula(group, [
    { text: letter, power: "new" }, "=", letter, "−", "η", "×", error, ...end,
  ], { size: FORMULA.size, y: FORMULA.y[i] }));
  // Both lines have their = below each other
  const move = formulas[0][1][0].position.x - formulas[1][1][0].position.x;
  for (const mesh of formulas[1].flat()) mesh.position.x += move;

  // The weight between the first neurons of both hidden layers
  const [before, after] = [layers[0][0], layers[1][0]], way = after.connections[0];
  const middle = { x: (way.from.x + way.to.x) / 2, y: (way.from.y + way.to.y) / 2 };
  const name = createFormula(network, ["w"], { size: NAME.size, x: middle.x, y: middle.y + NAME.up });

  const tl = createTimeline();
  const [inputLight] = createLights(network, 1, input), [errorLight] = createLights(network, 1, gradient);
  const changeBias = ({ bias }, at) => highlight(tl, bias.name, at);

  // 1. One weight, with the neurons at both ends
  showAll(tl, oldFormula, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  focusOn(tl, parts, [before.own, after.own, way.meshes], 0.4);
  let at = 1.3;
  showAll(tl, name, at);
  at += 0.6;
  showAll(tl, formulas[0].slice(0, 2), at);
  at = fly(tl, name, formulas[0][2], at + 0.2);
  showAll(tl, formulas[0].slice(3, 5), at);
  at += 0.9;

  // 2. The error comes from the neuron after it, and the input from the neuron before it. Both words fly out of their neurons
  sendLight(tl, errorLight, { from: way.to, to: middle }, at);
  showAll(tl, formulas[0][5], at + 0.6);
  fly(tl, spot(network, after.place), formulas[0][6], at + 0.2);
  at += LIGHT_TIME + 0.7;
  sendLight(tl, inputLight, { from: way.from, to: middle }, at);
  showAll(tl, formulas[0][7], at + 0.6);
  fly(tl, spot(network, before.place), formulas[0][8], at + 0.2);
  at += LIGHT_TIME;
  changeWeight(tl, way, at);
  highlight(tl, name.flat(), at);
  at += 2;

  // 3. The bias of the neuron
  showAll(tl, formulas[1].slice(0, 2), at);
  at = fly(tl, after.bias.name, formulas[1][2], at + 0.2);
  showAll(tl, formulas[1].slice(3, 6), at);
  at = fly(tl, spot(network, after.place), formulas[1][6], at + 0.2) + 0.3;
  changeBias(after, at);
  at += 2;

  // 4. All of them
  focusOn(tl, parts, null, at);
  showAll(tl, name, at, 0);
  changeTitle(tl, title, allTitle, at);
  at += 1.2;
  const neurons = layers.flat();
  for (const neuron of neurons) {
    neuron.connections.forEach((one) => changeWeight(tl, one, at));
    changeBias(neuron, at);
    recolor(tl, borderOf(neuron), BORDER_COLOR, at + 0.8, 0.5);  // the errors are used
  }
  at += 1.4;

  world.networkUpdate = { group, title: allTitle, formulas };
  hold(tl, at - tl.duration() + 3.5);
  return tl;
}
