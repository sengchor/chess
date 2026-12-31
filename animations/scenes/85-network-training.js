// Scene 85: the training of the small deep network, as for the single neuron in scene 78: forward, loss, backward and update again and again. All
// weights flash when they change, and the graph shows the loss of each step.
//
// Uses:  smallNetwork, networkBackward, networkNumbers, networkNumberUpdate
// Adds:  networkTraining  { group, title }, title: the texts at the top.
//        The network is smaller and at the left after this scene.
import * as THREE from "three";
import { ARROW_COLOR, createLights, recolor } from "../lib/focus.js";
import { createLossGraph } from "../lib/loss-graph.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { flash, sendLight } from "./69-single-neuron.js";
import { outputNames, STEPS } from "./83-network-number-forward.js";

const SMALL = { scale: 0.6, x: -3.6, y: 0.35 };  // the network, to make room for the graph
const HEIGHT = 5.6;  // of a loss of 1 in the graph
const TIMES = [0.75, 0.4, 0.22, 0.22], FAST = 0.1;  // how long a light needs for an arrow in the first steps, and in the others

export function networkTrainingScene(world) {
  const { network, layers, toOutput } = world.smallNetwork, { fromLoss } = world.networkBackward;
  const { state, meshes, passes } = world.networkNumbers, { title: oldTitle, formulas: old } = world.networkNumberUpdate;

  const group = new THREE.Group();
  world.scene.add(group);
  const title = createTitle(group, "Training", "forward, loss, backward, update, again and again");
  const endTitle = createTitle(group, "Training", "y reaches the right answer, and the loss is almost 0");
  const graph = createLossGraph(group, passes.map(({ loss }) => loss), HEIGHT);

  const tl = createTimeline();
  const forward = createLights(network, 9), backward = createLights(network, 9, PART_COLORS.gradient);
  const waysTo = layers.map((neurons) => neurons.flatMap(({ connections }) => connections)), arrows = waysTo.flat().map(({ meshes: arrow }) => arrow);

  // 1. The network makes room for the graph, with the loss of the pass that was shown
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  tl.to(network.position, { x: SMALL.x, y: SMALL.y, duration: 0.9 }, 0.3);
  tl.to(network.scale, { x: SMALL.scale, y: SMALL.scale, duration: 0.9 }, 0.3);
  graph.show(tl, 1.4);
  let at = 4;

  // 2. The steps. The weights are already the new ones, so each step starts with the forward pass
  for (let step = 1; step <= STEPS; step++) {
    const { y, loss } = passes[step], outputs = Object.entries(outputNames(passes[step])), time = TIMES[step - 1] ?? FAST;
    const change = (values) => tl.to(state, { ...values, duration: 0.8 * Math.min(time, 0.4), ease: "none" }, at);
    waysTo.forEach((ways, l) => {
      ways.forEach((way, i) => sendLight(tl, forward[i], way, at, time));
      at += time;
      for (const { circle } of layers[l]) flash(tl, circle, at, time);
      change(Object.fromEntries(outputs.filter(([name]) => name.startsWith(`output${l}`))));
    });
    sendLight(tl, forward[0], toOutput, at, time);
    at += time;
    change({ y });
    at += time;
    change({ loss });
    graph.step(tl, step, at, time);
    at += 1.5 * time;
    if (step === STEPS) break;

    sendLight(tl, backward[0], fromLoss, at, time);
    at += time;
    sendLight(tl, backward[0], back(toOutput), at, time);
    at += time;
    for (let l = waysTo.length - 1; l >= 0; l--) {
      for (const { circle } of layers[l]) flash(tl, circle, at, time);
      waysTo[l].forEach((way, i) => sendLight(tl, backward[i], back(way), at, time));
      at += time;
    }
    const length = Math.min(time, 0.4);
    recolor(tl, arrows, PART_COLORS.gradient, at, 0.5 * length);
    recolor(tl, arrows, ARROW_COLOR, at + length, length);
    at += 2 * length + 0.05;
  }

  // 3. The output is the right answer
  at += 0.4;
  changeTitle(tl, title, endTitle, at);
  highlight(tl, meshes.y, at + 0.4);
  at += 1.5;

  world.networkTraining = { group, title: endTitle };
  hold(tl, at - tl.duration() + 4);
  return tl;
}
