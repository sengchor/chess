// Scene 78: the training. Forward, loss, backward and update again and again, with the numbers of scene 77. The first steps are slow, the others
// fast. A graph shows the loss of each step: it falls to almost 0, and the output gets to the right answer.
//
// Uses:  singleNeuron, loss, numbers, numberUpdate
// Adds:  numberTraining  { group, title }, title: the texts at the top.
//        The group of the neuron is smaller and at the left after this scene.
import * as THREE from "three";
import { createLossGraph } from "../lib/loss-graph.js";
import { createTimeline, hold } from "../lib/timeline.js";
import { back, changeTitle, createTitle, highlight, PART_COLORS, showAll } from "../lib/training.js";
import { createLight, flash, sendLight } from "./69-single-neuron.js";
import { STEPS } from "./76-number-forward.js";

const SMALL = { scale: 0.68, x: -3.6, y: 0.3 };  // the neuron, to make room for the graph
const HEIGHT = 6.4;  // of a loss of 1 in the graph
const TIMES = [0.85, 0.5, 0.22, 0.22, 0.22], FAST = 0.1, SLOW = 0.4;  // how long a light needs for an arrow in the first steps, and in the others. SLOW: from here on there is time to see each change

export function numberTrainingScene(world) {
  const { group: neuron, circles, connections, toSum, toActivation, toOutput } = world.singleNeuron, { way: fromLoss } = world.loss;
  const { state, meshes, passes } = world.numbers, { title: oldTitle, formulas: old } = world.numberUpdate;

  const group = new THREE.Group();
  group.position.z = 0.4;
  world.scene.add(group);
  const title = createTitle(group, "Training", "forward, loss, backward, update, again and again");
  const endTitle = createTitle(group, "Training", "y reaches the right answer, and the loss is almost 0");

  const lossGraph = createLossGraph(group, passes.map(({ loss }) => loss), HEIGHT);

  const tl = createTimeline();
  const forward = [0, 1, 2].map(() => createLight(neuron)), backward = [0, 1, 2].map(() => createLight(neuron, PART_COLORS.gradient));

  // 1. The neuron makes room for the graph, with the loss of the pass that was shown
  showAll(tl, old, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  tl.to(neuron.position, { x: SMALL.x, y: SMALL.y, duration: 0.9 }, 0.3);
  tl.to(neuron.scale, { x: SMALL.scale, y: SMALL.scale, duration: 0.9 }, 0.3);
  let at = 1.4;
  lossGraph.show(tl, at);
  at += 1.2;
  at += 1.4;

  // 2. The steps. The weights are already the new ones, so each step starts with the forward pass
  for (let step = 1; step <= STEPS; step++) {
    const { sum, y, loss } = passes[step], time = TIMES[step - 1] ?? FAST;
    const change = (values) => tl.to(state, { ...values, duration: 0.8 * Math.min(time, SLOW), ease: "none" }, at);
    [...connections, toSum].forEach((way, i) => sendLight(tl, forward[i], way, at, time));
    at += time;
    flash(tl, circles.sum, at, time);
    change({ sum });
    sendLight(tl, forward[0], toActivation, at, time);
    at += time;
    flash(tl, circles.activation, at, time);
    sendLight(tl, forward[0], toOutput, at, time);
    at += time;
    change({ y });
    at += time;
    change({ loss });
    lossGraph.step(tl, step, at, time);
    at += 1.5 * time;
    if (step === STEPS) break;

    sendLight(tl, backward[0], fromLoss, at, time);
    at += time;
    sendLight(tl, backward[0], back(toOutput), at, time);
    at += time;
    flash(tl, circles.activation, at, time);
    sendLight(tl, backward[0], back(toActivation), at, time);
    at += time;
    flash(tl, circles.sum, at, time);
    [...connections, toSum].forEach((way, i) => sendLight(tl, backward[i], back(way), at, time));
    at += time;
    const { w, b } = passes[step + 1];
    change({ w1: w[0], w2: w[1], b });
    if (time > SLOW) for (const name of ["w1", "w2", "b"]) highlight(tl, meshes[name], at);
    at += time > SLOW ? 1.1 : 1.5 * time;
  }

  // 3. The output is the right answer
  at += 0.4;
  changeTitle(tl, title, endTitle, at);
  highlight(tl, meshes.y, at + 0.4);
  at += 1.5;

  world.numberTraining = { group, title: endTitle };
  hold(tl, at - tl.duration() + 4);
  return tl;
}
