// Scene 86: gradient descent with one weight. The curve shows the loss for each value of the weight, and a ball is where the weight is now. The slope
// of the curve is the gradient. The weight goes against it, so the ball always goes down. Near the lowest place the slope gets smaller, and so do
// the steps. From the other side the slope is negative, and the weight gets larger. The curve is a simple example.
//
// Uses:  smallNetwork, networkTraining
// Adds:  gradientDescent  { group, title, formula }, title: the texts at the top.
//        The small network is off after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { fly } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createState } from "../lib/numbers3d.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, derivative, PART_COLORS, showAll } from "../lib/training.js";
import { createStroke } from "./69-single-neuron.js";

/** x, y: the place of the lowest loss. stepX: for a weight of 1. height: the loss is height x weight x weight. */
const GRAPH = { x: 0, y: -1.55, stepX: 1.95, height: 0.5, end: 2.9, points: 160 };
const AXIS = { y: -2.05, left: -6.5, right: 6.6, top: 2.95, width: 0.025 };
const CURVE = 0.07, BALL = 0.17, TANGENT = { length: 3, width: 0.05 }, GUIDE = 0.018;
const RATE = 0.3, START = 2.7, OTHER_START = -2.6;
const FORMULA = { size: 0.72, y: -3.6 };
const GRADIENT = { size: 0.5, away: 1.05 };  // the name of the slope, from the ball

const LOW = new THREE.Color(GROUP_COLORS.blue), MIDDLE = new THREE.Color(GROUP_COLORS.purple), HIGH = new THREE.Color(GROUP_COLORS.red);
/** The colour of a loss from 0, the lowest, to 1, the highest. */
const lossColor = (t) => (t < 0.45 ? LOW.clone().lerp(MIDDLE, t / 0.45) : MIDDLE.clone().lerp(HIGH, (t - 0.45) / 0.55));

const slopeOf = (weight) => 2 * GRAPH.height * weight;
const placeOf = (weight) => ({ x: GRAPH.x + weight * GRAPH.stepX, y: GRAPH.y + GRAPH.height * weight * weight });
/** The weight after 0, 1, 2, ... steps. */
function weightsFrom(start, count) {
  const weights = [start];
  while (weights.length <= count) weights.push(weights.at(-1) - RATE * slopeOf(weights.at(-1)));
  return weights;
}

export function gradientDescentScene(world) {
  const { group: networkGroup } = world.smallNetwork, { group: training, title: oldTitle } = world.networkTraining;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x = 0, y = 0, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, x, y, color = COLORS.text) => add(createText(value, { size: 0.55, color, weight: 600 }), x, y, 0.02);
  const titles = ["the loss for each value of one weight", "the slope tells which way is down", "a smaller slope makes a smaller step", "a negative slope makes the weight larger"]
    .map((note) => createTitle(group, "Gradient descent", note));

  // The curve, in the colours of the loss
  const points = Array.from({ length: GRAPH.points + 1 }, (_, i) => placeOf((i / GRAPH.points * 2 - 1) * GRAPH.end)).map(({ x, y }) => new THREE.Vector2(x, y));
  const curve = add(createStroke(points, CURVE, 0xffffff), 0, 0, 0.02), highest = points[0].y - GRAPH.y;
  const colors = points.flatMap(({ y }) => [...lossColor((y - GRAPH.y) / highest).toArray(), ...lossColor((y - GRAPH.y) / highest).toArray()]);
  curve.geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  curve.material.vertexColors = true;

  // The ball with its slope, and the weight below it
  const guide = add(createFlat(unitPlane, COLORS.mutedText)), tangent = add(createFlat(unitPlane, PART_COLORS.gradient));
  const ball = add(createFlat(new THREE.CircleGeometry(BALL, 48), COLORS.highlight)), mark = add(createFlat(new THREE.CircleGeometry(0.09, 32), COLORS.text));
  const letter = text("w", 0, AXIS.y - 0.45), gradient = createFormula(group, [derivative("E", "w", PART_COLORS.gradient)], { size: GRADIENT.size }).flat();
  const gradientPlaces = gradient.map(({ position }) => position.clone());
  tangent.scale.set(TANGENT.length, TANGENT.width, 1);
  const state = createState({ weight: START, drawn: 0 }, ({ weight, drawn }) => {
    curve.geometry.setDrawRange(0, 6 * Math.round(drawn * GRAPH.points));
    const { x, y } = placeOf(weight), angle = Math.atan2(slopeOf(weight), GRAPH.stepX), side = weight < 0 ? -1 : 1;
    ball.position.set(x, y, 0.08);
    tangent.position.set(x, y, 0.05);
    tangent.rotation.z = angle;
    guide.position.set(x, (y + AXIS.y) / 2, 0.01);
    guide.scale.set(GUIDE, y - AXIS.y, 1);
    mark.position.set(x, AXIS.y, 0.06);
    letter.position.x = x;
    // Inside the curve, next to the ball
    gradient.forEach((mesh, i) => mesh.position.set(x - side * GRADIENT.away + gradientPlaces[i].x, y + 0.55 + gradientPlaces[i].y, 0.06));
  });

  const formula = createFormula(group, [{ text: "w", power: "new" }, "=", "w", "−", "η", derivative("E", "w", PART_COLORS.gradient)], FORMULA);

  const tl = createTimeline();
  const moving = [ball, tangent, mark, letter];

  // 1. The network leaves, and the curve comes
  for (const old of [networkGroup, training]) old.traverse((mesh) => { if (mesh.material && !oldTitle.includes(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  tl.set(networkGroup, { visible: false }, 0.6);
  changeTitle(tl, oldTitle, titles[0], 0);
  let at = 0.9;
  growArrow(tl, group, { x: AXIS.left, y: AXIS.y }, { x: AXIS.right, y: AXIS.y }, at, { width: AXIS.width });
  growArrow(tl, group, { x: AXIS.left, y: AXIS.y }, { x: AXIS.left, y: AXIS.top }, at, { width: AXIS.width });
  showAll(tl, text("E", AXIS.left - 0.45, AXIS.top - 0.1, PART_COLORS.loss), at + 0.4);
  at += 1;
  tl.set(curve.material, { opacity: 1 }, at);
  tl.to(state, { drawn: 1, duration: 1.5, ease: "sine.inOut" }, at);
  at += 2;
  showAll(tl, [ball, mark, letter], at);
  fade(tl, guide, 0.6, 0.3, at);
  at += 2;

  // 2. The slope
  changeTitle(tl, titles[0], titles[1], at);
  showAll(tl, tangent, at + 0.4);
  showAll(tl, gradient, at + 0.7);
  at += 2.2;

  const ghosts = [];
  /** One step: an arrow at the axis shows how far the weight goes, and the ball follows. A pale ball stays where it was. */
  const step = (from, to, time) => {
    const ghost = add(createFlat(new THREE.CircleGeometry(BALL * 0.75, 32), COLORS.highlight), placeOf(from).x, placeOf(from).y, 0.03);
    ghosts.push(ghost);
    const length = Math.abs(placeOf(to).x - placeOf(from).x);
    if (length > 0.3) {
      const arrow = growArrow(tl, group, { x: placeOf(from).x, y: AXIS.y + 0.22 }, { x: placeOf(to).x, y: AXIS.y + 0.22 }, at, {
        color: PART_COLORS.gradient, width: 0.055, head: { length: Math.min(0.2, length / 2), width: 0.24 }, duration: 0.5 * time,
      });
      showAll(tl, arrow, at + 1.6 * time, 0);
    }
    fade(tl, ghost, 0.35, 0.1, at + 0.6 * time);
    tl.to(state, { weight: to, duration: 0.8 * time }, at + 0.6 * time);
    at += 1.7 * time;
  };

  // 3. The first step, with its formula
  showAll(tl, formula.slice(0, 2), at);
  at = fly(tl, letter, formula[2], at + 0.2);
  showAll(tl, formula.slice(3, 5), at);
  at = fly(tl, gradient, formula[5], at + 0.2) + 1;
  const weights = weightsFrom(START, 14);
  step(weights[0], weights[1], 1.4);
  at += 0.8;

  // 4. The steps get smaller
  changeTitle(tl, titles[1], titles[2], at);
  showAll(tl, gradient, at, 0);
  at += 0.8;
  weights.slice(1, -1).forEach((weight, i) => step(weight, weights[i + 2], Math.max(1 - 0.12 * i, 0.25)));
  at += 1.4;

  // 5. From the other side
  showAll(tl, [moving, guide, ghosts], at, 0);
  tl.set(state, { weight: OTHER_START }, at + 0.35);
  changeTitle(tl, titles[2], titles[3], at);
  at += 0.7;
  showAll(tl, [moving, gradient], at);
  fade(tl, guide, 0.6, 0.3, at);
  at += 1.6;
  const others = weightsFrom(OTHER_START, 14);
  step(others[0], others[1], 1.2);
  showAll(tl, gradient, at, 0);
  others.slice(1, -1).forEach((weight, i) => step(weight, others[i + 2], Math.max(0.8 - 0.12 * i, 0.2)));

  world.gradientDescent = { group, title: titles[3], formula };
  hold(tl, at - tl.duration() + 3);
  return tl;
}
