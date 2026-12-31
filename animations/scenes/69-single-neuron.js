// Scene 69: the smallest network there is, one neuron with only 2 inputs. Each input has its own weight. The neuron adds up
// input x weight and a bias, and an activation function makes the output from this sum. The next scenes train this neuron, before the
// training of the whole network.
//
// Uses:  model3d
// Adds:  singleNeuron  { group, title, names, circles, connections, toSum, toActivation, toOutput, activation, output, inputs, outputLetter, bias, biasLetter }, title: the texts at the top.
//        names: the names of all parts.
//        circles: { sum, activation }, each one as from drawCircle(). connections, toSum, toActivation, toOutput: the arrows { from, to }, connections has
//        one for each weight, toSum is that of the bias. activation, output: the places { x, y }.
//        inputs: { place, name } for each one, name: the meshes of its letter. outputLetter: the mesh of y. bias: its place, biasLetter: the meshes of b
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { createTint, growArrow, TINT } from "../lib/diagram.js";
import { createFormula } from "../lib/formula.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { TITLE } from "./52-policy-planes.js";

const INPUTS = [{ x: -5.6, y: 1.55 }, { x: -5.6, y: -1.55 }], INPUT_RADIUS = 0.72;
const SUM = { x: -0.5, y: 0 }, ACTIVATION = { x: 3, y: 0 };
export const RADIUS = 0.9;  // of the sum and the activation function
const OUTPUT = { x: 6.1, y: 0 };
const BIAS = { x: SUM.x, y: -2.35 }, BIAS_RADIUS = 0.55;
const BORDER = 0.035;
export const GAP = 0.12;  // between a circle and an arrow
const ARROW = { color: COLORS.text, width: 0.045, head: { length: 0.24, width: 0.26 }, duration: 0.6 };
/** The sizes of the texts. */
export const LETTER = 0.75, NAME = 0.42;
const WEIGHT = 0.6;
const NAME_Y = RADIUS + 0.55;  // above the circles
const LIGHT_RADIUS = 0.13;
export const LIGHT_TIME = 1.1;

/** A line through points, as a flat shape. */
export function createStroke(points, width, color) {
  const places = [], faces = [];
  points.forEach((point, i) => {
    // At a corner, the border is on the line between both directions
    const before = i > 0 ? point.clone().sub(points[i - 1]).normalize() : null, after = i < points.length - 1 ? points[i + 1].clone().sub(point).normalize() : null;
    const way = (before ?? after).clone().add(after ?? before).normalize(), side = new THREE.Vector2(-way.y, way.x);
    const along = before ?? after, half = width / 2 / Math.max(Math.abs(side.dot(new THREE.Vector2(-along.y, along.x))), 0.3);
    for (const sign of [1, -1]) places.push(point.x + sign * half * side.x, point.y + sign * half * side.y, 0);
    if (i > 0) faces.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1);
  });
  const geometry = new THREE.BufferGeometry().setIndex(faces);
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(places, 3));
  const mesh = createFlat(geometry, color);
  mesh.material.side = THREE.DoubleSide;
  return mesh;
}
/** A circle in `group` with a white border. tint: the colour in it. Returns [{ mesh, opacity }], the inside and the border. */
export function drawCircle(group, { x, y }, radius, tint) {
  const inside = tint ? createTint(tint) : createFlat(unitPlane, COLORS.emptySlot);
  inside.geometry = new THREE.CircleGeometry(radius, 64);
  const ring = createFlat(new THREE.RingGeometry(radius - BORDER, radius, 64), COLORS.text);
  inside.position.set(x, y, 0);
  ring.position.set(x, y, 0.01);
  group.add(inside, ring);
  return [{ mesh: inside, opacity: tint ? TINT : 1 }, { mesh: ring, opacity: 1 }];
}

/** An arrow of the neuron grows. way: { from, to }. */
export const growConnection = (tl, group, { from, to }, at) => growArrow(tl, group, from, to, at, ARROW);

/** A light for the numbers that go through the neuron. */
export function createLight(group, color = COLORS.highlight) {
  const light = createFlat(new THREE.CircleGeometry(LIGHT_RADIUS, 32), color);
  light.position.z = 0.05;
  group.add(light);
  return light;
}
/** The light goes from one end of an arrow to the other one, in `time`. */
export function sendLight(tl, light, { from, to }, at, time = LIGHT_TIME) {
  tl.set(light.position, { x: from.x, y: from.y }, at);
  const edge = Math.min(0.12, time / 4);  // a fast light starts again at once
  fade(tl, light, 1, Math.min(0.1, edge), at);
  tl.to(light.position, { x: to.x, y: to.y, duration: time, ease: "sine.inOut" }, at);
  fade(tl, light, 0, edge, at + time - (time < 0.48 ? edge : 0.06));
}
/** A circle of drawCircle() gets brighter for a moment, when the numbers arrive. time: of the light, a fast one has a shorter flash. */
export function flash(tl, [{ mesh, opacity }], at, time = LIGHT_TIME) {
  const length = Math.min(time / 0.6, 1);
  fade(tl, mesh, opacity + 0.35, 0.15 * length, at);
  fade(tl, mesh, opacity, 0.45 * length, at + 0.15 * length);
}
/** The sign of the sum, and the curve of tanh, for createStroke(). */
export const sigmaPoints = (scale = 1) => [[0.3, 0.24], [0.3, 0.38], [-0.28, 0.38], [0.06, 0], [-0.28, -0.38], [0.3, -0.38], [0.3, -0.24]].map(([x, y]) => new THREE.Vector2(x * scale, y * scale));
export const tanhPoints = (scale = 1) => Array.from({ length: 41 }, (_, i) => {
  const t = i / 20 - 1;
  return new THREE.Vector2(0.5 * t * scale, 0.36 * Math.tanh(3.2 * t) * scale);
});

export function singleNeuronScene(world) {
  const { group: model, flat } = world.model3d;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text, z = 0.02 } = {}) => add(createText(value, { size, color, weight }), x, y, z);
  /** A letter with a small number, like x1. */
  const indexed = (letter, index, size, x, y) => createFormula(group, [{ text: letter, index }], { size, x, y }).flat();

  const title = [text("A single neuron", TITLE.size, 0, PLANES.titleY, { weight: 600 }), text("2 inputs, 2 weights, 1 bias, 1 output", TITLE.noteSize, 0, PLANES.sizeY)];

  // The circles and what is in them
  const inputs = INPUTS.map((place, i) => ({ place, circle: drawCircle(group, place, INPUT_RADIUS), name: indexed("x", `${i + 1}`, LETTER, place.x, place.y) }));
  const sum = drawCircle(group, SUM, RADIUS, GROUP_COLORS.green), activation = drawCircle(group, ACTIVATION, RADIUS, GROUP_COLORS.green);
  const bias = drawCircle(group, BIAS, BIAS_RADIUS), biasName = [...createFormula(group, ["b"], { size: LETTER * 0.9, ...BIAS }).flat(), text("Bias", NAME, BIAS.x + 1.1, BIAS.y)];
  const sigma = add(createStroke(sigmaPoints(), 0.065, COLORS.text), SUM.x, SUM.y, 0.02);
  const curve = add(createStroke(tanhPoints(), 0.065, COLORS.text), ACTIVATION.x, ACTIVATION.y, 0.02);
  const output = text("y", LETTER, OUTPUT.x, OUTPUT.y, { weight: 600 });

  // The arrows go from border to border. Those of the weights point to the middle of the sum, so they end at two places
  const connections = INPUTS.map((from, i) => {
    const length = Math.hypot(SUM.x - from.x, SUM.y - from.y), way = { x: (SUM.x - from.x) / length, y: (SUM.y - from.y) / length };
    const start = { x: from.x + way.x * (INPUT_RADIUS + GAP), y: from.y + way.y * (INPUT_RADIUS + GAP) }, end = { x: SUM.x - way.x * (RADIUS + GAP), y: SUM.y - way.y * (RADIUS + GAP) }, side = Math.sign(from.y);
    const middle = { x: (start.x + end.x) / 2 + 0.1, y: (start.y + end.y) / 2 + side * 0.55 };
    return { from: start, to: end, middle, name: indexed("w", `${i + 1}`, WEIGHT, middle.x, middle.y) };
  });
  const toSum = { from: { x: BIAS.x, y: BIAS.y + BIAS_RADIUS + GAP }, to: { x: SUM.x, y: SUM.y - RADIUS - GAP } };
  const toActivation = { from: { x: SUM.x + RADIUS + GAP, y: 0 }, to: { x: ACTIVATION.x - RADIUS - GAP, y: 0 } };
  const toOutput = { from: { x: ACTIVATION.x + RADIUS + GAP, y: 0 }, to: { x: OUTPUT.x - 0.45, y: 0 } };

  // The names
  const inputsName = text("Inputs", NAME, INPUTS[1].x, INPUTS[1].y - INPUT_RADIUS - 0.45);
  const weightsName = text("Weights", NAME, connections[1].middle.x, inputsName.position.y);
  const [sumName, activationName, outputName] = [["Weighted sum", SUM], ["Activation function", ACTIVATION], ["Output", OUTPUT]].map(([name, { x }]) => text(name, NAME, x, NAME_Y));

  const tl = createTimeline();
  const pop = (parts, at) => { for (const { mesh, opacity } of parts) popIn(tl, mesh, at, opacity); };
  const showAll = (meshes, at) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.3, at); };
  const grow = (way, at) => growConnection(tl, group, way, at);

  // 1. The model in 3D leaves
  const curtain = createFlat(unitPlane, COLORS.background);  // over the 3D stage
  curtain.position.z = -1;
  curtain.scale.set(60, 60, 1);
  group.add(curtain);
  flat.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  fade(tl, curtain, 1, 0.5, 0);
  tl.set([space, model], { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);
  fade(tl, title[0], 1, 0.3, 0.7);
  fade(tl, title[1], 0.5, 0.3, 0.9);

  // 2. The inputs
  let at = 1.6;
  inputs.forEach(({ circle: parts, name }, i) => {
    pop(parts, at + 0.3 * i);
    showAll(name, at + 0.3 * i + 0.1);
  });
  showAll([inputsName], at + 0.6);
  at += 1.8;

  // 3. Each one has a weight. The neuron adds them up, and the bias
  pop(sum, at);
  showAll([sigma], at + 0.1);
  at += 0.6;
  connections.forEach((connection, i) => {
    grow(connection, at + 0.4 * i);
    showAll(connection.name, at + 0.4 * i + 0.4);
  });
  showAll([weightsName], at + 1.1);
  at += 2.2;
  pop(bias, at);
  showAll(biasName, at + 0.1);
  grow(toSum, at + 0.4);
  at += 1.5;
  showAll([sumName], at);
  at += 1.5;

  // 4. The activation function and the output
  grow(toActivation, at);
  pop(activation, at + 0.5);
  showAll([curve], at + 0.6);
  showAll([activationName], at + 0.8);
  at += 2.2;
  grow(toOutput, at);
  showAll([output], at + 0.6);
  showAll([outputName], at + 0.8);
  at += 2;

  // 5. The numbers go through it, once
  const lights = [0, 1, 2].map(() => createLight(group));
  [...connections, toSum].forEach((way, i) => sendLight(tl, lights[i], way, at));
  at += LIGHT_TIME;
  flash(tl, sum, at);
  at += 0.35;
  sendLight(tl, lights[0], toActivation, at);
  at += LIGHT_TIME;
  flash(tl, activation, at);
  at += 0.35;
  sendLight(tl, lights[0], toOutput, at);
  at += LIGHT_TIME + 0.4;

  const names = [inputsName, weightsName, biasName.at(-1), sumName, activationName, outputName];
  world.singleNeuron = { group, title, names, circles: { sum, activation }, connections, toSum, toActivation, toOutput, activation: ACTIVATION, output: OUTPUT, inputs, outputLetter: output, bias: BIAS, biasLetter: biasName.slice(0, -1) };
  tl.to({}, { duration: 0.01 }, at);
  hold(tl, 3);
  return tl;
}
