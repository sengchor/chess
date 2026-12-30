// Scene 58, in 3D: the policy head with every weight and every neuron. The numbers are those of the trained network for the
// position of the last scenes (lib/policy.js), with the colours of scene 33 and the layers of scene 48.
//
// From left to right (x): the maps of the tower, the 64 filters of the 3x3 convolution, the wall after it, the 73 filters of
// the 1x1 convolution, its 73 planes, the table after the Flatten, the table of the policy logits and the board with the best move. One filter
// of the 1x1 convolution works alone first: it gives the score of this best move. The Reorder is as in
// scene 56: each column of the first table flies alone as a line and becomes a row of the second one.
//
// Uses:  tower3d, policyLogits
// Adds:  policyHead3d  { group, flat }, flat: the texts in front of the 3D stage
// The 3D stage is on after this scene, only with the policy head.
import * as THREE from "three";
import { parsePlacement, positionTexture, squareToWorld } from "../lib/board.js";
import { COLORS } from "../lib/config.js";
import { POSITION } from "../lib/convolution.js";
import { COLOR, createCaptions, createGlow, createState, format, signColor } from "../lib/numbers3d.js";
import { convolve, createLabel, createLinks, createPatches, createTarget, createWays } from "../lib/passes3d.js";
import { policyLayers, runPolicyOutput, runPolicySteps } from "../lib/policy.js";
import { createScores, createScoreWays, scoreAt } from "../lib/policy3d.js";
import { createArrow, createFlat } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { createTimeline, fade } from "../lib/timeline.js";
import { createFilters, createWall, FILTER_LENGTH, neuronAt, PLANES, SIZE, weightAt } from "../lib/tower3d.js";
import { nameOf } from "./56-policy-reorder.js";

/** The x of the layers. The first ones are as far from each other as in a block of the tower. */
export const LAYER = { input: 0, filters1: 3.7, middle: 12.4, filters2: 16.1, planes: 26, table: 40, logits: 50, board: 67 };
const BOARD_SIZE = 15;
/** The numbers with the largest ball. */
const FULL = { input: 2.4, convolution: 4, batchNorm: 4, scores: 10 };
const WIDE = { filter: 3.2, map: 2.2 };  // while a filter works alone
const THICK = 1.7;  // the 1x1 filters have only one row of cubes

const VIEWS = {
  start: { azimuth: -56, elevation: 7, distance: 42, x: 0, y: 0, z: 0 },
  first: { azimuth: -34, elevation: 14, distance: 54, x: 5.5, y: 0, z: 0 },
  firstClose: { azimuth: -42, elevation: 11, distance: 51, x: 6, y: 0, z: 0 },
  middle: { azimuth: -54, elevation: 7, distance: 42, x: LAYER.middle, y: 0, z: 0 },
  filter: { azimuth: -17, elevation: 13, distance: 46, x: LAYER.middle + 6, y: 0, z: 0 },
  neuron: { azimuth: -9, elevation: 12, distance: 30, x: LAYER.middle + 7, y: 0.6, z: -5 },
  second: { azimuth: -36, elevation: 13, distance: 60, x: LAYER.middle + 6, y: -1.5, z: 0 },
  secondClose: { azimuth: -44, elevation: 10, distance: 56, x: LAYER.middle + 7, y: -1.5, z: 0 },
  planes: { azimuth: -60, elevation: 6, distance: 54, x: LAYER.planes, y: -1.6, z: 0 },
  flatten: { azimuth: -40, elevation: 10, distance: 62, x: LAYER.planes + 8, y: -1.2, z: 0 },
  table: { azimuth: -62, elevation: 5, distance: 49, x: LAYER.table, y: -1.2, z: 0 },
  turn: { azimuth: -40, elevation: 10, distance: 58, x: LAYER.table + 4, y: -1.8, z: 0 },
  turnClose: { azimuth: -50, elevation: 7, distance: 57, x: LAYER.table + 5, y: -2, z: 0 },
  logits: { azimuth: -62, elevation: 5, distance: 47, x: LAYER.logits, y: -0.6, z: 0 },
  board: { azimuth: -31, elevation: 8, distance: 54, x: LAYER.logits + 8, y: 0, z: 0 },
  end: { azimuth: -20, elevation: 13, distance: 92, x: 33, y: -2, z: 0 },
  endClose: { azimuth: -26, elevation: 10, distance: 86, x: 32, y: -3, z: 0 },
};
/** y: below the 73 planes. The logits and the board are smaller, so their names are higher. */
const LABEL = { size: 1.5, y: -17.2, z: SIZE / 2, table: { y: -17.2, z: 10 }, logits: { y: -14.2, z: 9 }, board: { y: -9.8, z: 4 } };
const CONV = "Conv 3×3", ARROW = " → ";

/**
 * The policy head in `group`, still hidden. Returns { steps, layers, scores, table, passes, scoreWays, board, marked, arrow, beams, sparks, beam }.
 * layers: the walls and filters. scores: the balls that go to both tables, table: the same balls, to stay in the first one. passes: the two
 * convolutions, as for convolve(). board, marked: without and with the marks of the best move. beam: its lines `beams` with the lights `sparks`.
 */
export function createPolicyHead(group, world) {
  const inputs = world.tower3d.output, steps = runPolicySteps(inputs), planes = runPolicyOutput(steps.relu);
  const { from, to } = world.policyLogits.best[0];
  // The best move in the planes: the plane is to_sq, the neuron is from_sq
  const row = 7 - Math.floor(from / 8), col = from % 8, square = row * 8 + col;
  const add = (item) => {
    item.mesh.visible = false;  // until it is used
    group.add(item.mesh);
    return item;
  };

  // 1. The layers
  const input = add(createWall([{ maps: inputs, full: FULL.input }], { x: LAYER.input }));
  const filters1 = add(createFilters(policyLayers[0], { x: LAYER.filters1 }));
  const middle = add(createWall([
    { maps: steps.convolution, full: FULL.convolution }, { maps: steps.batchNorm, full: FULL.batchNorm }, { maps: steps.relu, full: FULL.batchNorm },
  ], { x: LAYER.middle }));
  const filters2 = add(createFilters(policyLayers[1], { x: LAYER.filters2, kernel: 1, thick: THICK, layout: PLANES, hero: to, heroWidth: WIDE.filter }));
  const output = add(createWall([{ maps: planes, full: FULL.scores }], { x: LAYER.planes, layout: PLANES, hero: to, heroWidth: WIDE.map, square }));
  // The balls leave the first table. `table` puts them there again for the last picture
  const tables = { from: LAYER.planes, table: LAYER.table, x: LAYER.logits, full: FULL.scores };
  const [scores, table] = [0, 1].map(() => add(createScores(planes, { ...tables, best: { from, to } })));

  // 2. All filters of the two convolutions
  const passes = [
    { walls: [input, filters1, middle], start: LAYER.input, end: LAYER.middle, filters: LAYER.filters1, outputs: steps.convolution, full: FULL.convolution, patches: createPatches(group, { square: 0 }) },
    { walls: [middle, filters2, output], start: LAYER.middle, end: LAYER.planes, filters: LAYER.filters2, outputs: planes, full: FULL.scores, layout: PLANES, patches: createPatches(group, { square, start: LAYER.middle, cells: 1 }) },
  ].map((pass) => ({ ...pass, ways: createWays(group, pass) }));
  const scoreWays = createScoreWays(group, planes, tables);

  // 3. The board. In its group a square is 1 wide. Two lines go to it from the score of the best move
  const root = new THREE.Group();
  root.position.x = LAYER.board;
  root.rotation.y = -Math.PI / 2;
  root.scale.set(BOARD_SIZE / 8, BOARD_SIZE / 8, 1);
  group.add(root);
  const letters = parsePlacement(POSITION);
  const [board, marked] = [[], [from, to]].map((marks, i) => {
    const picture = createFlat(new THREE.PlaneGeometry(8, 8), 0xffffff);
    picture.material.map = positionTexture(letters, marks, 1024);
    picture.material.fog = false;
    picture.renderOrder = i - 3;
    root.add(picture);
    return picture;
  });
  const arrow = createArrow(COLORS.pickerHover, 0.35);
  arrow.place(squareToWorld(from).clone(), squareToWorld(to).clone());
  arrow.group.position.z = 0.1;
  for (const { material } of arrow.meshes) material.fog = false;
  root.add(arrow.group);
  const beams = createGlow(group).createLines(2), sparks = createGlow(group).createLights(2, 2.6);
  const start = { x: LAYER.logits, ...scoreAt(from, to) }, ends = [from, to].map((sq) => {
    const { x, y } = squareToWorld(sq);
    return { x: LAYER.board - 0.1, y: y * BOARD_SIZE / 8, z: x * BOARD_SIZE / 8 };
  });
  /** From 0 to 1 the lines reach the board. */
  const beam = createState({ reach: 0 }, ({ reach }) => {
    ends.forEach((end, i) => {
      const tip = Object.fromEntries(["x", "y", "z"].map((axis) => [axis, THREE.MathUtils.lerp(start[axis], end[axis], reach)]));
      beams.set(i * 2, start, COLOR.positive, 0.9);
      beams.set(i * 2 + 1, tip, COLOR.positive, 0.9);
      sparks.set(i, tip, COLOR.positive, reach > 0 && reach < 1 ? 1 : 0);
    });
    beams.update();
    sparks.update();
  });

  return { steps, layers: { input, filters1, middle, filters2, output }, scores, table, passes, scoreWays, board, marked, arrow, beams, sparks, beam };
}

export function policyHead3dScene(world) {
  const { from, to, score } = world.policyLogits.best[0], row = 7 - Math.floor(from / 8), col = from % 8, square = row * 8 + col;

  const group = new THREE.Group();
  group.visible = false;  // other scenes use the 3D stage too
  space.add(group);
  const others = space.children.filter((child) => child !== group && !child.isLight);
  // 1. The layers, what goes between them, and the board
  const head = createPolicyHead(group, world), { steps, layers, scores, table, passes, scoreWays, board, marked, arrow, beams, sparks, beam } = head;
  const { input, filters1, middle, filters2, output } = layers, dots = passes[1].patches;

  // 2. One filter of the 1x1 convolution: a line from the same square of all 64 maps to its weight, and on to the neuron
  const neuron = { x: LAYER.planes, ...neuronAt(to, row, col, WIDE.map, PLANES) };
  const target = createTarget(group, neuron, WIDE.map);
  const hero = createLinks(group, policyLayers[1].weights[to].map((weight, p) => {
    const through = weightAt(to, p, 4, 1, PLANES);
    return {
      p, tint: signColor(weight), strength: Math.min(Math.abs(steps.relu[p][square] * weight) / 1.5, 1) ** 0.7,
      from: { x: LAYER.middle, ...neuronAt(p, row, col) }, through: { ...through, x: LAYER.filters2 + through.x },
    };
  }), neuron);

  // 3. The names of the layers
  const labels = [
    ["Tower output", LAYER.input], [CONV, LAYER.filters1 + FILTER_LENGTH / 2], ["ReLU", LAYER.middle], ["Conv 1×1", LAYER.filters2 + FILTER_LENGTH / 2],
    ["73×8×8", LAYER.planes], ["Flatten", LAYER.table, LABEL.table], ["Policy logits", LAYER.logits, LABEL.logits], [`${nameOf(from)}${ARROW}${nameOf(to)}`, LAYER.board, LABEL.board],
  ].map(([value, x, { y, z } = LABEL]) => createLabel(group, value, LABEL.size, x, y, z));

  const { flat, shade, showTitle: addTitle } = createCaptions(world.scene);
  const tl = createTimeline();
  const showTitle = (title, line, at) => addTitle(tl, title, line, at);
  const move = (view, at, duration, ease = "sine.inOut") => aim(tl, { ...VIEWS[view], ease }, at, duration);
  const go = (items, values, at, duration, ease = "none") => tl.to([items].flat().map(({ state }) => state), { ...values, duration, ease }, at);
  const show = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: true }, at);
  const hide = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: false }, at);

  // 1. The flat table leaves. The wall is the result of the tower
  world.policyLogits.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  world.policyReorder.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  tl.set(others, { visible: false }, 0.45);
  tl.set([space, group], { visible: true }, 0.45);
  move("start", 0.45, 0.01);
  show(input, 0.45);
  tl.set(input.state, { done: 64 }, 0.45);
  go(input, { appear: 1 }, 0.6, 1.8);
  fade(tl, shade, 1, 0.4, 0.4);
  showTitle("Tower output", "64×8×8", 0.4);

  // 2. The 3x3 convolution
  let at = 3.6;
  move("first", at, 3);
  show([filters1, middle], at);
  go(filters1, { all: 1 }, at + 0.4, 2.4);
  go(middle, { appear: 1 }, at + 0.8, 1.8);
  showTitle(CONV, "64 filters, 64×64×3×3 = 36,864 weights", at + 0.4);
  at += 3.2;
  move("firstClose", at, 5.5);
  at = convolve(tl, passes[0], at, 5);

  // 3. Batch norm and ReLU, on the wall alone
  move("middle", at, 2.4);
  go(input, { appear: 0 }, at, 1.2);
  go(filters1, { all: 0 }, at, 1.2);
  showTitle(`${CONV}${ARROW}BN`, "each channel is moved around 0, to a similar range", at + 0.4);
  go(middle, { step1: 1 }, at + 2, 2);
  at += 4.6;
  showTitle(`${CONV}${ARROW}BN${ARROW}ReLU`, "negative numbers become 0", at);
  go(middle, { step2: 1 }, at + 0.8, 2);
  at += 3.8;

  // 4. One filter of the 1x1 convolution
  move("filter", at, 3);
  show([filters2, output], at);
  go(filters2, { hero: 1 }, at + 1, 1.6);
  go(output, { heroAppear: 1 }, at + 1.6, 0.8);
  showTitle("One 1×1 filter", "64 weights, one for each map", at + 0.6);
  tl.set(dots.state, { square, start: LAYER.middle }, at);
  fade(tl, dots.mesh, 0.9, 0.4, at + 2.4);
  fade(tl, target.mesh, 1, 0.4, at + 2.4);
  fade(tl, hero.lines, 0.9, 0.3, at + 2.8);
  tl.to(hero.state, { reach: 1, duration: 1.4, ease: "power1.inOut" }, at + 2.8);
  at += 4.8;
  move("neuron", at, 3);
  tl.to(hero.state, { reach: 2, duration: 1, ease: "power1.inOut" }, at + 0.3);
  fade(tl, hero.lights, 1, 0.1, at + 1.1);
  tl.to(hero.state, { flow: 1, duration: 2.4, ease: "none" }, at + 1.1);
  showTitle(`Score of ${nameOf(from)}${ARROW}${nameOf(to)}`, `64 inputs × 64 weights + bias = ${format(score)}`, at + 0.4);
  go(output, { first: 1 }, at + 3.2, 0.5);
  at += 5.6;

  // 5. All 73 filters on all squares
  for (const mesh of [hero.lines, hero.lights, target.mesh, dots.mesh]) fade(tl, mesh, 0, 0.5, at);
  move("second", at, 3);
  go([filters2, output], { wide: 0 }, at + 0.4, 1, "power1.inOut");
  go(filters2, { all: 1 }, at + 0.8, 2.2);
  go(output, { appear: 1 }, at + 1, 1.8);
  // From now on the hero is like the others
  tl.set(filters2.state, { hero: 0 }, at + 3.1);
  tl.set(output.state, { heroAppear: 0 }, at + 3.1);
  showTitle("Conv 1×1", "73 filters, 73×64 = 4,672 weights", at + 0.6);
  at += 3.2;
  move("secondClose", at, 5.5);
  at = convolve(tl, passes[1], at, 5);

  // 6. The planes alone
  move("planes", at, 2.4);
  go(middle, { appear: 0 }, at, 1.2);
  go(filters2, { all: 0 }, at, 1.2);
  hide([input, filters1], at);
  showTitle("73×8×8", "64 target squares + 9 underpromotions", at + 0.4);
  at += 4.6;

  // 7. Flatten: each plane becomes a row of the table
  move("flatten", at, 2.2);
  show(scores, at);
  showTitle("Flatten", "73×8×8 = 4672 numbers, each plane is one row", at + 0.2);
  go(scores, { flatten: 1 }, at + 1.2, 5);
  at += 6.8;
  move("table", at, 2.4);
  go(output, { appear: 0 }, at, 1.2);
  at += 2.8;

  // 8. Reorder: the columns become the rows of a new table, then the 72 underpromotions follow
  move("turn", at, 1.6);
  showTitle("Reorder", "to_sq × 64 + from_sq → from_sq × 64 + to_sq", at);
  go(scores, { turn: 1 }, at + 1.2, 5.5);
  move("turnClose", at + 1.6, 5.4);
  at += 7.3;
  showTitle("Reorder", "72 underpromotions stay, 504 numbers are dropped", at);
  go(scores, { drop: 1 }, at + 1.2, 2.2);
  go(scores, { promote: 1 }, at + 3, 1.6);
  at += 5.2;
  move("logits", at, 2.4);
  showTitle("Policy logits", "4096 + 72 = 4168 scores, one for each move", at);
  at += 4;

  // 9. The highest score is the best move
  move("board", at, 3);
  fade(tl, board, 1, 0.8, at + 0.8);
  showTitle("Highest score", `${nameOf(from)}${ARROW}${nameOf(to)}: ${format(score)}`, at + 0.6);
  go(scores, { mark: 1 }, at + 1.6, 0.6, "back.out(2)");
  at += 2.8;
  fade(tl, beams.mesh, 0.8, 0.2, at);
  fade(tl, sparks.mesh, 1, 0.1, at);
  tl.to(beam, { reach: 1, duration: 1.4, ease: "power1.in" }, at);
  at += 1.4;
  fade(tl, marked, 1, 0.3, at);
  for (const mesh of arrow.meshes) fade(tl, mesh, 1, 0.3, at + 0.2);
  at += 3;

  // 10. The whole policy head. The numbers go through it again, as at the end of scene 33
  move("end", at, 4);
  show([input, filters1], at);
  go([input, middle, output], { appear: 1 }, at + 0.6, 1.8);
  go([filters1, filters2], { all: 1 }, at + 0.6, 2);
  show(table, at);
  go(table, { flatten: 1 }, at + 0.8, 2.6);
  showTitle("Policy Head", "64×8×8 → 4168 moves", at + 0.6);
  labels.forEach((label, i) => fade(tl, label, 0.85, 0.5, at + 2 + i * 0.12));
  at += 3.6;
  const all = [...passes.map(({ ways }) => ways), scoreWays], frames = passes.map(({ patches }) => patches), RUN = 12;
  passes.forEach(({ patches, start }) => tl.set(patches.state, { square: 0, start }, at - 0.1));
  tl.set(all.map(({ state }) => state), { square: 0, flow: 0 }, at - 0.1);
  for (const { mesh } of frames) fade(tl, mesh, 0.9, 0.6, at);
  for (const { lines, lights } of all) {
    fade(tl, lines, 0.6, 0.8, at);
    fade(tl, lights, 1, 0.8, at);
  }
  go(all, { flow: 5 }, at, RUN + 3);  // the lights do not stop while the last picture stays
  go([...frames, ...all], { square: 63 }, at + 0.4, RUN - 0.4);
  move("endClose", at + 0.6, RUN - 0.6);

  world.policyHead3d = { group, flat };
  return tl;
}
