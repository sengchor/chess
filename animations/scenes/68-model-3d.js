// Scene 68, in 3D: the whole network, ChessNet in ml/model.py. The stem, the residual tower and the two heads of the scenes 33, 48, 58
// and 67 are one model now, with every weight and every neuron. The numbers are those of the trained network for the same position.
//
// From left to right (x): the board, its 19 planes, the stem, the 6 blocks of the tower. Then the result of the tower goes to both heads:
// the policy head is above, the value head below. At first the model is built part by part, then all of it works.
//
// Uses:  tower3d, policyLogits, valueFlatten, valueNeuron, valueOutput, valueTanh, valueHead3d
// Adds:  model3d  { group, flat }, flat: the texts in front of the 3D stage
// The 3D stage is on after this scene, only with the model.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createCaptions } from "../lib/numbers3d.js";
import { createLabel, createPatches, sendPulse } from "../lib/passes3d.js";
import { createFlat } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { runStem } from "../lib/stem.js";
import { createStem, STEM } from "../lib/stem3d.js";
import { createTimeline, fade } from "../lib/timeline.js";
import { neuronAt, SIZE } from "../lib/tower3d.js";
import { createThreads } from "../lib/value3d.js";
import { BLOCK, createTower, SKIP } from "./48-residual-tower-3d.js";
import { createPolicyHead, LAYER as POLICY } from "./58-policy-head-3d.js";
import { createValueHead, LAYER as VALUE } from "./67-value-head-3d.js";

const PARAMETERS = 563034;  // python -m ml.model --blocks 6 --channels 64
const TOWER_END = 6 * BLOCK, HEADS = TOWER_END + 38;  // the x of the last wall of the tower, and of the first ones of the heads
const HEAD = 1.6;  // the heads are larger than the tower, because they are far away in the last picture
const HIGH = { policy: 33, value: -29 };  // the y of the heads
const THREADS = 768;  // from the tower to each head
const FULL = 2.4;  // the number with the brightest light on these threads

const VIEWS = {
  board: { azimuth: -90, elevation: 0, distance: 40, x: STEM.start, y: 0.5, z: 0 },
  planes: { azimuth: -42, elevation: 15, distance: 52, x: STEM.middle - 2, y: 0, z: 0 },
  stem: { azimuth: -36, elevation: 14, distance: 76, x: -15, y: 0, z: 0 },
  tower: { azimuth: -40, elevation: 18, distance: 172, x: 2.4 * BLOCK, y: 3, z: 0 },
  split: { azimuth: -38, elevation: 9, distance: 172, x: TOWER_END + 14, y: 3, z: 0 },
  policy: { azimuth: -30, elevation: 10, distance: 150, x: HEADS + 50, y: HIGH.policy - 1, z: 0 },
  value: { azimuth: -31, elevation: 20, distance: 134, x: HEADS + 47, y: HIGH.value + 1, z: 0 },
  end: { azimuth: -28, elevation: 13, distance: 262, x: 97, y: 23, z: 0 },
  endClose: { azimuth: -41, elevation: 12, distance: 209, x: 70, y: 17.5, z: 0 },
};
const LABEL = 7;

export function model3dScene(world) {
  const { inputs, results, output } = world.tower3d;

  const group = new THREE.Group();
  group.visible = false;  // other scenes use the 3D stage too
  space.add(group);
  const others = space.children.filter((child) => child !== group && !child.isLight);
  /** The layers of a head start at its own x = 0, and it has its own size. */
  const createPlace = (y) => {
    const place = new THREE.Group();
    place.position.set(HEADS, y, 0);
    place.scale.setScalar(HEAD);
    group.add(place);
    return place;
  };

  // 1. The four parts
  const stem = createStem(group, inputs, runStem(inputs).convolution);
  const { wallX, blocks, flights, passes } = createTower(group, results);
  const policy = createPolicyHead(createPlace(HIGH.policy), world), value = createValueHead(createPlace(HIGH.value), world);

  // 2. The last wall of the tower goes to both heads, on silk like that of the skip connections
  const silver = new THREE.Color(SKIP);
  const branches = [HIGH.policy, HIGH.value].map((high) => {
    const threads = createThreads(group, { x: TOWER_END, length: HEADS - TOWER_END, count: THREADS, full: 1 });
    threads.mesh.visible = false;  // until it is used
    for (let i = 0; i < THREADS; i++) {
      const map = i % 64, square = (i * 37 + map * 11) % 64, from = neuronAt(map, Math.floor(square / 8), square % 8);
      threads.set(i, { from, to: { y: from.y * HEAD + high, z: from.z * HEAD }, weight: 0.2, power: Math.min(output[map][square] / FULL, 1), tint: silver });
    }
    threads.update();
    return threads;
  });

  // 3. The patches on all walls of the tower, for the last picture
  const towerPasses = passes.flat(), patches = towerPasses.map(({ start }) => createPatches(group, { square: 0, start }));
  const working = [...patches.map(({ mesh }) => mesh), ...towerPasses.flatMap(({ ways: { lines, lights } }) => [lines, lights])];
  for (const mesh of working) mesh.visible = false;

  // 4. The names of the parts
  const labels = [
    ["Stem", STEM.middle + 6, SIZE / 2 + 7], ["Residual Tower", TOWER_END / 2, SIZE / 2 + 16],
    ["Policy Head", HEADS - 66, HIGH.policy + 12], ["Value Head", HEADS + 52, HIGH.value - SIZE / 2 * HEAD - 17],
  ].map(([name, x, y]) => createLabel(group, name, LABEL, x, y));

  const { flat, shade, showTitle: addTitle } = createCaptions(world.scene);
  const cover = createFlat(new THREE.PlaneGeometry(80, 80), COLORS.background);  // between the last 3D stage and this one
  cover.position.z = -1;
  flat.add(cover);

  const tl = createTimeline();
  const showTitle = (title, line, at) => addTitle(tl, title, line, at);
  const move = (view, at, duration, ease = "sine.inOut") => aim(tl, { ...VIEWS[view], ease }, at, duration);
  const go = (items, values, at, duration, ease = "none") => tl.to([items].flat().map(({ state }) => state), { ...values, duration, ease }, at);
  const put = (items, values, at) => tl.set([items].flat().map(({ state }) => state), values, at);
  const show = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: true }, at);
  /** The layers come one after the other, with their last numbers. */
  const build = (layers, at, step, duration, done = 128) => layers.forEach((layer, n) => {
    const { state } = layer, start = at + n * step;
    show(layer, start);
    for (const name of ["done", "step1", "step2", "relu"]) if (name in state) tl.set(state, { [name]: name === "done" ? done : 1 }, start);
    if ("wide" in state) tl.set(state, { wide: 0 }, start);
    go(layer, "all" in state ? { all: 1 } : { appear: 1 }, start, duration);
  });

  // 1. The value head leaves, and the board is seen from the front
  world.valueHead3d.flat.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.3, 0.1); });
  fade(tl, cover, 1, 0.4, 0);
  tl.set(others, { visible: false }, 0.45);
  tl.set([space, group], { visible: true }, 0.45);
  move("board", 0.45, 0.01);
  fade(tl, stem.board, 1, 0.01, 0.45);
  fade(tl, cover, 0, 0.5, 0.55);
  fade(tl, shade, 1, 0.4, 0.5);
  showTitle("Chess position", "", 0.5);

  // 2. The stem: the 19 planes, 64 filters and the first wall
  let at = 2.2;
  move("planes", at, 2.8);
  tl.set(stem.chips.material, { opacity: 1 }, at);
  tl.to(stem.planes, { spread: 1, duration: 2.6, ease: "none" }, at + 0.4);
  showTitle("Input planes", "19×8×8", at + 0.6);
  at += 3.6;
  move("stem", at, 2.6);
  show([stem.filters, wallX], at);
  go(stem.filters, { all: 1 }, at + 0.3, 1.8);
  go(wallX, { appear: 1 }, at + 0.8, 1.4);
  showTitle("Stem", "19×8×8 → 64×8×8", at + 0.3);
  at += 2.4;
  const { meshes: patchMeshes, state: patchState } = stem.patch, stemWays = [[stem.ways.lines, 0.7], [stem.ways.lights, 1]];
  for (const [mesh, opacity] of [...patchMeshes, ...stemWays]) fade(tl, mesh, opacity, 0.4, at);
  tl.to(stem.ways.state, { flow: 2, duration: 4.4, ease: "none" }, at);
  tl.to([patchState, stem.ways.state], { square: 63.5, duration: 3.8, ease: "none" }, at + 0.4);
  go(wallX, { done: 64 }, at + 0.4, 3.85);
  at += 4.6;
  for (const [mesh] of [...patchMeshes, ...stemWays]) fade(tl, mesh, 0, 0.4, at);

  // 3. The tower: each block gets the result of the one before
  move("tower", at, 5.4);
  showTitle("Residual Tower", "6 blocks, 64×8×8 → 64×8×8", at + 0.4);
  blocks.forEach(({ filters1, middle, filters2, correction, sum, wires }, b) => {
    const start = at + 0.6 + b * 0.75;
    build([filters1, middle, filters2, correction, sum], start, 0.17, 0.9);
    show(wires, start);
    go(wires, { grow: 1 }, start + 0.2, 1.1, "power1.inOut");
  });
  at += 6.6;

  // 4. Both heads get the same numbers
  const { layers: policyLayers, scores, table, scoreWays } = policy, { layers: valueLayers, pass, moves, silk, last } = value;
  move("split", at, 3);
  show(branches, at + 1.4);
  put(branches, { opacity: 0.8, spread: 1 }, at + 1.4);
  go(branches, { reach: 1 }, at + 1.6, 1.8, "power1.inOut");
  go(branches, { flow: 2 }, at + 1.6, 4.4);
  build([policyLayers.input], at + 2.8, 0, 1.2);
  build([valueLayers.input], at + 2.8, 0, 1.2);
  showTitle("Two heads", "both get the same 64×8×8", at + 0.6);
  at += 5.2;

  // 5. The policy head and its best move
  move("policy", at, 3);
  showTitle("Policy Head", "which move should I play?", at + 0.4);
  build([policyLayers.filters1, policyLayers.middle, policyLayers.filters2, policyLayers.output], at + 1, 0.4, 1.2);
  show([table, scores], at + 2.8);
  go([table, scores], { flatten: 1 }, at + 2.8, 1.8);
  go(scores, { turn: 1 }, at + 4.4, 2);
  go(scores, { drop: 1 }, at + 5, 1.2);
  go(scores, { promote: 1 }, at + 5.6, 0.9);
  fade(tl, policy.board, 1, 0.8, at + 5);
  go(scores, { mark: 1 }, at + 6.6, 0.5, "back.out(2)");
  at += 7.1;
  fade(tl, policy.beams.mesh, 0.8, 0.2, at);
  fade(tl, policy.sparks.mesh, 1, 0.1, at);
  tl.to(policy.beam, { reach: 1, duration: 1, ease: "power1.in" }, at);
  at += 1;
  fade(tl, policy.marked, 1, 0.3, at);
  for (const mesh of policy.arrow.meshes) fade(tl, mesh, 1, 0.3, at + 0.2);
  at += 1.8;

  // 6. The value head and its value
  move("value", at, 3);
  showTitle("Value Head", "who is winning?", at + 0.4);
  build([valueLayers.filters, valueLayers.maps], at + 1, 0.4, 1.2);
  show([valueLayers.list, moves, silk, last], at + 2);
  put([moves, silk, last], { spread: 1 }, at + 2);
  put(moves, { opacity: 0.7 }, at + 2);
  put(silk, { opacity: 0.28 }, at + 2);
  put(last, { opacity: 1 }, at + 2);
  go([valueLayers.list], { flatten: 1 }, at + 2.2, 1.8);
  go(moves, { reach: 1 }, at + 2.2, 1.6, "power1.inOut");
  build([valueLayers.row], at + 3.4, 0, 1);
  go(silk, { reach: 1 }, at + 3.6, 1.2, "power1.inOut");
  go(last, { reach: 1 }, at + 4.6, 1, "power1.inOut");
  build([valueLayers.neuron], at + 5.2, 0, 0.6, 1);
  value.gauge.forEach((mesh) => fade(tl, mesh, 1, 0.5, at + 5.2));
  go([moves, silk, last], { flow: 1 }, at + 2.2, 6);
  at += 6;
  fade(tl, value.beams.mesh, 0.8, 0.2, at);
  fade(tl, value.sparks.mesh, 1, 0.1, at);
  tl.to(value.beam, { reach: 1, duration: 0.9, ease: "power1.in" }, at);
  at += 0.9;
  for (const mesh of [value.point, value.pointText]) fade(tl, mesh, 1, 0.3, at);
  at += 1.8;

  // 7. The whole model. Only the network stays: both boards and the line from loss to win leave
  const around = [
    stem.board, policy.board, policy.marked, ...policy.arrow.meshes, policy.beams.mesh, policy.sparks.mesh,
    ...value.gauge, value.point, value.pointText, value.beams.mesh, value.sparks.mesh,
  ];
  for (const mesh of around) fade(tl, mesh, 0, 0.8, at);
  move("end", at, 4.6);
  showTitle("The whole model", `${PARAMETERS.toLocaleString("en-US")} parameters`, at + 0.6);
  labels.forEach((label, i) => fade(tl, label, 0.9, 0.5, at + 2.4 + i * 0.25));
  at += 4.2;

  // 8. All of it at work: the numbers go from the board to both answers
  const RUN = 15, REST = 3, TIMES = 3, headPasses = [...policy.passes, pass];
  const ways = [stem.ways, ...towerPasses.map((item) => item.ways), ...headPasses.map((item) => item.ways), scoreWays];
  const frames = [...patches, ...headPasses.map((item) => item.patches)], threads = [...branches, moves, silk, last];
  tl.set(working, { visible: true }, at - 0.1);
  put([...ways, ...threads], { flow: 0 }, at - 0.1);
  put([...ways, ...frames, stem.patch], { square: 0 }, at - 0.1);
  for (const { lines, lights } of ways) {
    fade(tl, lines, 0.7, 0.8, at);
    fade(tl, lights, 1, 0.8, at);
  }
  for (const { mesh } of frames) fade(tl, mesh, 0.6, 0.6, at);
  for (const [mesh, opacity] of patchMeshes) fade(tl, mesh, opacity, 0.6, at);
  go(blocks.map(({ wires }) => wires), { opacity: 0.35 }, at, 1.2);  // so that they do not hide the lines
  go([...ways, ...threads], { flow: 6 }, at, RUN + REST);  // the lights do not stop while the last picture stays
  go([...ways, ...frames, stem.patch], { square: 63 }, at + 0.4, RUN - 0.4);
  move("endClose", at + 0.4, RUN - 0.4);

  // The light goes through the stem and the tower, and then through both heads at the same time
  const trunk = [stem.filters, wallX, ...blocks.flatMap(({ wires, ...rest }) => Object.values(rest))], flying = flights.flat();
  const heads = [...Object.values(policyLayers), table, scores, ...Object.values(valueLayers)];
  const first = STEM.planes - 6, end = HEADS + HEAD * (Math.max(POLICY.logits, VALUE.neuron) + 8);
  show(flying, at);
  put(flights.map(([over]) => over), { scale: 1.7, light: 0.78 }, at);  // as at the end of scene 48
  for (let n = 0; n < TIMES; n++) {
    const start = at + n * RUN / TIMES, duration = RUN / TIMES - 0.1;
    sendPulse(tl, trunk, first, end, start, duration);
    sendPulse(tl, heads, (first - HEADS) / HEAD, (end - HEADS) / HEAD, start, duration);
    put(flying, { flow: 0 }, start);
    go(flying, { flow: 1 }, start, duration);
  }

  world.model3d = { group, flat };
  return tl;
}
