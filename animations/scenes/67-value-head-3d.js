// Scene 67, in 3D: the value head with every neuron. The numbers are those of the trained network for the position of the last
// scenes (lib/value.js), with the colours of scene 33 and the layers of scene 58.
//
// From left to right (x): the maps of the tower, the 8 filters of the 1x1 convolution, their 8 maps, the list of 512 numbers after the
// Flatten, the 128 neurons of the first linear layer, the only neuron of the last one, and the value between loss and win. Between the
// linear layers each thread is a weight. One neuron after the other gets all numbers, and later only the strongest weights are
// drawn: all 65,536 would hide each other.
//
// Uses:  tower3d, valueFlatten, valueNeuron, valueOutput, valueTanh, valueResult
// Adds:  valueHead3d  { group, flat }, flat: the texts in front of the 3D stage
// The 3D stage is on after this scene, only with the value head.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { FULL as LINEAR_FULL } from "../lib/linear.js";
import { COLOR, createCaptions, createGlow, createState, format } from "../lib/numbers3d.js";
import { convolve, createLabel, createPatches, createWays, sendPulse } from "../lib/passes3d.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { createTimeline, fade } from "../lib/timeline.js";
import { createFilters, createWall, FILTER_LENGTH, neuronAt, VALUE_MAPS } from "../lib/tower3d.js";
import { runValueSteps, valueHidden, valueLayer, valueOutput } from "../lib/value.js";
import { CENTER, createFan3d, createList, createNeuron, createRow, createThreads, listAt, rowAt } from "../lib/value3d.js";

/** The x of the layers. The first ones are as far from each other as in scene 58. */
export const LAYER = { input: 0, filters: 3.7, maps: 12.4, list: 23, row: 39, neuron: 51, scale: 61 };
/** The numbers with the largest ball. */
const FULL = { input: 2.4, convolution: 4, batchNorm: 2.4, row: 4 };
const THICK = 2.4;  // the 1x1 filters have only one row of cubes
const FULL_OUTPUT = 0.12;  // the weight of the last layer with the strongest thread
const SILK = 12;  // threads for each neuron, when all are shown together
const NEURON_SIZE = 0.8;
const GAUGE = { half: 5.5, width: 0.14, tick: 1, size: 1.5, point: 0.5 };  // from loss to win, in the units of the 3D stage

const VIEWS = {
  start: { azimuth: -56, elevation: 7, distance: 42, x: 0, y: 0, z: 0 },
  filters: { azimuth: -9, elevation: 10, distance: 57, x: 7, y: 1, z: 0 },
  filtersClose: { azimuth: -16, elevation: 12, distance: 53, x: 7.5, y: 1, z: 0 },
  maps: { azimuth: -52, elevation: 7, distance: 27, x: LAYER.maps, y: 0.6, z: 0 },
  flatten: { azimuth: -34, elevation: 9, distance: 52, x: LAYER.maps + 5, y: 1, z: 0 },
  one: { azimuth: -30, elevation: 20, distance: 50, x: LAYER.list + 8, y: 1, z: 0 },
  all: { azimuth: -44, elevation: 26, distance: 49, x: LAYER.list + 8, y: 1, z: 0 },
  row: { azimuth: -52, elevation: 20, distance: 33, x: LAYER.row, y: 1, z: 0 },
  neuron: { azimuth: -36, elevation: 22, distance: 36, x: LAYER.row + 6, y: 1, z: 0 },
  value: { azimuth: -40, elevation: 9, distance: 32, x: LAYER.neuron + 5, y: 0.8, z: 0 },
  end: { azimuth: -26, elevation: 24, distance: 84, x: 28.5, y: -2.5, z: 0 },
  endClose: { azimuth: -33, elevation: 27, distance: 80, x: 27.5, y: -3, z: 0 },
};
const LABEL = { size: 1.4, wall: { y: -24, z: -15 }, maps: { y: -8, z: 3 }, list: { y: -13.6, z: 0 }, row: { y: -2.2, z: 10.5 }, neuron: { y: 3, z: 0 } };
const ARROW = " → ";

/**
 * The value head in `group`, still hidden. Returns { layers, after, pass, moves, fan, silk, last, gauge, point, pointText, beams, sparks, beam }.
 * after: the 128 numbers after ReLU. pass: the 1x1 convolution, as for convolve(). moves, silk, last: the threads to the list, to the 128 neurons and to
 * the last one, fan: those of one neuron after the other. gauge: the line from loss to win, point, pointText: the value on it. beam: its line `beams` with the light `sparks`.
 */
export function createValueHead(group, world) {
  const inputs = world.tower3d.output, steps = runValueSteps(inputs), { numbers } = world.valueFlatten, sums = world.valueNeuron.outputs;
  const { value } = world.valueTanh, after = sums.map((number) => Math.max(number, 0));
  const add = (item) => {
    item.mesh.visible = false;  // until it is used
    group.add(item.mesh);
    return item;
  };

  // 1. The layers
  const input = add(createWall([{ maps: inputs, full: FULL.input }], { x: LAYER.input }));
  const filters = add(createFilters(valueLayer, { x: LAYER.filters, kernel: 1, thick: THICK, layout: VALUE_MAPS }));
  const maps = add(createWall([
    { maps: steps.convolution, full: FULL.convolution }, { maps: steps.batchNorm, full: FULL.batchNorm }, { maps: steps.relu, full: FULL.batchNorm },
  ], { x: LAYER.maps, layout: VALUE_MAPS }));
  const list = add(createList(steps.relu, { from: LAYER.maps, x: LAYER.list, full: FULL.batchNorm }));
  const row = add(createRow(sums, { x: LAYER.row, full: FULL.row }));
  const neuron = add(createNeuron(value, { x: LAYER.neuron, size: NEURON_SIZE }));

  // 2. What goes between them
  const pass = {
    walls: [input, filters, maps], start: LAYER.input, end: LAYER.maps, filters: LAYER.filters, outputs: steps.convolution, full: FULL.convolution,
    layout: VALUE_MAPS, each: 14, patches: createPatches(group, { square: 0, cells: 1 }),
  };
  pass.ways = createWays(group, pass);
  // From each neuron of the 8 maps to its place in the list. The maps start at a8, the list at a1
  const moves = add(createThreads(group, { x: LAYER.maps, length: LAYER.list - LAYER.maps, count: numbers.length, full: FULL.batchNorm }));
  numbers.forEach((number, i) => {
    const from = neuronAt(Math.floor(i / 64), 7 - Math.floor(i % 64 / 8), i % 8, 1, VALUE_MAPS);
    moves.set(i, { from, to: listAt(i), weight: number, power: Math.min(number / FULL.batchNorm, 1) });
  });
  moves.update();
  const { weights } = valueHidden, first = { x: LAYER.list, length: LAYER.row - LAYER.list };
  const fan = add(createFan3d(group, { ...first, numbers, brightest: FULL.batchNorm, weights }));
  const strongest = weights.flatMap((all, n) => all.map((weight, i) => ({ weight, i, n })).sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, SILK));
  const silk = add(createThreads(group, { ...first, count: strongest.length, full: LINEAR_FULL.weight }));
  strongest.forEach(({ weight, i, n }, t) => silk.set(t, { from: listAt(i), to: rowAt(n), weight, power: Math.min(numbers[i] / FULL.batchNorm, 1) }));
  silk.update();
  const last = add(createThreads(group, { x: LAYER.row, length: LAYER.neuron - LAYER.row, count: after.length, full: FULL_OUTPUT }));
  after.forEach((number, n) => last.set(n, { from: rowAt(n), to: CENTER, weight: valueOutput.weights[0][n], power: Math.min(number / 1.5, 1) }));
  last.update();

  // 3. The value between loss and win, upright. It looks to the left, as the board of scene 58
  const root = new THREE.Group();
  root.position.x = LAYER.scale;
  root.rotation.y = -Math.PI / 2;
  group.add(root);
  const place = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    mesh.material.fog = false;
    root.add(mesh);
    return mesh;
  };
  const bar = (width, height, y) => {
    const mesh = place(createFlat(unitPlane, COLORS.mutedText), 0, y);
    mesh.scale.set(width, height, 1);
    return mesh;
  };
  const gauge = [bar(GAUGE.width, 2 * GAUGE.half, 0), ...[["Win", 1, COLOR.positive], ["Draw", 0, COLORS.text], ["Loss", -1, COLOR.negative]].flatMap(([name, at, color]) => [
    bar(GAUGE.tick, GAUGE.width, at * GAUGE.half),
    place(createText(name, { size: GAUGE.size, color: `#${new THREE.Color(color).getHexString()}`, weight: 600 }), 2.8, at * GAUGE.half),
  ])];
  const valueY = value * GAUGE.half;
  const point = place(createFlat(new THREE.CircleGeometry(GAUGE.point, 48), COLORS.highlight), 0, valueY, 0.1);
  const pointText = place(createText(format(value), { size: GAUGE.size, color: `#${COLOR.positive.getHexString()}`, weight: 600 }), -2.4, valueY);
  const beams = createGlow(group).createLines(1), sparks = createGlow(group).createLights(1, 2.6);
  /** From 0 to 1 a line goes from the neuron to the value. */
  const beam = createState({ reach: 0 }, ({ reach }) => {
    const start = { x: LAYER.neuron, y: 0, z: 0 }, tip = { x: LAYER.neuron + (LAYER.scale - 0.15 - LAYER.neuron) * reach, y: valueY * reach, z: 0 };
    beams.set(0, start, COLOR.positive, 0.9);
    beams.set(1, tip, COLOR.positive, 0.9);
    sparks.set(0, tip, COLOR.positive, reach > 0 && reach < 1 ? 1 : 0);
    beams.update();
    sparks.update();
  });

  return { layers: { input, filters, maps, list, row, neuron }, after, pass, moves, fan, silk, last, gauge, point, pointText, beams, sparks, beam };
}

export function valueHead3dScene(world) {
  const { sum } = world.valueOutput, { value } = world.valueTanh;

  const group = new THREE.Group();
  group.visible = false;  // other scenes use the 3D stage too
  space.add(group);
  const others = space.children.filter((child) => child !== group && !child.isLight);
  // The layers, what goes between them, and the value
  const { layers, after, pass, moves, fan, silk, last, gauge, point, pointText, beams, sparks, beam } = createValueHead(group, world);
  const { input, filters, maps, list, row, neuron } = layers;

  // The names of the layers
  const labels = [
    ["Tower output", LAYER.input - 4, LABEL.wall], ["Conv 1×1", LAYER.filters + FILTER_LENGTH / 2, LABEL.maps], ["ReLU", LAYER.maps + 1, LABEL.maps],
    ["Flatten", LAYER.list, LABEL.list], ["Linear, ReLU", LAYER.row, LABEL.row], ["Linear, tanh", LAYER.neuron, LABEL.neuron],
  ].map(([name, x, { y, z }]) => createLabel(group, name, LABEL.size, x, y, z));

  const { flat, shade, showTitle: addTitle } = createCaptions(world.scene);
  const tl = createTimeline();
  const showTitle = (title, line, at) => addTitle(tl, title, line, at);
  const move = (view, at, duration, ease = "sine.inOut") => aim(tl, { ...VIEWS[view], ease }, at, duration);
  const go = (items, values, at, duration, ease = "none") => tl.to([items].flat().map(({ state }) => state), { ...values, duration, ease }, at);
  const show = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: true }, at);
  const hide = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: false }, at);

  // 1. The flat line leaves. The wall is the result of the tower
  world.valueResult.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  tl.set(others, { visible: false }, 0.45);
  tl.set([space, group], { visible: true }, 0.45);
  move("start", 0.45, 0.01);
  show(input, 0.45);
  tl.set(input.state, { done: 64 }, 0.45);
  go(input, { appear: 1 }, 0.6, 1.8);
  fade(tl, shade, 1, 0.4, 0.4);
  showTitle("Tower output", "64×8×8", 0.4);

  // 2. The 1x1 convolution
  let at = 3.6;
  move("filters", at, 3);
  show([filters, maps], at);
  go(filters, { all: 1 }, at + 0.4, 2.4);
  go(maps, { appear: 1 }, at + 0.8, 1.8);
  showTitle("Conv 1×1", "8 filters, 8×64 = 512 weights", at + 0.4);
  at += 3.2;
  move("filtersClose", at, 5.5);
  at = convolve(tl, pass, at, 5);

  // 3. Batch norm and ReLU, on the 8 maps alone
  move("maps", at, 2.4);
  go(input, { appear: 0 }, at, 1.2);
  go(filters, { all: 0 }, at, 1.2);
  showTitle(`Conv 1×1${ARROW}BN`, "each channel is moved around 0, to a similar range", at + 0.4);
  go(maps, { step1: 1 }, at + 2, 1.6);
  at += 4.2;
  showTitle(`Conv 1×1${ARROW}BN${ARROW}ReLU`, "negative numbers become 0", at);
  go(maps, { step2: 1 }, at + 0.8, 1.6);
  at += 3.4;

  // 4. Flatten
  move("flatten", at, 2.4);
  hide([input, filters], at);
  show(list, at);
  showTitle("Flatten", "8×8×8 = 512 numbers, one long list", at + 0.2);
  go(list, { flatten: 1 }, at + 1.6, 4.4);
  at += 7;

  // 5. The first linear layer: one neuron, then all of them
  move("one", at, 2.6);
  go(maps, { appear: 0 }, at, 1.2);
  show([row, fan], at);
  go(row, { appear: 1 }, at + 0.6, 1.4);
  showTitle("Linear: one neuron", "512 numbers × 512 weights + bias", at + 0.4);
  tl.set(fan.state, { opacity: 1 }, at);
  go(fan, { reach: 1 }, at + 2.2, 1.4, "power1.inOut");
  go(fan, { flow: 1 }, at + 3.8, 1.6);
  go(row, { done: 1 }, at + 5.3, 0.4);
  at += 6.4;
  showTitle("Linear", "128 neurons, 512×128 = 65,536 weights", at);
  move("all", at, 8);
  go(fan, { neuron: 127 }, at + 0.4, 7, "sine.inOut");
  go(row, { done: 128 }, at + 0.4, 7, "sine.inOut");
  at += 7.6;
  show(silk, at);
  tl.set(silk.state, { reach: 1, spread: 1 }, at);
  go(fan, { opacity: 0 }, at, 0.8);
  go(silk, { opacity: 0.55 }, at, 0.8);
  go(silk, { flow: 1 }, at, 3);
  at += 3;

  // 6. ReLU
  move("row", at, 2.4);
  go(silk, { opacity: 0 }, at, 1);
  go(list, { flatten: 0 }, at + 1, 0.01);  // it is behind the camera
  hide([fan, maps, list], at + 1);
  showTitle(`Linear${ARROW}ReLU`, `${after.filter((number) => number > 0).length} of 128 numbers stay above 0`, at + 0.4);
  go(row, { relu: 1 }, at + 2.2, 2);
  at += 5.4;

  // 7. The last linear layer
  move("neuron", at, 2.4);
  show([neuron, last], at);
  go(neuron, { appear: 1 }, at + 0.8, 0.6, "back.out(2)");
  showTitle("Linear: only one neuron", `128 numbers × 128 weights + bias = ${format(sum)}`, at + 0.4);
  tl.set(last.state, { opacity: 1 }, at);
  go(last, { reach: 1 }, at + 1.8, 1.2, "power1.inOut");
  go(last, { flow: 1 }, at + 3.2, 1.6);
  go(neuron, { done: 1 }, at + 4.6, 0.6);
  at += 6.2;

  // 8. The value
  move("value", at, 2.6);
  showTitle("tanh", `tanh(${format(sum)}) = ${format(value)}`, at + 0.2);
  gauge.forEach((mesh) => fade(tl, mesh, 1, 0.5, at + 1.4));
  at += 2.8;
  fade(tl, beams.mesh, 0.8, 0.2, at);
  fade(tl, sparks.mesh, 1, 0.1, at);
  tl.to(beam, { reach: 1, duration: 1.2, ease: "power1.in" }, at);
  at += 1.2;
  for (const mesh of [point, pointText]) fade(tl, mesh, 1, 0.3, at);
  at += 2.6;

  // 9. The whole value head. The numbers go through it again, as at the end of scene 58
  move("end", at, 4);
  show([input, filters, maps, list], at);
  go([input, maps], { appear: 1 }, at + 0.6, 1.8);
  go(filters, { all: 1 }, at + 0.6, 2);
  go(list, { flatten: 1 }, at + 0.8, 2.6);
  show(moves, at);
  tl.set(moves.state, { reach: 1, spread: 1 }, at);
  go(moves, { opacity: 0.7 }, at + 2.4, 1);
  go(silk, { opacity: 0.28 }, at + 2.4, 1);
  showTitle("Value Head", `64×8×8${ARROW}one value`, at + 0.6);
  labels.forEach((label, i) => fade(tl, label, 0.85, 0.5, at + 2 + i * 0.12));
  at += 3.6;
  const RUN = 12, REST = 3, TIMES = 3, { patches, ways } = pass;
  tl.set([patches.state, ways.state], { square: 0 }, at - 0.1);
  tl.set(ways.state, { flow: 0 }, at - 0.1);
  tl.set(last.state, { spread: 1 }, at);
  tl.set([silk.state, last.state], { flow: 0 }, at);
  for (const [mesh, opacity] of [[patches.mesh, 0.9], [ways.lines, 0.6], [ways.lights, 1]]) fade(tl, mesh, opacity, 0.8, at);
  go([ways, moves, silk, last], { flow: 5 }, at, RUN + REST);  // the lights do not stop while the last picture stays
  go([patches, ways], { square: 63 }, at + 0.4, RUN - 0.4);
  for (let n = 0; n < TIMES; n++) sendPulse(tl, Object.values(layers), -6, LAYER.neuron + 8, at + n * RUN / TIMES, RUN / TIMES - 0.1);
  move("endClose", at + 0.6, RUN - 0.6);

  world.valueHead3d = { group, flat };
  return tl;
}
