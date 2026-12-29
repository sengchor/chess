// Scene 48, in 3D: the residual tower with every weight and every neuron. The numbers are those of the trained network
// for the position of the last scenes (lib/tower.js), with the colours of scene 33.
//
// From left to right (x) the layers of block 1: the wall x, the 64 filters of the first
// convolution, the wall after it, the filters of the second one, the wall F(x) and the wall x + F(x). The skip connection
// is made of fine wires over the block. First block 1 step by step, then all 6 blocks.
//
// Uses:  convolution19, blockSight
// Adds:  tower3d  { group, flat }, flat: the texts in front of the 3D stage
// The 3D stage is on after this scene, only with the tower.
import * as THREE from "three";
import { createRandom } from "../lib/boxes.js";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { COLOR, createCaptions, createGlow, createState, format, signColor, squareAt, strengthOf } from "../lib/numbers3d.js";
import { createText } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { runStem } from "../lib/stem.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { runTower, towerLayers } from "../lib/tower.js";
import {
  CELL, createFilters, createFlight, createWall, createWires, FILTER_LENGTH, neuronAt, SIZE, tileAt, weightAt,
} from "../lib/tower3d.js";

const MARK = new THREE.Color(GROUP_COLORS.orange);  // the 3 x 3 patches and the neuron that they give
const SKIP = 0xaeb6c8;  // the silk of the skip connections, bright silver
const COUNT = 64;

/** The x of the layers in a block. The sum is the wall x of the next block. */
const LAYER = { x: 0, filters1: 3.7, middle: 12.4, filters2: 16.1, correction: 23.2, sum: 30 };
const BLOCK = LAYER.sum;

const HERO = 35;         // the filter that is explained. Its map has positive and negative numbers
const HERO_SQUARE = 34;  // where one neuron is explained
const WIDE = { filter: 3.2, map: 2.2 };  // while it works alone

/** The numbers with the largest ball. It is the same for x, F(x) and their sum, so they can be compared. */
const FULL = { x: 1.7, convolution: 2.6, batchNorm: 2.2 };

const VIEWS = {
  start: { azimuth: -56, elevation: 7, distance: 42, x: 0, y: 0, z: 0 },
  filter: { azimuth: -36, elevation: 12, distance: 44, x: 4.5, y: 0, z: 0 },
  neuron: { azimuth: -30, elevation: 9, distance: 27, x: 7, y: -0.5, z: 0 },
  all: { azimuth: -34, elevation: 14, distance: 52, x: 5.5, y: 0, z: 0 },
  allClose: { azimuth: -42, elevation: 11, distance: 50, x: 6, y: 0, z: 0 },
  middle: { azimuth: -54, elevation: 7, distance: 42, x: LAYER.middle, y: 0, z: 0 },
  second: { azimuth: -40, elevation: 12, distance: 50, x: LAYER.middle + 6, y: 0, z: 0 },
  correction: { azimuth: -54, elevation: 7, distance: 42, x: LAYER.correction, y: 0, z: 0 },
  skip: { azimuth: -27, elevation: 6, distance: 96, x: 14, y: -1.5, z: 0 },
  sum: { azimuth: -46, elevation: 10, distance: 54, x: LAYER.sum - 2, y: 1, z: 0 },
  block: { azimuth: -33, elevation: 7, distance: 96, x: 14, y: -1.5, z: 0 },
  tower: { azimuth: -40, elevation: 18, distance: 168, x: 2.5 * BLOCK, y: 4, z: 0 },
  end: { azimuth: -26, elevation: 15, distance: 176, x: 2.75 * BLOCK, y: 4, z: 0 },
};
const LABEL = { block: 4, layer: 1.35, above: SIZE * 0.93, below: -SIZE / 2 - 2 };

const { lerp, clamp } = THREE.MathUtils;
const between = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), z: lerp(a.z, b.z, t) });

export function residualTower3dScene(world) {
  const inputs = world.convolution19.planes.map(({ squares }) => {
    const plane = new Array(64).fill(0);
    for (const sq of squares) plane[(7 - Math.floor(sq / 8)) * 8 + (sq % 8)] = 1;
    return plane;
  });
  const results = runTower(runStem(inputs).relu);

  const group = new THREE.Group();
  group.visible = false;  // other scenes use the 3D stage too
  space.add(group);
  const others = space.children.filter((child) => child !== group && !child.isLight);
  const add = (item) => {
    item.mesh.visible = false;  // until it is used
    group.add(item.mesh);
    return item;
  };

  // 1. The layers
  const wallX = add(createWall([{ maps: results[0].x, full: FULL.x }], { x: 0 }));
  const blocks = results.map((result, b) => {
    const start = b * BLOCK, [first, second] = towerLayers[b];
    return {
      filters1: add(createFilters(first, { x: start + LAYER.filters1, ...(b === 0 && { hero: HERO, heroWidth: WIDE.filter }) })),
      middle: add(createWall([
        { maps: result.convolution1, full: FULL.convolution }, { maps: result.batchNorm1, full: FULL.batchNorm }, { maps: result.relu1, full: FULL.batchNorm },
      ], { x: start + LAYER.middle, ...(b === 0 && { hero: HERO, heroWidth: WIDE.map, square: HERO_SQUARE }) })),
      filters2: add(createFilters(second, { x: start + LAYER.filters2 })),
      correction: add(createWall([
        { maps: result.convolution2, full: FULL.convolution }, { maps: result.correction, full: FULL.x },
      ], { x: start + LAYER.correction })),
      sum: add(createWall([{ maps: result.sum, full: FULL.x }, { maps: result.output, full: FULL.x }], { x: start + LAYER.sum })),
      wires: add(createWires(SKIP, { x: start, length: BLOCK })),
    };
  });
  const [block1] = blocks, later = blocks.slice(1);
  const flights = [
    add(createFlight({ maps: results[0].x, full: FULL.x }, { x: 0, length: BLOCK, over: true })),
    add(createFlight({ maps: results[0].correction, full: FULL.x }, { x: LAYER.correction, length: LAYER.sum - LAYER.correction, time: 0.4 })),
  ];

  // 2. The 3 x 3 patches: at the same place on all 64 maps, and a frame around the neuron that they give
  const { createLines } = createGlow(group, { soft: true }), { createLights } = createGlow(group);
  const patches = createLines(COUNT * 4), target = createLines(4);
  const drawFrame = (lines, i, x, { y, z }, size) => {
    const corners = [[-1, -1], [-1, 1], [1, 1], [1, -1]].map(([a, b]) => ({ x, y: y + a * size / 2, z: z + b * size / 2 }));
    corners.forEach((corner, n) => {
      lines.set((i * 4 + n) * 2, corner, MARK, 1);
      lines.set((i * 4 + n) * 2 + 1, corners[(n + 1) % 4], MARK, 1);
    });
  };
  /** start: the x of the wall with the patches. */
  const patch = createState({ square: HERO_SQUARE, start: 0 }, ({ square, start }) => {
    const { row, col } = squareAt(square);
    for (let k = 0; k < COUNT; k++) drawFrame(patches, k, start - 0.1, neuronAt(k, row, col), 3 * CELL);
    patches.update();
  });
  const heroPlace = { x: LAYER.middle, ...neuronAt(HERO, Math.floor(HERO_SQUARE / 8), HERO_SQUARE % 8, WIDE.map) };
  drawFrame(target, 0, LAYER.middle - 0.4, heroPlace, WIDE.map * CELL);

  // 3. One filter: a line from each of the 576 inputs to its weight, and on to the neuron. A line from an
  // input of 0 is almost dark
  const LINKS = COUNT * 9, heroLines = createLines(LINKS * 2), heroLights = createLights(LINKS, 0.9);
  const links = towerLayers[0][0].weights[HERO].map((weight, j) => {
    const p = Math.floor(j / 9), i = j % 9;
    const row = Math.floor(HERO_SQUARE / 8) + Math.floor(i / 3) - 1, col = HERO_SQUARE % 8 + i % 3 - 1;
    const through = weightAt(HERO, p, i, WIDE.filter);
    return {
      p, tint: signColor(weight), strength: Math.min(Math.abs(results[0].x[p][row * 8 + col] * weight) / 0.15, 1) ** 0.7,
      from: { x: 0, ...neuronAt(p, row, col) }, through: { ...through, x: LAYER.filters1 + through.x },
    };
  });
  /** reach: 0 to 2, how far the lines go. flow: 0 to 1, the numbers go to the neuron. */
  const hero = createState({ reach: 0, flow: 0 }, ({ reach, flow }) => {
    links.forEach(({ p, tint, strength, from, through }, j) => {
      const light = 0.05 + 0.6 * strength;
      heroLines.set(j * 4, from, tint, light);
      heroLines.set(j * 4 + 1, between(from, through, clamp(reach, 0, 1)), tint, light);
      heroLines.set(j * 4 + 2, through, tint, light);
      heroLines.set(j * 4 + 3, between(through, heroPlace, clamp(reach - 1, 0, 1)), tint, light);
      const t = clamp((flow - 0.3 * p / COUNT) / 0.7, 0, 1) * 2, moving = t > 0 && t < 2;
      heroLights.set(j, t < 1 ? between(from, through, t) : between(through, heroPlace, t - 1), t < 1 ? COLOR.positive : tint, moving ? 0.35 * strength : 0);
    });
    heroLines.update();
    heroLights.update();
  });

  // 4. All filters: each one gets numbers from all 64 maps. Only some of these lines are drawn
  const WAYS = COUNT * 3, allLines = createLines(WAYS + COUNT), allLights = createLights(WAYS, 0.9);
  const random = createRandom(8);
  const ways = Array.from({ length: WAYS }, (_, n) => ({ map: Math.floor(random() * COUNT), filter: n % COUNT, delay: random() }));
  const outputs = [results[0].convolution1, results[0].convolution2];
  /** layer: 0 or 1, the convolution of block 1. flow: how often the lights went through it. */
  const together = createState({ layer: 0, square: 0, flow: 0 }, ({ layer, square, flow }) => {
    const { i, row, col } = squareAt(square), which = Math.round(layer), start = which * LAYER.middle;
    const end = which === 0 ? LAYER.middle : LAYER.correction;
    ways.forEach(({ map, filter, delay }, n) => {
      const tile = tileAt(filter), value = outputs[which][filter][i], tint = signColor(value);
      const points = [
        { x: start, ...neuronAt(map, row, col) }, { x: start + LAYER.filters1 - 0.1, ...tile },
        { x: start + LAYER.filters1 + FILTER_LENGTH + 0.1, ...tile }, { x: end, ...neuronAt(filter, row, col) },
      ];
      allLines.set(n * 2, points[0], COLOR.positive, 0.22);
      allLines.set(n * 2 + 1, points[1], COLOR.positive, 0.22);
      if (n < COUNT) {
        const strength = 0.3 + 0.7 * strengthOf(value, FULL.convolution);
        allLines.set((WAYS + n) * 2, points[2], tint, strength);
        allLines.set((WAYS + n) * 2 + 1, points[3], tint, strength);
      }
      const t = ((flow + delay) % 1) * 3, s = Math.floor(t);
      allLights.set(n, between(points[s], points[s + 1], t - s), s === 0 ? COLOR.positive : tint, 0.8);
    });
    allLines.update();
    allLights.update();
  });

  // 5. The names of the layers and blocks. They always look at the camera
  const createLabel = (value, size, x, y, z = 0) => {
    const label = createText(value, { size, color: COLORS.text, weight: 600 });
    Object.assign(label.material, { fog: false, depthTest: false });
    label.position.set(x, y, z);
    label.renderOrder = 2000;
    label.onBeforeRender = (renderer, scene, camera) => {
      label.quaternion.copy(camera.quaternion);
      label.updateMatrixWorld();
    };
    group.add(label);
    return label;
  };
  const layerLabels = [["x", LAYER.x], ["Conv 3\u00d73", LAYER.filters1 + FILTER_LENGTH * 0.37], ["ReLU", LAYER.middle], ["Conv 3\u00d73", LAYER.filters2 + FILTER_LENGTH * 0.37], ["F(x)", LAYER.correction], ["x + F(x)", LAYER.sum]]
    .map(([value, x]) => createLabel(value, LABEL.layer, x, LABEL.below, SIZE / 2));
  const blockLabels = blocks.map((_, b) => createLabel(`Block ${b + 1}`, LABEL.block, (b + 0.5) * BLOCK, LABEL.above));

  const { flat, shade, showTitle: addTitle } = createCaptions(world.scene);
  const tl = createTimeline();
  const showTitle = (title, line, at) => addTitle(tl, title, line, at);
  const move = (view, at, duration, ease = "sine.inOut") => aim(tl, { ...VIEWS[view], ease }, at, duration);
  const go = (items, values, at, duration, ease = "none") => tl.to([items].flat().map(({ state }) => state), { ...values, duration, ease }, at);
  const show = (items, at) => tl.set([items].flat().map(({ mesh }) => mesh), { visible: true }, at);
  /** A light goes through the layers, from one x to another. */
  const sendPulse = (items, from, to, at, duration) => {
    const states = items.map(({ state }) => state);
    tl.set(states, { pulse: from }, at);
    tl.to(states, { pulse: to, duration, ease: "none" }, at);
    tl.set(states, { pulse: -1000 }, at + duration);
  };
  const CONV = "Conv 3\u00d73", ARROW = " \u2192 ";

  // 1. The flat boards leave. The wall is the result of the stem
  world.blockSight.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  tl.set(others, { visible: false }, 0.45);
  tl.set([space, group], { visible: true }, 0.45);
  move("start", 0.45, 0.01);
  show(wallX, 0.45);
  tl.set(wallX.state, { done: 64 }, 0.45);
  go(wallX, { appear: 1 }, 0.6, 1.8);
  fade(tl, shade, 1, 0.4, 0.4);
  showTitle("Input x", "64\u00d78\u00d78, the result of the stem", 0.4);

  // 2. One filter and its 576 lines
  const { filters1, filters2 } = block1;
  let at = 3.6;
  move("filter", at, 3);
  show([filters1, block1.middle], at);
  go(filters1, { hero: 1 }, at + 1, 1.8);
  go(block1.middle, { heroAppear: 1 }, at + 1.6, 0.8);
  showTitle("One filter", "64\u00d73\u00d73 = 576 weights", at + 0.8);
  fade(tl, patches.mesh, 0.9, 0.4, at + 2.6);
  fade(tl, target.mesh, 1, 0.4, at + 2.6);
  fade(tl, heroLines.mesh, 0.7, 0.3, at + 3);
  tl.to(hero, { reach: 1, duration: 1.4, ease: "power1.inOut" }, at + 3);

  // 3. Input x weight, and the sum is one neuron
  at += 4.8;
  move("neuron", at, 3.2);
  tl.to(hero, { reach: 2, duration: 1, ease: "power1.inOut" }, at + 0.3);
  fade(tl, heroLights.mesh, 1, 0.1, at + 1.1);
  tl.to(hero, { flow: 1, duration: 2.6, ease: "none" }, at + 1.1);
  showTitle("One neuron", `576 inputs \u00d7 576 weights, added up = ${format(results[0].convolution1[HERO][HERO_SQUARE])}`, at + 0.4);
  go(block1.middle, { first: 1 }, at + 3.4, 0.5);

  // 4. All 64 filters on all squares
  at += 5.4;
  for (const { mesh } of [heroLines, heroLights, target, patches]) fade(tl, mesh, 0, 0.5, at);
  move("all", at, 3);
  go([filters1, block1.middle], { wide: 0 }, at + 0.4, 1, "power1.inOut");
  go(filters1, { all: 1 }, at + 0.8, 2.4);
  go(block1.middle, { appear: 1 }, at + 1, 2);
  // From now on the hero is like the others
  tl.set(filters1.state, { hero: 0 }, at + 3.3);
  tl.set(block1.middle.state, { heroAppear: 0 }, at + 3.3);
  showTitle(CONV, "64 filters, 64\u00d764\u00d73\u00d73 = 36,864 weights", at + 0.6);
  const convolve = (layer, from, cubes, to, start, duration) => {
    const x = layer * LAYER.middle;
    tl.set(patch, { square: 0, start: x }, start);
    tl.set(together, { layer, square: 0, flow: 0 }, start);
    fade(tl, patches.mesh, 0.9, 0.4, start);
    fade(tl, allLines.mesh, 0.8, 0.4, start);
    fade(tl, allLights.mesh, 1, 0.4, start);
    tl.to([patch, together], { square: 63.5, duration, ease: "none" }, start + 0.4);
    tl.to(together, { flow: Math.round(duration / 2), duration: duration + 0.8, ease: "none" }, start);
    go(to, { done: 64 }, start + 0.4, duration + 0.05);
    const times = Math.round(duration / 2);
    for (let n = 0; n < times; n++) sendPulse([from, cubes, to], x - 5, x + LAYER.middle + 5, start + 0.4 + n * duration / times, duration / times);
    for (const { mesh } of [patches, allLines, allLights]) fade(tl, mesh, 0, 0.4, start + duration + 0.4);
    return start + duration + 0.8;
  };
  at += 3.4;
  move("allClose", at, 6.5);
  at = convolve(0, wallX, filters1, block1.middle, at, 6);

  // 5. Batch norm and ReLU, on the wall alone
  move("middle", at, 2.4);
  go(wallX, { appear: 0 }, at, 1.2);
  go(filters1, { all: 0 }, at, 1.2);
  showTitle(`${CONV}${ARROW}BN`, "each channel is moved around 0, to a similar range", at + 0.4);
  go(block1.middle, { step1: 1 }, at + 2.2, 2.4);
  at += 5.4;
  showTitle(`${CONV}${ARROW}BN${ARROW}ReLU`, "negative numbers become 0", at);
  go(block1.middle, { step2: 1 }, at + 1, 2.4);
  at += 4.4;

  // 6. The second convolution and its batch norm
  move("second", at, 3);
  show([filters2, block1.correction], at);
  go(filters2, { all: 1 }, at + 0.6, 2.2);
  go(block1.correction, { appear: 1 }, at + 1, 1.6);
  showTitle(`${CONV}${ARROW}BN${ARROW}ReLU${ARROW}${CONV}`, "64 other filters, again 36,864 weights", at + 0.5);
  at = convolve(1, block1.middle, filters2, block1.correction, at + 3, 4);
  move("correction", at, 2.4);
  go(block1.middle, { appear: 0 }, at, 1.2);
  go(filters2, { all: 0 }, at, 1.2);
  showTitle(`${CONV}${ARROW}BN${ARROW}ReLU${ARROW}${CONV}${ARROW}BN = F(x)`, "a small correction for x", at + 0.4);
  go(block1.correction, { step1: 1 }, at + 2, 2.4);
  at += 5.4;

  // 7. The whole block. x goes over it, and both are added
  move("skip", at, 3.2);
  go([wallX, block1.middle], { appear: 1 }, at + 0.4, 1.6);
  go([filters1, filters2], { all: 1 }, at + 0.5, 1.8);
  layerLabels.forEach((label, i) => fade(tl, label, 0.8, 0.5, at + 1.4 + i * 0.1));
  showTitle("x + F(x)", "skip connection: x goes over the block and is added", at + 0.8);
  show([block1.wires, block1.sum], at + 1.8);
  go(block1.sum, { appear: 1 }, at + 2, 1.4);
  go(block1.wires, { grow: 1 }, at + 2, 2, "power1.inOut");
  at += 4.2;
  show(flights, at);
  go(flights, { flow: 1 }, at, 5);
  sendPulse([block1.wires], -8, BLOCK + 8, at + 0.3, 4.4);  // x is easier to see on bright wires
  go(block1.sum, { arrive: 1 }, at, 5);
  at += 5.4;
  move("sum", at, 2.4);
  for (const label of layerLabels) fade(tl, label, 0, 0.5, at);
  go([wallX, block1.middle, block1.correction], { appear: 0 }, at, 1.2);
  go([filters1, filters2], { all: 0 }, at, 1.2);
  go(block1.wires, { opacity: 0 }, at, 1);
  showTitle(`x + F(x)${ARROW}ReLU`, "negative numbers become 0", at + 0.4);
  go(block1.sum, { step1: 1 }, at + 2.4, 2.4);
  at += 5.6;

  // 8. The whole block
  const partsOf = (block) => Object.values(block);
  move("block", at, 3);
  go([wallX, block1.middle, block1.correction], { appear: 1 }, at + 0.3, 1.6);
  go([filters1, filters2], { all: 1 }, at + 0.4, 1.8);
  go(block1.wires, { opacity: 1 }, at + 0.4, 1.4);
  layerLabels.forEach((label) => fade(tl, label, 0.8, 0.5, at + 1.8));
  showTitle("Residual Block", "64\u00d78\u00d78 \u2192 64\u00d78\u00d78", at + 0.3);
  sendPulse([wallX, ...partsOf(block1)], -8, BLOCK + 8, at + 2.6, 2.6);
  at += 5.6;

  // 9. The output of a block is the input of the next one: 6 blocks are the tower
  move("tower", at, 6);
  for (const label of layerLabels) fade(tl, label, 0, 0.5, at);
  showTitle("Residual Tower", "6 blocks, 442,368 weights", at + 0.6);
  fade(tl, blockLabels[0], 0.9, 0.5, at + 1.4);
  later.forEach((block, i) => {
    const start = at + 1.2 + i * 0.8, { middle, correction, sum, wires } = block;
    show(partsOf(block), start);
    // These walls have their last numbers from the start
    tl.set([middle, correction, sum].map(({ state }) => state), { done: 64, step1: 1, step2: 1 }, start);
    [block.filters1, middle, block.filters2, correction, sum].forEach((layer, n) => {
      go(layer, "all" in layer.state ? { all: 1 } : { appear: 1 }, start + n * 0.2, 0.9);
    });
    go(wires, { grow: 1 }, start + 0.2, 1.2, "power1.inOut");
    fade(tl, blockLabels[i + 1], 0.9, 0.5, start + 0.6);
  });
  at += 6.6;
  move("end", at, 13);
  const everything = [wallX, ...blocks.flatMap(partsOf)];
  for (let n = 0; n < 3; n++) sendPulse(everything, -8, 6 * BLOCK + 8, at + n * 4.4, 4.2);

  world.tower3d = { group, flat };
  hold(tl, 3);
  return tl;
}
