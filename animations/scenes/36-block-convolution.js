// Scene 36: the first 3x3 convolution of the residual block, 64 -> 64 channels. It is calculated as in scenes 27 to 30,
// only with 64 channels as the input and not 19 planes. One filter has a kernel for each of the 64 channels. The 64
// results of a patch are added, and the sum is one square of ONE new channel. So filter 0 gives channel 0, filter 1
// gives channel 1, and so on. Only channels 0, 1 and 63 are shown, but the sums are those of all 64.
//
// This is conv1 of ResidualBlock in ml/model.py. The kernels are simple examples, not from the trained network.
//
// Uses:  batchNorm, stemOutput
// Adds:  blockConvolution  { group, outputs, dots, title, size, stepNames }, outputs: the new channels, see
//        createOutput(), stepNames: the texts of the title
import * as THREE from "three";
import { createRandom } from "../lib/boxes.js";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BEHIND, mapTexture } from "../lib/convolution.js";
import { growArrow } from "../lib/diagram.js";
import { createCounter, createFlat, createGlyph, createText, outlineGeometry, placeText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";
import { COLUMN, createDots, DOTS, LABEL } from "./35-stem-output.js";

const COUNT = 64;
/** The rows are lower than in scene 35, to make room for the title. y: of the channels 0, 1 and 63, dots: between them. */
export const ROWS = { y: [1.7, -0.4, -3.3], dots: -1.85 };
/** x: the centre of each column, from left to right. */
export const INPUT_X = -4.3, OUTPUT_X = 4.9;
export const KERNEL = { x: -1.2, size: 1.1 }, RESULT = { x: 0.1, size: 0.42 };
export const SUM = { x: 1.75, y: -0.85, radius: 0.33, arm: 0.13, thick: 0.045, totalX: 2.85, totalSize: 0.5, note: 0.3 };
/** The title of the scene is the step of the residual block. */
export const STEP = { name: "Conv 3×3", y: 4.18, size: 0.45 };
export const TITLE = { y: 3.5, size: 0.45, noteY: 3.03, noteSize: 0.36 };  // of a column
const CELL = COLUMN.size / 8;
const MARK = { color: GROUP_COLORS.blue, border: 0.035, tint: 0.25, z: 0.8 };

/** Simple kernels for the channels that are shown, one row for each of the filters 0, 1 and 63. */
const SHOWN_KERNELS = [
  ["100010001", "001010100", "000111000"],
  ["010010010", "101010101", "110110000"],
  ["000011011", "010111010", "100000001"],
];
/**
 * The kernels of the other channels also have -1, else the numbers would be very large in positions with full castling
 * planes, and all numbers of this position far below the mean. used: how many of the channels a filter uses. ones: how
 * many weights are 1, and as many are -1. SEEDS: for each filter, chosen so that the batch norm gives numbers on both sides of 0.
 */
const OTHERS = { used: 0.3, ones: 0.125 };
const SEEDS = [4940, 4403, 4629];

const BRIGHTEST = 0.6;  // the brightest colour starts at this part of the highest number, else most squares would be dark

const PASS_TIMES = [4.5, 2.2, 1.3];  // each filter over the whole board

export const MOVE_TIME = 1.1;

/** One digit after the point, with a real minus sign. */
export const format = (value) => value.toFixed(1).replace(/^-0\.0$/, "0.0").replace("-", "−");

/** The centre of a square of the map at x, y. row, col: from the top left. cell: the size of a square. */
export const squareAt = (x, y, row, col, cell = CELL) => ({ x: x + (col - 3.5) * cell, y: y + (3.5 - row) * cell });

/** A picture with a border, as the maps of scene 35. Returns its two meshes. */
function createTile(group, texture, x, y, size) {
  const edge = createFlat(unitPlane, BEHIND.color), picture = createGlyph(texture);
  edge.position.set(x, y, -0.002);
  edge.scale.setScalar(size + 2 * COLUMN.border);
  picture.position.set(x, y, 0);
  picture.scale.setScalar(size);
  group.add(edge, picture);
  return [edge, picture];
}

/**
 * A new channel in the right column, still empty. colors: 64 numbers for mapTexture(), max: the brightest one.
 * squares: how many of them can be seen is its draw range, 6 for each square from the top left.
 */
export function createOutput(group, { channel, y }, values, colors, max) {
  const tile = createTile(group, mapTexture(colors.map(() => 0), { size: 256 }), OUTPUT_X, y, COLUMN.size);
  const squares = new THREE.PlaneGeometry(1, 1, 8, 8), result = createGlyph(mapTexture(colors, { size: 512, max }));
  squares.setDrawRange(0, 0);
  result.geometry = squares;
  result.position.set(OUTPUT_X, y, 0.001);
  result.scale.setScalar(COLUMN.size);
  const label = createText(`Channel ${channel}`, { size: LABEL.size, color: COLORS.text });
  placeText(label, OUTPUT_X + COLUMN.size / 2 + LABEL.gap, y);
  group.add(result, label);
  return { channel, y, values, colors, squares, result, tile, label };
}

/** A blue mark around `cells` x `cells` squares. cell: the size of a square. */
export function createMark(group, cells, cell = CELL) {
  const size = cells * cell + (cells === 1 ? MARK.border : 0), mark = new THREE.Group();
  const tint = createFlat(unitPlane, MARK.color), frame = createFlat(outlineGeometry(size, size, MARK.border), MARK.color);
  tint.scale.setScalar(size);
  mark.add(tint, frame);
  mark.position.z = MARK.z;
  group.add(mark);
  return { mark, tint, frame };
}

export function showMark(tl, { tint, frame }, on, at) {
  fade(tl, tint, on ? MARK.tint : 0, 0.3, at);
  fade(tl, frame, on ? 1 : 0, 0.3, at);
}

/**
 * A pass over the 64 squares. done: how many squares are ready, from 0 to 64, with a fraction. Returns where the mark is
 * { row, col }, count: how many results can be seen, and last: the square of the newest one.
 */
export function passAt(done) {
  const i = Math.min(Math.floor(done), 63), moved = Math.min((done - i) / 0.6, 1);
  // It moves in the first part of the time for a square, and then the result comes. A new row starts at once
  const col = i % 8 - (i % 8 === 0 ? 0 : 1 - THREE.MathUtils.smoothstep(moved, 0, 1)), count = i + (moved === 1 ? 1 : 0);
  return { row: Math.floor(i / 8), col, count, last: Math.max(count - 1, 0) };
}

/** The arrows from the results in the rows ys to a plus sign, and the note next to it. fromX: where they start. It takes 1.3 s. */
export function popSum(tl, group, ys, at, { fromX = RESULT.x + 0.5, sum = SUM, note = `sum of all ${COUNT}` } = {}) {
  for (const y of ys) {
    const from = { x: fromX, y }, length = Math.hypot(sum.x - from.x, sum.y - y), end = 1 - (sum.radius + 0.08) / length;
    growArrow(tl, group, from, { x: from.x + (sum.x - from.x) * end, y: y + (sum.y - y) * end }, at, { duration: 0.5 });
  }
  at += 0.5;
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  popIn(tl, add(createFlat(new THREE.CircleGeometry(sum.radius, 64), GROUP_COLORS.green), sum.x, sum.y, -0.01), at, 0.2);
  popIn(tl, add(createFlat(new THREE.RingGeometry(sum.radius - 0.027, sum.radius, 64), GROUP_COLORS.green), sum.x, sum.y), at);
  for (const size of [[2 * sum.arm, sum.thick], [sum.thick, 2 * sum.arm]]) {
    popIn(tl, add(createFlat(new THREE.PlaneGeometry(...size), COLORS.text), sum.x, sum.y), at);
  }
  fade(tl, add(createText(note, { size: sum.note, color: COLORS.text }), sum.totalX, sum.y - 0.45), 0.6, 0.3, at + 0.2);
}

/** The example filter of a seed: a kernel of 9 weights for each of the 64 channels. */
export function createKernels(seed) {
  const random = createRandom(seed);
  return Array.from({ length: COUNT }, () => {
    const used = random() < OTHERS.used;
    return Array.from({ length: 9 }, () => {
      const value = random();
      return !used || value >= 2 * OTHERS.ones ? 0 : value < OTHERS.ones ? 1 : -1;
    });
  });
}

/** The numbers of one new channel. inputs: 64 numbers for each channel, kernels: 9 for each channel. */
export function convolve(inputs, kernels) {
  return inputs[0].map((_, square) => {
    let sum = 0;
    inputs.forEach((input, k) => { sum += multiply(input, kernels[k], Math.floor(square / 8), square % 8); });
    return sum;
  });
}

/** One kernel on one patch. The padding is 0. */
function multiply(input, kernel, row, col) {
  return kernel.reduce((sum, weight, i) => {
    const r = row + Math.floor(i / 3) - 1, c = col + (i % 3) - 1;
    return r < 0 || r > 7 || c < 0 || c > 7 ? sum : sum + weight * input[r * 8 + c];
  }, 0);
}

/** The input of the first convolution: the 64 channels of the stem after ReLU. */
export const stemChannels = (world) => world.batchNorm.maps.map(({ values }) => values.map((value) => Math.max(value, 0)));

/**
 * A convolution of the block, between the input column on the left and a new column on the right.
 * column: the channels that are shown { channel, y }, inputs: the numbers of all 64 channels, after ReLU.
 * shownKernels, seeds: one entry for each shown filter, as SHOWN_KERNELS and SEEDS. passTimes: of each filter.
 * play(tl, at): adds the animation and returns its end. result: { outputs, dots, title, size } for the next step.
 */
export function createConvolution(group, { column, inputs, shownKernels, seeds, passTimes }) {
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  // The filters 0, 1 and 63, and the channels that they give
  const filters = column.map(({ channel }, f) => {
    const kernels = createKernels(seeds[f]);
    column.forEach((input, i) => { kernels[input.channel] = [...shownKernels[f][i]].map(Number); });
    return {
      kernels,
      title: text(`Filter ${channel}`, TITLE.size, KERNEL.x, TITLE.y, 600),
      tiles: column.map(({ channel: k, y }) => createTile(group, mapTexture(kernels[k], { size: 256, max: 1, numbers: true }), KERNEL.x, y, KERNEL.size)),
    };
  });
  const filterSize = text(`${COUNT}×3×3 weights`, TITLE.noteSize, KERNEL.x, TITLE.noteY);
  const kernelDots = createDots(group, KERNEL.x, ROWS.dots), resultDots = createDots(group, RESULT.x, ROWS.dots), outputDots = createDots(group, OUTPUT_X, ROWS.dots);

  const outputs = column.map((entry, f) => {
    const values = convolve(inputs, filters[f].kernels);
    return createOutput(group, entry, values, values.map((value) => Math.max(value, 0)), BRIGHTEST * Math.max(...values));
  });
  // The numbers change while the filter moves: one for each shown channel, and the sum
  const addCounter = (size, x, y) => {
    const { mesh, set } = createCounter({ size, color: COLORS.text, digits: 4, weight: 600 });
    add(mesh, x, y);
    return { mesh, set: (value) => set(format(value)) };
  };
  const counters = column.map(({ channel, y }) => ({ channel, ...addCounter(RESULT.size, RESULT.x, y) }));
  const sumCounter = addCounter(SUM.totalSize, SUM.totalX, SUM.y);
  const outputTitle = text("After Conv 3×3", TITLE.size, OUTPUT_X, TITLE.y, 600);
  const outputSize = text(`${COUNT}×8×8`, TITLE.noteSize, OUTPUT_X, TITLE.noteY);

  // The blue marks: the patch on each input channel, and the square of the new channel
  const patches = column.map(({ y }) => ({ y, ...createMark(group, 3) })), target = createMark(group, 1);

  // Everything that moves in a pass follows from one number: which filter, and how many squares are done, from 0 to 64
  const PASS = 65;
  const work = {
    current: 0,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const f = Math.min(Math.floor(value / PASS), outputs.length - 1), { row, col, count, last } = passAt(value - f * PASS);
      for (const { y, mark } of patches) Object.assign(mark.position, squareAt(INPUT_X, y, row, col));
      Object.assign(target.mark.position, squareAt(OUTPUT_X, outputs[f].y, row, col));
      outputs.forEach(({ squares }, j) => squares.setDrawRange(0, 6 * (j < f ? 64 : j > f ? 0 : count)));
      for (const { channel, set } of counters) set(multiply(inputs[channel], filters[f].kernels[channel], Math.floor(last / 8), last % 8));
      sumCounter.set(outputs[f].values[last]);
    },
  };
  work.value = 0;

  const play = (tl, at) => {
    const showAll = (meshes, start) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.3, start); };
    const kernelLeft = KERNEL.x - KERNEL.size / 2, inputRight = INPUT_X + COLUMN.size / 2;

    // 1. The filter has a kernel for each channel
    showAll([filters[0].title, ...kernelDots], at);
    fade(tl, filterSize, 0.5, 0.3, at + 0.2);
    filters[0].tiles.forEach((tile, i) => showAll(tile, at + 0.15 * i));
    for (const { y } of column) growArrow(tl, group, { x: inputRight + 0.15, y }, { x: kernelLeft - 0.12, y }, at + 0.6);
    at += 2;

    // 2. The new channel, still empty
    showAll([outputTitle, outputs[0].label, ...outputs[0].tile], at);
    fade(tl, outputSize, 0.5, 0.3, at + 0.2);
    at += 0.9;

    // 3. Each kernel gives one number, and the sum of all 64 numbers is one square
    popSum(tl, group, column.map(({ y }) => y), at);
    at += 1.3;

    // 4. The filter goes over all squares, and then the other filters. Each one gives one channel
    for (const mark of [...patches, target]) showMark(tl, mark, true, at);
    showAll([...counters.map(({ mesh }) => mesh), ...resultDots, sumCounter.mesh], at + 0.2);
    at += 1;
    outputs.forEach(({ label, tile, result }, f) => {
      if (f > 0) {
        const last = filters[f - 1], next = filters[f];
        swap(tl, last.title, next.title, at);
        next.tiles.forEach((meshes, i) => meshes.forEach((mesh, part) => swap(tl, last.tiles[i][part], mesh, at)));
        if (f === outputs.length - 1) showAll(outputDots, at);
        showAll([label, ...tile], at + 0.2);
        at += 0.9;
      }
      tl.set(result.material, { opacity: 1 }, at);
      tl.set(work, { value: f * PASS }, at);
      tl.to(work, { value: f * PASS + 64, duration: passTimes[f], ease: "none" }, at);
      at += passTimes[f] + 0.5;
    });
    for (const mark of [...patches, target]) showMark(tl, mark, false, at);
    return at;
  };
  return { play, result: { outputs, dots: outputDots, title: outputTitle, size: outputSize } };
}

export function blockConvolutionScene(world) {
  const { column: stemColumn, dots: inputDots, title: inputTitle, size: inputSize } = world.stemOutput;
  const column = stemColumn.map((entry, i) => ({ ...entry, y: ROWS.y[i] }));

  const group = new THREE.Group();
  world.scene.add(group);
  const { play, result } = createConvolution(group, {
    column, inputs: stemChannels(world), shownKernels: SHOWN_KERNELS, seeds: SEEDS, passTimes: PASS_TIMES,
  });
  const stepName = createText(STEP.name, { size: STEP.size, color: COLORS.text, weight: 600 });
  stepName.position.set(0, STEP.y, 0);
  group.add(stepName);

  const tl = createTimeline();

  // 1. x goes to the left, and a little down
  for (const { map, label, y } of column) {
    tl.to(map.mesh.position, { x: INPUT_X, y, duration: MOVE_TIME }, 0);
    tl.to(label.position, { x: label.position.x + INPUT_X - COLUMN.x, y, duration: MOVE_TIME }, 0);
  }
  tl.to(inputTitle.position, { x: INPUT_X, y: TITLE.y, duration: MOVE_TIME }, 0);
  tl.to(inputSize.position, { x: INPUT_X, y: TITLE.noteY, duration: MOVE_TIME }, 0);
  for (const { position } of inputDots) tl.to(position, { x: INPUT_X, y: position.y + ROWS.dots - DOTS.y, duration: MOVE_TIME }, 0);

  // 2. The name of the step, and the convolution
  fade(tl, stepName, 1, 0.3, MOVE_TIME);
  play(tl, MOVE_TIME + 0.6);

  world.blockConvolution = { group, ...result, stepNames: [stepName] };
  hold(tl, 4);
  return tl;
}
