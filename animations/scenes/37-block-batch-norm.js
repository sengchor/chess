// Scene 37: the batch norm after the first convolution of the residual block. It is calculated as in scene 31. The
// convolution mixes all channels, but here each channel is alone, with its own mean and its own standard deviation, so
// all channels are calculated at the same time. In the formula of each channel, only the number of the
// square changes.
//
// This is the batch norm in conv1 of ResidualBlock in ml/model.py, in training, without the learned scale and shift.
//
// Uses:  stemOutput, blockConvolution
// Adds:  blockBatchNorm  { group, outputs, dots, title, size, stepNames }, outputs: see createOutput() in scene 36
//        stepNames: the texts of the title. The next steps use the functions here too
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { createCounter, createText, placeText, textWidth } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { colorValue } from "./31-batch-norm.js";
import { COLUMN, createDots, LABEL } from "./35-stem-output.js";
import {
  createMark, createOutput, format, INPUT_X, MOVE_TIME, OUTPUT_X, passAt, ROWS, showMark, squareAt, STEP, TITLE,
} from "./36-block-convolution.js";

/**
 * Mean and standard deviation of the channels 0, 1 and 63. Measured with the example filters of scene 36 on the batch
 * of 1024 real positions in scene 31, so new filters need new numbers.
 */
const STATS = [[2.2, 4.0], [1.0, 3.0], [1.2, 2.7]];

/** The formula of a channel, in the middle of its arrow. space: next to the number. */
export const FORMULA = { x: (INPUT_X + OUTPUT_X) / 2, size: 0.42, space: 0.1 };
const ARROW_GAP = 0.15;
const TITLE_SPACE = 0.14;  // between the steps
const PASS_TIME = 6;

/**
 * A text that changes with the square, for a formula. texts: one for each of the 64 squares. set(square, x): shows the
 * text of a square, x: its left end, or its right end with `alignRight`. widest: the width of the longest one.
 */
export function createSquareText(group, texts, y, { alignRight = false } = {}) {
  const { size } = FORMULA, style = { size, color: COLORS.text };
  const widths = new Map([...new Set(texts)].map((value) => [value, textWidth(createText(value, style))]));
  const { mesh, set } = createCounter({ ...style, digits: 5 });
  mesh.position.y = y;
  group.add(mesh);
  return {
    mesh,
    widest: Math.max(...widths.values()),
    set: (square, x) => {
      const half = widths.get(texts[square]) / 2;
      set(texts[square]);
      mesh.position.x = x + (alignRight ? -half : half);
    },
  };
}

/** Adds one more text to the title of the scene. The others move, so that the title stays in the middle. Returns all texts. */
function extendTitle(tl, group, texts, value, at) {
  const added = createText(value, { size: STEP.size, color: COLORS.text, weight: 600 }), all = [...texts, added];
  group.add(added);
  let left = -all.reduce((sum, mesh) => sum + textWidth(mesh) + TITLE_SPACE, -TITLE_SPACE) / 2;
  for (const mesh of all) {
    const width = textWidth(mesh), x = left + width / 2;
    if (mesh === added) mesh.position.set(x, STEP.y, 0);
    else tl.to(mesh.position, { x, duration: MOVE_TIME }, at);
    left += width + TITLE_SPACE;
  }
  fade(tl, added, 1, 0.3, at + MOVE_TIME);
  return all;
}

/**
 * The start of a next step of the residual block: the last result goes to the left as the new input, everything else
 * leaves, and the title gets one more step.
 * last: what the scene before gives to `world`, leaving: other things on screen that must go.
 * name: of the step, for the title of the scene.
 * Returns the timeline `tl`, `at`: the time after the start, the new `group`, text() for it, and `stepNames`.
 */
export function startNextStep(world, { last, leaving = [], name }) {
  const { group: lastGroup, outputs: inputs, dots: inputDots, title: inputTitle, size: inputSize, stepNames: lastSteps } = last;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, weight = 400) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };

  const tl = createTimeline();

  // The last result is the input now. It goes to the left, and everything else leaves
  const moving = [...inputDots, inputTitle, inputSize, ...inputs.flatMap(({ tile, result }) => [...tile, result])];
  const kept = new Set([...moving, ...lastSteps, ...inputs.map(({ label }) => label)]);
  for (const root of [lastGroup, ...leaving]) {
    root.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  }
  let at = 0.3;
  for (const { position } of moving) tl.to(position, { x: INPUT_X, duration: MOVE_TIME }, at);
  for (const { label } of inputs) {  // it comes back on the other side of the map
    fade(tl, label, 0, 0.3, 0);
    tl.set(label.position, { x: INPUT_X - COLUMN.size / 2 - LABEL.gap - textWidth(label) / 2 }, at + 0.1);
    fade(tl, label, 1, 0.3, at + MOVE_TIME - 0.1);
  }
  const stepNames = extendTitle(tl, group, lastSteps, `→ ${name}`, at);
  at += MOVE_TIME + 0.6;
  return { tl, at, group, text, stepNames };
}

/**
 * A step of the residual block that looks at each number alone: each channel goes through its formula to a new channel
 * on the right.
 * last, leaving, name: see startNextStep(). title: of the new column, heading: the formula with n.
 * results: for each channel { values, colors }, 64 numbers each.
 * createFormula(group, input, i): the formula of a channel { half, show, meshes }, half: of its width, show(square):
 * changes it to the number of a square. passTime: for all squares.
 * titleEnd: a text that joins the title of the scene when all squares are done.
 * Returns the timeline, and `result`, which is `last` for the next step.
 */
export function createChannelStep(world, { title, heading, results, createFormula, passTime = PASS_TIME, titleEnd, ...start }) {
  const { tl, group, text, ...begin } = startNextStep(world, start), { outputs: inputs } = start.last;
  let { at, stepNames } = begin;

  const outputs = inputs.map((input, i) => createOutput(group, input, results[i].values, results[i].colors, 3));  // the colours of scenes 31 and 32
  const outputTitle = text(title, TITLE.size, OUTPUT_X, TITLE.y, 600);
  const outputSize = text("64×8×8", TITLE.noteSize, OUTPUT_X, TITLE.noteY);
  const outputDots = createDots(group, OUTPUT_X, ROWS.dots);

  const formulaTitle = text(heading, TITLE.size, FORMULA.x, TITLE.y, 600);
  const formulas = inputs.map((input, i) => createFormula(group, input, i));

  // Everything that moves in the pass follows from one number: how many squares are done, from 0 to 64
  const marks = inputs.flatMap(({ y }) => [INPUT_X, OUTPUT_X].map((x) => ({ x, y, ...createMark(group, 1) })));
  const work = {
    current: 0,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const { row, col, count } = passAt(value);
      for (const { x, y, mark } of marks) Object.assign(mark.position, squareAt(x, y, row, col));
      for (const { squares } of outputs) squares.setDrawRange(0, 6 * count);
      for (const { show } of formulas) show(row * 8 + Math.round(col));  // the square of the mark
    },
  };
  work.value = 0;

  const showAll = (meshes, time) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.3, time); };

  // 1. Each channel gives one new channel
  showAll([formulaTitle], at);
  at += 0.6;
  inputs.forEach(({ y }, i) => {
    const { half, meshes } = formulas[i], map = COLUMN.size / 2 + ARROW_GAP, formula = half + ARROW_GAP;
    growArrow(tl, group, { x: INPUT_X + map, y }, { x: FORMULA.x - formula, y }, at);
    showAll(meshes, at + 0.3);
    growArrow(tl, group, { x: FORMULA.x + formula, y }, { x: OUTPUT_X - map, y }, at + 0.6);
  });
  at += 1.2;
  showAll([outputTitle, ...outputDots, ...outputs.flatMap(({ tile, label }) => [...tile, label])], at);
  fade(tl, outputSize, 0.5, 0.3, at + 0.2);
  at += 0.9;

  // 2. All squares, for all channels at the same time
  for (const mark of marks) showMark(tl, mark, true, at);
  at += 0.6;
  for (const { result } of outputs) tl.set(result.material, { opacity: 1 }, at);
  tl.to(work, { value: 64, duration: passTime, ease: "none" }, at);
  at += passTime + 0.5;
  for (const mark of marks) showMark(tl, mark, false, at);
  if (titleEnd) stepNames = extendTitle(tl, group, stepNames, titleEnd, at + 0.4);

  hold(tl, 4);
  return { timeline: tl, result: { group, outputs, dots: outputDots, title: outputTitle, size: outputSize, stepNames } };
}

/**
 * A batch norm of the block. stats: mean and standard deviation of each shown channel.
 * The others, and what it returns: see createChannelStep().
 */
export function createBatchNormStep(world, { stats, ...options }) {
  return createChannelStep(world, {
    name: "BN",
    title: "After BatchNorm",
    heading: "(n − mean) / std",
    results: options.last.outputs.map((input, i) => {
      const [mean, std] = stats[i], values = input.values.map((value) => (value - mean) / std);
      return { values, colors: values.map(colorValue) };
    }),
    createFormula: (group, { y, values }, i) => {
      const [mean, std] = stats[i].map(format), { size, space } = FORMULA;
      // "(14.8" ends at the same place for each number, so that there is no gap before the minus
      const start = createSquareText(group, values.map((value) => `(${format(value)}`), y, { alignRight: true });
      const rest = createText(`− ${mean}) / ${std}`, { size, color: COLORS.text });
      group.add(rest);
      const half = (start.widest + space + textWidth(rest)) / 2, end = FORMULA.x - half + start.widest;
      placeText(rest, end + space, y);
      return { half, show: (square) => start.set(square, end), meshes: [start.mesh, rest] };
    },
    ...options,
  });
}

export function blockBatchNormScene(world) {
  const { group: stemGroup, column: stemColumn } = world.stemOutput;
  const { timeline, result } = createBatchNormStep(world, {
    last: world.blockConvolution, leaving: [stemGroup, ...stemColumn.map(({ map }) => map.mesh)], stats: STATS,
  });
  world.blockBatchNorm = result;
  return timeline;
}
