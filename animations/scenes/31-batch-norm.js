// Scene 31: the batch norm after the convolution. The numbers of a channel can be anything, so they are moved and
// scaled until their mean is 0 and their standard deviation is 1. Both are measured over all squares of all
// positions in the batch, separately for each channel. Shown for the first feature map, and then for all 64.
// It starts with 31-batch-mean-std.js: where the positions of the batch come from, and how both numbers are calculated.
//
// This is nn.BatchNorm2d(c_out) of conv_bn() in ml/model.py, in training.
//
// Uses:  convolution, convolution19, convolution3d, featureMaps
// Adds:  batchNorm  { group, input, output, cells, marks, maps, mapsSize }
//        cells: the numbers after the batch norm { row, col, number, value, cell }, value: as text
//        marks: the blue marks on a square of both planes { planeX, mark, tint, frame }
//        maps: all channels after the batch norm { values, mesh, edge, result }, the first one is below `cells`. mapsSize: the text above them
import * as THREE from "three";
import { COLORS, GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND, createStack, mapTexture, RESULT_CELLS, resultTexture } from "../lib/convolution.js";
import { planeTexture } from "../lib/planes.js";
import { createFlat, createGlyph, createRunningText, createText, outlineGeometry, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";
import { FRAME, MAPS, slotAt } from "./30-feature-maps.js";
import { showMeanAndStd } from "./31-batch-mean-std.js";

// Mean and standard deviation of each channel. Measured: the 64 example filters of scene 30 on a batch of 1024 real
// positions, the one in 31-batch-mean-std.js, so new filters need new numbers. Many are higher than in the maps of this position,
// because the castling planes are full of 1 in many other positions
const STATS = [
  [1.9, 2.5], [1.0, 1.1], [1.5, 2.4], [1.9, 3.0], [0.9, 1.2], [1.9, 3.2], [1.4, 1.9], [2.5, 4.3],
  [1.1, 1.8], [2.7, 3.8], [1.7, 3.0], [2.6, 3.8], [1.6, 2.5], [2.3, 3.3], [1.5, 1.7], [1.5, 2.0],
  [1.7, 2.5], [2.1, 2.7], [1.5, 2.5], [0.3, 0.5], [1.2, 1.8], [1.8, 2.9], [0.4, 0.6], [2.4, 3.7],
  [1.5, 2.5], [2.3, 3.8], [1.5, 2.0], [1.3, 1.6], [0.8, 1.1], [2.1, 3.0], [0.2, 0.4], [1.5, 1.9],
  [1.4, 2.2], [0.6, 0.7], [1.5, 1.9], [1.2, 1.6], [1.6, 2.0], [1.2, 1.7], [2.0, 3.1], [1.9, 2.8],
  [1.4, 2.1], [1.2, 2.0], [0.9, 1.2], [1.6, 2.1], [1.6, 2.1], [1.2, 1.7], [0.8, 1.3], [0.6, 0.9],
  [0.6, 0.9], [1.9, 2.6], [0.5, 0.7], [1.2, 2.3], [1.0, 1.6], [2.4, 3.7], [2.5, 3.8], [1.6, 2.5],
  [2.1, 2.7], [1.4, 2.1], [1.3, 2.0], [1.3, 1.9], [1.0, 1.3], [2.0, 3.3], [1.3, 1.7], [0.7, 0.9],
];
const [MEAN, STD] = STATS[0];

export const PLANES = { x: 3.4, y: 0.55, size: 4.4, titleY: 4.18, sizeY: 3.68 };  // as in scene 27
export const CELL = PLANES.size / 8;
const LEFT = -PLANES.x - PLANES.size / 2;  // the left edges of the planes
export const RIGHT = PLANES.x - PLANES.size / 2;
/** Below the planes: two rows, each one with a small text under it. */
export const ROWS = { y: [-2.45, -3.5], noteStep: 0.46, size: 0.45, noteSize: 0.36, gap: 0.5 };
export const CALCULATION = { y: -2.95, size: 0.5, space: 0.1 };
export const NUMBER_SIZE = 0.29;  // in the result, relative to a square. As large as fits
export const MARK = { color: GROUP_COLORS.blue, border: 0.05, tint: 0.18 };

/** The squares where the calculation is shown, as in scene 27. The others are quick. */
const SHOWN = [{ row: 0, col: 0 }, { row: 3, col: 3 }];
const FLY_TIME = 0.9, FLY_STEP = 0.6;  // the numbers go to the calculation, one after the other
const QUICK_TIME = 0.07, MOVE_TIME = 0.6;

// Times after the formulas of the mean and the standard deviation
const STACK = 0.2;    // the maps of the other positions go behind the first one, and all of them become large
// Times after that
const OUTPUT = 1.7;
const START = 2.9;

/** At the end: all channels, before and after. x: the middle of each grid, to the left and to the right. */
export const GRID = { ...MAPS, x: 4 };
export const CAPTION = { y: -4.05, size: 0.45 };
/** One channel after the other. Each one takes FASTER of the time before, but not less than `last`. */
const CHANNEL_TIME = { first: 1.2, last: 0.07 }, FASTER = 0.8;

/** The centre of a square. row, col: from the top left. */
export const cellAt = (planeX, row, col) => ({ x: planeX + (col - 3.5) * CELL, y: PLANES.y + (3.5 - row) * CELL });

/** For mapTexture(), after the batch norm: the four numbers of the first channel get its four colours, 0 to 3. */
export const colorValue = (number) => Math.max(0, number * STD + MEAN);

/**
 * The results of all channels, as in the grid of scene 30. The first one starts large, below the numbers of the plane
 * at PLANES.x. Returns { mesh, edge, result } for each one: `result` is the picture, without it the map is empty.
 */
export function createChannelMaps(colors, group) {
  const emptyMap = mapTexture(colors[0].map(() => 0), { size: 256 });
  return colors.map((values, k) => {
    const mesh = createGlyph(emptyMap), result = createGlyph(mapTexture(values, { size: k === 0 ? 1024 : 256 }));
    const edge = createFlat(unitPlane, BEHIND.color);
    const { x, y } = k === 0 ? PLANES : slotAt(GRID, k);
    mesh.position.set(x, y, k === 0 ? 0.05 : 0);
    mesh.scale.setScalar(k === 0 ? PLANES.size : GRID.size);
    edge.scale.setScalar(k === 0 ? 1 + 2 * BEHIND.border / PLANES.size : GRID.edge);
    edge.position.z = -0.002;
    result.position.z = 0.001;
    mesh.add(edge, result);
    group.add(mesh);
    return { mesh, edge, result };
  });
}

/** Blue frames around the same channel in both grids. */
export function createChannelMarks(group) {
  return [-GRID.x, GRID.x].map((x) => {
    const mark = createFlat(outlineGeometry(FRAME.map, FRAME.map, FRAME.width), MARK.color), slot = slotAt({ ...GRID, x }, 0);
    mark.position.set(slot.x, slot.y, LAYER.flying + 0.1);
    group.add(mark);
    return { x, mark };
  });
}

const SHRINK_TIME = 1.1;

/** A large map goes to the first place of the grid at x. Its numbers, the cells, fade out on the way: they are too small there. */
export function shrinkToGrid(tl, { mesh, edge }, cells, x, at) {
  const slot = slotAt({ ...GRID, x }, 0), cellSize = GRID.size / 8;
  tl.to(mesh.position, { ...slot, duration: SHRINK_TIME }, at);
  tl.to(mesh.scale, { x: GRID.size, y: GRID.size, duration: SHRINK_TIME }, at);
  tl.to(edge.scale, { x: GRID.edge, y: GRID.edge, duration: SHRINK_TIME }, at);
  for (const { row, col, cell } of cells) {
    tl.to(cell.position, { x: slot.x + (col - 3.5) * cellSize, y: slot.y + (3.5 - row) * cellSize, duration: SHRINK_TIME }, at);
    tl.to(cell.scale, { x: cellSize, y: cellSize, duration: SHRINK_TIME }, at);
    fade(tl, cell, 0, SHRINK_TIME * 0.5, at + SHRINK_TIME * 0.3);
  }
}

/** The other channels come: `inputs` in the left grid, and `outputs` in the right one, still empty. */
export function showOthers(tl, inputs, outputs, at) {
  inputs.slice(1).forEach(({ mesh, edge }, i) => {
    const output = outputs[i + 1], start = at + i * 0.008;
    tl.set(mesh.position, slotAt({ ...GRID, x: -GRID.x }, i + 1), at);
    const materials = [output.mesh.material];
    mesh.traverse((part) => { if (part.material && part !== edge) materials.push(part.material); });
    tl.to(materials, { opacity: 1, duration: 0.3, ease: "none" }, start);
    // The edge is a whole square behind the map, so it can only come when the map hides its middle
    tl.to([edge.material, output.edge.material], { opacity: 1, duration: 0.2, ease: "none" }, start + 0.3);
  });
}

/** The results come for one channel after the other, faster and faster. onChannel(k, at): for more changes. Returns the end. */
export function fillChannels(tl, maps, marks, at, onChannel) {
  maps.forEach(({ result }, k) => {
    if (k === 0) return;
    const duration = Math.max(CHANNEL_TIME.first * FASTER ** (k - 1), CHANNEL_TIME.last);
    for (const { x, mark } of marks) tl.set(mark.position, slotAt({ ...GRID, x }, k), at);
    onChannel?.(k, at);
    fade(tl, result, 1, Math.max(duration * 0.3, 0.1), at + duration * 0.4);
    at += duration;
  });
  for (const { mark } of marks) fade(tl, mark, 0, 0.3, at + 0.3);
  return at + 0.3;
}

const format = (value) => value.toFixed(2).replace("-", "−");

export function batchNormScene(world) {
  const { planes, cells: sums } = world.convolution19;
  const { featureStack, filterTexts } = world.convolution3d;
  const { group: lastGroup, maps: inputMaps, numbers } = world.featureMaps;
  const [firstMap] = inputMaps;
  const { inputStack } = world.convolution;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, weight = 400) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const textFrom = (value, size, x, y, weight) => {  // x: its left end
    const mesh = text(value, size, x, y, weight);
    placeText(mesh, x, y);
    return mesh;
  };

  // The two planes, and the planes behind them for the other positions
  const depth = BEHIND.count * BEHIND.step;
  const createPlaneTexts = (x, name, size) => ({
    title: text(name, 0.45, x + depth / 2, PLANES.titleY, 600),
    size: text(size, 0.42, x + depth / 2, PLANES.sizeY),
    batchSize: text("Channel 1, 1024 positions", 0.42, x + depth / 2, PLANES.sizeY),
  });
  const input = createPlaneTexts(-PLANES.x, "Feature map", "Channel 1, 8×8");
  const output = createPlaneTexts(PLANES.x, "After batch norm", "Channel 1, 8×8");
  for (const [side, x] of [[input, -PLANES.x], [output, PLANES.x]]) {
    [side.frontPlane, ...side.behind] = createStack({ position: { x, y: PLANES.y }, scale: { x: PLANES.size } });
    group.add(...side.frontPlane, ...side.behind.flat());
  }
  output.plane = createGlyph(planeTexture([], "1", 1024, ""));
  output.plane.position.set(PLANES.x, PLANES.y, 0);
  output.plane.scale.setScalar(PLANES.size);
  group.add(output.plane);

  // What is measured, with a short explanation
  const [meanY, stdY] = ROWS.y;
  const createMeasure = (name, value, x, y, note) => {
    const label = textFrom(name, ROWS.size, x, y, 600);
    const number = textFrom(String(value), ROWS.size, x + textWidth(label) + 0.16, y, 600);
    return { label, number, note: note && textFrom(note, ROWS.noteSize, x, y - ROWS.noteStep), end: number.position.x + textWidth(number) / 2 };
  };
  const mean = createMeasure("Mean", MEAN, LEFT, meanY, "average of all 1024×64 numbers");
  const std = createMeasure("Std", STD, LEFT, stdY, "usual distance from the mean");
  const newMean = createMeasure("Mean", 0, RIGHT, meanY, "of all 1024×64 numbers");
  const newStd = createMeasure("Std", 1, newMean.end + ROWS.gap, meanY);
  const learned = [textFrom("× γ + β", ROWS.size, RIGHT, stdY, 600), textFrom("2 learned numbers per channel", ROWS.noteSize, RIGHT, stdY - ROWS.noteStep)];

  // The square that is calculated has the same mark in both planes
  const marks = [-PLANES.x, PLANES.x].map((planeX) => {
    const mark = new THREE.Group();
    const tint = createFlat(unitPlane, MARK.color);
    tint.scale.setScalar(CELL);
    const frame = createFlat(outlineGeometry(CELL + MARK.border, CELL + MARK.border, MARK.border), MARK.color);
    mark.add(tint, frame);
    const { x, y } = cellAt(planeX, 0, 0);
    mark.position.set(x, y, LAYER.flying + 0.05);  // the feature map is at LAYER.flying
    group.add(mark);
    return { planeX, mark, tint, frame };
  });

  /** (number - mean) / std = result, centred below the result. Copies of the three numbers fly to it. */
  const createCalculation = ({ row, col, sum }, value) => {
    const { size, space, y } = CALCULATION;
    const parts = ["(", String(sum), "−", String(MEAN), ")", "÷", String(STD), "=", value].map((part, i) => text(part, size, 0, y, i === 8 ? 600 : 400));
    const spaces = parts.map((_, i) => (i === 0 || i === 1 || i === 4 ? 0 : space));  // none next to the brackets
    let x = PLANES.x - (parts.reduce((width, part) => width + textWidth(part), 0) + spaces.reduce((a, b) => a + b)) / 2;
    parts.forEach((part, i) => { x = placeText(part, x + spaces[i], y); });

    const tile = createGlyph(resultTexture(RESULT_CELLS[sum], sum));
    const { x: tileX, y: tileY } = cellAt(-PLANES.x, row, col);
    tile.position.set(tileX, tileY, 0);
    tile.scale.setScalar(CELL);
    const copies = [mean, std].map(({ number }, i) => text(String([MEAN, STD][i]), ROWS.size, number.position.x, number.position.y, 600));
    const flying = [[tile, parts[1]], [copies[0], parts[3]], [copies[1], parts[6]]].map(([mesh, part]) => ({ mesh, part }));
    for (const { mesh } of flying) mesh.position.z = LAYER.flying + 0.1;
    const result = text(value, size, parts[8].position.x, y, 600);  // goes to the plane
    result.position.z = LAYER.flying + 0.1;
    group.add(tile);
    return { parts, flying, result };
  };

  const values = RESULT_CELLS.map((_, sum) => format((sum - MEAN) / STD));
  // The order of the numbers stays the same, and so do the colours. Only the darkest text is brighter, because it is small
  const textures = RESULT_CELLS.map((style, sum) => resultTexture(sum ? style : { ...style, text: COLORS.mutedText }, values[sum], { size: NUMBER_SIZE }));
  const cells = sums.map(({ row, col, sum }) => {
    const cell = createGlyph(textures[sum]), { x, y } = cellAt(PLANES.x, row, col);
    cell.position.set(x, y, LAYER.pieces);
    cell.scale.setScalar(CELL);
    group.add(cell);
    const shown = SHOWN.some((square) => square.row === row && square.col === col);
    return { row, col, number: (sum - MEAN) / STD, value: values[sum], cell, calculation: shown && createCalculation({ row, col, sum }, values[sum]) };
  });

  // All channels after the batch norm. The same colour is the same number in all maps
  const normalized = inputMaps.map(({ values: inputs }, k) => inputs.map((value) => (value - STATS[k][0]) / STATS[k][1]));
  const maps = createChannelMaps(normalized.map((numbers) => numbers.map(colorValue)), group).map((map, k) => ({ ...map, values: normalized[k] }));
  const mapsTitle = text("Feature maps", 0.45, -GRID.x, PLANES.titleY, 600);
  const [inputMapsSize, mapsSize] = [-GRID.x, GRID.x].map((x) => text("64 channels, 8×8", 0.42, x, PLANES.sizeY));
  const channelMarks = createChannelMarks(group);
  const channelText = createRunningText({
    start: 0, digits: 24, size: CAPTION.size, color: COLORS.text,
    format: (k) => `Channel ${k + 1}: mean ${STATS[k][0].toFixed(1)}, std ${STATS[k][1].toFixed(1)}`,
  });
  channelText.mesh.position.set(0, CAPTION.y, 0);
  group.add(channelText.mesh);
  const caption = text("Each channel has its own mean and std", CAPTION.size, 0, CAPTION.y);

  const tl = createTimeline();

  // 1. Only the first feature map stays. The batch, and how its mean and standard deviation are calculated
  const kept = new Set(), leaving = [];
  firstMap.mesh.traverse((mesh) => kept.add(mesh));
  for (const root of [lastGroup, ...planes.map(({ mesh }) => mesh)]) {
    root.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) leaving.push(mesh.material); });
  }
  for (const { material } of [inputStack.title, inputStack.sizeText, featureStack.title, featureStack.sizeText, ...filterTexts]) leaving.push(material);
  tl.to(leaving, { opacity: 0, duration: 0.4, ease: "none" }, 0);
  tl.set(firstMap.mesh.position, { z: LAYER.flying }, 0);
  const { end: explained, hide, stackMaps, removeOthers } = showMeanAndStd(tl, group, { map: firstMap, numbers });

  // 2. The maps of the other positions go behind the first one and become simple planes. The stack becomes large.
  // Then the two planes of this scene take the place of those behind the first map
  hide(explained, 0.4);
  const measured = stackMaps(explained + STACK, { x: -PLANES.x, y: PLANES.y, size: PLANES.size });
  tl.set(input.behind.flat().map(({ material }) => material), { opacity: 1 }, measured);
  removeOthers(measured);

  // 3. The mean and the standard deviation of all these numbers. They fade in while the stack becomes slower
  const textsAt = measured - 0.4;
  for (const { material } of [input.title, mean.label, mean.number, std.label, std.number]) tl.to(material, { opacity: 1, duration: 0.5, ease: "sine.inOut" }, textsAt);
  for (const { material } of [input.batchSize, mean.note, std.note]) tl.to(material, { opacity: 0.5, duration: 0.5, ease: "sine.inOut" }, textsAt);
  const showBatch = ({ size, batchSize, behind }, at) => {
    swap(tl, size, batchSize, at, 0.5);
    behind.forEach((meshes, i) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.5, at + 0.1 + i * 0.4); });
  };
  const showMeasure = ({ label, number, note }, at) => {
    fade(tl, label, 1, 0.3, at);
    popIn(tl, number, at + 0.1);
    if (note) fade(tl, note, 0.5, 0.3, at + 0.2);
  };

  // 4. The result has the same size
  for (const mesh of [output.plane, output.title]) fade(tl, mesh, 1, 0.4, measured + OUTPUT);
  fade(tl, output.size, 0.5, 0.4, measured + OUTPUT);

  // 5. The same calculation for each number
  let at = measured + START;
  for (const { tint, frame } of marks) {
    fade(tl, tint, MARK.tint, 0.3, at);
    fade(tl, frame, 1, 0.3, at);
  }
  at += 0.7;
  let last = null;  // the calculation on screen
  cells.forEach(({ row, col, cell, calculation }, i) => {
    if (i > 0) {
      if (last) for (const part of last.parts) fade(tl, part, 0, 0.3, at);
      last = null;
      for (const { planeX, mark } of marks) {
        const duration = col === 0 ? 0 : calculation ? MOVE_TIME : QUICK_TIME * 0.6;  // a new row starts at once
        tl.to(mark.position, { ...cellAt(planeX, row, col), duration }, at);
      }
    }
    if (!calculation) {
      fade(tl, cell, 1, QUICK_TIME * 0.6, at);
      at += QUICK_TIME;
      return;
    }
    if (i > 0) at += MOVE_TIME + 0.3;

    const { parts, flying, result } = calculation;
    // Each number brings the signs around it
    const signs = [[parts[0]], [parts[2]], [parts[4], parts[5]]];
    flying.forEach(({ mesh, part }, k) => {
      const start = at + k * FLY_STEP, land = start + FLY_TIME;
      tl.set(mesh.material, { opacity: 1 }, start);
      tl.to(mesh.position, { x: part.position.x, y: part.position.y, duration: FLY_TIME }, start);
      const size = k === 0 ? { x: CALCULATION.size, y: CALCULATION.size } : { x: part.scale.x, y: part.scale.y };
      tl.to(mesh.scale, { ...size, duration: FLY_TIME }, start);
      fade(tl, mesh, 0, 0.15, land);
      for (const sign of [part, ...signs[k]]) fade(tl, sign, 1, 0.15, land);
    });
    at += 2 * FLY_STEP + FLY_TIME + 0.3;
    fade(tl, parts[7], 1, 0.2, at);
    popIn(tl, parts[8], at);

    at += 1;
    const scale = (CELL * NUMBER_SIZE / 0.75) / CALCULATION.size;  // as large as the numbers of the plane
    tl.set(result.material, { opacity: 1 }, at);
    tl.to(result.position, { x: cell.position.x, y: cell.position.y, duration: 0.8 }, at);
    tl.to(result.scale, { x: result.scale.x * scale, y: result.scale.y * scale, duration: 0.8 }, at);
    swap(tl, result, cell, at + 0.8);
    at += 1.5;
    last = calculation;
  });
  for (const { tint, frame } of marks) for (const mesh of [tint, frame]) fade(tl, mesh, 0, 0.3, at + 0.3);

  // 6. The other positions too. Now the mean of all numbers is 0, and the standard deviation is 1
  at += 0.9;
  for (const mesh of output.frontPlane) fade(tl, mesh, 1, 0.4, at);
  showBatch(output, at);
  showMeasure(newMean, at + 1.4);
  showMeasure(newStd, at + 1.8);

  // 7. The network can choose another mean and deviation. γ starts at 1 and β at 0, which changes nothing
  fade(tl, learned[0], 1, 0.3, at + 4);
  fade(tl, learned[1], 0.5, 0.3, at + 4.2);

  // 8. Both planes become small and go to the first place of a grid, with the maps of the other channels
  at += 8;
  const rows = [mean, std, newMean, newStd].flatMap(({ label, number, note }) => [label, number, ...(note ? [note] : [])]);
  const leavingNow = [...rows, ...learned, ...input.behind.flat(), ...output.behind.flat(), input.title, input.batchSize, output.batchSize];
  tl.to(leavingNow.map(({ material }) => material), { opacity: 0, duration: 0.3, ease: "none" }, at);
  at += 0.3;
  tl.set([output.plane, ...output.frontPlane].map(({ material }) => material), { opacity: 0 }, at);
  tl.set([maps[0].mesh, maps[0].edge, maps[0].result].map(({ material }) => material), { opacity: 1 }, at);
  shrinkToGrid(tl, firstMap, [], -GRID.x, at);
  fade(tl, numbers, 0, SHRINK_TIME * 0.5, at + SHRINK_TIME * 0.3);
  shrinkToGrid(tl, maps[0], cells, GRID.x, at);
  tl.to(output.title.position, { x: GRID.x, duration: SHRINK_TIME }, at);
  fade(tl, mapsTitle, 1, 0.3, at + 0.2);
  for (const size of [inputMapsSize, mapsSize]) fade(tl, size, 0.5, 0.3, at + 0.2);

  at += SHRINK_TIME;
  showOthers(tl, inputMaps, maps, at);

  // 9. The same for each channel, with its own mean and standard deviation, faster and faster
  at += 1.4;
  for (const { mark } of channelMarks) fade(tl, mark, 1, 0.3, at);
  fade(tl, channelText.mesh, 1, 0.3, at);
  at += 1.4;
  at = fillChannels(tl, maps, channelMarks, at, (k, start) => tl.set(channelText, { value: k }, start));
  swap(tl, channelText.mesh, caption, at);

  world.batchNorm = { group, input, output, cells, marks, maps, mapsSize };
  hold(tl, 4);
  return tl;
}
