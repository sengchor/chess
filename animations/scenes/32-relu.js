// Scene 32: ReLU, the last step of the stem. It looks at each number alone: below 0 it becomes 0, and the others stay.
// Shown for the first channel, and then for all 64.
// Without it, one convolution after the other would be the same as only one, however many layers the network has.
//
// This is nn.ReLU() after conv_bn() in ml/model.py.
//
// Uses:  featureMaps, batchNorm
// Adds:  relu  { group, output, cells, maps, mapsSize }, cells: the numbers after ReLU { row, col, value, cell }
//        maps: all channels after ReLU { mesh, edge, result }, mapsSize: the text above them
import * as THREE from "three";
import { COLORS, GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND, createStack, RESULT_CELLS, resultTexture } from "../lib/convolution.js";
import { planeTexture } from "../lib/planes.js";
import { createFlat, createGlyph, createText, placeText, textWidth } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";
import {
  CALCULATION, CAPTION, CELL, cellAt, colorValue, createChannelMaps, createChannelMarks, fillChannels, GRID, MARK, NUMBER_SIZE,
  PLANES, RIGHT, ROWS, showOthers, shrinkToGrid,
} from "./31-batch-norm.js";

/** Below the input. x, y: the place of (0, 0), unit: length of 1. */
const GRAPH = { x: -PLANES.x, y: -4.02, unit: 2, end: 1.1, axis: 0.02, line: 0.07, dot: 0.12, labelSize: 0.32 };
const NAME = { x: -PLANES.x - PLANES.size / 2, y: -2.4, step: 0.46 };
const ZERO_SIZE = 0.45;  // the 0 is short, so it can be larger than the other numbers

/** The squares where the calculation is shown: a little above 0, below 0, and the highest number. */
const SHOWN = [{ row: 0, col: 0 }, { row: 0, col: 1 }, { row: 3, col: 3 }];
const FLY_TIME = 0.9, QUICK_TIME = 0.07, MOVE_TIME = 0.6;

const MOVE = 0.4;      // the first channel after the batch norm is the input now
const DRAW = 2;        // the graph
const OUTPUT = 5.2;
const START = 6.2;

export function reluScene(world) {
  const { group: inputMaps } = world.featureMaps;
  const { group: lastGroup, output: input, cells: inputCells, marks, maps: normalized, mapsSize: inputMapsSize } = world.batchNorm;
  const [firstMap] = normalized;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  const textFrom = (value, size, x, y, weight) => {  // x: its left end
    const mesh = text(value, size, x, y, weight);
    placeText(mesh, x, y);
    return mesh;
  };

  const output = {
    plane: add(createGlyph(planeTexture([], "1", 1024, "")), PLANES.x, PLANES.y),
    title: text("After ReLU", 0.45, PLANES.x, PLANES.titleY, 600),
    size: text("Channel 1, 8×8", 0.42, PLANES.x, PLANES.sizeY),
  };
  output.plane.scale.setScalar(PLANES.size);
  [output.frontPlane] = createStack(output.plane);
  group.add(...output.frontPlane);

  // The graph of the function, with a dot for the number that is calculated
  const pointAt = (x, y) => ({ x: GRAPH.x + x * GRAPH.unit, y: GRAPH.y + y * GRAPH.unit });
  const createLine = (from, to, width, color, z) => {  // it can grow from its start
    const mesh = createFlat(new THREE.PlaneGeometry(1, width).translate(0.5, 0, 0), color);
    add(mesh, from.x, from.y, z);
    mesh.rotation.z = Math.atan2(to.y - from.y, to.x - from.x);
    mesh.scale.x = mesh.userData.length = Math.hypot(to.x - from.x, to.y - from.y);
    return mesh;
  };
  const axes = [
    createLine(pointAt(-GRAPH.end, 0), pointAt(GRAPH.end, 0), GRAPH.axis, COLORS.mutedText, 0),
    createLine(pointAt(0, 0), pointAt(0, 1), GRAPH.axis, COLORS.mutedText, 0),
  ];
  const axisLabels = [[-1, "−1"], [0, "0"], [1, "1"]].map(([x, label]) => text(label, GRAPH.labelSize, pointAt(x, 0).x, GRAPH.y - 0.27));
  const curve = [[pointAt(-GRAPH.end, 0), pointAt(0, 0)], [pointAt(0, 0), pointAt(1, 1)]].map(([from, to]) => createLine(from, to, GRAPH.line, COLORS.highlight, 0.02));
  const corner = add(createFlat(new THREE.CircleGeometry(GRAPH.line / 2, 24), COLORS.highlight), GRAPH.x, GRAPH.y, 0.02);
  const dot = add(createFlat(new THREE.CircleGeometry(GRAPH.dot, 32), GROUP_COLORS.blue), GRAPH.x, GRAPH.y, LAYER.letters);
  const name = textFrom("ReLU", ROWS.size, NAME.x, NAME.y, 600);
  const formula = textFrom("max(0, x)", ROWS.noteSize, NAME.x, NAME.y - NAME.step);

  /** max(0, number) = result, centred below the result. A copy of the square flies to it. */
  const createCalculation = ({ row, col, value, cell }, result) => {
    const { size, y } = CALCULATION;
    const parts = ["max(0,", value, ")", "=", result].map((part, i) => text(part, size, 0, y, i === 4 ? 600 : 400));
    const spaces = [0, CALCULATION.space, 0, CALCULATION.space, CALCULATION.space];
    let x = PLANES.x - (parts.reduce((width, part) => width + textWidth(part), 0) + spaces.reduce((a, b) => a + b)) / 2;
    parts.forEach((part, i) => { x = placeText(part, x + spaces[i], y); });
    const from = cellAt(-PLANES.x, row, col);
    const tile = add(createGlyph(cell.material.map), from.x, from.y, LAYER.flying + 0.1);
    tile.scale.setScalar(CELL);
    const copy = text(result, size, parts[4].position.x, y, 600);  // goes to the plane
    copy.position.z = LAYER.flying + 0.1;
    return { parts, tile, copy };
  };

  const zeroTexture = resultTexture(RESULT_CELLS[0], 0, { size: ZERO_SIZE });
  const cells = inputCells.map((source) => {
    const { row, col, number } = source, positive = number > 0;
    const value = positive ? source.value : "0", { x, y } = cellAt(PLANES.x, row, col);
    const cell = add(createGlyph(positive ? source.cell.material.map : zeroTexture), x, y, LAYER.pieces);
    cell.scale.setScalar(CELL);
    const shown = SHOWN.some((square) => square.row === row && square.col === col);
    return { row, col, number, value, cell, positive, calculation: shown && createCalculation(source, value) };
  });

  // What it does, and why it is there
  const [firstY, secondY] = ROWS.y;
  const notes = [["Below 0 becomes 0", "only the strong matches stay", firstY], ["Without ReLU", "many layers would act like only one", secondY]].map(([title, note, y]) =>
    [textFrom(title, ROWS.size, RIGHT, y, 600), textFrom(note, ROWS.noteSize, RIGHT, y - ROWS.noteStep)]);

  // All channels. Numbers below 0 get the colour of 0, and the others keep theirs
  const maps = createChannelMaps(normalized.map(({ values }) => values.map((number) => (number > 0 ? colorValue(number) : 0))), group);
  const mapsSize = text("64 channels, 8×8", 0.42, GRID.x, PLANES.sizeY);
  const channelMarks = createChannelMarks(group);
  const caption = text("The same function for every number, nothing to learn", CAPTION.size, 0, CAPTION.y);

  const tl = createTimeline();

  // 1. Only the first channel stays. It goes to the left, and its numbers can be read again
  const kept = new Set([input.title, input.size, inputMapsSize]), leaving = [];
  firstMap.mesh.traverse((mesh) => kept.add(mesh));
  for (const root of [lastGroup, inputMaps]) {
    root.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) leaving.push(mesh.material); });
  }
  tl.to(leaving, { opacity: 0, duration: 0.4, ease: "none" }, 0);
  const grow = 1.1, edgeSize = 1 + 2 * BEHIND.border / PLANES.size;
  tl.to(firstMap.mesh.position, { x: -PLANES.x, y: PLANES.y, duration: grow }, MOVE);
  tl.to(firstMap.mesh.scale, { x: PLANES.size, y: PLANES.size, duration: grow }, MOVE);
  tl.to(firstMap.edge.scale, { x: edgeSize, y: edgeSize, duration: grow }, MOVE);
  for (const { row, col, cell } of inputCells) {
    tl.to(cell.position, { ...cellAt(-PLANES.x, row, col), duration: grow }, MOVE);
    tl.to(cell.scale, { x: CELL, y: CELL, duration: grow }, MOVE);
    fade(tl, cell, 1, 0.5, MOVE + 0.6);
  }
  for (const { position } of [input.title, input.size, inputMapsSize]) tl.to(position, { x: -PLANES.x, duration: grow }, MOVE);
  swap(tl, inputMapsSize, input.size, MOVE + 0.8, 0.5);

  // 2. The function
  for (const mesh of [...axes, name]) fade(tl, mesh, 1, 0.3, DRAW);
  for (const mesh of [...axisLabels, formula]) fade(tl, mesh, 0.5, 0.3, DRAW);
  curve.forEach((line, i) => {
    const at = DRAW + 0.8 + i * 0.8;
    tl.set(line.material, { opacity: 1 }, at);
    tl.fromTo(line.scale, { x: 0.001 }, { x: line.userData.length, duration: 0.8, ease: "none" }, at);
  });
  tl.set(corner.material, { opacity: 1 }, DRAW + 1.6);

  // 3. The result has the same size
  for (const mesh of [output.plane, output.title, ...output.frontPlane]) fade(tl, mesh, 1, 0.4, OUTPUT);
  fade(tl, output.size, 0.5, 0.4, OUTPUT);

  // 4. Each number goes through the function
  let at = START;
  for (const { planeX, mark, tint, frame } of marks) {
    tl.set(mark.position, cellAt(planeX, 0, 0), at);
    fade(tl, tint, MARK.tint, 0.3, at);
    fade(tl, frame, 1, 0.3, at);
  }
  at += 0.7;
  let last = null;  // the calculation on screen
  cells.forEach(({ row, col, number, cell, positive, calculation }, i) => {
    const result = pointAt(number, Math.max(0, number));
    if (last) for (const part of last.parts) fade(tl, part, 0, 0.3, at);
    last = null;
    if (i > 0) {
      for (const { planeX, mark } of marks) {
        const duration = col === 0 ? 0 : calculation ? MOVE_TIME : QUICK_TIME * 0.6;  // a new row starts at once
        tl.to(mark.position, { ...cellAt(planeX, row, col), duration }, at);
      }
    }
    if (!calculation) {
      tl.set(dot.position, result, at);
      fade(tl, cell, 1, QUICK_TIME * 0.6, at);
      at += QUICK_TIME;
      return;
    }
    if (i > 0) {
      fade(tl, dot, 0, 0.2, at);
      at += MOVE_TIME + 0.2;
    }

    const { parts, tile, copy } = calculation;
    tl.set(tile.material, { opacity: 1 }, at);
    tl.to(tile.position, { x: parts[1].position.x, y: parts[1].position.y, duration: FLY_TIME }, at);
    at += FLY_TIME;
    fade(tl, tile, 0, 0.15, at);
    for (const part of parts.slice(0, 3)) fade(tl, part, 1, 0.15, at);
    // The dot starts at the number on the axis, and goes up to the line
    tl.set(dot.position, pointAt(number, 0), at);
    fade(tl, dot, 1, 0.2, at);
    if (positive) tl.to(dot.position, { ...result, duration: 0.5 }, at + 0.4);
    at += 0.9;
    fade(tl, parts[3], 1, 0.2, at);
    popIn(tl, parts[4], at);

    at += 0.8;
    const scale = CELL * (positive ? NUMBER_SIZE : ZERO_SIZE) / 0.75 / CALCULATION.size;  // as large as the numbers of the plane
    tl.set(copy.material, { opacity: 1 }, at);
    tl.to(copy.position, { x: cell.position.x, y: cell.position.y, duration: 0.8 }, at);
    tl.to(copy.scale, { x: copy.scale.x * scale, y: copy.scale.y * scale, duration: 0.8 }, at);
    swap(tl, copy, cell, at + 0.8);
    at += 1.3;
    last = calculation;
  });
  for (const mesh of [dot, ...marks.flatMap(({ tint, frame }) => [tint, frame])]) fade(tl, mesh, 0, 0.3, at + 0.3);

  // 5. Only the numbers above 0 are left
  at += 0.9;
  notes.forEach(([title, note], i) => {
    fade(tl, title, 1, 0.3, at + i * 2.6);
    fade(tl, note, 0.5, 0.3, at + 0.2 + i * 2.6);
  });

  // 6. Both planes go to the first place of a grid, and the other channels come
  at += 6.6;
  const graph = [...axes, ...axisLabels, ...curve, corner, name, formula];
  tl.to([...graph, ...notes.flat(), input.size, output.size].map(({ material }) => material), { opacity: 0, duration: 0.3, ease: "none" }, at);
  at += 0.3;
  tl.set([output.plane, ...output.frontPlane].map(({ material }) => material), { opacity: 0 }, at);
  tl.set([maps[0].mesh, maps[0].edge, maps[0].result].map(({ material }) => material), { opacity: 1 }, at);
  shrinkToGrid(tl, firstMap, inputCells, -GRID.x, at);
  shrinkToGrid(tl, maps[0], cells, GRID.x, at);
  tl.to(input.title.position, { x: -GRID.x, duration: 1.1 }, at);
  tl.to(output.title.position, { x: GRID.x, duration: 1.1 }, at);
  tl.set(inputMapsSize.position, { x: -GRID.x }, at);
  for (const size of [inputMapsSize, mapsSize]) fade(tl, size, 0.5, 0.3, at + 0.2);
  at += 1.1;
  showOthers(tl, normalized, maps, at);

  // 7. The same for each channel, faster and faster
  at += 1.2;
  for (const { mark } of channelMarks) fade(tl, mark, 1, 0.3, at);
  fade(tl, caption, 1, 0.3, at);
  at = fillChannels(tl, maps, channelMarks, at + 0.9);

  world.relu = { group, output, cells, maps, mapsSize };
  hold(tl, 4);
  return tl;
}
