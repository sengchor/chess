// Scene 28: one filter works on all 19 input planes at the same time. It has a kernel of 3 x 3 weights for
// each plane. Every kernel is calculated as in scene 27, and the sum of the 19 results is one square of the
// feature map.
//
// Uses:  convolution
// Adds:  convolution19  { group, planes, filterTexts, filterMove, featureMap, cells, target }
//        filterMove: how far the filter goes to the right when the stack opens
//        cells: the values of the feature map, target: the mark on one of its squares
import * as THREE from "three";
import { parsePlacement } from "../lib/board.js";
import { COLORS, GROUP_COLORS, LAYER, PIECE_LETTERS } from "../lib/config.js";
import { kernelTexture, POSITION, RESULT_CELLS, resultTexture, WEIGHTS } from "../lib/convolution.js";
import { planeTexture } from "../lib/planes.js";
import { createFlat, createGlyph, createText, outlineGeometry, placeText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

const NAMES = [...PIECE_LETTERS, ..."KQkq", "ep", "clock", "repetition"];  // as in scene 22

/** The planes stand in rows of 5. x, y: the first one. Its kernel is to the right, with the result below. */
const GRID = { columns: 5, x: -7.25, y: 2.56, stepX: 2.18, stepY: 1.93, size: 1.28 };
const CELL = GRID.size / 8;
const KERNEL = { x: GRID.stepX / 2, y: 2.5 * CELL };  // from the centre of its plane, halfway to the next one
const RESULT = { y: -0.3, size: 0.42 };
const LABEL = { y: -GRID.size / 2 - 0.27, size: 0.26 };
const EDGE = { color: 0x8c8c8c, size: 1.03, kernelSize: 1.05 };  // a thin line around each plane, as in scene 22

const FEATURE = { x: 5.4 };  // the feature map makes room for the planes
const MARK = { color: GROUP_COLORS.blue, tint: 0.25, border: 0.035 };
/** The 19 results below the feature map, in rows of 7, and their sum. */
const SUM = { x: 3.45, y: -2.4, columns: 7, stepX: 0.63, stepY: 0.68, size: 0.42, totalX: 6.55, totalSize: 0.55 };

// Simple examples, not from the trained network. The first one is the kernel of scene 27
export const KERNELS = [
  WEIGHTS.flat().join(""), "010000010", "001010100", "000111000", "000010000", "010010000",
  "101000000", "000010001", "001000100", "010010010", "000011000", "000010000",
  "110000000", "000000011", "001001000", "100100000",
  "000010000", "111000000", "000000111",
].map((weights) => [0, 3, 6].map((start) => [...weights.slice(start, start + 3)].map(Number)));

const EXPAND = 0.4, EXPAND_TIME = 1.1, EXPAND_STEP = 0.03;
const FILTERS = 2.2;   // the kernels of the filter come out
const MARKS = 4.4;     // the first patch on all planes
const MULTIPLY = 5.4;  // the kernels lie on their patches
const ADD = 7.6;
const TOTAL = 9.0;
const SLIDE = 11.4, SLIDE_TIME = 0.12;  // over the other squares

export function convolution19Scene(world) {
  const { inputStack, filterStack, step, plane, kernel: firstKernel, featureMap, featureTexts, cells } = world.convolution;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };

  // Castling, en passant, the clock and repetition are all 0 in this position
  const letters = parsePlacement(POSITION);
  const ones = NAMES.map((_, k) => letters.flatMap((letter, sq) => (k < PIECE_LETTERS.length && letter === PIECE_LETTERS[k] ? [sq] : [])));
  const inputAt = (k, row, col) => (row >= 0 && row < 8 && col >= 0 && col < 8 && ones[k].includes((7 - row) * 8 + col) ? 1 : 0);
  const kernelResult = (k, row, col) =>
    KERNELS[k].flatMap((weights, r) => weights.map((weight, c) => weight * inputAt(k, row + r - 1, col + c - 1))).reduce((a, b) => a + b);

  // The filter goes under the feature map, to make room for the planes
  const filterMeshes = [firstKernel, ...filterStack.frontPlane, ...filterStack.behind.flat()];
  const filterTexts = [filterStack.title, filterStack.sizeText];
  const filterMove = FEATURE.x - plane.position.x;

  // The planes start in the stack of the last scene, and the kernels in the stack of the filter
  const slotAt = (k) => ({ x: GRID.x + (k % GRID.columns) * GRID.stepX, y: GRID.y - Math.floor(k / GRID.columns) * GRID.stepY });
  const planes = ones.map((squares, k) => {
    const slot = slotAt(k), depth = Math.min(k, inputStack.behind.length) * step;
    const mesh = add(createGlyph(planeTexture(squares, "1", 512)), plane.position.x + depth, plane.position.y + depth, -0.02 * k);
    mesh.scale.copy(plane.scale);
    const kernel = add(createGlyph(kernelTexture(KERNELS[k])), firstKernel.position.x + filterMove + depth, firstKernel.position.y + depth, LAYER.flying - 0.01 * k);
    kernel.scale.setScalar(firstKernel.userData.fullScale.x);  // popIn() has changed its scale
    const [edge, kernelEdge] = [[mesh, EDGE.size], [kernel, EDGE.kernelSize]].map(([parent, size]) => {
      const line = createFlat(unitPlane, EDGE.color);
      line.scale.setScalar(size);
      line.position.z = -0.002;  // behind its own plane, in front of the next one
      parent.add(line);
      return line;
    });
    const label = add(createText(`${k}: ${NAMES[k]}`, { size: LABEL.size, color: COLORS.text }), slot.x, slot.y + LABEL.y);
    return { squares, slot, mesh, edge, kernel, kernelEdge, label };
  });

  // The last place in the rows is free, for the name of the filter
  const free = slotAt(planes.length);

  // All patches move together: they are at the same place on their planes. The position of `patches` is
  // the way from the first patch to the current one
  const patches = new THREE.Group();
  const patchFrame = createFlat(outlineGeometry(3 * CELL + MARK.border, 3 * CELL + MARK.border, MARK.border), MARK.color);
  const patchTint = createFlat(unitPlane, MARK.color);
  const firstPatch = { x: -3.5 * CELL, y: 3.5 * CELL };  // from the centre of the plane
  for (const { slot } of planes) {
    for (const [source, scale] of [[patchTint, 3 * CELL], [patchFrame, 1]]) {
      const mesh = new THREE.Mesh(source.geometry, source.material);  // one material, so that they fade together
      mesh.scale.setScalar(scale);
      mesh.position.set(slot.x + firstPatch.x, slot.y + firstPatch.y, LAYER.letters);
      patches.add(mesh);
    }
  }
  group.add(patches);

  // The square of the feature map that gets the sum
  const bigCell = featureMap.scale.x / 8;
  const cellAt = (row, col) => ({ x: FEATURE.x + (col - 3.5) * bigCell, y: featureMap.position.y + (3.5 - row) * bigCell });
  const first = cellAt(0, 0);
  const target = new THREE.Group();
  const targetTint = createFlat(unitPlane, MARK.color);
  targetTint.scale.setScalar(bigCell);
  const targetFrame = createFlat(outlineGeometry(bigCell + 0.05, bigCell + 0.05, 0.05), MARK.color);
  target.add(targetTint, targetFrame);
  add(target, first.x, first.y, LAYER.letters);

  // Copies of the kernels, which go to their patches
  const copies = planes.map(({ slot }, k) => {
    const copy = add(createGlyph(kernelTexture(KERNELS[k])), slot.x + KERNEL.x, slot.y + KERNEL.y, LAYER.flying);
    copy.scale.setScalar(3 * CELL);
    return copy;
  });

  // One result for each kernel. They stay beside their planes, and copies of them go to the sum
  const numberColor = (number) => (number ? RESULT_CELLS[3].fill : COLORS.mutedText);
  const results = planes.map(({ slot }, k) => {
    const number = kernelResult(k, 0, 0);
    const create = () => add(createText(String(number), { size: RESULT.size, color: numberColor(number), weight: 600 }), slot.x + KERNEL.x, slot.y + RESULT.y);
    const place = { x: SUM.x + (k % SUM.columns) * SUM.stepX, y: SUM.y - Math.floor(k / SUM.columns) * SUM.stepY };
    const plus = k > 0 && add(createText("+", { size: 0.34, color: COLORS.mutedText }), place.x - SUM.stepX / 2, place.y);
    const mesh = create(), term = create();
    term.position.z = LAYER.flying;
    return { number, mesh, term, plus, place };
  });
  const total = results.reduce((sum, { number }) => sum + number, 0);
  const totalY = SUM.y - 2 * SUM.stepY;
  const equals = createText("=", { size: SUM.totalSize, color: COLORS.text });
  const equalsEnd = placeText(equals, SUM.totalX, totalY);
  const [totalText, value] = [0, 1].map(() => createText(String(total), { size: SUM.totalSize, color: COLORS.text, weight: 600 }));
  placeText(totalText, equalsEnd + 0.12, totalY);
  value.position.copy(totalText.position).setZ(LAYER.flying);  // goes to the feature map
  group.add(equals, totalText, value);

  const cellTextures = RESULT_CELLS.map(resultTexture);
  const sums = Array.from({ length: 64 }, (_, i) => {
    const row = Math.floor(i / 8), col = i % 8, { x, y } = cellAt(row, col);
    const sum = KERNELS.reduce((part, _, k) => part + kernelResult(k, row, col), 0);
    const cell = add(createGlyph(cellTextures[sum]), x, y, LAYER.pieces);
    cell.scale.setScalar(bigCell);
    return { row, col, x, y, sum, cell };
  });

  const tl = createTimeline();

  // 1. The feature map is empty again, and the stack opens
  for (const cell of cells) fade(tl, cell, 0, 0.3, 0);
  tl.set([plane.material, ...[inputStack.frontPlane, ...inputStack.behind].flat().map(({ material }) => material)], { opacity: 0 }, EXPAND);
  planes.forEach(({ slot, mesh, edge, label }, k) => {
    const at = EXPAND + k * EXPAND_STEP;
    tl.set([mesh.material, edge.material], { opacity: 1 }, EXPAND);
    tl.to(mesh.position, { ...slot, duration: EXPAND_TIME }, at);
    tl.to(mesh.scale, { x: GRID.size, y: GRID.size, duration: EXPAND_TIME }, at);
    fade(tl, label, 1, 0.3, at + EXPAND_TIME);
  });
  const middle = GRID.x + ((GRID.columns - 1) * GRID.stepX + KERNEL.x) / 2;
  for (const text of [inputStack.title, inputStack.sizeText]) tl.to(text.position, { x: middle, duration: EXPAND_TIME }, EXPAND);
  for (const mesh of [featureMap, ...featureTexts]) tl.to(mesh.position, { x: FEATURE.x, duration: EXPAND_TIME }, EXPAND);
  for (const { position } of [...filterMeshes, ...filterTexts]) {
    tl.set(position, { z: position.z + LAYER.flying }, EXPAND);  // above the planes
    tl.to(position, { x: position.x + filterMove, duration: EXPAND_TIME }, EXPAND);
  }

  // 2. The filter has one kernel for each plane
  tl.set(filterMeshes.map(({ material }) => material), { opacity: 0 }, FILTERS);
  planes.forEach(({ slot, kernel, kernelEdge }, k) => {
    const at = FILTERS + k * EXPAND_STEP;
    tl.set([kernel.material, kernelEdge.material], { opacity: 1 }, FILTERS);
    tl.to(kernel.position, { x: slot.x + KERNEL.x, y: slot.y + KERNEL.y, duration: 0.9 }, at);
    tl.to(kernel.scale, { x: 3 * CELL, y: 3 * CELL, duration: 0.9 }, at);
    fade(tl, kernelEdge, 0, 0.4, at + 0.5);
  });
  filterTexts.forEach(({ position }, i) => tl.to(position, { x: free.x + 0.3, y: free.y + 0.25 - 0.5 * i, duration: 0.9 }, FILTERS + 0.6));

  // 3. The same patch on all planes
  for (const [mesh, opacity] of [[patchTint, MARK.tint], [patchFrame, 1], [targetTint, MARK.tint], [targetFrame, 1]]) fade(tl, mesh, opacity, 0.3, MARKS);

  // 4. All kernels are multiplied with their patches at the same time
  copies.forEach((copy, k) => {
    const { slot } = planes[k];
    tl.set(copy.material, { opacity: 1 }, MULTIPLY);
    tl.to(copy.position, { x: slot.x + firstPatch.x, y: slot.y + firstPatch.y, duration: 0.8 }, MULTIPLY);
    fade(tl, copy, 0, 0.3, MULTIPLY + 1.1);
    popIn(tl, results[k].mesh, MULTIPLY + 1.2);
  });

  // 5. The 19 results are added
  for (const { term, plus, place } of results) {
    tl.set(term.material, { opacity: 1 }, ADD);
    tl.to(term.position, { ...place, duration: 0.9 }, ADD);
    if (plus) fade(tl, plus, 1, 0.2, ADD + 0.9);
  }
  fade(tl, equals, 1, 0.2, TOTAL);
  popIn(tl, totalText, TOTAL);
  const scale = (bigCell * 0.8) / SUM.totalSize;  // as large as the numbers of the feature map
  tl.set(value.material, { opacity: 1 }, TOTAL + 0.9);
  tl.to(value.position, { x: first.x, y: first.y, duration: 0.8 }, TOTAL + 0.9);
  tl.to(value.scale, { x: value.scale.x * scale, y: value.scale.y * scale, duration: 0.8 }, TOTAL + 0.9);
  swap(tl, value, sums[0].cell, TOTAL + 1.7);

  // 6. The patches go over the other squares together
  for (const mesh of [equals, totalText, ...results.flatMap(({ mesh, term, plus }) => [mesh, term, ...(plus ? [plus] : [])])]) fade(tl, mesh, 0, 0.3, SLIDE - 0.3);
  sums.slice(1).forEach(({ row, col, x, y, cell }, i) => {
    const at = SLIDE + i * SLIDE_TIME, duration = col === 0 ? 0 : SLIDE_TIME * 0.6;  // a new row starts at once
    tl.to(patches.position, { x: col * CELL, y: -row * CELL, duration }, at);
    tl.to(target.position, { x, y, duration }, at);
    fade(tl, cell, 1, SLIDE_TIME * 0.6, at);
  });
  const end = SLIDE + 63 * SLIDE_TIME + 0.3;
  for (const mesh of [patchTint, patchFrame, targetTint, targetFrame]) fade(tl, mesh, 0, 0.3, end);

  world.convolution19 = { group, planes, filterTexts, filterMove, featureMap, cells: sums, target };
  hold(tl, 3);
  return tl;
}
