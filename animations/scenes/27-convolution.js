// Scene 27: what a convolution does, explained with the stem of the network. It starts with only one of
// the 19 input planes, 0: P, with a 1 on each square where a pawn of the side to move stands. The
// position is from a real game. Its pawns are spread out, so the kernel finds different patterns.
//
// The stem is conv_bn(19, 64, 3) and ReLU in ml/model.py.
//
// Uses:  networkStructure
// Adds:  convolution  { group, plane, kernel, featureMap, featureTexts, cells, inputStack, filterStack, step }
//        the stacks: { frontPlane, behind, title, sizeText }, the borders and texts of the input board and
//        of the filter. step: from one plane of a stack to the next
import * as THREE from "three";
import { parsePlacement } from "../lib/board.js";
import { COLORS, GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND, createStack, kernelTexture, POSITION, RESULT_CELLS, resultTexture, WEIGHTS } from "../lib/convolution.js";
import { cellTexture, planeTexture } from "../lib/planes.js";
import { canvasTexture, createFlat, createGlyph, createText, FONT, outlineGeometry, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

/** The input is x to the left, the feature map x to the right. The padding has room around the input. */
const PLANES = { x: 3.4, y: 0.55, size: 4.4, titleY: 4.18 };
const CELL = PLANES.size / 8;

/** The kernel is under the input, from the same left edge. Its cells are as large as those of the input. */
const KERNEL = { x: -PLANES.x - PLANES.size / 2 + 1.5 * CELL, y: -3.4, textGap: 0.3 };

/** A title and the size of the plane or kernel under it. */
const TEXT = { title: 0.45, size: 0.42, sizeOpacity: 0.5, lineStep: 0.5, space: 0.07 };

/**
 * The kernel is on 3 x 3 cells of the padded input, the patch. The square in its middle gets the result.
 * It goes over all squares. These are the ones where the calculation is shown, the others are quick.
 * row, col: of the result, from the top left. time: for each product.
 */
const SHOWN = [
  { row: 0, col: 0, time: 0.75 },
  { row: 3, col: 3, time: 0.6 },  // d5, in the middle of three pawns on the diagonal
];
const FLY = { time: 1.1, size: 0.4 };  // the two squares of a product go to their numbers in the calculation
const QUICK_TIME = 0.12;  // for each of the other squares
const MARK = { color: GROUP_COLORS.blue, border: 0.05, tint: 0.18, cursor: 0.035 };
/** One product for each cell of the patch, in 3 rows. x: the first product, step: to the next one. */
const SUM = { x: 1.65, step: 0.95, size: 0.42, resultX: 4.35, resultSize: 0.55 };
const RESULT_SCALE = (CELL * 0.8) / SUM.resultSize;  // in the feature map, as large as the numbers of the input
const MARK_START = 6.2;
const MOVE_TIME = 0.6;  // to a patch where the calculation is shown

/** The zeros around the input. Their cells are only dashed lines, because they are not squares of the board. */
function paddingTexture() {
  const cell = 128, count = 10, gap = cell * 0.07;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = count * cell;
  const ctx = canvas.getContext("2d");
  ctx.textAlign = "center";
  ctx.font = `400 ${cell * 0.6}px ${FONT}`;  // the zeros of planeTexture()
  ctx.fillStyle = "#6e6e6e";
  ctx.strokeStyle = "#5a5a5e";
  ctx.lineWidth = 4;
  ctx.setLineDash([12, 10]);
  for (let row = 0; row < count; row++) {
    for (let col = 0; col < count; col++) {
      if (row % (count - 1) && col % (count - 1)) continue;  // the input is here
      ctx.strokeRect(col * cell + gap, row * cell + gap, cell - 2 * gap, cell - 2 * gap);
      ctx.fillText("0", (col + 0.5) * cell, (row + 0.72) * cell);
    }
  }
  return canvasTexture(canvas);
}

export function convolutionScene(world) {
  const { networkStructure } = world;
  const squares = parsePlacement(POSITION).flatMap((letter, sq) => (letter === "P" ? [sq] : []));

  const group = new THREE.Group();
  world.scene.add(group);

  const plane = createGlyph(planeTexture(squares, "1", 1024));
  // The output of the kernel, as large as the input because of the padding. It has no values yet
  const featureMap = createGlyph(planeTexture([], "1", 1024, ""));
  const titles = [], sizes = [];
  for (const [mesh, x, name] of [[plane, -PLANES.x, "Input plane"], [featureMap, PLANES.x, "Feature map"]]) {
    mesh.position.set(x, PLANES.y, 0);
    mesh.scale.setScalar(PLANES.size);
    const title = createText(name, { size: TEXT.title, color: COLORS.text, weight: 600 });
    title.position.set(x, PLANES.titleY, 0);
    const size = createText("8×8", { size: TEXT.size, color: COLORS.text });
    size.position.set(x, PLANES.titleY - TEXT.lineStep, 0);
    titles.push(title);
    sizes.push(size);
    group.add(mesh, title, size);
  }

  const padding = createGlyph(paddingTexture());
  padding.position.copy(plane.position);
  padding.scale.setScalar(10 * CELL);
  const paddingTitle = createText("+ padding", { size: TEXT.title, color: COLORS.text, weight: 600 });
  const paddedSize = createText("10×10", { size: TEXT.size, color: COLORS.text });
  paddedSize.position.copy(sizes[0].position);
  // Both parts of the title together are centred above the input
  const partWidths = [titles[0], paddingTitle].map(textWidth);
  const titleX = -PLANES.x - (partWidths[0] + TEXT.space + partWidths[1]) / 2;
  placeText(paddingTitle, titleX + partWidths[0] + TEXT.space, PLANES.titleY);
  group.add(padding, paddingTitle, paddedSize);

  const kernel = createGlyph(kernelTexture(WEIGHTS));
  kernel.position.set(KERNEL.x, KERNEL.y, 0);
  kernel.scale.setScalar(3 * CELL);
  const kernelTitle = createText("Kernel", { size: TEXT.title, color: COLORS.text, weight: 600 });
  const kernelSize = createText("3×3", { size: TEXT.size, color: COLORS.text });
  const textX = KERNEL.x + 1.5 * CELL + KERNEL.textGap;
  placeText(kernelTitle, textX, KERNEL.y + TEXT.lineStep / 2);
  placeText(kernelSize, textX, KERNEL.y - TEXT.lineStep / 2);
  group.add(kernel, kernelTitle, kernelSize);

  // The centre of a cell. Rows and columns -1 and 8 are the padding
  const cellAt = (planeX, row, col) => new THREE.Vector3(planeX + (col - 3.5) * CELL, PLANES.y + (3.5 - row) * CELL, LAYER.letters);
  const inputAt = (row, col) => (row >= 0 && row < 8 && col >= 0 && col < 8 && squares.includes((7 - row) * 8 + col) ? 1 : 0);

  // The patch and its result square have the same mark
  const marks = [[-PLANES.x, 3], [PLANES.x, 1]].map(([planeX, count]) => {
    const size = count * CELL;
    const tint = createFlat(unitPlane, MARK.color);
    tint.scale.setScalar(size);
    const frame = createFlat(outlineGeometry(size + MARK.border, size + MARK.border, MARK.border), MARK.color);
    for (const mesh of [tint, frame]) mesh.position.copy(cellAt(planeX, 0, 0));
    group.add(tint, frame);
    return { planeX, tint, frame };
  });

  // The two numbers that are multiplied now: one in the patch, one in the kernel
  const cursors = [0, 1].map(() => createFlat(outlineGeometry(CELL, CELL, MARK.cursor), "#ffffff"));
  group.add(...cursors);

  const resultTextures = RESULT_CELLS.map(resultTexture);

  // The whole calculation of one square in the feature map
  const createCalculation = (patch) => {
    const products = [];
    let sum = 0;
    WEIGHTS.forEach((weights, r) => weights.forEach((weight, c) => {
      const row = patch.row + r - 1, col = patch.col + c - 1, input = inputAt(row, col);
      sum += input * weight;
      const x = SUM.x + c * SUM.step, y = KERNEL.y + (1 - r) * CELL;
      const texts = [[`${input}×${weight}`, x]];
      if (products.length) texts.push(["+", x - SUM.step / 2]);
      const places = [cellAt(-PLANES.x, row, col), new THREE.Vector3(KERNEL.x + (c - 1) * CELL, y, LAYER.letters)];
      // Copies of the two squares, and where their numbers are in the text
      const [whole, ...widths] = [texts[0][0], String(input), String(weight)].map((text) => textWidth(createText(text, { size: SUM.size, color: COLORS.text })));
      const tiles = [input, weight].map((number, k) => {
        const mesh = createGlyph(number ? cellTexture("1") : resultTextures[0]);
        mesh.scale.setScalar(CELL);
        mesh.position.copy(places[k]).setZ(LAYER.flying);
        const outline = createFlat(outlineGeometry(1, 1, MARK.cursor / CELL), "#ffffff");  // a 0 is hard to see on the board
        outline.position.z = 0.01;
        mesh.add(outline);
        group.add(mesh);
        return { mesh, outline, x: x + (k ? 1 : -1) * (whole - widths[k]) / 2, y };
      });
      products.push({
        texts: texts.map(([text, textX]) => {
          const mesh = createText(text, { size: SUM.size, color: input * weight && text !== "+" ? RESULT_CELLS[3].fill : COLORS.text });
          mesh.position.set(textX, y, 0);
          group.add(mesh);
          return mesh;
        }),
        places,
        tiles,
      });
    }));
    const equals = createText("=", { size: SUM.resultSize, color: COLORS.text });
    const equalsEnd = placeText(equals, SUM.resultX, KERNEL.y);
    const [result, value] = [0, 1].map(() => createText(String(sum), { size: SUM.resultSize, color: COLORS.text, weight: 600 }));
    placeText(result, equalsEnd + 0.15, KERNEL.y);
    value.position.copy(result.position).setZ(LAYER.flying);  // goes to the feature map
    group.add(equals, result, value);
    return { products, equals, result, value };
  };

  const steps = [];
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const sum = WEIGHTS.flatMap((weights, r) => weights.map((weight, c) => weight * inputAt(row + r - 1, col + c - 1))).reduce((a, b) => a + b);
      const cell = createGlyph(resultTextures[sum]);
      cell.position.copy(cellAt(PLANES.x, row, col)).setZ(LAYER.pieces);  // below the mark
      cell.scale.setScalar(CELL);
      group.add(cell);
      const shown = SHOWN.find((patch) => patch.row === row && patch.col === col);
      steps.push({ row, col, cell, time: shown?.time, calculation: shown && createCalculation(shown) });
    }
  }

  // At the end there are more planes behind the input, because it is a whole board, and more kernels behind
  // the kernel: together they are a filter. old: the texts that the new ones replace
  const stacks = [
    { front: plane, name: "Input board", size: "19 planes, 8×8", old: [titles[0], paddingTitle, paddedSize] },
    { front: kernel, name: "Filter", size: "19×3×3", old: [kernelTitle, kernelSize] },
  ].map(({ front, name, size, old }) => {
    const [frontPlane, ...behind] = createStack(front);
    group.add(...frontPlane, ...behind.flat());
    const title = createText(name, { size: TEXT.title, color: COLORS.text, weight: 600 });
    const sizeText = createText(size, { size: TEXT.size, color: COLORS.text });
    const depth = BEHIND.step * BEHIND.count;
    if (front === plane) {  // centred above all the planes
      title.position.set(front.position.x + depth / 2, PLANES.titleY, 0);
      sizeText.position.set(front.position.x + depth / 2, PLANES.titleY - TEXT.lineStep, 0);
    } else {  // beside the kernels, as the old texts
      placeText(title, textX + depth, KERNEL.y + TEXT.lineStep / 2);
      placeText(sizeText, textX + depth, KERNEL.y - TEXT.lineStep / 2);
    }
    group.add(title, sizeText);
    return { frontPlane, behind, title, sizeText, old };
  });

  const tl = createTimeline();

  // 1. The diagram leaves, and the input and the output of one kernel take its place
  networkStructure.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  for (const mesh of [plane, featureMap, ...titles]) fade(tl, mesh, 1, 0.4, 0.5);
  for (const mesh of sizes) fade(tl, mesh, TEXT.sizeOpacity, 0.4, 0.5);

  // 2. The kernel
  popIn(tl, kernel, 1.9);
  fade(tl, kernelTitle, 1, 0.3, 2.1);
  fade(tl, kernelSize, TEXT.sizeOpacity, 0.3, 2.1);

  // 3. The padding, so that the kernel can also be centred on the squares at the edge
  tl.to(titles[0].position, { x: titleX + partWidths[0] / 2, duration: 0.5 }, 4);
  fade(tl, padding, 1, 0.5, 4.2);
  fade(tl, paddingTitle, 1, 0.3, 4.3);
  swap(tl, sizes[0], paddedSize, 4.3, TEXT.sizeOpacity);

  // 4. The first patch, and the square of the feature map that gets its result
  for (const { tint, frame } of marks) {
    fade(tl, tint, MARK.tint, 0.3, MARK_START);
    popIn(tl, frame, MARK_START);
  }

  let at = MARK_START + 1;
  steps.forEach(({ row, col, cell, time, calculation }, i) => {
    // 5. The marks go to the next patch, and the last calculation leaves
    const last = steps[i - 1]?.calculation;
    if (last) for (const mesh of [...last.products.flatMap(({ texts }) => texts), last.equals, last.result]) fade(tl, mesh, 0, 0.3, at);
    if (i > 0) {
      for (const { planeX, tint, frame } of marks) {
        const { x, y } = cellAt(planeX, row, col);
        for (const mesh of [tint, frame]) {
          if (col === 0) tl.set(mesh.position, { x, y }, at);  // a new row
          else tl.to(mesh.position, { x, y, duration: calculation ? MOVE_TIME : QUICK_TIME * 0.6 }, at);
        }
      }
    }
    if (!calculation) {
      fade(tl, cell, 1, QUICK_TIME * 0.6, at);
      at += QUICK_TIME;
      return;
    }
    if (i > 0) at += MOVE_TIME + 0.4;

    // 6. Each square of the patch and the square of the kernel at the same place go to the calculation
    // and become the numbers of one product. The next pair starts before they are there
    const { products, equals, result, value } = calculation;
    for (const cursor of cursors) fade(tl, cursor, 1, 0.1, at);
    products.forEach(({ texts, places, tiles }) => {
      cursors.forEach((cursor, k) => tl.set(cursor.position, { x: places[k].x, y: places[k].y, z: places[k].z }, at));
      const land = at + FLY.time;
      for (const { mesh, outline, x, y } of tiles) {
        for (const part of [mesh, outline]) {
          tl.set(part.material, { opacity: 1 }, at);
          fade(tl, part, 0, 0.15, land);
        }
        tl.to(mesh.position, { x, y, duration: FLY.time }, at);
        tl.to(mesh.scale, { x: FLY.size, y: FLY.size, duration: FLY.time }, at);
      }
      for (const text of texts) fade(tl, text, 1, 0.15, land);
      at += time;
    });
    for (const cursor of cursors) fade(tl, cursor, 0, 0.2, at);
    at += FLY.time - time;  // the last pair is there
    fade(tl, equals, 1, 0.2, at + 0.2);
    popIn(tl, result, at + 0.2);

    // 7. The result goes into the feature map
    at += 1.1;
    tl.set(value.material, { opacity: 1 }, at);
    tl.to(value.position, { x: cell.position.x, y: cell.position.y, duration: 0.8 }, at);
    tl.to(value.scale, { x: value.scale.x * RESULT_SCALE, y: value.scale.y * RESULT_SCALE, duration: 0.8 }, at);
    swap(tl, value, cell, at + 0.8);
    at += 1.6;
  });

  // 8. The feature map is complete
  for (const { tint, frame } of marks) for (const mesh of [tint, frame]) fade(tl, mesh, 0, 0.3, at + 0.3);

  // 9. The input has more planes, and there is a kernel for each of them. Together the kernels are one
  // filter. The padding is not shown any more
  at += 1.4;
  fade(tl, padding, 0, 0.4, at);
  stacks.forEach(({ frontPlane, behind, title, sizeText, old }) => {
    for (const mesh of old) fade(tl, mesh, 0, 0.2, at);
    fade(tl, title, 1, 0.3, at + 0.2);
    fade(tl, sizeText, TEXT.sizeOpacity, 0.3, at + 0.2);
    for (const mesh of frontPlane) fade(tl, mesh, 1, 0.4, at + 0.3);
    behind.forEach((meshes, i) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.5, at + 0.4 + i * 0.4); });
  });

  world.convolution = {
    group, plane, kernel,
    featureMap, featureTexts: [titles[1], sizes[1]], cells: steps.map(({ cell }) => cell),
    inputStack: stacks[0], filterStack: stacks[1], step: BEHIND.step,
  };
  hold(tl, 3);
  return tl;
}
