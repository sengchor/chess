// Scene 29: the same calculation as in scene 28, now in 3D. The 19 planes stand behind each other, as at the
// end of scene 27, and so do the 19 kernels: the filter is a box, 19 x 3 x 3. It goes through all planes at
// once, so it only moves along the rows and columns of the board, and every place gives one number of the
// feature map. One filter gives one feature map. The network has 64 filters, so at the end there are more maps.
//
// Uses:  convolution, convolution19
// Adds:  convolution3d  { group, box, featureStack, filterTexts }
//        featureStack: { frontPlane, behind, title, sizeText }, as the stacks of scene 27
import * as THREE from "three";
import { COLORS, GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND, createStack } from "../lib/convolution.js";
import { createFlat, createText, outlineGeometry, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

const BORDER = BEHIND.border;  // the line around each plane, as in scene 27
/** Opacity: only the front of the box, the patch on the first plane, is bright. The rest is in the planes. */
const BOX = { color: GROUP_COLORS.blue, width: BORDER, front: 0.25, side: 0.1, edge: 0.4 };

// The way back to the stacks is that of scene 28 in reverse: the same times, and the last plane goes first
const FLY_STEP = 0.03;
const KERNELS = 0.3, KERNEL_TIME = 0.9;  // the kernels go back into the filter
const CLOSE = 2.1, CLOSE_TIME = 1.1;     // the planes go back on their stack
const PATCH = 4.2;       // the filter as a box in the planes, at the first patch
const SLIDE = 5.8, SLIDE_TIME = 0.12;  // over the other squares, as in scene 28

/**
 * A clear box with the edges that can be seen. x = y = 0 is the centre of its front, and the back is `depth` to the right and up.
 * Returns { group, parts: [{ mesh, opacity }] }.
 */
function createBox(size, depth) {
  const group = new THREE.Group(), parts = [], half = size / 2;
  const addPart = (mesh, opacity) => {
    group.add(mesh);
    parts.push({ mesh, opacity });
  };
  const addSide = (points, opacity) => {
    const shape = new THREE.Shape(points.map(([x, y]) => new THREE.Vector2(x, y)));
    addPart(createFlat(new THREE.ShapeGeometry(shape), BOX.color), opacity);
  };
  addSide([[-half, -half], [half, -half], [half, half], [-half, half]], BOX.front);
  addSide([[-half, half], [half, half], [half + depth, half + depth], [-half + depth, half + depth]], BOX.side);
  addSide([[half, -half], [half, half], [half + depth, half + depth], [half + depth, -half + depth]], BOX.side);

  const addEdge = ([x1, y1], [x2, y2]) => {
    const mesh = createFlat(unitPlane, BOX.color);
    mesh.position.set((x1 + x2) / 2, (y1 + y2) / 2, 0);
    mesh.scale.set(Math.hypot(x2 - x1, y2 - y1) + BOX.width, BOX.width, 1);
    mesh.rotation.z = Math.atan2(y2 - y1, x2 - x1);
    addPart(mesh, BOX.edge);
  };
  // Three corners of the front and the same corners of the back. The bottom left one of the back is hidden
  const front = [[half, -half], [half, half], [-half, half]];
  const back = front.map(([x, y]) => [x + depth, y + depth]);
  front.forEach((corner, i) => addEdge(corner, back[i]));
  addEdge(back[0], back[1]);
  addEdge(back[1], back[2]);
  addPart(createFlat(outlineGeometry(size + BOX.width, size + BOX.width, BOX.width), BOX.color), 1);
  return { group, parts };
}

export function convolution3dScene(world) {
  const { inputStack, plane, kernel: firstKernel, featureMap, featureTexts, step } = world.convolution;
  const { planes, filterTexts, filterMove, cells, target } = world.convolution19;

  const group = new THREE.Group();
  world.scene.add(group);

  // All scenes are built before anything plays, so these are still the places of scene 27
  const input = { x: plane.position.x, y: plane.position.y, size: plane.scale.x };
  const filter = { x: firstKernel.position.x, y: firstKernel.position.y, size: firstKernel.userData.fullScale.x };
  const cellSize = input.size / 8;
  // As in scene 27, only two planes can be seen behind the first one. The others are at the place of the last
  // of them, because 19 borders are too many lines
  const depthAt = (k) => Math.min(k, inputStack.behind.length) * step;
  const depth = depthAt(planes.length - 1);
  const featureX = featureMap.position.x;
  const squareAt = (row, col) => ({ x: featureX + (col - 3.5) * cellSize, y: featureMap.position.y + (3.5 - row) * cellSize });
  const box = createBox(filter.size, depth);
  box.group.position.z = LAYER.flying + 0.05;  // over all planes, or most of it could not be seen
  group.add(box.group);
  const patchAt = (row, col) => ({ x: input.x + (col - 3.5) * cellSize, y: input.y + (3.5 - row) * cellSize });
  Object.assign(box.group.position, patchAt(0, 0));

  // Of the planes and kernels behind the first ones only the borders are shown. This hides their numbers
  const createCover = (mesh) => {
    const cover = createFlat(unitPlane, COLORS.background);
    cover.position.z = 0.001;
    mesh.add(cover);
    return cover;
  };

  // The feature maps of the other filters, and the new texts, centred above all of them
  const [frontPlane, ...behind] = createStack(featureMap);
  const [title, sizeText] = [
    createText("Feature maps", { size: 0.45, color: COLORS.text, weight: 600 }),
    createText("64 channels, 8×8", { size: 0.42, color: COLORS.text }),
  ];
  [title, sizeText].forEach((text, i) => text.position.set(featureX + depth / 2, featureTexts[i].position.y, 0));
  group.add(...frontPlane, ...behind.flat(), title, sizeText);
  const newFilterTexts = [
    createText("Filters", { size: 0.45, color: COLORS.text, weight: 600 }),
    createText("64×19×3×3", { size: 0.42, color: COLORS.text }),
  ];
  newFilterTexts.forEach((text, i) => {  // they start where the old ones start
    const { position } = filterTexts[i];
    placeText(text, position.x - textWidth(filterTexts[i]) / 2, position.y);
    group.add(text);
  });

  const tl = createTimeline();

  // 1. The feature map is empty again, and the kernels go back into the filter, below the feature map
  for (const { row, col, cell } of cells) {
    fade(tl, cell, 0, 0.3, 0);
    tl.set(cell.position, squareAt(row, col), 0.35);
  }
  const texts = filterTexts.map(({ position }) => ({ position, x: position.x, y: position.y }));
  for (const { position, x, y } of texts) tl.to(position, { x: x + filterMove, y, duration: KERNEL_TIME }, KERNELS);
  /** A plane or kernel goes to its place in the stack `to`, and then only its border is left if it is not the first one. */
  const goBack = (mesh, line, k, to, start, duration) => {
    const at = start + (planes.length - 1 - k) * FLY_STEP, lineSize = 1 + 2 * BORDER / to.size;
    tl.to(mesh.position, { x: to.x + depthAt(k), y: to.y + depthAt(k), duration }, at);
    tl.to(mesh.scale, { x: to.size, y: to.size, duration }, at);
    tl.to(line.scale, { x: lineSize, y: lineSize, duration }, at);
    if (k > 0) fade(tl, createCover(mesh), 1, 0.3, at + duration - 0.1);
    return at;
  };
  planes.forEach(({ kernel, kernelEdge }, k) => {
    const at = goBack(kernel, kernelEdge, k, { ...filter, x: filter.x + filterMove }, KERNELS, KERNEL_TIME);
    fade(tl, kernelEdge, 1, 0.4, at);
  });

  // 2. The stack closes, and everything goes back to its place
  planes.forEach(({ mesh, edge, label }, k) => {
    const at = goBack(mesh, edge, k, input, CLOSE, CLOSE_TIME);
    fade(tl, label, 0, 0.3, at - 0.3);
  });
  const slide = CLOSE + (planes.length - 1) * FLY_STEP;  // they arrive with the first plane
  for (const { position } of [inputStack.title, inputStack.sizeText]) {
    tl.set(position, { z: LAYER.flying + 0.1 }, slide);  // in front of the box, which comes near it in the first row
    tl.to(position, { x: position.x, duration: CLOSE_TIME }, slide);
  }
  for (const { position } of [featureMap, ...featureTexts]) tl.to(position, { x: position.x, duration: CLOSE_TIME }, slide);
  planes.forEach(({ kernel }, k) => tl.to(kernel.position, { x: filter.x + depthAt(k), duration: CLOSE_TIME }, slide));
  for (const { position, x } of texts) tl.to(position, { x, duration: CLOSE_TIME }, slide);

  // 3. The filter is a box that goes through all planes at the first patch
  const [first, ...others] = cells;
  for (const { mesh, opacity } of box.parts) fade(tl, mesh, opacity, 0.3, PATCH);
  const marks = target.children.map((mesh, i) => ({ mesh, opacity: [0.25, 1][i] }));  // the tint and the frame
  tl.set(target.position, squareAt(0, 0), PATCH);
  for (const { mesh, opacity } of marks) fade(tl, mesh, opacity, 0.3, PATCH);
  fade(tl, first.cell, 1, 0.3, PATCH + 0.6);

  // 4. It goes over the other squares
  others.forEach(({ row, col, cell }, i) => {
    const at = SLIDE + i * SLIDE_TIME, duration = col === 0 ? 0 : SLIDE_TIME * 0.6;  // a new row starts at once
    tl.to(box.group.position, { ...patchAt(row, col), duration }, at);
    tl.to(target.position, { ...squareAt(row, col), duration }, at);
    fade(tl, cell, 1, SLIDE_TIME * 0.6, at);
  });
  const end = SLIDE + others.length * SLIDE_TIME + 0.3;
  for (const { mesh } of [...box.parts, ...marks]) fade(tl, mesh, 0, 0.3, end);

  // 5. There is one feature map for each of the 64 filters
  const maps = end + 1.3;
  for (const text of [...featureTexts, ...filterTexts]) fade(tl, text, 0, 0.2, maps);
  for (const text of [title, newFilterTexts[0]]) fade(tl, text, 1, 0.3, maps + 0.2);
  for (const text of [sizeText, newFilterTexts[1]]) fade(tl, text, 0.5, 0.3, maps + 0.2);
  for (const mesh of frontPlane) fade(tl, mesh, 1, 0.4, maps + 0.3);
  behind.forEach((meshes, i) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.5, maps + 0.4 + i * 0.4); });

  world.convolution3d = { group, box, featureStack: { frontPlane, behind, title, sizeText }, filterTexts: newFilterTexts };
  hold(tl, 3);
  return tl;
}
