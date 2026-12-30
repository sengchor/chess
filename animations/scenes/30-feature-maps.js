// Scene 30: the 64 filters and the 64 feature maps. Each filter goes over the same 19 planes and gives its own
// map, which is at the same place in its grid as the filter. Both stacks open as in scene 28, first the filters.
// The first filter and the first map are those that were calculated. The other maps are still empty: the blue box
// goes over the board once for each of the other filters, faster and faster.
//
// Uses:  convolution, convolution19, convolution3d
// Adds:  featureMaps  { group, filters, maps, numbers }, numbers: those of the first map
import * as THREE from "three";
import { createRandom } from "../lib/boxes.js";
import { GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND, createStack, mapTexture, WEIGHTS } from "../lib/convolution.js";
import { createFlat, createGlyph, outlineGeometry, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

const COUNT = 64, COLUMNS = 8;
/** The three columns. x, y: the centre of the input board, and of the first row of the grids. */
const INPUT = { x: -6.25, y: 1.54, size: 2.9 };  // with free space around it for the box at the first and last patches
const FILTERS = { x: -1.67, y: 2.9, stepX: 0.6, stepY: 0.85, size: 0.46 };
export const MAPS = { x: 4.55, y: 2.9, stepX: 0.85, stepY: 0.85, size: 0.75, edge: 1.04 };

const MOVE = 0.4;            // the input board makes room
const OPEN_FILTERS = 1.2, OPEN_MAPS = 4.1;
const OPEN_TIME = 1.1, OPEN_STEP = 0.015;

/** The box goes over the board for one filter after the other. Each time takes FASTER of the time before, but not less than `last`. */
const FIRST_PASS = 6.6, PASS_TIME = { first: 3.84, last: 0.12 }, FASTER = 0.65;
const PASS_GAP = 0.12;  // time at the last square, relative to the time of the pass
export const FRAME = { width: 0.03, filter: 0.58, map: 0.84 };  // the blue lines around the filter and the map in use

/** The place of filter or map k in a grid. x, y: the middle of the first row. */
export const slotAt = ({ x, y, stepX, stepY, columns = COLUMNS }, k) => ({ x: x + (k % columns - (columns - 1) / 2) * stepX, y: y - Math.floor(k / columns) * stepY });

/**
 * Simple examples, not from the trained network: 19 kernels of 0 and 1. Each filter looks at some of the
 * planes only, so the maps are different. The first kernel can be seen, so it is never empty.
 */
function createFilter(random, planeCount) {
  const share = 0.4 + 0.35 * random();
  return Array.from({ length: planeCount }, (_, k) => {
    const used = k === 0 || random() < share;
    const kernel = Array.from({ length: 9 }, () => (random() < 0.3 && used ? 1 : 0));
    if (k === 0 && !kernel.includes(1)) kernel[4] = 1;
    return kernel;
  });
}

export function featureMapsScene(world) {
  const { plane, kernel: firstKernel, featureMap, inputStack, step } = world.convolution;
  const { planes, cells } = world.convolution19;
  const { box, featureStack, filterTexts } = world.convolution3d;

  const group = new THREE.Group();
  world.scene.add(group);

  // The same calculation as in scene 28. Outside of the board there is only the padding
  const inputs = planes.map(({ squares }) => new Set(squares));
  const inputAt = (k, row, col) => (row >= 0 && row < 8 && col >= 0 && col < 8 && inputs[k].has((7 - row) * 8 + col) ? 1 : 0);
  const convolve = (kernels) => cells.map(({ row, col }) => {
    let sum = 0;
    kernels.forEach((kernel, k) => kernel.forEach((weight, i) => {
      sum += weight * inputAt(k, row + Math.floor(i / 3) - 1, col + (i % 3) - 1);
    }));
    return sum;
  });
  const random = createRandom(64);
  const calculated = cells.map(({ sum }) => sum);
  const examples = Array.from({ length: COUNT }, (_, k) => {
    if (k === 0) return { firstKernel: WEIGHTS.flat(), values: calculated };
    const kernels = createFilter(random, planes.length);
    return { firstKernel: kernels[0], values: convolve(kernels) };
  });

  // Each filter is a small copy of the stack in the last scene: the first kernel and two borders behind it.
  // They start at the place of that stack, behind each other
  const filterSize = firstKernel.userData.fullScale.x;
  const filters = examples.map((example, k) => {
    const filter = new THREE.Group();
    const kernel = createGlyph(mapTexture(example.firstKernel, { size: k === 0 ? 512 : 192, max: 1, numbers: true }));
    kernel.scale.setScalar(filterSize);
    filter.add(kernel, ...createStack(kernel).flat());
    filter.position.set(firstKernel.position.x, firstKernel.position.y, LAYER.flying - 0.02 * k);
    filter.scale.z = 0.1;  // all its parts are in front of the next filter
    group.add(filter);
    return filter;
  });

  // The numbers of the maps come square by square. A geometry of 8 x 8 squares starts at the top left, so it can
  // draw only the first ones
  const createSquares = () => {
    const squares = new THREE.PlaneGeometry(1, 1, 8, 8);
    squares.setDrawRange(0, 0);
    return squares;
  };
  const emptyMap = mapTexture(cells.map(() => 0), { size: 256 });

  const maps = examples.map(({ values }, k) => {
    // They start in the stack of the last scene. Only two maps can be seen behind the first one
    const depth = Math.min(k, BEHIND.count) * step;
    const mesh = createGlyph(k === 0 ? mapTexture(values, { size: 1024 }) : emptyMap);
    mesh.position.set(featureMap.position.x + depth, featureMap.position.y + depth, -0.02 * k);
    mesh.scale.setScalar(featureMap.scale.x);
    const edge = createFlat(unitPlane, BEHIND.color);
    edge.scale.setScalar(1 + 2 * BEHIND.border / featureMap.scale.x);
    edge.position.z = -0.002;  // behind its own map, in front of the next one
    mesh.add(edge);
    const squares = k > 0 ? createSquares() : null;
    if (squares) {
      const result = createGlyph(mapTexture(values, { size: 256 }));
      result.geometry = squares;
      result.position.z = 0.001;
      mesh.add(result);
    }
    group.add(mesh);
    return { values, mesh, edge, squares };
  });
  // The numbers are too small to read in the grid, so only the colours are left there
  const numbers = createGlyph(mapTexture(calculated, { size: 1024, numbers: true }));
  numbers.position.z = 0.001;
  maps[0].mesh.add(numbers);

  // The blue marks: frames around the filter and the map in use, and the square that is calculated. They share one material
  const cellSize = MAPS.size / 8, patch = INPUT.size / 8;
  const small = INPUT.size / plane.scale.x, filterDepth = BEHIND.count * step * FILTERS.size / filterSize;
  const marks = createFlat(outlineGeometry(FRAME.filter, FRAME.filter, FRAME.width), GROUP_COLORS.blue);
  const [mapMark, squareMark] = [FRAME.map, cellSize + FRAME.width].map((size) => new THREE.Mesh(outlineGeometry(size, size, FRAME.width), marks.material));
  for (const mark of [marks, mapMark, squareMark]) {
    mark.position.z = LAYER.flying + 0.1;
    group.add(mark);
  }

  // Everything that moves in a pass follows from one number: how many squares are done, from 0 to 64, and for
  // which filter. So one tween is enough for each pass, also when it is faster than one square in a frame
  const PASS = cells.length + 1;
  const showWork = (value) => {
    const k = 1 + Math.floor(value / PASS), done = value % PASS;
    const i = Math.min(Math.floor(done), cells.length - 1), { row, col } = cells[i];
    // It moves in the first part of the time for a square, and then the number comes. A new row starts at once
    const moved = Math.min((done - i) / 0.6, 1);
    const x = col - 3.5 - (col === 0 ? 0 : 1 - THREE.MathUtils.smoothstep(moved, 0, 1)), y = 3.5 - row;
    const filter = slotAt(FILTERS, k), map = slotAt(MAPS, k);
    Object.assign(box.group.position, { x: INPUT.x + x * patch, y: INPUT.y + y * patch });
    Object.assign(marks.position, { x: filter.x + filterDepth / 2, y: filter.y + filterDepth / 2 });
    Object.assign(mapMark.position, map);
    Object.assign(squareMark.position, { x: map.x + x * cellSize, y: map.y + y * cellSize });
    maps.forEach(({ squares }, j) => {  // two triangles for each square
      const count = j < k ? cells.length : j > k ? 0 : i + (moved === 1 ? 1 : 0);
      squares?.setDrawRange(0, 6 * count);
    });
  };
  let current = 0;
  const work = {
    get value() { return current; },
    set value(value) { showWork(current = value); },
  };

  const tl = createTimeline();
  const materialsOf = (objects) => {
    const materials = [];
    for (const object of objects) object.traverse(({ material }) => { if (material) materials.push(material); });
    return materials;
  };
  const moveTexts = (texts, x, at) => texts.forEach((text, i) => {
    tl.to(text.position, { x, y: [inputStack.title, inputStack.sizeText][i].position.y, duration: OPEN_TIME }, at);
  });

  // 1. The input board makes room
  planes.forEach(({ mesh }, k) => {
    const depth = Math.min(k, BEHIND.count) * step * small;
    tl.to(mesh.position, { x: INPUT.x + depth, y: INPUT.y + depth, duration: OPEN_TIME }, MOVE);
    tl.to(mesh.scale, { x: INPUT.size, y: INPUT.size, duration: OPEN_TIME }, MOVE);
  });
  moveTexts([inputStack.title, inputStack.sizeText], INPUT.x + BEHIND.count * step * small / 2, MOVE);

  // 2. The filters
  tl.set(materialsOf(planes.map(({ kernel }) => kernel)), { opacity: 0 }, OPEN_FILTERS);
  tl.set(materialsOf(filters), { opacity: 1 }, OPEN_FILTERS);
  filters.forEach((filter, k) => {
    const at = OPEN_FILTERS + k * OPEN_STEP, scale = FILTERS.size / filterSize;
    tl.to(filter.position, { ...slotAt(FILTERS, k), duration: OPEN_TIME }, at);
    tl.to(filter.scale, { x: scale, y: scale, duration: OPEN_TIME }, at);
  });
  moveTexts(filterTexts, FILTERS.x, OPEN_FILTERS);

  // 3. The feature maps
  tl.set(materialsOf([featureMap, ...cells.map(({ cell }) => cell), ...featureStack.frontPlane, ...featureStack.behind.flat()]), { opacity: 0 }, OPEN_MAPS);
  tl.set(materialsOf(maps.map(({ mesh }) => mesh)), { opacity: 1 }, OPEN_MAPS);
  fade(tl, numbers, 0, OPEN_TIME * 0.5, OPEN_MAPS + OPEN_TIME * 0.3);
  maps.forEach(({ mesh, edge }, k) => {
    const at = OPEN_MAPS + k * OPEN_STEP;
    tl.to(mesh.position, { ...slotAt(MAPS, k), duration: OPEN_TIME }, at);
    tl.to(mesh.scale, { x: MAPS.size, y: MAPS.size, duration: OPEN_TIME }, at);
    tl.to(edge.scale, { x: MAPS.edge, y: MAPS.edge, duration: OPEN_TIME }, at);
  });
  moveTexts([featureStack.title, featureStack.sizeText], MAPS.x, OPEN_MAPS);

  // 4. The box goes over the board for each filter. Every patch gives one number of its map
  const startPatch = { x: INPUT.x - 3.5 * patch, y: INPUT.y + 3.5 * patch };
  tl.set(box.group.scale, { x: small, y: small }, FIRST_PASS);
  tl.set(box.group.position, startPatch, FIRST_PASS);  // when the movie goes back, this puts the box back for scene 29
  tl.set(work, { value: 0 }, FIRST_PASS);
  for (const { mesh, opacity } of box.parts) fade(tl, mesh, opacity, 0.3, FIRST_PASS);
  fade(tl, marks, 1, 0.3, FIRST_PASS);

  let at = FIRST_PASS + 0.6;
  for (let pass = 0; pass < COUNT - 1; pass++) {
    const duration = Math.max(PASS_TIME.first * FASTER ** pass, PASS_TIME.last);
    if (pass > 0) tl.set(work, { value: pass * PASS }, at);
    tl.to(work, { value: pass * PASS + cells.length, duration, ease: "none" }, at);
    at += duration * (1 + PASS_GAP);
  }
  for (const { mesh } of box.parts) fade(tl, mesh, 0, 0.3, at + 0.2);
  fade(tl, marks, 0, 0.3, at + 0.2);

  world.featureMaps = { group, filters, maps, numbers };
  hold(tl, 3);
  return tl;
}
