// Scene 54: all 73 filters of the 1x1 convolution. The three channels and plane a1 of the last scene go back to their places.
// Every filter uses the same 64 numbers of a8, each with its own 64 weights. So each filter gives the square a8 of its
// plane. Then the filters go over all squares, and the planes fill together. At the end the 9 planes for underpromotions go
// to the 64 others: the result of the convolution is 73 planes in one grid.
//
// The numbers and the colours are those of scene 53.
//
// Uses:  policyConvolution, policyPlanes, policyFilter
// Adds:  policyOutput  { group, planes, title }, planes: for each of the 73 planes its meshes, [edge, empty, result],
//        title: the two texts above them
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BEHIND, mapTexture } from "../lib/convolution.js";
import { rectify } from "../lib/layers.js";
import { createState } from "../lib/numbers3d.js";
import { policyFilters } from "../lib/policy.js";
import { growArrow } from "../lib/diagram.js";
import { createCounter, createFlat, createGlyph, createText, outlineGeometry, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { slotAt } from "./30-feature-maps.js";
import { PLANES } from "./31-batch-norm.js";
import { format, passAt } from "./36-block-convolution.js";
import { BOARD_X, COORDINATE, FILL, PLANE, STEP, TITLE, TO_X, UNDER_X, Y } from "./52-policy-planes.js";
import { BRIGHTEST, cellColor, FILTER, weightColor } from "./53-policy-filter.js";

const SQUARE = 0;  // a8, the first square from the top left of a map
const INPUT = { x: BOARD_X, y: Y + 3.5 * STEP, stepX: STEP, stepY: STEP };  // where the board of scene 52 was
const OUTPUT_X = (TO_X - 4 * STEP + UNDER_X + 1.5 * STEP) / 2;  // the middle of all planes
const CELL = PLANE.size / 8;

/** The calculation at the bottom: a row of 64 numbers, and below it a row of 64 weights. x: the left end. */
const ROW = { x: -5.55, y: [-3.2, -3.62], step: 0.18, size: 0.155, height: 0.3 };
const LABEL = { size: 0.36, gap: 0.2 };
const SUM = { x: ROW.x + 64 * ROW.step + 0.95, y: (ROW.y[0] + ROW.y[1]) / 2, size: 0.5 };
const CAPTION = { y: -4.05, size: 0.38, opacity: 0.7 };
/** The last picture, as in scene 51: the 64 maps, an arrow, and all 73 planes in 8 columns. x: the centre of each grid. */
const RESULT = { inputX: -4, outputX: 4, arrow: 0.75, nameY: 0.4, nameSize: 0.36, time: 1.2, down: 0.8, step: 0.06 };
const MARK = { color: GROUP_COLORS.blue, width: 0.022, z: 0.8 };

const BACK_TIME = 1.1;
const FLY_TIME = 0.9, FLY_STEP = 0.018;
const FILTERS_TIME = 5, PASS_TIME = 5;

/** The place of a square in a map, from its centre. square: from the top left. */
const cellAt = (square) => ({ x: (square % 8 - 3.5) * CELL, y: (3.5 - Math.floor(square / 8)) * CELL });

export function policyOutputScene(world) {
  const inputs = world.policyConvolution.values, { planes, coordinates, icons } = world.policyPlanes;
  const { group: lastGroup, values, maps: shownMaps, plane: shownPlane } = world.policyFilter;
  const numbers = inputs.map((map) => map[SQUARE]);

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, { x, y }, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), { x, y });
  const titles = [[BOARD_X, "3×3 conv output", "64×8×8"], [OUTPUT_X, "1×1 conv output", "73×8×8"]].map(([x, title, size]) => [
    text(title, TITLE.size, x, PLANES.titleY, 600), text(size, TITLE.noteSize, x, PLANES.sizeY),
  ]);

  // Three of the maps are there already
  const places = inputs.map((_, k) => slotAt(INPUT, k)), shown = new Set(shownMaps.map(({ channel }) => channel));
  const inputMaps = inputs.flatMap((map, k) => {
    if (shown.has(k)) return [];
    const edge = add(createFlat(unitPlane, BEHIND.color), places[k]), picture = add(createGlyph(mapTexture(map, { size: 256, max: BRIGHTEST.input })), places[k], 0.01);
    edge.scale.setScalar(PLANE.size * PLANE.edge);
    picture.scale.setScalar(PLANE.size);
    return [{ k, edge, picture }];
  });

  // The new planes fill together, so they share one geometry. Before that, only the square a8 is there. Plane a1 is full
  const squares = new THREE.PlaneGeometry(1, 1, 8, 8), here = cellAt(SQUARE);
  const results = rectify(values).map((map, k) => {
    if (k === FILTER) return shownPlane.result;
    const picture = add(createGlyph(mapTexture(map, { size: 256, max: BRIGHTEST.output })), planes[k], 0.02);
    picture.geometry = squares;
    picture.scale.setScalar(PLANE.size);
    return picture;
  });
  const first = planes.map(({ x, y }, k) => {
    const cell = add(createFlat(unitPlane, cellColor(values[k][SQUARE], BRIGHTEST.output)), { x: x + here.x, y: y + here.y }, 0.03);
    cell.scale.setScalar(CELL * FILL);
    return cell;
  });

  // The blue marks: one square of every map, the same square of every plane, and the plane of the filter in use
  const frame = outlineGeometry(CELL + 2 * MARK.width, CELL + 2 * MARK.width, MARK.width);
  const [inputMark, outputMark] = [places, planes].map((all) => {
    const { material } = createFlat(unitPlane, MARK.color), marks = add(new THREE.Group(), { x: 0, y: 0 }, MARK.z);
    for (const { x, y } of all) {
      const mark = new THREE.Mesh(frame, material);
      mark.position.set(x, y, 0);
      marks.add(mark);
    }
    return { marks, material };
  });
  const planeMark = add(createFlat(outlineGeometry(STEP, STEP, 0.03), MARK.color), planes[0], MARK.z);

  // The calculation
  const rowAt = (k, row) => ({ x: ROW.x + (k + 0.5) * ROW.step, y: ROW.y[row] });
  const tiles = numbers.map((value, k) => {
    const tile = add(createFlat(unitPlane, cellColor(value, BRIGHTEST.input)), { x: places[k].x + here.x, y: places[k].y + here.y }, 0.9);
    tile.scale.setScalar(CELL);
    return tile;
  });
  const weights = numbers.map((_, k) => {
    const tile = add(createFlat(unitPlane, 0xffffff), rowAt(k, 1));
    tile.scale.set(ROW.size, ROW.height, 1);
    return tile;
  });
  const [numbersLabel, filtersLabel] = ["Square a8", "× 73 filters"].map((value, row) => {
    const label = text(value, LABEL.size, 0, ROW.y[row]);
    label.position.x = ROW.x - LABEL.gap - textWidth(label) / 2;
    return label;
  });
  const sum = createCounter({ size: SUM.size, color: COLORS.text, digits: 6, weight: 600 });
  add(sum.mesh, SUM);
  const name = text("1×1 conv", RESULT.nameSize, 0, Y + RESULT.nameY);
  const caption = text("Each square is the score of one move", CAPTION.size, 0, CAPTION.y);

  /** How many of the 73 filters are done for a8. The next one is in use. */
  const filters = createState({ done: 0 }, ({ done }) => {
    const k = Math.min(Math.floor(done), planes.length - 1);
    weights.forEach(({ material }, p) => weightColor(policyFilters[k][p], material.color));
    sum.set(`= ${format(values[k][SQUARE])}`);
    Object.assign(planeMark.position, { x: planes[k].x, y: planes[k].y });
    first.forEach((cell, i) => { cell.visible = i < done; });
  });
  /** The pass over the board: how many squares are done, from 0 to 64. At 0 the marks are on a8. */
  const pass = createState({ done: 0 }, ({ done }) => {
    const { row, col, count } = passAt(done);
    for (const { marks: { position } } of [inputMark, outputMark]) Object.assign(position, { x: (col - 3.5) * CELL, y: (3.5 - row) * CELL });
    squares.setDrawRange(0, 6 * count);
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };

  // 1. The three channels and plane a1 go to their places among the others
  const moving = [
    ...shownMaps.map(({ channel, edge, picture }) => ({ place: places[channel], edge, pictures: [picture] })),
    { place: planes[FILTER], edge: shownPlane.edge, pictures: [shownPlane.empty, shownPlane.result] },
  ];
  const kept = new Set(moving.flatMap(({ edge, pictures }) => [edge, ...pictures]));
  lastGroup.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.4;
  for (const { place: { x, y }, edge, pictures } of moving) {
    tl.to([edge, ...pictures].map(({ position }) => position), { x, y, duration: BACK_TIME }, at);
    tl.to(pictures.map(({ scale }) => scale), { x: PLANE.size, y: PLANE.size, duration: BACK_TIME }, at);
    tl.to(edge.scale, { x: PLANE.size * PLANE.edge, y: PLANE.size * PLANE.edge, duration: BACK_TIME }, at);
  }
  at += 0.8;
  titles.forEach(([title, size], i) => {
    fade(tl, title, 1, 0.3, at + 0.3 * i);
    fade(tl, size, 0.5, 0.3, at + 0.3 * i + 0.1);
  });
  const appear = (edge, picture, start) => {
    fade(tl, picture, 1, 0.3, start);
    fade(tl, edge, 1, 0.2, start + 0.3);  // it can only come when the picture hides its middle
  };
  const delay = (k) => (k % 8 + Math.floor(k / 8)) * 0.03;  // from the left top
  for (const { k, edge, picture } of inputMaps) appear(edge, picture, at + delay(k));
  planes.forEach(({ edge, empty }, k) => { if (k !== FILTER) appear(edge, empty, at + 0.3 + delay(k)); });
  showAll(coordinates, COORDINATE.opacity, at + 0.6);
  showAll(icons, 1, at + 0.6);
  at += 2.2;

  // 2. The square a8 of all 64 maps: 64 numbers
  fade(tl, inputMark, 1, 0.3, at);
  at += 0.9;
  fade(tl, numbersLabel, 1, 0.3, at + 0.5);
  tiles.forEach((tile, k) => {
    const start = at + k * FLY_STEP;
    tl.set(tile.material, { opacity: 1 }, start);
    tl.to(tile.position, { ...rowAt(k, 0), duration: FLY_TIME }, start);
    tl.to(tile.scale, { x: ROW.size, y: ROW.height, duration: FLY_TIME }, start);
  });
  at += 64 * FLY_STEP + FLY_TIME + 0.4;

  // 3. Each filter has its own 64 weights for them, and gives one square of its plane
  fade(tl, filtersLabel, 1, 0.3, at);
  weights.forEach((tile, k) => fade(tl, tile, 1, 0.2, at + 0.2 + k * 0.008));
  at += 1.2;
  showAll([planeMark, sum.mesh], 1, at);
  tl.set(first.map(({ material }) => material), { opacity: 1 }, at);  // they are not visible yet
  at += 1;
  tl.to(filters, { done: planes.length, duration: FILTERS_TIME, ease: "none" }, at);
  at += FILTERS_TIME + 0.6;

  // 4. The same for all squares
  showAll([...tiles, ...weights, numbersLabel, filtersLabel, sum.mesh, planeMark], 0, at);
  fade(tl, outputMark, 1, 0.3, at + 0.3);
  at += 1;
  tl.set(results.filter((_, k) => k !== FILTER).map(({ material }) => material), { opacity: 1 }, at);
  tl.to(pass, { done: 64, duration: PASS_TIME, ease: "none" }, at);
  at += PASS_TIME + 0.3;
  showAll([inputMark, outputMark], 0, at);
  tl.set(first.map(({ material }) => material), { opacity: 0 }, at);  // the full planes have this square too
  at += 1;

  // 5. The result: the 9 planes for underpromotions go below the 64 others, and all 73 are one grid
  showAll([...coordinates, ...icons], 0, at);
  at += 0.3;
  // They go down first, before the others make room, so that they do not cross them
  planes.slice(64).forEach(({ edge, empty }, i) => {
    const meshes = [edge, empty, results[64 + i]], { x, y } = slotAt({ ...INPUT, x: RESULT.outputX }, 64 + i);
    meshes.forEach(({ position }, part) => {
      tl.set(position, { z: 0.1 + (8 - i) * 0.04 + part * 0.01 }, at);  // each one in front of the next
      tl.to(position, { y, duration: RESULT.down }, at + (8 - i) * RESULT.step);
      tl.to(position, { x, duration: RESULT.time }, at + RESULT.down + i * RESULT.step);
    });
  });
  at += RESULT.down;
  const move = (meshes, place, start) => { tl.to(meshes.map(({ position }) => position), { ...place, duration: RESULT.time }, start); };
  const allMaps = [...inputMaps, ...shownMaps.map(({ channel, edge, picture }) => ({ k: channel, edge, picture }))];
  for (const { k, edge, picture } of allMaps) move([edge, picture], { x: places[k].x + RESULT.inputX - BOARD_X }, at);
  const outputs = planes.map(({ edge, empty }, k) => (k === FILTER ? [shownPlane.edge, shownPlane.empty, shownPlane.result] : [edge, empty, results[k]]));
  planes.slice(0, 64).forEach(({ x }, k) => {
    move(outputs[k], { x: x + RESULT.outputX - TO_X }, at);
  });
  titles.forEach((meshes, i) => move(meshes, { x: [RESULT.inputX, RESULT.outputX][i] }, at));
  at += RESULT.time + 0.6;
  growArrow(tl, group, { x: -RESULT.arrow, y: Y }, { x: RESULT.arrow, y: Y }, at);
  fade(tl, name, 1, 0.3, at + 0.1);
  fade(tl, caption, CAPTION.opacity, 0.4, at + 1);

  world.policyOutput = { group, planes: outputs, title: titles[1] };
  hold(tl, 5);
  return tl;
}
