// Scene 53: one filter of the 1x1 convolution, the second step of the policy head. It is calculated as in scene 36, but a
// kernel is only one weight. So the filter does not look at the squares around, only at one square of all 64 channels. Filter
// a1 gives plane a1, the scores of all moves to a1. First the square a8: the score of a8 to a1,
// the first move of scene 52. Then the filter goes over all squares, and the board shows the move of each score.
//
// This is nn.Conv2d(c, POLICY_PLANES, 1) in self.policy_head of ChessNet in ml/model.py, with the numbers of the trained
// network for the position of the last scenes. Three channels are shown, but the sums are those of all 64. There is
// no ReLU, so a score can be below 0, as for a8. It is dark, like 0. The bias is in the sums, but it is not shown: here it is
// only -0.05.
//
// Uses:  policyConvolution, policyPlanes
// Adds:  policyFilter  { group, values, maps, plane }, values: the 73 planes, 64 numbers each from the top left. maps: the
//        channels that are shown, { channel, edge, picture }, plane: plane a1, { edge, empty, result }
import * as THREE from "three";
import { createMark as createSquareMark, parsePlacement, positionTexture } from "../lib/board.js";
import { COLORS, LAYER } from "../lib/config.js";
import { BEHIND, mapTexture, POSITION, RESULT_CELLS } from "../lib/convolution.js";
import { rectify } from "../lib/layers.js";
import { createState, format as formatWeight, signColor, strengthOf } from "../lib/numbers3d.js";
import { policyFilters, runPolicyOutput } from "../lib/policy.js";
import { createArrow, createCounter, createFlat, createGlyph, createText, outlineGeometry, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { COLUMN, createDots, LABEL } from "./35-stem-output.js";
import { createMark, format, INPUT_X, KERNEL, passAt, popSum, ROWS, showMark, squareAt, STEP as NAME, SUM, TITLE } from "./36-block-convolution.js";
import { PLANE } from "./52-policy-planes.js";

export const FILTER = 0;  // plane a1
/** The numbers with the brightest colour. */
export const BRIGHTEST = { input: 5, weight: 0.35, output: 10 };

/** The same channels and places as in scene 36. */
const CHANNELS = [0, 1, 63].map((channel, i) => ({ channel, y: ROWS.y[i] }));
const MAP = { size: COLUMN.size, edge: 1 + 2 * COLUMN.border / COLUMN.size };
/** value x weight = product. The weight is at KERNEL.x. */
const PRODUCT = { valueX: -2.6, timesX: -1.93, equalsX: -0.5, x: 0.1, size: 0.42, tile: 0.72 };
/** The right column: plane a1, and below it the board with the move. */
const RIGHT = { x: 5.6, size: 2.4, planeY: 1.35, boardY: -1.75, moveY: -3.3 };

const PASS_TIME = 9;

const NO_WEIGHT = new THREE.Color(0x2d2d30);  // as the cells for 0
/** The colour of a number, as mapTexture() draws it. */
export const cellColor = (value, max) => RESULT_CELLS[Math.round(THREE.MathUtils.clamp(value / max, 0, 1) * (RESULT_CELLS.length - 1))].fill;
/** The colour of a weight: yellow above 0, blue below 0. */
export const weightColor = (weight, color = new THREE.Color()) => color.copy(NO_WEIGHT).lerp(signColor(weight), strengthOf(weight, BRIGHTEST.weight));

const nameOf = (square) => `${"abcdefgh"[square % 8]}${8 - Math.floor(square / 8)}`;  // square: from the top left

export function policyFilterScene(world) {
  const inputs = world.policyConvolution.values, { planes } = world.policyPlanes;
  const values = runPolicyOutput(inputs), scores = values[FILTER], filter = policyFilters[FILTER];

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text } = {}) => add(createText(value, { size, color, weight }), x, y);
  const heading = (title, note, x) => [text(title, TITLE.size, x, TITLE.y, { weight: 600 }), text(note, TITLE.noteSize, x, TITLE.noteY)];
  const name = text("1×1 conv: one square of all 64 channels", NAME.size, 0, NAME.y, { weight: 600 });
  const inputTitle = heading("3×3 conv output", "64×8×8", INPUT_X), filterTitle = heading("Filter a1", "64×1×1 weights", KERNEL.x);
  const planeTitle = heading("Plane a1", "8×8 scores", RIGHT.x);

  const counterAt = (x, y, size, digits = 4) => {
    const { mesh, set } = createCounter({ size, digits, color: COLORS.text, weight: 600 });
    return { mesh: add(mesh, x, y), set };
  };
  const rows = CHANNELS.map(({ channel, y }, i) => {
    const z = -0.01 * i;  // each map is in front of the next, for the moment when they cross in scene 54
    const weight = filter[channel], label = text(`Channel ${channel}`, LABEL.size, 0, y);
    label.position.x = INPUT_X - MAP.size / 2 - LABEL.gap - textWidth(label) / 2;
    const edge = add(createFlat(unitPlane, BEHIND.color), INPUT_X, y, z - 0.002), picture = add(createGlyph(mapTexture(inputs[channel], { size: 512, max: BRIGHTEST.input })), INPUT_X, y, z);
    edge.scale.setScalar(MAP.size * MAP.edge);
    picture.scale.setScalar(MAP.size);
    const tile = add(createFlat(unitPlane, weightColor(weight)), KERNEL.x, y);
    tile.scale.setScalar(PRODUCT.tile);
    return {
      channel, weight, label, edge, picture, tile,
      number: text(formatWeight(weight), 0.32, KERNEL.x, y, { weight: 600, color: "#262626" }),
      signs: [["×", PRODUCT.timesX], ["=", PRODUCT.equalsX]].map(([sign, x]) => text(sign, PRODUCT.size, x, y)),
      value: counterAt(PRODUCT.valueX, y, PRODUCT.size), product: counterAt(PRODUCT.x, y, PRODUCT.size),
      ...createMark(group, 1, MAP.size / 8), y,
    };
  });
  const [mapDots, weightDots, productDots] = [INPUT_X, KERNEL.x, PRODUCT.x].map((x) => createDots(group, x, ROWS.dots));
  const total = counterAt(SUM.totalX, SUM.y, SUM.totalSize);

  // Plane a1 comes from its place among the 73 planes
  const place = planes[FILTER], squares = new THREE.PlaneGeometry(1, 1, 8, 8), CELL = RIGHT.size / 8;
  const plane = {
    // Only a border: else a thin line of it is seen between the two triangles of the map
    edge: add(createFlat(outlineGeometry(1, 1, 0.05), BEHIND.color), place.x, place.y, 0.04),
    empty: add(createGlyph(mapTexture(scores.map(() => 0), { size: 512 })), place.x, place.y, 0.05),
    result: add(createGlyph(mapTexture(rectify([scores])[0], { size: 512, max: BRIGHTEST.output })), RIGHT.x, RIGHT.planeY, 0.06),
  };
  plane.edge.scale.setScalar(PLANE.size * PLANE.edge);
  plane.empty.scale.setScalar(PLANE.size);
  plane.result.scale.setScalar(RIGHT.size);
  plane.result.geometry = squares;
  const target = createMark(group, 1, CELL), first = squareAt(RIGHT.x, RIGHT.planeY, 0, 0, CELL);
  const score = text(format(scores[0]), SUM.totalSize, SUM.totalX, SUM.y, { weight: 600 });  // of a8
  score.position.z = 0.9;

  // The board with the move of the score. In its group a square is 1 wide
  const root = add(new THREE.Group(), RIGHT.x, RIGHT.boardY);
  root.scale.set(RIGHT.size / 8, RIGHT.size / 8, 1);
  const letters = parsePlacement(POSITION), board = [positionTexture(letters.map(() => null), [], 1024), positionTexture(letters, [], 1024, null)].map((texture, i) => {
    const picture = createGlyph(texture);
    picture.scale.setScalar(8);
    picture.position.z = [LAYER.squares, LAYER.pieces][i];  // the marks are between them
    root.add(picture);
    return picture;
  });
  const toBoard = (row, col) => ({ x: col - 3.5, y: 3.5 - row }), to = toBoard(7, 0);
  const [fromMark, toMark] = [0, FILTER].map((sq) => createSquareMark({ root }, sq));
  const arrow = createArrow(COLORS.pickerHover, 0.3);
  arrow.group.position.z = LAYER.letters;
  root.add(arrow.group);
  const move = counterAt(RIGHT.x, RIGHT.moveY, 0.4, 6);

  /** How many squares are done, from 0 to 64. */
  const work = createState({ done: 0 }, ({ done }) => {
    const { row, col, count, last } = passAt(done);
    for (const { mark, y } of rows) Object.assign(mark.position, squareAt(INPUT_X, y, row, col, MAP.size / 8));
    Object.assign(target.mark.position, squareAt(RIGHT.x, RIGHT.planeY, row, col, CELL));
    squares.setDrawRange(0, 6 * count);
    for (const { channel, weight, value, product } of rows) {
      value.set(format(inputs[channel][last]));
      product.set(format(inputs[channel][last] * weight));
    }
    total.set(format(scores[last]));
    const from = toBoard(row, col);
    Object.assign(fromMark.position, from);
    arrow.group.visible = Math.hypot(to.x - from.x, to.y - from.y) > 0.9;  // not on a1 itself
    arrow.place(from, to);
    move.set(`${nameOf(last)} → a1`);
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };
  const showTitle = ([title, note], at) => {
    fade(tl, title, 1, 0.3, at);
    fade(tl, note, 0.5, 0.3, at + 0.1);
  };

  // 1. Only plane a1 stays, and it is empty
  fade(tl, plane.empty, 1, 0.4, 0);
  tl.set(plane.edge.material, { opacity: 1 }, 0.4);  // it can only come when the empty plane hides its middle
  world.policyPlanes.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0.3); });
  let at = 0.9;
  tl.to([plane.edge.position, plane.empty.position], { x: RIGHT.x, y: RIGHT.planeY, duration: 1 }, at);
  tl.to(plane.edge.scale, { x: RIGHT.size * 1.015, y: RIGHT.size * 1.015, duration: 1 }, at);
  tl.to(plane.empty.scale, { x: RIGHT.size, y: RIGHT.size, duration: 1 }, at);
  fade(tl, name, 1, 0.4, at + 0.6);
  showTitle(planeTitle, at + 1);
  at += 1.8;

  // 2. The question: what is the score of the move a8 to a1?
  showAll(board, 1, at, 0.4);
  at += 0.7;
  showAll([fromMark, toMark], 0.6, at);
  showAll([...arrow.meshes, move.mesh], 1, at + 0.2);
  at += 1.4;

  // 3. The square a8 of the channels
  showTitle(inputTitle, at);
  rows.forEach(({ label, edge, picture: map }, i) => {
    const start = at + 0.2 * i;
    showAll([map, label], 1, start);
    fade(tl, edge, 1, 0.1, start + 0.3);
  });
  showAll(mapDots, 1, at + 0.4);
  at += 1.5;
  for (const mark of rows) showMark(tl, mark, true, at);
  at += 0.7;
  rows.forEach(({ value, y }, i) => {  // the number comes out of the square
    const start = at + 0.25 * i, from = squareAt(INPUT_X, y, 0, 0, MAP.size / 8);
    fade(tl, value.mesh, 1, 0.2, start);
    tl.fromTo(value.mesh.position, from, { x: PRODUCT.valueX, y, duration: 0.7 }, start);
  });
  at += 1.9;

  // 4. The filter has one weight for each channel
  showTitle(filterTitle, at);
  rows.forEach(({ tile, number, signs: [times] }, i) => {
    const start = at + 0.4 + 0.25 * i;
    popIn(tl, tile, start);
    fade(tl, number, 1, 0.2, start + 0.1);
    fade(tl, times, 1, 0.2, start);
  });
  showAll(weightDots, 1, at + 0.8);
  at += 2.3;
  rows.forEach(({ product, signs: [, equals] }, i) => showAll([equals, product.mesh], 1, at + 0.5 * i, 0.2));
  showAll(productDots, 1, at + 1.2);
  at += 2.1;

  // 5. The sum is the score of the move, one square of plane a1
  popSum(tl, group, rows.map(({ y }) => y), at);
  at += 1.1;
  fade(tl, total.mesh, 1, 0.3, at);
  at += 1.2;
  const { x: width, y: height } = score.scale, small = 0.2 / SUM.totalSize;  // it fits into a square
  fade(tl, score, 1, 0.1, at);
  tl.to(score.position, { ...first, duration: 0.9 }, at + 0.1);
  tl.to(score.scale, { x: width * small, y: height * small, duration: 0.9 }, at + 0.1);
  showMark(tl, target, true, at + 1);
  at += 3;

  // 6. The filter goes over all squares: the moves from every square to a1
  fade(tl, score, 0, 0.3, at);
  at += 0.4;
  tl.set(plane.result.material, { opacity: 1 }, at);
  tl.to(work, { done: 64, duration: PASS_TIME, ease: "none" }, at);
  at += PASS_TIME + 0.3;
  for (const mark of [...rows, target]) showMark(tl, mark, false, at);

  world.policyFilter = { group, values, maps: rows.map(({ channel, edge, picture: map }) => ({ channel, edge, picture: map })), plane };
  hold(tl, 3);
  return tl;
}
