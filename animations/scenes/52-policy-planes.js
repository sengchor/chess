// Scene 52: why the 1x1 convolution of the policy head gives 73x8x8. A move is from_sq and to_sq, as in scene 10. The square
// in a plane is from_sq, and the plane is to_sq: 64 planes. The 64 planes are arranged like a board, so the plane of e4 is
// where e4 is. Only a pawn is on the board, on from_sq. There is a plane for every to_sq, also when it cannot go
// there. The underpromotions of scenes 11 and 12 need 9 more, for 3 directions and 3 pieces.
//
// This is POLICY_PLANES = 64 + UNDERPROMO_PLANES in ml/model.py. Plane 64 + direction * 3 + piece is in column `direction`
// and row `piece`. Only the 7th rank of these planes is used. The colours are those of scene 12: yellow for the moves of
// from_sq and to_sq, blue for the underpromotions.
//
// Uses:  networkStructure, policyConvolution
// Adds:  policyPlanes  { group, planes, coordinates, icons }, planes: the 73 empty planes in the order of the network,
//        { x, y, edge, empty }, coordinates, icons: the texts and pieces next to them
import * as THREE from "three";
import { createMark, createPiece, positionTexture, squareToWorld } from "../lib/board.js";
import { COLORS, LAYER } from "../lib/config.js";
import { BEHIND, mapTexture } from "../lib/convolution.js";
import { createArrow, createFlat, createGlyph, createRunningText, createText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { passAt } from "./36-block-convolution.js";
import { SCALE } from "./49-two-heads.js";

export const STEP = 0.65, Y = 0.4;  // a square of the board is as wide as the step from one plane to the next
export const BOARD_X = -4.35, TO_X = 1.45, UNDER_X = 5.95;  // the centre of each column
export const PLANE = { size: 0.58, edge: 1.04 };
const SIZE = 8 * STEP, CELL = PLANE.size / 8;
export const FILL = 0.92;  // of a cell, as in mapTexture()
export const TITLE = { size: 0.45, noteSize: 0.36 };
export const COORDINATE = { size: 0.27, gap: 0.2, opacity: 0.5 };
const EQUATION = { y: -3.4, size: 0.6, space: 0.16 };
const CAPTION = { y: -4.05, size: 0.38, opacity: 0.7 };

const DIMMED = 0.25;  // the other steps of the diagram, as in scene 51
const FROM = 56, TO = 0;  // a8 and a1, where from_sq and to_sq start. The plane of a1 is explained
const MARK = { from: 0.95, to: 0.5 };  // opacity on the board
const PAWN = 51, DIRECTIONS = [-1, 0, 1], PROMOTIONS = "NBR";  // as in scene 12
const RANK_7 = 48;

const SWEEP_TIME = 6;  // to_sq over all squares, faster and faster
const PASS_TIME = 3.5;

/** The place of a square on a board with the centre x, or of a plane in the grid that is arranged like a board. */
const squareAt = (x, sq) => ({ x: x + (sq % 8 - 3.5) * STEP, y: Y + (Math.floor(sq / 8) - 3.5) * STEP });
/** The place of a square in a plane, from its centre. */
const cellAt = (sq, cell = CELL) => ({ x: (sq % 8 - 3.5) * cell, y: (Math.floor(sq / 8) - 3.5) * cell });

export function policyPlanesScene(world) {
  const { parts, heads: { policy } } = world.networkStructure, [first, second] = policy.steps;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, { x, y }, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400 } = {}) => add(createText(value, { size, color, weight }), { x, y });
  const css = (color) => `#${new THREE.Color(color).getHexString()}`;

  const title = (value, x) => text(value, TITLE.size, x, PLANES.titleY, { weight: 600 });
  const note = (value, x) => text(value, TITLE.noteSize, x, PLANES.sizeY);
  const from = { title: title("from_sq", BOARD_X), note: note("8×8 squares", BOARD_X) };
  const to = { title: title("to_sq", TO_X), first: note("a1: 1 plane", TO_X) };
  const planeCount = createRunningText({ start: 1, digits: 7, size: TITLE.noteSize, color: COLORS.text, format: (count) => `${count} plane${count === 1 ? "" : "s"}` });
  add(planeCount.mesh, { x: TO_X, y: PLANES.sizeY });
  const under = { title: title("underpromotions", UNDER_X), note: note("9 planes", UNDER_X) };
  /** a to h and 1 to 8, around the board and around the planes. */
  const [boardCoordinates, planeCoordinates] = [BOARD_X, TO_X].map((x) => Array.from({ length: 8 }, (_, i) => [
    text("abcdefgh"[i], COORDINATE.size, squareAt(x, i).x, Y - SIZE / 2 - COORDINATE.gap),
    text(String(i + 1), COORDINATE.size, x - SIZE / 2 - COORDINATE.gap, squareAt(x, 8 * i).y),
  ]).flat());

  // The board. In its group a square is 1 wide
  const root = new THREE.Group();
  root.position.set(BOARD_X, Y, 0);
  root.scale.set(STEP, STEP, 1);
  group.add(root);
  const squares = createGlyph(positionTexture(new Array(64).fill(null), [], 512));
  squares.scale.setScalar(8);
  root.add(squares);
  const createMove = (start, end) => {
    const arrow = createArrow(COLORS.pickerHover, 0.3);
    arrow.place(squareToWorld(start).clone(), squareToWorld(end).clone());
    arrow.group.position.z = LAYER.letters;
    root.add(arrow.group);
    return arrow;
  };
  const pieceOn = (letter, sq) => {
    const piece = createPiece(letter);
    squareToWorld(sq, piece.position).z = LAYER.flying;  // above the arrows
    piece.material.opacity = 0;
    root.add(piece);
    return piece;
  };
  const board = { root }, move = createMove(FROM, TO);
  const toMarks = Array.from({ length: 64 }, (_, sq) => createMark(board, sq)), fromMark = createMark(board, FROM);
  const piece = pieceOn("P", FROM);
  toMarks[FROM].visible = false;  // from_sq has its own mark

  // The planes: a border, the empty squares, and a coloured square for from_sq
  const emptyMap = mapTexture(new Array(64).fill(0), { size: 256 });
  const createPlane = (place) => {
    const edge = add(createFlat(unitPlane, BEHIND.color), place), empty = add(createGlyph(emptyMap), place, 0.01);
    edge.scale.setScalar(PLANE.size * PLANE.edge);
    empty.scale.setScalar(PLANE.size);
    return [edge, empty];
  };
  const createCell = (parent, { x, y }, color) => {
    const cell = createFlat(unitPlane, color);
    cell.position.set(x, y, 0.03);
    cell.scale.setScalar(CELL * FILL);
    parent.add(cell);
    return cell;
  };
  const cells = new THREE.Group();  // from_sq on all planes. It moves, and with it the square on every plane
  group.add(cells);
  // All 64 planes fill together, so they share one geometry
  const filled = new THREE.PlaneGeometry(1, 1, 8, 8), fullMap = mapTexture(new Array(64).fill(1), { size: 256, max: 1 });
  const planes = Array.from({ length: 64 }, (_, sq) => {
    const place = squareAt(TO_X, sq), inside = cellAt(FROM);
    const fill = add(createGlyph(fullMap), place, 0.02);
    fill.geometry = filled;
    fill.scale.setScalar(PLANE.size);
    return { meshes: [...createPlane(place), createCell(cells, { x: place.x + inside.x, y: place.y + inside.y }, COLORS.highlight)], fill };
  });

  // The plane of a1 is large at first, as large as the board. The square a8 flies from the board to it
  const large = {
    edge: add(createFlat(unitPlane, BEHIND.color), { x: TO_X, y: Y }, 0.05),
    // Without it, a thin line of the edge is seen between the two triangles of the map. It is turned, so its own line is not there
    cover: add(createFlat(unitPlane, COLORS.background), { x: TO_X, y: Y }, 0.055),
    empty: add(createGlyph(mapTexture(new Array(64).fill(0), { size: 1024 })), { x: TO_X, y: Y }, 0.06),
    cell: add(createFlat(unitPlane, COLORS.highlight), squareAt(BOARD_X, FROM), LAYER.flying - 0.01),  // below the pawn
  };
  large.edge.scale.setScalar(SIZE + 0.05);
  large.cover.rotation.z = Math.PI / 2;
  for (const mesh of [large.cover, large.empty]) mesh.scale.setScalar(SIZE);
  large.cell.scale.setScalar(STEP);

  // The 9 planes for underpromotions. Columns: the direction of the pawn, rows: the piece
  const underAt = (d, p) => ({ x: UNDER_X + (d - 1) * STEP, y: Y + (1 - p) * STEP });
  const underPlanes = DIRECTIONS.map((_, d) => [...PROMOTIONS].map((_, p) => {
    const place = underAt(d, p);
    return {
      meshes: createPlane(place),
      cells: Array.from({ length: 8 }, (_, file) => {
        const inside = cellAt(RANK_7 + file);
        return createCell(group, { x: place.x + inside.x, y: place.y + inside.y }, COLORS.added);
      }),
    };
  }));
  const heads = DIRECTIONS.map((df, d) => {
    const arrow = createArrow(COLORS.pickerHover), { x, y } = underAt(d, 0), start = { x: x - 0.17 * df, y: y + 0.4 };
    arrow.group.scale.setScalar(0.45);
    arrow.place(start, { x: start.x + 0.75 * df, y: start.y + 0.75 });
    group.add(arrow.group);
    return arrow.meshes;
  });
  const icons = [...PROMOTIONS].map((letter, p) => {
    const { y } = underAt(0, p), icon = add(createPiece(letter), { x: UNDER_X - 2 * STEP, y });
    icon.scale.setScalar(0.52);
    icon.material.opacity = 0;
    return icon;
  });
  const pawn = pieceOn("P", PAWN), victims = [-1, 1].map((df) => pieceOn("p", PAWN + 8 + df));
  const promotions = DIRECTIONS.map((df) => createMove(PAWN, PAWN + 8 + df).meshes);
  const pawnMark = createMark(board, PAWN, COLORS.added);

  // 73x8x8 = (64 + 9) x 8x8. The first part comes from the diagram
  const equation = [
    ["73×8×8"], ["="], ["("], ["64", css(COLORS.highlight)], ["+"], ["9", css(COLORS.added)], [")"], ["×"], ["8×8"],
  ].map(([value, color]) => text(value, EQUATION.size, 0, EQUATION.y, { color, weight: 600 }));
  const [result, ...terms] = equation, close = new Set([equation[3], equation[6]]);  // no space next to the brackets
  const spaces = equation.map((mesh, i) => (i === 0 ? 0 : close.has(mesh) ? 0.03 : EQUATION.space));
  let x = -(equation.reduce((sum, mesh) => sum + textWidth(mesh), 0) + spaces.reduce((a, b) => a + b)) / 2;
  const places = equation.map((mesh, i) => {
    const left = x + spaces[i];
    x = left + textWidth(mesh);
    return left + textWidth(mesh) / 2;
  });
  terms.forEach((mesh, i) => { mesh.position.x = places[i + 1]; });
  const caption = text("From each square: 64 target squares + 9 underpromotions", CAPTION.size, 0, CAPTION.y);
  // In the diagram it is as large as the text below the block, and lies over it
  const shapeSize = SCALE * second.shape.scale.y / EQUATION.size, full = result.scale.clone();
  const shapePlace = { x: SCALE * (second.shape.position.x - policy.x), y: SCALE * (second.shape.position.y - policy.y) };
  result.position.set(shapePlace.x, shapePlace.y, 0);
  result.scale.set(full.x * shapeSize, full.y * shapeSize, 1);

  /** to_sq goes over the board: how many squares are done, from 1 to 64. Each one brings its plane. At 1 it is only a1. */
  const sweep = {
    current: 1,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const done = Math.ceil(value), to = done - 1, isThere = (sq) => sq < done;
      planes.forEach(({ meshes }, sq) => { for (const mesh of meshes) mesh.visible = isThere(sq); });
      toMarks.forEach((mark, sq) => { mark.visible = sq !== FROM && isThere(sq); });
      move.group.visible = to !== FROM;
      move.place(squareToWorld(FROM).clone(), squareToWorld(to).clone());
      planeCount.value = done;
    },
  };
  sweep.value = 1;
  /** The pass of from_sq over the board: how many squares are done, from 0 to 64. */
  const pass = {
    current: 0,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const { row, col, count } = passAt(value);  // at 0 it is on a8
      for (const { position } of [fromMark, piece]) Object.assign(position, { x: col - 3.5, y: 3.5 - row });
      Object.assign(cells.position, { x: col * CELL, y: -row * CELL });
      filled.setDrawRange(0, 6 * count);
    },
  };
  pass.value = 0;

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };
  const showTitle = ({ title, note }, at) => {
    fade(tl, title, 1, 0.3, at);
    fade(tl, note, 0.5, 0.3, at + 0.1);
  };

  // 1. The maps leave. The diagram is there again, now with its second step in focus
  world.policyConvolution.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  showAll(first.texts, 0, 0);
  for (const mesh of first.texts) tl.set(mesh.position, { x: mesh.position.x, y: mesh.position.y }, 0.45);  // scene 51 has moved them
  const inFocus = new Set([...second.box, ...second.texts, second.shape]), inHead = new Set();
  policy.group.traverse((mesh) => inHead.add(mesh));
  const diagram = parts.filter(({ mesh }) => inHead.has(mesh));
  for (const { mesh, opacity } of diagram) fade(tl, mesh, inFocus.has(mesh) ? opacity : DIMMED * opacity, 0.4, 0.5);

  // 2. Its 73x8x8 stays, and goes to the bottom
  let at = 2.1;
  swap(tl, second.shape, result, at);
  at += 0.6;
  for (const { mesh } of diagram) if (mesh !== second.shape) fade(tl, mesh, 0, 0.4, at);
  tl.to(result.position, { x: 0, y: EQUATION.y, duration: 1 }, at);
  tl.to(result.scale, { x: full.x, y: full.y, duration: 1 }, at);
  at += 0.9;

  // 3. A move starts on a square of the board
  fade(tl, squares, 1, 0.4, at);
  showAll(boardCoordinates, COORDINATE.opacity, at + 0.1);
  showTitle(from, at + 0.2);
  at += 1.4;
  fade(tl, piece, 1, 0.3, at);
  fade(tl, fromMark, MARK.from, 0.3, at);
  at += 0.8;

  // 4. The plane of a1 has a number for each square that a piece can come from
  showAll(move.meshes, 1, at);
  fade(tl, toMarks[TO], MARK.to, 0.3, at);
  at += 0.8;
  showAll([large.empty], 1, at);
  showAll([large.edge, large.cover], 1, at + 0.3, 0.2);
  fade(tl, to.title, 1, 0.3, at + 0.1);
  fade(tl, to.first, 0.5, 0.3, at + 0.2);
  showAll(planeCoordinates, COORDINATE.opacity, at + 0.1);
  at += 0.9;
  tl.set(large.cell.material, { opacity: 1 }, at);
  tl.to(large.cell.position, { ...squareAt(TO_X, FROM), duration: 1 }, at);
  tl.to(large.cell.scale, { x: STEP * FILL, y: STEP * FILL, duration: 1 }, at);
  at += 2.2;

  // 5. It gets small, and goes to the place of a1
  const slot = squareAt(TO_X, TO), inside = cellAt(FROM), shrink = 1.1;
  tl.to([large.edge.position, large.cover.position, large.empty.position], { ...slot, duration: shrink }, at);
  tl.to([large.cover.scale, large.empty.scale], { x: PLANE.size, y: PLANE.size, duration: shrink }, at);
  tl.to(large.edge.scale, { x: PLANE.size * PLANE.edge, y: PLANE.size * PLANE.edge, duration: shrink }, at);
  tl.to(large.cell.position, { x: slot.x + inside.x, y: slot.y + inside.y, duration: shrink }, at);
  tl.to(large.cell.scale, { x: CELL * FILL, y: CELL * FILL, duration: shrink }, at);
  at += shrink;
  tl.set(planes.flatMap(({ meshes }) => meshes.map(({ material }) => material)), { opacity: 1 }, at);  // the others are not visible yet
  tl.set(Object.values(large).map(({ material }) => material), { opacity: 0 }, at);
  at += 0.8;

  // 6. The same for every to_sq
  swap(tl, to.first, planeCount.mesh, at - 0.2, 0.5);
  tl.set(toMarks.filter((_, sq) => sq !== TO).map(({ material }) => material), { opacity: MARK.to }, at);
  tl.to(sweep, { value: 64, duration: SWEEP_TIME, ease: "power1.in" }, at);
  at += SWEEP_TIME + 1;
  showAll([...move.meshes, ...toMarks], 0, at);
  at += 0.9;

  // 7. from_sq goes over the board: each plane has a square for it
  tl.set(planes.map(({ fill }) => fill.material), { opacity: 1 }, at);
  tl.to(pass, { value: 64, duration: PASS_TIME, ease: "none" }, at);
  at += PASS_TIME + 0.3;
  showAll([fromMark, piece], 0, at);
  tl.to(planes.map(({ meshes }) => meshes[2].material), { opacity: 0, duration: 0.3, ease: "none" }, at);
  at += 1;

  // 8. A pawn on the 7th rank: 3 directions and 3 pieces
  showAll([pawn, ...victims], 1, at);
  fade(tl, pawnMark, 0.75, 0.3, at + 0.4);
  at += 1;
  showTitle({ title: under.title, note: under.note }, at);
  DIRECTIONS.forEach((_, d) => {
    showAll([...promotions[d], ...heads[d]], 1, at + 0.3 + d * 0.4, 0.2);
  });
  at += 1.9;
  icons.forEach((icon, p) => {
    popIn(tl, icon, at);
    DIRECTIONS.forEach((_, d) => {
      const { meshes: [edge, empty], cells: ranks } = underPlanes[d][p], start = at + 0.2 + d * 0.12;
      showAll([empty, ranks[PAWN - RANK_7]], 1, start, 0.2);
      fade(tl, edge, 1, 0.1, start + 0.2);
    });
    at += 0.7;
  });
  at += 0.6;
  // The other pawns on this rank
  for (const { cells: ranks } of underPlanes.flat()) ranks.forEach((cell, file) => fade(tl, cell, 1, 0.12, at + file * 0.1));
  at += 1.6;

  // 9. Both together
  tl.to(result.position, { x: places[0], duration: 0.7 }, at);
  at += 0.6;
  const [equals, open, normal, plus, promotion, closing, times, size] = terms;
  [[equals, open, normal], [plus, promotion, closing], [times, size]].forEach((meshes, i) => {
    for (const mesh of meshes) fade(tl, mesh, 1, 0.3, at + i * 0.7);
  });
  fade(tl, caption, CAPTION.opacity, 0.4, at + 2.4);

  world.policyPlanes = {
    group,
    planes: [
      ...planes.map(({ meshes: [edge, empty] }) => [edge, empty]), ...underPlanes.flat().map(({ meshes }) => meshes),
    ].map(([edge, empty]) => ({ x: edge.position.x, y: edge.position.y, edge, empty })),
    coordinates: planeCoordinates, icons,
  };
  hold(tl, 6);
  return tl;
}
