// Scene 16: one position of the game is encoded. The camera zooms in on the 13th board, and the
// position becomes one entry in each of the five arrays: codes, meta, moves, values and scores.
//
// This is encode_games() in ml/prepare_data.py, and the arrays are those of ml/storage.py.
// White is to move, so the board is not mirrored. The values are checked with encode_board() and
// move_to_index(). The game has no evaluations in the Lichess file, so its score is NO_SCORE.
//
// Uses:  pgn
// Adds:  encoded  { group, root, arrays }
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS, LAYER, pieceCode, ZERO_OPACITY } from "../lib/config.js";
import { positionTexture, squareToWorld } from "../lib/board.js";
import { BADGE_COLORS, createBadge } from "../lib/games.js";
import { createArrow, createFlat, createGlyph, createText, placeText, slotTextures, unitPlane } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const POSITION = 12;  // the 13th, before 7. d4
const MOVE = { from: 11, to: 27 };  // d2 to d4, a1 = 0
const WHITE_KING = 6, BLACK_KING = 60, BLACK_ROOKS = [56, 63];

const CLOSE_UP = 7;  // size of the board after the zoom
const BOARD = { x: -4.9, size: 6 };  // and beside the arrays
const TITLE_Y = 3.85, CAPTION_Y = -3.6;

const PANEL = { left: -1, width: 8.8 };
const CODES = { columns: 16, top: 3.1, slot: 0.55, tile: 0.52 };
const META = { titleY: 0.7, labelY: 0.12, y: -0.42 };
const SINGLE = { titleY: -1.4, y: -2.05 };  // moves, values and scores hold one number each
const TILE_HEIGHT = 0.7, GAP = 0.06;

const COVER_STEP = 0.025, WRITE_STEP = 0.035;
const META_HOLD = 2.8, SINGLE_HOLD = 3.8;

const signed = (value) => String(value).replace("-", "−");

/** Where the board and its title and caption stay for the next scene. */
export const LAYOUT = { board: BOARD, titleY: TITLE_Y, captionY: CAPTION_Y, panel: PANEL };

export function encodePositionScene(world) {
  const { pgn } = world;
  const { letters, marks: lastMove } = pgn.positions[POSITION];

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400, z = 0 } = {}) =>
    add(createText(value, { size, color, weight }), x, y, z);
  /** Returns [mesh, the x where it ends]. */
  const textFrom = (value, size, x, y, style) => {
    const mesh = text(value, size, 0, 0, style);
    return [mesh, placeText(mesh, x, y)];
  };
  const box = (x, y, width, height, color = COLORS.emptySlot, z = 0) => {
    const mesh = add(createFlat(unitPlane, color), x, y, z);
    mesh.scale.set(width, height, 1);
    return mesh;
  };

  // The flat board takes the place of the 3D one. In root one square is one unit, as in lib/board.js
  const root = new THREE.Group();
  root.scale.setScalar(CLOSE_UP / 8);
  group.add(root);
  /** The whole board as one picture, with yellow squares under the pieces. Later ones cover earlier ones. */
  const [picture, cleanPicture, castlingPicture, movePicture] = [
    lastMove, [], [BLACK_KING, ...BLACK_ROOKS], [MOVE.from, MOVE.to],
  ].map((marks, i) => {
    const mesh = createGlyph(positionTexture(letters, marks, 1024));
    mesh.scale.setScalar(8);
    mesh.position.z = i * 0.01;
    root.add(mesh);
    return mesh;
  });
  const curtain = box(0, 0, 60, 60, COLORS.background, -1);  // hides the 3D stage behind the flat board
  const title = text("13th position", 0.6, 0, TITLE_Y, { weight: 600 });
  const { x: gridX, y: gridY, tile: gridTile } = pgn.gridPlace(POSITION);
  const frame = add(createFlat(frameGeometry(gridTile, 0.08), COLORS.highlight), gridX, gridY);

  // The five arrays
  const arrays = {};
  const createArray = (name, type, x, y) => {
    const [heading, end] = textFrom(name, 0.52, x, y, { weight: 600 });
    const [dtype] = textFrom(type, 0.36, end + 0.15, y - 0.03, { color: COLORS.mutedText });
    return arrays[name] = { heading, dtype, slots: [], labels: [] };
  };

  const codes = createArray("codes", "64 × uint8", PANEL.left, TITLE_Y);
  const codePlace = (i) => ({
    x: PANEL.left + (i % CODES.columns + 0.5) * CODES.slot, y: CODES.top - Math.floor(i / CODES.columns) * CODES.slot,
  });
  const cells = letters.map((letter, i) => {
    const { x, y } = codePlace(i);
    codes.slots.push(box(x, y, CODES.tile, CODES.tile));
    if (i % CODES.columns === 0) codes.labels.push(text(String(i), 0.28, PANEL.left - 0.27, y, { color: COLORS.mutedText }));
    const cell = new THREE.Group();
    const isLight = (i % 8 + Math.floor(i / 8)) % 2 === 1;
    const tile = createFlat(unitPlane, isLight ? COLORS.lightSquare : COLORS.darkSquare);
    const code = createGlyph(slotTextures[letter ? pieceCode(letter) : 0]);
    code.position.z = 0.005;
    cell.add(tile, code);
    add(cell, 0, 0, 1 + i * 0.01);  // each one passes over the ones before it
    return { cell, tile, code, opacity: letter ? 1 : ZERO_OPACITY };
  });

  const meta = createArray("meta", "4 × uint8", PANEL.left, META.titleY);
  const metaStep = PANEL.width / 4;
  const metaX = (i) => PANEL.left + (i + 0.5) * metaStep;
  ["bits", "ep", "halfmove", "repetition"].forEach((name, i) => {
    meta.labels.push(text(name, 0.36, metaX(i), META.labelY));
    meta.slots.push(box(metaX(i), META.y, metaStep - GAP, TILE_HEIGHT));
  });

  const singleStep = PANEL.width / 3;
  const singleX = (i) => PANEL.left + (i + 0.5) * singleStep;
  [["moves", "int16"], ["values", "int8"], ["scores", "int16"]].forEach(([name, type], i) => {
    const left = PANEL.left + i * singleStep;
    const array = createArray(name, type, left, SINGLE.titleY);
    array.slots.push(box(singleX(i), SINGLE.y, singleStep - GAP, TILE_HEIGHT));
  });

  const tl = createTimeline();

  // 1. One board of the grid is chosen, and the camera zooms in on it
  for (const mesh of pgn.group.children) fade(tl, mesh, 0, 0.3, 0);
  fade(tl, frame, 1, 0.15, 0.3);
  fade(tl, frame, 0.2, 0.2, 0.55);
  fade(tl, frame, 1, 0.2, 0.75);
  fade(tl, frame, 0, 0.2, 1.4);
  const { distance, ...target } = pgn.closeUp(POSITION, CLOSE_UP);
  aim(tl, target, 1.5, 1.5);
  aim(tl, { distance }, 1.5, 2);
  // The flat board is in the same place now, and the other boards disappear behind the curtain
  fade(tl, picture, 1, 0.2, 3.6);
  fade(tl, curtain, 1, 0.5, 3.8);
  tl.set(space, { visible: false }, 4.3);
  fade(tl, curtain, 0, 0.01, 4.35);
  fade(tl, title, 1, 0.4, 4.1);

  // 2. It makes room for the arrays
  let at = 5.6;
  tl.to(root.position, { x: BOARD.x, duration: 1 }, at);
  tl.to(root.scale, { x: BOARD.size / 8, y: BOARD.size / 8, duration: 1 }, at);
  tl.to(title.position, { x: BOARD.x, duration: 1 }, at);
  fade(tl, cleanPicture, 1, 0.5, at + 0.9);
  Object.values(arrays).forEach(({ heading, dtype, slots, labels }, i) => {
    for (const mesh of [heading, dtype, ...slots, ...labels]) fade(tl, mesh, 1, 0.4, at + 0.8 + i * 0.2);
  });
  at += 2.8;

  /** The line under the board that explains the current number. It takes the place of the last one. */
  let caption = null;
  const explain = (value, start) => {
    if (caption) fade(tl, caption, 0, 0.15, start);
    caption = value && text(value, 0.42, BOARD.x, CAPTION_Y);
    if (caption) fade(tl, caption, 1, 0.3, start + 0.1);
  };
  const write = (value, x, y, start) =>
    popIn(tl, text(signed(value), 0.6, x, y, { color: "#ffffff", weight: 600, z: LAYER.flying }), start);
  const showFor = (meshes, start, duration) => {
    for (const mesh of meshes) {
      fade(tl, mesh, 1, 0.25, start);
      fade(tl, mesh, 0, 0.25, start + duration - 0.25);
    }
  };

  // 3. codes: every square becomes its number, and the numbers go into the array
  explain("Piece → number, empty = 0", at);
  const writeAt = at + 63 * COVER_STEP + 1.4;
  const square = BOARD.size / 8;
  cells.forEach(({ cell, tile, code, opacity }, i) => {
    const from = squareToWorld(i).multiplyScalar(square);
    const { x, y } = codePlace(i);
    cell.position.x = BOARD.x + from.x;
    cell.position.y = from.y;
    cell.scale.set(square, square, 1);
    fade(tl, tile, 1, 0.2, at + i * COVER_STEP);
    fade(tl, code, opacity, 0.2, at + i * COVER_STEP);
    tl.to(cell.position, { x, y, duration: 0.8 }, writeAt + i * WRITE_STEP);
    tl.to(cell.scale, { x: CODES.tile, y: CODES.tile, duration: 0.8 }, writeAt + i * WRITE_STEP);
  });
  at = writeAt + 63 * WRITE_STEP + 1.8;

  // 4. meta
  [
    { value: 12, caption: "Only Black can castle: 4 + 8 = 12", pictures: [castlingPicture] },
    { value: 64, caption: "No en passant = 64" },
    { value: 2, caption: "2 half-moves since the last capture" },
    { value: 0, caption: "New position = 0" },
  ].forEach(({ value, caption: line, pictures = [] }, i) => {
    explain(line, at);
    showFor(pictures, at + 0.1, META_HOLD - 0.1);
    write(value, metaX(i), META.y, at + 0.8);
    at += META_HOLD;
  });

  // 5. moves: the move that was played in this position
  explain(`d2 → d4 = ${MOVE.from} × 64 + ${MOVE.to}`, at);
  const arrow = createArrow(COLORS.hint, 0.45);  // it starts above the pawn
  arrow.place(squareToWorld(MOVE.from), squareToWorld(MOVE.to));
  arrow.group.position.z = LAYER.letters;
  root.add(arrow.group);
  showFor([movePicture], at + 0.1, SINGLE_HOLD - 0.1);
  showFor(arrow.meshes, at + 0.4, SINGLE_HOLD - 0.4);
  write(MOVE.from * 64 + MOVE.to, singleX(0), SINGLE.y, at + 1.4);
  at += SINGLE_HOLD;

  // 6. values: how the game ended for the side to move
  explain("White to move, Black wins = −1", at);
  showFor([[WHITE_KING, "lose"], [BLACK_KING, "win"]].flatMap(([sq, name]) => createBadge({ root }, sq, BADGE_COLORS[name])),
    at + 0.1, SINGLE_HOLD - 0.1);
  write(-1, singleX(1), SINGLE.y, at + 1.4);
  at += SINGLE_HOLD;

  // 7. scores
  explain("No evaluation = −32768", at);
  write(-32768, singleX(2), SINGLE.y, at + 1);
  at += SINGLE_HOLD;

  world.encoded = { group, root, arrays };
  hold(tl, 4);
  return tl;
}

/** A square ring around a tile of this size. */
function frameGeometry(size, border) {
  const corners = (half) => [[-half, -half], [half, -half], [half, half], [-half, half]].map(([x, y]) => new THREE.Vector2(x, y));
  const shape = new THREE.Shape(corners(size / 2 + border));
  shape.holes.push(new THREE.Path(corners(size / 2).reverse()));
  return new THREE.ShapeGeometry(shape);
}
