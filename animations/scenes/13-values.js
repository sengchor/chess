// Scene 13: the result of a game becomes a value, 1, -1 or 0. It is seen from the side to move, so
// with Black to move the sign is the other way round. Every position before a move gets one.
//
// This is RESULT_VALUE and encode_games() in ml/prepare_data.py. The games are
// in lib/games.js. (prepare_data.py skips the first 8 half-moves of a game by default.)
//
// Uses:  board, ep.indices, promotionIndex
// Adds:  values  { group, game }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createPiece, resetPieces } from "../lib/board.js";
import { createGame, E1, E8, FOOLS_MATE, SCHOLARS_MATE } from "../lib/games.js";
import { createFlat, createText, placeText, unitPlane } from "../lib/shapes.js";
import { PANEL } from "../lib/meta.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

/** RESULT_VALUE. value is for White. The draw has no moves here: only the kings are left. */
const RESULTS = [
  { result: "1-0", text: "White wins", value: 1, moves: SCHOLARS_MATE, badges: ["win", "lose"] },
  { result: "0-1", text: "Black wins", value: -1, moves: FOOLS_MATE, badges: ["lose", "win"] },
  { result: "1/2-1/2", text: "Draw", value: 0, moves: [], badges: ["draw", "draw"] },
];

const RESULT_X = PANEL.left + 0.8, TEXT_X = PANEL.left + 1.85, VALUE_X = [5.65, 7.0];
const rowY = (row) => 1.3 - row * 1;
const NOTE_Y = -1.75, STRIP_Y = -2.6, STRIP_SIDE_Y = -3.4, STRIP_STEP = 0.92, STRIP_TILE = 0.84;

const GAMES_START = 1.3, MOVE_STEP = 0.75, AFTER_GAME = 3;
const REPLAY_STEP = 1.5;

const signed = (value) => String(value).replace("-", "−");

export function valuesScene(world) {
  const { board, ep, promotionIndex } = world;
  const { pieces } = board;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const number = (value, x, y) =>
    add(createText(signed(value), { size: 0.6, color: "#ffffff", weight: 600 }), x, y, LAYER.flying);
  const textFrom = (value, size, x, y, { color = COLORS.text, weight = 400 } = {}) => {
    const mesh = createText(value, { size, color, weight });
    group.add(mesh);
    return [mesh, placeText(mesh, x, y)];
  };
  const box = (x, y, width, height, color = COLORS.emptySlot, z = 0) => {
    const mesh = add(createFlat(unitPlane, color), x, y, z);
    mesh.scale.set(width, height, 1);
    return mesh;
  };
  /** A king on a green tile, for the side to move. Returns [tile, king]. */
  const king = (letter, x, y, size) => {
    const mesh = add(createPiece(letter), x, y, LAYER.pieces);
    mesh.scale.setScalar(size * 0.95);
    mesh.material.opacity = 0;
    return [box(x, y, size, size, COLORS.darkSquare), mesh];
  };

  const [title, titleEnd] = textFrom("values", 0.6, PANEL.left, 3.6, { weight: 600 });
  const [type] = textFrom("int8", 0.4, titleEnd + 0.17, 3.57, { color: COLORS.mutedText });
  const [sideTitle] = textFrom("side to move", 0.38, 5.4, 2.95);
  const sideKings = ["K", "k"].map((letter, side) => king(letter, VALUE_X[side], 2.3, 0.8));
  const notes = ["Other side = opposite sign", "One value for every position"]
    .map((note) => textFrom(note, 0.42, PANEL.left, NOTE_Y)[0]);

  const rows = RESULTS.map(({ result, text, value }, row) => {
    const y = rowY(row);
    return {
      resultTile: box(RESULT_X, y, 1.6, 0.8),
      result: add(createText(result, { size: 0.48, color: COLORS.text, weight: 600 }), RESULT_X, y, LAYER.pieces),
      text: textFrom(text, 0.46, TEXT_X, y)[0],
      cells: [value, value === 0 ? 0 : -value].map((cellValue, side) => ({
        value: cellValue, x: VALUE_X[side], y,
        frame: box(VALUE_X[side], y, 1.2, 0.9, COLORS.highlight),
        tile: box(VALUE_X[side], y, 1.1, 0.8, COLORS.emptySlot, 0.01),
        number: number(cellValue, VALUE_X[side], y),
      })),
    };
  });

  const tl = createTimeline();
  const game = createGame(board);
  world.values = { group, game };

  // The last panel leaves. The board already shows the start position
  for (const mesh of [...promotionIndex.group.children, ...ep.indices]) fade(tl, mesh, 0, 0.4, 0);
  fade(tl, title, 1, 0.4, 0.5);
  fade(tl, type, 1, 0.4, 0.5);

  // Three games, and the value of each result for White
  let at = GAMES_START;
  RESULTS.forEach(({ moves, badges }, row) => {
    if (row > 0) {
      game.clear(tl, at);
      resetPieces(tl, board, at);
      at += 1;
    }
    if (moves.length === 0) {
      pieces.forEach((piece, sq) => { if (piece && sq !== E1 && sq !== E8) fade(tl, piece, 0, 0.4, at); });
      at += 0.7;
    }
    moves.forEach((move, i) => game.play(tl, move, at + i * MOVE_STEP));
    at += moves.length * MOVE_STEP + 0.2;
    game.showBadges(tl, badges, at);
    const { resultTile, result, text, cells: [cell] } = rows[row];
    for (const mesh of [resultTile, result, text]) fade(tl, mesh, 1, 0.3, at + 0.4);
    fade(tl, cell.tile, 1, 0.3, at + 1.1);
    popIn(tl, cell.number, at + 1.1);
    at += AFTER_GAME;
  });

  // These are for White to move. For Black to move the sign changes
  fade(tl, sideTitle, 1, 0.3, at);
  sideKings.forEach(([tile, mesh], side) => {
    fade(tl, tile, 1, 0.2, at + 0.3 + side);
    popIn(tl, mesh, at + 0.3 + side);
  });
  rows.forEach(({ cells: [, cell] }, row) => {
    fade(tl, cell.tile, 1, 0.3, at + 1.9 + row * 0.5);
    popIn(tl, cell.number, at + 1.9 + row * 0.5);
  });
  fade(tl, notes[0], 1, 0.3, at + 3.4);
  at += 6.2;

  // The first game again: every position gets the value for the side that moves next
  game.clear(tl, at);
  resetPieces(tl, board, at);
  swap(tl, notes[0], notes[1], at + 0.3);
  for (const row of rows.slice(1)) {
    for (const mesh of [row.resultTile, row.result, row.text, ...row.cells.flatMap((cell) => [cell.tile, cell.number])]) {
      fade(tl, mesh, 0.25, 0.3, at + 0.3);
    }
  }
  at += 1.2;
  SCHOLARS_MATE.forEach((move, i) => {
    const side = i % 2, cell = rows[0].cells[side];
    const x = PANEL.left + STRIP_TILE / 2 + i * STRIP_STEP;
    const start = at + i * REPLAY_STEP;
    fade(tl, cell.frame, 1, 0.1, start);
    fade(tl, cell.frame, 0, 0.2, start + REPLAY_STEP - 0.25);
    fade(tl, box(x, STRIP_Y, STRIP_TILE, 0.8), 1, 0.2, start);
    for (const mesh of king("Kk"[side], x, STRIP_SIDE_Y, 0.6)) fade(tl, mesh, 1, 0.2, start);
    const copy = number(cell.value, cell.x, cell.y);
    tl.set(copy.material, { opacity: 1 }, start + 0.1);
    tl.to(copy.position, { x, y: STRIP_Y }, start + 0.1);
    game.play(tl, move, start + 0.75);
  });
  at += SCHOLARS_MATE.length * REPLAY_STEP + 0.1;
  game.showBadges(tl, RESULTS[0].badges, at);

  hold(tl, 3);
  return tl;
}
