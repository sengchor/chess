// Scene 12: underpromotions get the indices after 4095. A table has a row for every file of the
// pawn, and in it 3 directions with 3 pieces each. Counting through it gives 4096 to 4167:
// 4096 + (file * 3 + direction) * 3 + piece, as in move_to_index().
//
// White is to move. The values are checked with move_to_index(). Two groups of the table are never
// used, because a pawn on the a-file cannot capture to the left, or on the h-file to the right.
//
// Uses:  board, ep.indices (still on the board), underpromotion
// Adds:  promotionIndex  { group, pieces, picker, arrows }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, createPiece, resetPieces, squareToWorld } from "../lib/board.js";
import { createArrow, createFlat, createGlyph, createText, gridTexture, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { PANEL } from "../lib/meta.js";
import { createPicker, openPicker } from "../lib/picker.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

const FILES = "abcdefgh";
const DIRECTIONS = [-1, 0, 1];  // files to the right
const PROMOTIONS = "NBR";       // UNDERPROMOTIONS in ml/encoding.py
const FIRST = 4096, PER_FILE = DIRECTIONS.length * PROMOTIONS.length, COUNT = FILES.length * PER_FILE;
const D2 = 11, D = 3;           // the pawn, and the file of the example
const RANK_7 = 48, RANK_8 = 56;

const TABLE = { left: 2.05, top: 1.3, column: 0.6, group: 0.12, row: 0.53 };
const cellX = (i) => TABLE.left + i * TABLE.column + Math.floor(i / 3) * TABLE.group;
const rowY = (file) => TABLE.top - file * TABLE.row;
const START_Y = 2.92, ICON_Y = 1.95, NOTE_Y = -3.2;

/** The 64 x 64 grid of the Move index scene at the end, larger, with the 72 cells below it. */
const GRID = { left: 2.35, top: 2.25, size: 5.15, gap: 0.1 };
const GRID_CELL = GRID.size / 64;

const START_NOTE = 1.2;
const DIRECTIONS_START = 4, DIRECTION_STEP = 2;
const PIECES_START = DIRECTIONS_START + 3 * DIRECTION_STEP + 0.8;
const FILES_START = PIECES_START + 2;
const COUNT_START = FILES_START + 2.4, FIRST_ROW_STEP = 0.28, STEP = 0.08;
/** When the count reaches a cell: the first row slowly, then a short pause and the rest. */
const countTime = (i) => COUNT_START + (i < PER_FILE ? i * FIRST_ROW_STEP : PER_FILE * FIRST_ROW_STEP + 0.4 + (i - PER_FILE) * STEP);
const EXAMPLE_START = countTime(COUNT) + 1.8;
const CHOICES_START = EXAMPLE_START + 2.6, CHOICE_STEP = 1.4;
const TOTAL_START = CHOICES_START + PROMOTIONS.length * CHOICE_STEP + 0.4;

export function promotionIndexScene(world) {
  const { board, underpromotion } = world;
  const pawn = board.pieces[D2];

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400, z = 0 } = {}) =>
    add(createText(value, { size, color, weight }), x, y, z);
  /** Texts that follow each other on one line. */
  const line = (parts, size, y, colors = []) => {
    let x = PANEL.left;
    return parts.map((part, i) => {
      const mesh = text(part, size, 0, 0, { color: colors[i] ?? COLORS.text });
      placeText(mesh, x, y);
      x += textWidth(mesh) + 0.12;
      return mesh;
    });
  };

  const title = text("move (underpromotions)", 0.6, 0, 0, { weight: 600 });
  const moveName = text("d7 → d8", 0.5, 0, 0, { color: COLORS.mutedText });
  placeText(moveName, placeText(title, PANEL.left, 3.6) + 0.25, 3.57);
  const startNote = line(["0–4095 are used,", "so start at 4096"], 0.42, START_Y);
  const countNote = line(["3 directions", "× 3 pieces", "× 8 files", "= 72"], 0.42, NOTE_Y);

  // The head of the table: the three pieces for each direction
  const headIcons = Array.from({ length: PER_FILE }, (_, i) => {
    const icon = add(createPiece(PROMOTIONS[i % 3]), cellX(i), ICON_Y, LAYER.pieces);
    icon.scale.setScalar(0.56);
    icon.material.opacity = 0;
    return icon;
  });

  // The rows
  const labels = [...FILES].map((file, i) => text(file, 0.42, PANEL.left + 0.2, rowY(i), { weight: 600 }));
  const cells = Array.from({ length: COUNT }, (_, i) => {
    const file = Math.floor(i / PER_FILE), column = i % PER_FILE;
    const x = cellX(column), y = rowY(file);
    const box = (color, z) => {
      const mesh = add(createFlat(unitPlane, color), x, y, z);
      mesh.scale.set(TABLE.column - 0.05, TABLE.row - 0.06, 1);
      return mesh;
    };
    const target = file + DIRECTIONS[Math.floor(column / 3)];
    return {
      x, y, file, isUsed: target >= 0 && target < 8,
      tile: box(COLORS.emptySlot, 0), flash: box(COLORS.highlight, 0.01),
      number: text(String(FIRST + i), 0.29, x, y, { weight: 600, z: 0.02 }),
    };
  });

  // On the board: an arrow for every direction of every file, and the pieces of the example
  const arrows = [...FILES].map((_, file) => DIRECTIONS.map((df) => {
    if (file + df < 0 || file + df > 7) return null;
    const arrow = createArrow(COLORS.pickerHover, 0.3);
    arrow.place(squareToWorld(RANK_7 + file), squareToWorld(RANK_8 + file + df));
    arrow.group.position.z = LAYER.letters;
    board.root.add(arrow.group);
    return arrow;
  }));
  const pieceOn = (letter, sq) => {
    const piece = createPiece(letter);
    squareToWorld(sq, piece.position).z = LAYER.pieces;
    piece.material.opacity = 0;
    board.root.add(piece);
    return piece;
  };
  // Black pawns to capture on both sides, by direction. They only stand for any black piece
  const victims = DIRECTIONS.map((df) => (df === 0 ? null : pieceOn("p", RANK_8 + D + df)));
  const picker = createPicker(board, RANK_8 + D);

  const tl = createTimeline();
  const fadeArrow = (arrow, opacity, duration, at) => arrow?.meshes.forEach((mesh) => fade(tl, mesh, opacity, duration, at));
  const pawnTo = (file, at) => {
    const { x, y } = squareToWorld(RANK_7 + file);
    tl.set(pawn.position, { x, y }, at);
  };

  // The last panel leaves, and the pawn is on d7 again
  for (const mesh of [...underpromotion.group.children, ...underpromotion.marks, ...underpromotion.options.map(({ piece }) => piece)]) {
    fade(tl, mesh, 0, 0.4, 0);
  }
  pawnTo(D, 0.4);
  fade(tl, pawn, 1, 0.3, 0.5);
  fade(tl, title, 1, 0.4, 0.5);
  startNote.forEach((mesh, i) => fade(tl, mesh, 1, 0.3, START_NOTE + i));

  // 3 directions, two of them captures. The pawn plays each move and takes it back
  for (const victim of victims) if (victim) fade(tl, victim, 1, 0.3, DIRECTIONS_START - 0.6);
  const home = squareToWorld(RANK_7 + D);
  tl.set(pawn.position, { z: LAYER.flying }, DIRECTIONS_START);  // above the arrows
  DIRECTIONS.forEach((df, i) => {
    const at = DIRECTIONS_START + i * DIRECTION_STEP, arriveAt = at + 0.8, backAt = at + 1.45;
    const { x, y } = squareToWorld(RANK_8 + D + df);
    const mark = createMark(board, RANK_8 + D + df, victims[i] ? COLORS.capture : COLORS.highlight);
    fadeArrow(arrows[D][i], 1, 0.2, at);
    tl.to(pawn.position, { x, y, duration: 0.6 }, at + 0.35);
    fade(tl, mark, 0.75, 0.2, arriveAt);  // red as the black pawn disappears
    if (victims[i]) fade(tl, victims[i], 0, 0.2, arriveAt);
    tl.to(pawn.position, { x: home.x, y: home.y, duration: 0.4 }, backAt);
    fade(tl, mark, 0, 0.2, backAt + 0.1);
    if (victims[i]) fade(tl, victims[i], 1, 0.2, backAt + 0.2);
  });
  tl.set(pawn.position, { z: LAYER.pieces }, DIRECTIONS_START + 3 * DIRECTION_STEP);
  fade(tl, countNote[0], 1, 0.3, DIRECTIONS_START + 3 * DIRECTION_STEP - 0.2);

  // 3 pieces for each direction
  headIcons.forEach((icon, i) => popIn(tl, icon, PIECES_START + i * 0.1));
  fade(tl, countNote[1], 1, 0.3, PIECES_START + 1);

  // 8 files
  labels.forEach((label, i) => popIn(tl, label, FILES_START + i * 0.1));
  for (const { tile, file } of cells) fade(tl, tile, 1, 0.2, FILES_START + file * 0.1);
  fade(tl, countNote[2], 1, 0.3, FILES_START + 1);

  // The count goes through the table, and the pawn and its arrow show the move
  for (const victim of victims) if (victim) fade(tl, victim, 0, 0.3, COUNT_START - 0.7);
  for (const arrow of arrows[D]) fadeArrow(arrow, 0, 0.3, COUNT_START - 0.7);
  fade(tl, pawn, 0, 0.2, COUNT_START - 0.6);
  fade(tl, pawn, 1, 0.2, COUNT_START - 0.3);
  cells.forEach(({ number, flash, file, isUsed }, i) => {
    const at = countTime(i);
    fade(tl, number, isUsed ? 1 : 0.3, 0.1, at);
    fade(tl, flash, 0.5, 0.06, at);
    fade(tl, flash, 0, 0.3, at + 0.1);
    if (i % PER_FILE === 0) pawnTo(file, i === 0 ? COUNT_START - 0.35 : at);
    if (i % 3 === 0) {
      const arrow = arrows[file][(i % PER_FILE) / 3];
      fadeArrow(arrow, 1, 0.04, at);
      fadeArrow(arrow, 0, 0.04, countTime(i + 2) + (file === 0 ? FIRST_ROW_STEP : STEP) - 0.04);
    }
  });
  fade(tl, countNote[3], 1, 0.3, countTime(COUNT) + 0.3);

  // The example of the last scene: row d, forward, and the three pieces
  fade(tl, pawn, 0, 0.2, EXAMPLE_START - 0.5);
  pawnTo(D, EXAMPLE_START - 0.25);
  fade(tl, pawn, 1, 0.2, EXAMPLE_START - 0.2);
  fade(tl, moveName, 1, 0.3, EXAMPLE_START);
  fadeArrow(arrows[D][1], 1, 0.2, EXAMPLE_START);
  for (const { number, file } of cells) if (file !== D) fade(tl, number, 0.25, 0.3, EXAMPLE_START + 0.3);
  labels.forEach((label, file) => { if (file !== D) fade(tl, label, 0.25, 0.3, EXAMPLE_START + 0.3); });
  cells.forEach(({ number, file }, i) => {
    if (file === D && Math.floor((i % PER_FILE) / 3) !== 1) fade(tl, number, 0.25, 0.3, EXAMPLE_START + 0.7);
  });
  headIcons.forEach((icon, i) => { if (Math.floor(i / 3) !== 1) fade(tl, icon, 0.25, 0.3, EXAMPLE_START + 0.7); });

  // The pawn moves and the picker opens. Each choice has its own cell
  const moveAt = EXAMPLE_START + 1.1;
  fadeArrow(arrows[D][1], 0, 0.2, moveAt);
  const { x, y } = squareToWorld(RANK_8 + D);
  tl.to(pawn.position, { x, y }, moveAt);
  openPicker(tl, picker, moveAt + 0.8);
  [...PROMOTIONS].forEach((letter, i) => {
    const at = CHOICES_START + i * CHOICE_STEP;
    const column = PROMOTIONS.length + i;  // the second group, forward
    const { x, y, flash, number } = cells[D * PER_FILE + column];
    const { hover } = picker.choices.find((choice) => choice.letter === letter);
    fade(tl, hover, 1, 0.1, at);
    if (i < PROMOTIONS.length - 1) fade(tl, hover, 0, 0.1, at + CHOICE_STEP - 0.1);
    fade(tl, flash, 1, 0.15, at);
    swap(tl, number, text(String(FIRST + D * PER_FILE + column), 0.29, x, y, { color: COLORS.blackLetter.fill, weight: 600, z: 0.03 }), at);
  });

  // All indices together. The 72 cells of the table turn blue, and shrink to make room for the grid
  const table = [...group.children];
  const blueCells = cells.map(({ x, y, tile }) => {
    const mesh = add(createFlat(unitPlane, COLORS.added), x, y, 0.05);
    mesh.scale.copy(tile.scale);
    fade(tl, mesh, 1, 0.4, TOTAL_START);
    return mesh;
  });

  blueCells.forEach((mesh, i) => {
    const x = GRID.left + GRID.size - (PER_FILE - i % PER_FILE - 0.5) * GRID_CELL;
    const y = NOTE_Y - (Math.floor(i / PER_FILE) + 0.5) * GRID_CELL;
    tl.to(mesh.position, { x, y, duration: 0.7 }, TOTAL_START + 0.8);
    tl.to(mesh.scale, { x: GRID_CELL * 0.85, y: GRID_CELL * 0.85, duration: 0.7 }, TOTAL_START + 0.8);
  });

  // The 4096 moves of from_sq and to_sq come back, and the board goes back to the start position
  const gridAt = TOTAL_START + 1.6, addAt = gridAt + 1.7;
  for (const mesh of [...table, ...picker.meshes, pawn]) fade(tl, mesh, 0, 0.3, gridAt - 0.8);
  tl.set(pawn.position, squareToWorld(D2), gridAt + 0.15);
  resetPieces(tl, board, gridAt + 0.2);
  const centerX = GRID.left + GRID.size / 2, centerY = GRID.top - GRID.size / 2;
  const allMoves = add(createFlat(unitPlane, COLORS.highlight), centerX, centerY, 0.01);
  const lines = add(createGlyph(gridTexture()), centerX, centerY, 0.02);
  for (const mesh of [allMoves, lines]) mesh.scale.setScalar(GRID.size);
  const axes = [text("from_sq", 0.38, 1.75, centerY), text("to_sq", 0.38, centerX, GRID.top + 0.3)];
  axes[0].rotation.z = Math.PI / 2;
  const totalTitle = text("total moves", 0.6, 0, 0, { weight: 600 });
  placeText(totalTitle, PANEL.left, 3.6);
  fade(tl, totalTitle, 1, 0.4, gridAt + 0.1);
  fade(tl, allMoves, 0.85, 0.4, gridAt + 0.1);
  for (const mesh of [lines, ...axes]) fade(tl, mesh, 1, 0.4, gridAt + 0.1);

  // The blue cells go on where the grid ends: index 4096 is the next cell after 4095
  blueCells.forEach((mesh, i) => {
    const x = GRID.left + (i % 64 + 0.5) * GRID_CELL;
    const y = GRID.top - GRID.size - GRID.gap - (Math.floor(i / 64) + 0.5) * GRID_CELL;
    tl.to(mesh.position, { x, y, duration: 0.7 }, addAt + i * 0.015);
  });
  const css = (color) => `#${new THREE.Color(color).getHexString()}`;
  const totalNote = line(["4096", "+", "72", "= 4168 moves in total"], 0.42, NOTE_Y - 0.4, [css(COLORS.highlight), COLORS.text, css(COLORS.added), COLORS.text]);
  fade(tl, totalNote[0], 1, 0.3, gridAt + 0.4);
  for (const mesh of totalNote.slice(1, 3)) fade(tl, mesh, 1, 0.3, addAt + 1.2);
  fade(tl, totalNote[3], 1, 0.3, addAt + 2);

  world.promotionIndex = { group, pieces: victims.filter(Boolean), picker, arrows: arrows.flat().filter(Boolean) };
  hold(tl, 3);
  return tl;
}
