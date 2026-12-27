// Scene 7: ep is the index of the square where White can capture en passant, or 64 for none.
//
// The board starts again from the full set, where bits is 15. Only pawns move here, so it stays 15.
// The values are checked with core/board.py and encode_board(). In the last example Board.ep_square is 40 (a6), but encode_state() writes
// 64, because no White pawn can capture there.
//
// Uses:  board, meta, castling, bits
// Adds:  ep  { group, indices, marks }, indices are the square numbers on the board
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, playMove, resetPieces, squareToWorld } from "../lib/board.js";
import { createFlat, createText, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { LEGEND_BOARD_X } from "../lib/legend.js";
import { changeSlot, flyToSlot, focusSlot, PANEL } from "../lib/meta.js";
import { createPanel, TILE } from "../lib/panel.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

// Squares, a1 = 0
const A2 = 8, E2 = 12, H2 = 15, A3 = 16, H3 = 23, A5 = 32, D5 = 35, E5 = 36, D6 = 43, H6 = 47, A7 = 48, D7 = 51, H7 = 55;
const NO_EP = 64;

const ROWS = [
  { value: D6, text: "White can capture on d6" },
  { value: NO_EP, text: "No pawn moved two squares" },
  { value: NO_EP, text: "No White pawn can capture" },
];
const NOTE_Y = -3.6;
const INDEX_OPACITY = 0.5;
const OFF_BOARD = { x: LEGEND_BOARD_X + 4.37, y: 3.5, size: 0.76 };  // beside h8, where square 64 would be

const EP_START = 1.7;
const CAPTURE_START = 4.5, NUMBER_START = 8.9, SECOND_START = 13.7, THIRD_START = 22.8;
const COUNT_STEP = 0.03;

export function enPassantScene(world) {
  const { board, meta, castling, bits } = world;
  const { pieces } = board;

  const ep = world.ep = createPanel("en passant square", ROWS);
  // One line in two parts, which appear one after the other
  const squaresNote = ep.addText("0–63 = square,", 0.42, PANEL.left, NOTE_Y);
  const noneNote = ep.addText("64 = none", 0.42, PANEL.left + textWidth(squaresNote) + 0.12, NOTE_Y);
  world.scene.add(ep.group);
  ep.indices = createIndices(board);
  ep.marks = [];
  const hint = createFlat(new THREE.CircleGeometry(1 / 6, 48), COLORS.hint);
  squareToWorld(D6, hint.position).z = LAYER.pieces - 0.01;
  board.root.add(hint);

  const tl = createTimeline();
  const play = (piece, from, to, at) => ep.marks.push(...playMove(tl, board, piece, from, to, at));
  const clearMarks = (at) => {
    for (const mark of ep.marks) fade(tl, mark, 0, 0.3, at);
    ep.marks = [];
  };
  const showRow = (i, at) => {
    fade(tl, ep.rows[i].tile, 1, 0.3, at);
    fade(tl, ep.rows[i].text, 1, 0.3, at);
  };
  const rowToSlot = (i, at) => flyToSlot(tl, meta, "ep", String(ROWS[i].value), ep.rows[i].tile.position, at);

  /** The number of row i appears at { x, y } on a dark tile, and later flies to its row at full size. */
  const bringNumber = (i, { x, y, size = 1 }, popAt, flyAt) => {
    const { tile, number } = ep.rows[i];
    const carrier = createFlat(unitPlane, COLORS.emptySlot);
    carrier.scale.setScalar(TILE);
    carrier.position.z = LAYER.letters;
    ep.group.add(carrier);
    for (const mesh of [carrier, number]) {
      const fullSize = { x: mesh.scale.x, y: mesh.scale.y };
      mesh.scale.multiplyScalar(size);
      if (size !== 1) tl.to(mesh.scale, { ...fullSize, duration: 0.8 }, flyAt);
      mesh.position.set(x, y, mesh.position.z);
      tl.to(mesh.position, { x: tile.position.x, y: tile.position.y, duration: 0.8 }, flyAt);
    }
    fade(tl, carrier, 1, 0.15, popAt);
    popIn(tl, number, popAt);
  };

  // The castling panel leaves, and the board goes back to the start position with bits = 15
  for (const mesh of [...castling.group.children, ...bits.group.children, ...bits.marks]) fade(tl, mesh, 0, 0.4, 0);
  resetPieces(tl, board, 0.2);
  changeSlot(tl, meta, "bits", "15", 0.5);

  // Every square shows its number, and the White e-pawn appears on e5
  focusSlot(tl, meta, "ep", EP_START);
  fade(tl, ep.heading, 1, 0.4, EP_START + 0.3);
  ep.indices.forEach((mesh, sq) => {
    fade(tl, mesh, INDEX_OPACITY, 0.3, EP_START + 0.3 + (sq % 8 + Math.floor(sq / 8)) * 0.05);
  });
  const whitePawn = pieces[E2], blackPawn = pieces[D7];
  fade(tl, whitePawn, 0, 0.25, EP_START + 0.8);
  tl.set(whitePawn.position, { y: squareToWorld(E5).y }, EP_START + 1.1);
  fade(tl, whitePawn, 1, 0.25, EP_START + 1.15);

  // Example 1. Black's pawn passes d6, so White can capture it there. Show it and take it back
  play(blackPawn, D7, D5, CAPTURE_START - 0.7);
  fade(tl, hint, 0.35, 0.3, CAPTURE_START + 0.4);
  showRow(0, CAPTURE_START + 0.6);
  const d6 = squareToWorld(D6), e5 = squareToWorld(E5);
  const captured = createMark(board, D5, COLORS.capture);
  fade(tl, hint, 0, 0.15, CAPTURE_START + 1.7);
  tl.to(whitePawn.position, { x: d6.x, y: d6.y }, CAPTURE_START + 1.7);
  fade(tl, blackPawn, 0, 0.25, CAPTURE_START + 2.1);  // the red mark appears as the pawn disappears
  fade(tl, captured, 0.75, 0.25, CAPTURE_START + 2.1);
  for (const mark of ep.marks) fade(tl, mark, 0, 0.25, CAPTURE_START + 2.1);
  tl.to(whitePawn.position, { x: e5.x, y: e5.y }, CAPTURE_START + 3.3);
  fade(tl, blackPawn, 1, 0.25, CAPTURE_START + 3.4);
  fade(tl, captured, 0, 0.25, CAPTURE_START + 3.4);
  for (const mark of ep.marks) fade(tl, mark, 0.6, 0.25, CAPTURE_START + 3.4);

  // ep is the number of that square
  fade(tl, ep.indices[D6], 0, 0.2, NUMBER_START);
  bringNumber(0, { x: d6.x + LEGEND_BOARD_X, y: d6.y }, NUMBER_START, NUMBER_START + 1.7);
  fade(tl, ep.indices[D6], INDEX_OPACITY, 0.3, NUMBER_START + 1.9);
  rowToSlot(0, NUMBER_START + 2.8);

  // Example 2. White does not capture, and Black's next pawn move is only one square
  clearMarks(SECOND_START);
  play(pieces[H2], H2, H3, SECOND_START + 0.2);
  clearMarks(SECOND_START + 1.3);
  play(pieces[H7], H7, H6, SECOND_START + 1.3);
  showRow(1, SECOND_START + 2.3);

  // Why 64: count all squares, 0 to 63. The next number is the first one that is not on the board
  const countStart = SECOND_START + 3, countEnd = countStart + 64 * COUNT_STEP;
  clearMarks(countStart - 0.2);
  fade(tl, squaresNote, 1, 0.4, countStart);
  board.squares.forEach((_, sq) => {
    const flash = createMark(board, sq, COLORS.emptySlot);
    fade(tl, flash, 0.6, 0.08, countStart + sq * COUNT_STEP);
    fade(tl, flash, 0, 0.45, countStart + sq * COUNT_STEP + 0.1);
  });
  bringNumber(1, OFF_BOARD, countEnd + 0.1, countEnd + 1.5);
  fade(tl, noneNote, 1, 0.4, countEnd + 0.3);
  rowToSlot(1, countEnd + 2.5);

  // Example 3. A two-square move, but there is no White pawn next to it
  clearMarks(THIRD_START);
  play(pieces[A2], A2, A3, THIRD_START + 0.2);
  clearMarks(THIRD_START + 1.3);
  play(pieces[A7], A7, A5, THIRD_START + 1.3);
  showRow(2, THIRD_START + 2.3);
  popIn(tl, ep.rows[2].number, THIRD_START + 2.8);
  rowToSlot(2, THIRD_START + 3.6);

  hold(tl, 2.2);
  return tl;
}

/** The number of every square, small in its top left corner. */
function createIndices(board) {
  return board.squares.map((_, sq) => {
    const mesh = createText(String(sq), { size: 0.27, color: COLORS.blackLetter.fill, weight: 600 });
    const { x, y } = squareToWorld(sq);
    placeText(mesh, x - 0.45, y + 0.36);
    mesh.position.z = LAYER.pieces - 0.02;
    board.root.add(mesh);
    return mesh;
  });
}
