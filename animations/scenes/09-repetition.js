// Scene 9: repetition is 1 when the same position was on the board before, otherwise 0.
// At the third time the game is a draw.
//
// Every position is kept as a small picture, like position_keys in core/board.py. Both knights go
// out and back, so the last position is the first one again: encode_board() gives [15, 64, 4, 1].
//
// Uses:  board, meta, halfmove
// Adds:  repetition  { group, marks }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { playMove, resetPieces } from "../lib/board.js";
import { canvasTexture, createFlat, createGlyph, unitPlane } from "../lib/shapes.js";
import { LEGEND_BOARD_X } from "../lib/legend.js";
import { changeSlot, DIMMED, flyToSlot, focusSlot, PANEL } from "../lib/meta.js";
import { createPanel } from "../lib/panel.js";
import { createTimeline, fade, hold, popIn, pulse } from "../lib/timeline.js";

const ROWS = [
  { value: 0, text: "New" },
  { value: 1, text: "Seen before" },
];
/** piece: the square where it stands at the start of the game, a1 = 0. */
const MOVES = [
  { piece: 6, from: 6, to: 21 },    // Nf3
  { piece: 62, from: 62, to: 45 },  // Nf6
  { piece: 6, from: 21, to: 6 },    // Ng1
  { piece: 62, from: 45, to: 62 },  // Ng8, the start position again
];

// One picture for the start and one per move, in rows of three. The draw note takes the sixth place
const PICTURE = { size: 1.7, step: 1.87, top: -1.28, columns: 3, frame: 0.12 };
const ROW_STEP = 3.25;  // the two rules stand side by side, which leaves room for the pictures
const PANEL_START = 1.4;
const MOVES_START = 5, MOVE_STEP = 2;
const MATCH_START = MOVES_START + MOVES.length * MOVE_STEP;

const picturePlace = (i) => ({
  x: PANEL.left + PICTURE.size / 2 + (i % PICTURE.columns) * PICTURE.step,
  y: PICTURE.top - Math.floor(i / PICTURE.columns) * PICTURE.step,
});

export function repetitionScene(world) {
  const { board, meta, halfmove } = world;
  const { pieces } = board;

  const repetition = world.repetition = createPanel("repetition", ROWS);
  world.scene.add(repetition.group);
  const drawNote = repetition.addText("3rd time = draw", 0.42, picturePlace(5).x - PICTURE.size / 2, picturePlace(5).y);
  repetition.marks = [];

  const tl = createTimeline();
  const [newRow, seenRow] = repetition.rows;
  for (const mesh of Object.values(seenRow)) {
    mesh.position.x += ROW_STEP;
    mesh.position.y = newRow.tile.position.y;
  }
  const showRow = ({ tile, number, text }, at) => {
    fade(tl, tile, 1, 0.3, at);
    fade(tl, text, 1, 0.3, at);
    popIn(tl, number, at + 0.1);
  };

  /** The board is copied to picture i. squareOf: where each piece stands, by its first square. */
  const takePicture = (i, squareOf, at) => {
    const picture = createPicture(board, squareOf);
    picture.position.set(LEGEND_BOARD_X, 0, LAYER.flying);
    picture.scale.setScalar(8);
    repetition.group.add(picture);
    tl.set(picture.material, { opacity: 1 }, at);
    tl.to(picture.position, { ...picturePlace(i), duration: 0.8 }, at);
    tl.to(picture.scale, { x: PICTURE.size, y: PICTURE.size, duration: 0.8 }, at);
    return picture;
  };

  // The half-move panel leaves, and the board goes back to the start position with halfmove = 0
  for (const mesh of [...halfmove.group.children, ...halfmove.marks]) fade(tl, mesh, 0, 0.4, 0);
  resetPieces(tl, board, 0.2);
  changeSlot(tl, meta, "halfmove", "0", 0.5);

  // The start position is new: 0
  focusSlot(tl, meta, "repetition", PANEL_START);
  fade(tl, repetition.heading, 1, 0.4, PANEL_START + 0.3);
  const squareOf = pieces.map((piece, sq) => sq);
  takePicture(0, squareOf, PANEL_START + 0.6);
  showRow(newRow, PANEL_START + 1.5);
  flyToSlot(tl, meta, "repetition", "0", newRow.tile.position, PANEL_START + 2.2);

  MOVES.forEach(({ piece, from, to }, i) => {
    const at = MOVES_START + i * MOVE_STEP;
    for (const mark of repetition.marks) fade(tl, mark, 0, 0.3, at);
    repetition.marks = playMove(tl, board, pieces[piece], from, to, at);
    changeSlot(tl, meta, "halfmove", String(i + 1), at + 0.6, DIMMED);
    squareOf[piece] = to;
    takePicture(i + 1, squareOf, at + 0.8);
    // Another new position: the rule lights up again, and the slot stays 0
    if (i < MOVES.length - 1) pulse(tl, newRow.number, at + 1.5);
  });

  // The last position is the same as the first: 1
  for (const mark of repetition.marks) fade(tl, mark, 0, 0.3, MATCH_START);
  for (const i of [0, MOVES.length]) {
    const frame = createFlat(unitPlane, COLORS.highlight);
    const { x, y } = picturePlace(i);
    frame.position.set(x, y, LAYER.squares);
    frame.scale.setScalar(PICTURE.size + PICTURE.frame);
    repetition.group.add(frame);
    fade(tl, frame, 1, 0.25, MATCH_START);
  }
  showRow(seenRow, MATCH_START + 0.7);
  flyToSlot(tl, meta, "repetition", "1", seenRow.tile.position, MATCH_START + 1.4);
  fade(tl, drawNote, 1, 0.4, MATCH_START + 2.7);

  hold(tl, 2.5);
  return tl;
}

/** The whole board as one picture, one unit wide. Pieces away from their first square stand on yellow. */
function createPicture(board, squareOf) {
  const cell = 96, padding = 2;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 8 * cell;
  const ctx = canvas.getContext("2d");
  const corner = (sq) => [(sq % 8) * cell, (7 - Math.floor(sq / 8)) * cell];
  const fillSquare = (sq, color) => {
    ctx.fillStyle = `#${color.getHexString()}`;
    ctx.fillRect(...corner(sq), cell, cell);
  };
  board.squares.forEach((square, sq) => fillSquare(sq, square.material.color));
  ctx.imageSmoothingQuality = "high";
  board.pieces.forEach((piece, i) => {
    if (!piece) return;
    if (squareOf[i] !== i) fillSquare(squareOf[i], new THREE.Color(COLORS.highlight));
    const [x, y] = corner(squareOf[i]);
    ctx.drawImage(piece.material.map.image, x + padding, y + padding, cell - 2 * padding, cell - 2 * padding);
  });
  return createGlyph(canvasTexture(canvas));
}
