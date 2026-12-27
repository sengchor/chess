// Scene 8: halfmove counts the moves since the last pawn move or capture. Each move of one side
// is one half-move. At 100 the game is a draw, the 50-move rule.
//
// The values are checked with core/board.py and encode_board(). bits stays 15 and ep stays 64.
//
// Uses:  board, meta, ep
// Adds:  halfmove  { group, marks }
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, playMove, resetPieces } from "../lib/board.js";
import { createText } from "../lib/shapes.js";
import { changeSlot, flyToSlot, focusSlot, PANEL } from "../lib/meta.js";
import { createPanel } from "../lib/panel.js";
import { createTimeline, fade, hold, popIn, pulse } from "../lib/timeline.js";

const ROWS = [
  { value: "+1", text: "Piece moves" },
  { value: 0, text: "Pawn moves" },
  { value: 0, text: "Capture" },
];
const [PIECE, PAWN, CAPTURE] = [0, 1, 2];

/** piece: the square where it stands at the start of the game, a1 = 0. */
const MOVES = [
  { piece: 6, from: 6, to: 21, rule: PIECE },     // Nf3   1
  { piece: 57, from: 57, to: 42, rule: PIECE },   // Nc6   2
  { piece: 1, from: 1, to: 18, rule: PIECE },     // Nc3   3
  { piece: 52, from: 52, to: 36, rule: PAWN },    // e5    0
  { piece: 1, from: 18, to: 35, rule: PIECE },    // Nd5   1
  { piece: 62, from: 62, to: 45, rule: PIECE },   // Nf6   2
  { piece: 6, from: 21, to: 36, rule: CAPTURE, captured: 52 },  // Nxe5  0
];

const COUNTER_START = 1.4;
const MOVES_START = 3.4, MOVE_STEP = 2.3;
const DRAW_START = MOVES_START + MOVES.length * MOVE_STEP + 0.4;

export function halfmoveScene(world) {
  const { board, meta, ep } = world;
  const { pieces } = board;

  const halfmove = world.halfmove = createPanel("half-move clock", ROWS);
  world.scene.add(halfmove.group);
  const sideNote = halfmove.addText("1 half-move = one side moves", 0.42, PANEL.left, -3.05);
  const drawNote = halfmove.addText("100 = draw", 0.42, PANEL.left, -3.6);
  halfmove.marks = [];

  const tl = createTimeline();

  // The en passant panel leaves, and the board goes back to the start position
  for (const mesh of [...ep.group.children, ...ep.indices, ...ep.marks]) fade(tl, mesh, 0, 0.4, 0);
  resetPieces(tl, board, 0.2);

  // The counter starts at 0
  focusSlot(tl, meta, "halfmove", COUNTER_START);
  fade(tl, halfmove.heading, 1, 0.4, COUNTER_START + 0.3);
  changeSlot(tl, meta, "halfmove", "0", COUNTER_START + 0.5);
  fade(tl, sideNote, 1, 0.4, COUNTER_START + 0.9);

  let count = 0;
  const shownRows = new Set();
  MOVES.forEach(({ piece, from, to, rule, captured }, i) => {
    const at = MOVES_START + i * MOVE_STEP;
    for (const mark of halfmove.marks) fade(tl, mark, 0, 0.3, at);
    halfmove.marks = playMove(tl, board, pieces[piece], from, to, at);
    if (captured !== undefined) {
      const mark = createMark(board, to, COLORS.capture);  // appears as the pawn disappears
      fade(tl, pieces[captured], 0, 0.25, at + 0.5);
      fade(tl, mark, 0.75, 0.25, at + 0.5);
      halfmove.marks.push(mark);
    }

    // The rule for this move appears, or lights up again
    const { tile, number, text } = halfmove.rows[rule];
    if (shownRows.has(rule)) {
      pulse(tl, number, at + 0.8);
    } else {
      fade(tl, tile, 1, 0.3, at + 0.7);
      fade(tl, text, 1, 0.3, at + 0.7);
      popIn(tl, number, at + 0.8);
      shownRows.add(rule);
    }

    // It changes the counter: add 1, or start again from 0
    if (rule === PIECE) {
      count += 1;
      flyPlusOne(tl, meta, tile.position, at + 1.2);
      changeSlot(tl, meta, "halfmove", String(count), at + 1.85);
    } else {
      count = 0;
      flyToSlot(tl, meta, "halfmove", "0", tile.position, at + 1.2);
    }
  });

  fade(tl, drawNote, 1, 0.4, DRAW_START);
  hold(tl, 2.5);
  return tl;
}

/** "+1" flies into the halfmove slot and disappears in the number there. */
function flyPlusOne(tl, meta, from, at) {
  const { x, y } = meta.slots.halfmove.tile.position;
  const mesh = createText("+1", { size: 0.62, color: "#ffffff", weight: 600 });
  mesh.position.set(from.x, from.y, LAYER.flying);
  meta.group.add(mesh);
  tl.set(mesh.material, { opacity: 1 }, at);
  tl.to(mesh.position, { x, y, duration: 0.8 }, at);
  fade(tl, mesh, 0, 0.2, at + 0.55);
}
