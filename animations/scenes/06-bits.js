// Scene 6: the four castling rights become four bits, and the bits become one integer.
// As in ml/encoding.py: bits = K | Q << 1 | k << 2 | q << 3, so K is the last binary digit.
//
// The examples are one line of play, checked with core/board.py and encode_board(). Each one
// ends with White to move: after White's move alone, bits would be counted from Black's side.
//
// Uses:  board (without knights, bishops and queens, see scene 5), meta, castling
// Adds:  bits  { group, marks }, marks of the last moves on the board. The scene ends on the last example, not on the start position.
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { playMove } from "../lib/board.js";
import { createFlat, createText, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { flyToSlot, PANEL } from "../lib/meta.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";
import { STRING_SPACING } from "./05-castling.js";

const RIGHTS = [..."KQkq"];  // bit 0 to bit 3

/** moves: [from, to, rights that are lost], one move of each side. */
const EXAMPLES = [
  { castling: "KQkq", moves: [] },                              // 1111 = 15
  { castling: "Kk", moves: [[0, 1, "Q"], [56, 57, "q"]] },      // 0101 = 5, the rooks a1 and a8 move
  { castling: "", moves: [[4, 3, "K"], [60, 59, "k"]] },        // 0000 = 0, the kings move
];
const bitsOf = (castling) => RIGHTS.reduce((sum, ch, bit) => sum + (castling.includes(ch) ? 1 << bit : 0), 0);

const COLUMN_STEP = 1.2;
const Y = { tile: 0.1, bit: -0.85, weight: -1.6, product: -2.5, note: -3.65 };
/** The highest bit is written first, so the columns read q k Q K. */
const columnX = (bit) => PANEL.left + 0.43 + (RIGHTS.length - 1 - bit) * COLUMN_STEP;
const RESULT_X = columnX(0) + 1.75;

// First example, step by step
const DIGITS_START = 1.4;
const WEIGHTS_START = 3.3;
const SUM_START = 4.9;
const RESULT_START = 6.3;
// The others: the moves, then the new digits, sum and result
const SECOND_START = 9, EXAMPLE_STEP = 7.6;

export function bitsScene(world) {
  const { board, meta, castling } = world;
  const { pieces } = board;

  const bits = world.bits = createBits();
  world.scene.add(bits.group);

  const tl = createTimeline();

  const resultToSlot = (i, at) =>
    flyToSlot(tl, meta, "bits", String(bitsOf(EXAMPLES[i].castling)), bits.results[i].position, at);

  // The row texts leave, and the letters line up at once: highest bit first
  fade(tl, castling.note, 0, 0.3, 0);
  RIGHTS.forEach((ch, bit) => {
    const { tile, letter, text } = castling.rows[ch];
    fade(tl, text, 0, 0.25, 0);
    for (const mesh of [tile, letter]) {
      tl.to(mesh.position, { x: columnX(bit), y: Y.tile, duration: 0.9 }, 0.15 + bit * 0.06);
    }
  });

  // Example 1. Every right is available, so every digit is 1
  fade(tl, bits.note, 1, 0.4, DIGITS_START - 0.2);
  bits.columns.forEach(({ tile, one, weight, product }, bit) => {
    fade(tl, tile, 1, 0.2, DIGITS_START + bit * 0.35);
    popIn(tl, one, DIGITS_START + bit * 0.35 + 0.05);
    // Each digit has its weight: 1, 2, 4, 8 from the right. The products are added up.
    popIn(tl, weight, WEIGHTS_START + bit * 0.3);
    fade(tl, product, 1, 0.2, SUM_START + bit * 0.25);
    tl.fromTo(product.position, { y: Y.weight }, { y: Y.product, duration: 0.5 }, SUM_START + bit * 0.25);
  });
  for (const mesh of bits.signs) fade(tl, mesh, 1, 0.3, SUM_START + 1);
  popIn(tl, bits.results[0], RESULT_START);
  resultToSlot(0, RESULT_START + 0.8);

  // Examples 2 and 3. Each side makes a move and loses a right, whose digit becomes 0
  bits.marks = [];
  EXAMPLES.slice(1).forEach(({ castling: rights, moves }, n) => {
    const i = n + 1;
    const start = SECOND_START + n * EXAMPLE_STEP;
    for (const mark of bits.marks) fade(tl, mark, 0, 0.3, start);
    bits.marks = [];

    moves.forEach(([from, to, lost], m) => {
      const at = start + 0.3 + m * 1.3;
      bits.marks.push(...playMove(tl, board, pieces[from], from, to, at));
      const { tile, letter, inString } = castling.rows[lost];
      fade(tl, inString, 0, 0.3, at + 0.75);
      for (const mesh of [tile, letter]) fade(tl, mesh, 0.25, 0.3, at + 0.75);
    });
    closeString(tl, castling, rights, start + 2.8);

    const recount = start + 3.4;
    for (const [, , lost] of moves) {
      const { one, zero, weight, product, noProduct } = bits.columns[RIGHTS.indexOf(lost)];
      swap(tl, one, zero, recount);
      fade(tl, weight, 0.3, 0.3, recount + 0.6);
      swap(tl, product, noProduct, recount + 0.8);
    }
    swap(tl, bits.results[i - 1], bits.results[i], recount + 1.4);
    resultToSlot(i, recount + 2.1);
  });

  hold(tl, 2);
  return tl;
}

/** Close the gaps that lost letters leave in castling = "KQkq". */
function closeString(tl, castling, rights, at) {
  const [, , quote] = castling.heading;
  const first = castling.rows.K.inString;
  let x = first.position.x - textWidth(first) / 2;
  for (const mesh of [...[...rights].map((ch) => castling.rows[ch].inString), quote]) {
    tl.to(mesh.position, { x: x + textWidth(mesh) / 2, duration: 0.4 }, at);
    x += textWidth(mesh) + STRING_SPACING;
  }
}

/**
 * Returns { group, note, columns, signs, results }. columns[bit] holds the digit (tile, one and
 * zero), its weight, and its product: weight times 1, or 0. results has one number per example.
 */
function createBits() {
  const group = new THREE.Group();
  const add = (mesh, x, y, z = LAYER.letters) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const strong = (text, size) => createText(text, { size, color: COLORS.text, weight: 600 });
  const muted = (text, size) => createText(text, { size, color: COLORS.mutedText });

  const columns = RIGHTS.map((_, bit) => {
    const x = columnX(bit);
    const tile = add(createFlat(unitPlane, COLORS.emptySlot), x, Y.bit, LAYER.squares);
    tile.scale.setScalar(0.86);
    return {
      tile,
      one: add(strong("1", 0.72), x, Y.bit),
      zero: add(strong("0", 0.72), x, Y.bit),
      weight: add(muted(`× ${1 << bit}`, 0.42), x, Y.weight),
      product: add(strong(String(1 << bit), 0.66), x, Y.product),
      noProduct: add(muted("0", 0.66), x, Y.product),
    };
  });

  const signs = [0, 1, 2].map((bit) => add(muted("+", 0.5), columnX(bit) - COLUMN_STEP / 2, Y.product));
  signs.push(add(muted("=", 0.5), (columnX(0) + RESULT_X) / 2, Y.product));

  const note = add(muted("1 = available,  0 = not available", 0.38), 0, 0);
  placeText(note, PANEL.left, Y.note);
  return {
    group, note, columns, signs,
    results: EXAMPLES.map(({ castling }) => add(strong(String(bitsOf(castling)), 0.66), RESULT_X, Y.product)),
  };
}
