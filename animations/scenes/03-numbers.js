// Scene 3: encode_state() turns every letter into a number, 1-6 and 7-12, and empty squares into 0.
//
// Uses:  board, legend, letters
// Adds:  codes  number mesh on each of the 64 squares
import { LAYER, PIECE_LETTERS, PIECE_TYPES, pieceCode, ZERO_OPACITY } from "../lib/config.js";
import { squareToWorld } from "../lib/board.js";
import { codeTextures, createGlyph } from "../lib/shapes.js";
import { flyToBoard } from "../lib/legend.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const COUNT_START = 1.3, COUNT_STEP = 0.2;
const REPLACE_START = COUNT_START + PIECE_LETTERS.length * COUNT_STEP + 1, REPLACE_STEP = 0.75;
const ZEROS_START = REPLACE_START + PIECE_TYPES.length * REPLACE_STEP + 0.4;

export function numbersScene(world) {
  const { board, legend, letters } = world;
  const { pieces } = board;

  const codes = world.codes = pieces.map((piece, sq) => {
    const code = createGlyph(codeTextures[piece ? pieceCode(piece.userData.letter) : 0]);
    squareToWorld(sq, code.position).z = LAYER.letters;
    board.root.add(code);
    return code;
  });

  const tl = createTimeline();

  // In the legend, the letters take the place of the pieces and get their numbers, counted 1 to 12
  for (const mesh of legend.notes) fade(tl, mesh, 0, 0.3, 0);
  for (const mesh of legend.codeNotes) fade(tl, mesh, 1, 0.3, 0.3);
  [...PIECE_LETTERS].forEach((ch, i) => {
    const { pieceTile, piece, letterTile, letter, codeTile, code } = legend.entries[ch];
    const slide = (i % PIECE_TYPES.length) * 0.06;
    fade(tl, piece, 0, 0.3, slide);
    for (const mesh of [letterTile, letter]) {
      tl.to(mesh.position, { x: pieceTile.position.x, duration: 0.7 }, slide);
    }
    const count = COUNT_START + i * COUNT_STEP;
    fade(tl, codeTile, 1, 0.2, count - 0.1);
    popIn(tl, code, count);
  });

  // The numbers fly to the board and replace the letters, one type at a time
  PIECE_TYPES.forEach((type, i) => {
    const at = REPLACE_START + i * REPLACE_STEP;
    for (const ch of [type, type.toLowerCase()]) {
      const source = legend.entries[ch].code;
      flyToBoard(tl, { ch, source, pieces, oldMeshes: letters, newMeshes: codes, at });
    }
  });

  // The empty squares become 0, in a wave from the top left
  codes.forEach((code, sq) => {
    const file = sq % 8, rank = Math.floor(sq / 8);
    if (!pieces[sq]) fade(tl, code, ZERO_OPACITY, 0.3, ZEROS_START + (file + 7 - rank) * 0.05);
  });

  hold(tl, 0.9);
  return tl;
}
