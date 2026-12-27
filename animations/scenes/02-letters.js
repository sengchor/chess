// Scene 2: every piece gets a letter, PNBRQK for White and pnbrqk for Black.
//
// Uses:  board
// Adds:  legend   see lib/legend.js
//        letters  letter mesh on each of the 64 squares, or null
import { PIECE_TYPES } from "../lib/config.js";
import { squaresWith, squareToWorld } from "../lib/board.js";
import { createGlyph, letterTextures } from "../lib/shapes.js";
import { createLegend, flyToBoard, LEGEND_BOARD_X } from "../lib/legend.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const LEGEND_START = 2.2, LEGEND_STEP = 0.75;
const REPLACE_START = LEGEND_START + PIECE_TYPES.length * LEGEND_STEP + 1.4, REPLACE_STEP = 0.95;

export function lettersScene(world) {
  const { board } = world;
  const { pieces } = board;

  const legend = world.legend = createLegend();
  world.scene.add(legend.group);

  const letters = world.letters = pieces.map((piece) => {
    if (!piece) return null;
    const letter = createGlyph(letterTextures[piece.userData.letter]);
    board.root.add(letter);
    return letter;
  });

  const tl = createTimeline();

  // The board makes room for the legend
  tl.to(board.root.position, { x: LEGEND_BOARD_X, duration: 1, ease: "power3.inOut" }, 1);
  for (const mesh of [...legend.titles, ...legend.notes]) fade(tl, mesh, 1, 0.4, 1.7);

  // One piece of each type flies out of the board and gets its letter
  PIECE_TYPES.forEach((type, i) => {
    const at = LEGEND_START + i * LEGEND_STEP;
    for (const ch of [type, type.toLowerCase()]) {
      const { pieceTile, piece, arrow, letterTile, letter } = legend.entries[ch];
      const from = squareToWorld(nearestSquare(pieces, ch));
      fade(tl, pieceTile, 1, 0.3, at);
      tl.set(piece.material, { opacity: 1 }, at);
      tl.fromTo(piece.position,
        { x: from.x + LEGEND_BOARD_X, y: from.y },
        { x: piece.position.x, y: piece.position.y, duration: 0.7, immediateRender: false }, at);
      fade(tl, arrow, 1, 0.25, at + 0.6);
      fade(tl, letterTile, 1, 0.25, at + 0.75);
      popIn(tl, letter, at + 0.8);
    }
  });

  // The letters fly to the board and replace the pieces, one type at a time
  PIECE_TYPES.forEach((type, i) => {
    const at = REPLACE_START + i * REPLACE_STEP;
    for (const ch of [type, type.toLowerCase()]) {
      const source = legend.entries[ch].letter;
      flyToBoard(tl, { ch, source, pieces, oldMeshes: pieces, newMeshes: letters, at });
    }
  });

  hold(tl, 1);
  return tl;
}

/** The square with this piece that is nearest to the legend, on the right of the board. */
function nearestSquare(pieces, ch) {
  return squaresWith(pieces, ch).reduce((best, sq) => (sq % 8 > best % 8 ? sq : best));
}
