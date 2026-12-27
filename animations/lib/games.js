// Short games that are played on the board, with the result badges of the game on the kings.
// They are checked with core/board.py.
import * as THREE from "three";
import { COLORS, LAYER, START_PLACEMENT } from "./config.js";
import { createMark, parsePlacement, playMove, squareToWorld } from "./board.js";
import { createFlat } from "./shapes.js";
import { fade } from "./timeline.js";

export const E1 = 4, E8 = 60;  // the kings do not move in these games
/** Moves are { piece, from, to, captured }, pieces by the square where they start, a1 = 0. */
export const SCHOLARS_MATE = [
  { piece: 12, from: 12, to: 28 },  // e4
  { piece: 52, from: 52, to: 36 },  // e5
  { piece: 5, from: 5, to: 26 },    // Bc4
  { piece: 57, from: 57, to: 42 },  // Nc6
  { piece: 3, from: 3, to: 39 },    // Qh5
  { piece: 62, from: 62, to: 45 },  // Nf6
  { piece: 3, from: 39, to: 53, captured: 53 },  // Qxf7#
];
export const FOOLS_MATE = [
  { piece: 13, from: 13, to: 21 },  // f3
  { piece: 52, from: 52, to: 36 },  // e5
  { piece: 14, from: 14, to: 30 },  // g4
  { piece: 59, from: 59, to: 31 },  // Qh4#
];
/** A real game of the Lichess file of 2016-02 that prepare_data.py accepts: 40 half-moves. */
export const LICHESS_GAME =
  "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 a4c6 d7c6 " +
  "e1g1 f8d6 d2d4 d8e7 h2h3 c8d7 c2c4 c6c5 d4e5 d6e5 " +
  "f3e5 e7e5 b1c3 e8c8 d1b3 f6e4 f1e1 f7f5 f2f3 e5g3 " +
  "c1e3 e4c3 b2c3 f5f4 e3c5 d7h3 e1e2 h8e8 c5f2 g3g2";

/** The number of games in the Lichess file of 2016-02, counted. */
export const FILE_GAMES = 5015361;

/** The position before each move, as encode_games() stores them: [{ letters, marks }]. */
export function positionsBeforeMoves(moves) {
  const letters = parsePlacement(START_PLACEMENT);
  const square = (name) => "abcdefgh".indexOf(name[0]) + (Number(name[1]) - 1) * 8;
  let marks = [];  // the squares of the last move
  return moves.split(" ").map((move) => {
    const position = { letters: [...letters], marks };
    const from = square(move.slice(0, 2)), to = square(move.slice(2, 4));
    const piece = letters[from], side = piece === piece.toUpperCase() ? 1 : -1;
    const type = piece.toUpperCase(), steps = to - from;
    if (type === "K" && Math.abs(steps) === 2) {  // castling moves the rook too
      const rook = steps > 0 ? to + 1 : to - 2;
      letters[(from + to) / 2] = letters[rook];
      letters[rook] = null;
    }
    if (type === "P" && steps % 8 && !letters[to]) letters[to - 8 * side] = null;  // en passant
    const promoted = move[4] && (side > 0 ? move[4].toUpperCase() : move[4]);
    letters[to] = promoted || piece;
    letters[from] = null;
    marks = [from, to];
    return position;
  });
}

export const BADGE_COLORS = { win: 0x85b75b, lose: 0xd73232, draw: 0xffd700 };  // gui/constants.py

/** Plays moves and shows results. It remembers the marks and badges on the board, to remove them later. */
export function createGame(board) {
  let marks = [], badges = [];
  return {
    play(tl, { piece, from, to, captured }, at) {
      for (const mark of marks) fade(tl, mark, 0, 0.3, at);
      marks = playMove(tl, board, board.pieces[piece], from, to, at);
      if (captured === undefined) return;
      const mark = createMark(board, to, COLORS.capture);  // appears as the piece disappears
      fade(tl, board.pieces[captured], 0, 0.2, at + 0.5);
      fade(tl, mark, 0.75, 0.2, at + 0.5);
      marks.push(mark);
    },
    /** names: "win", "lose" or "draw" for White and for Black. */
    showBadges(tl, names, at) {
      badges = [E1, E8].flatMap((sq, i) => createBadge(board, sq, BADGE_COLORS[names[i]]));
      for (const mesh of badges) fade(tl, mesh, 1, 0.25, at);
    },
    clear(tl, at) {
      for (const mesh of [...marks, ...badges]) fade(tl, mesh, 0, 0.3, at);
      marks = [];
      badges = [];
    },
  };
}

/** A badge as in _draw_result_badges() of gui/renderer.py. Returns its two meshes. */
export function createBadge(board, sq, color) {
  const radius = 1 / 6.5, border = 1 / 80;
  const { x, y } = squareToWorld(sq);
  const offset = 0.5 - radius - border;
  return [[radius + border, 0xffffff], [radius, color]].map(([size, fill], i) => {
    const mesh = createFlat(new THREE.CircleGeometry(size, 48), fill);
    mesh.position.set(x + offset, y + offset, LAYER.letters + i * 0.01);
    board.root.add(mesh);
    return mesh;
  });
}
