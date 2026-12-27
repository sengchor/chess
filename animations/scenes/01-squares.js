// Scene 1: a square has a name, file a-h and rank 1-8, and an index from 0 to 63.
// The index is the one of core/board.py: a1 = 0, b1 = 1, ... h8 = 63.
//
// Uses:  board. The pieces are hidden here and appear at the end
// Adds:  nothing, everything else leaves at the end
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, squareToWorld } from "../lib/board.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const FILES = "abcdefgh", RANKS = "12345678";
const LABEL_EDGE = 4.3;  // distance of the labels from the centre of the board

const FILES_START = 0.8, RANKS_START = 2.5, LABEL_STEP = 0.15;
const FIRST_RANK_STEP = 0.18, SQUARE_STEP = 0.05;
/** Seconds until a fill reaches a square: the first rank slowly, then a short pause and the rest. */
const fillTime = (sq) => sq < 8 ? sq * FIRST_RANK_STEP : 8 * FIRST_RANK_STEP + 0.3 + (sq - 8) * SQUARE_STEP;
const NAMES_START = 4.2;
const CLEAR_START = NAMES_START + fillTime(63) + 1.5;
const INDEX_START = CLEAR_START + 0.7;
const END_START = INDEX_START + fillTime(63) + 2.2;

const squareName = (sq) => FILES[sq % 8] + RANKS[Math.floor(sq / 8)];

export function squaresScene(world) {
  const { board } = world;
  for (const piece of board.pieces) if (piece) piece.material.opacity = 0;

  const group = new THREE.Group();
  board.root.add(group);
  const add = (mesh, x, y, z) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const label = (text, x, y) => add(createText(text, { size: 0.5, color: COLORS.text, weight: 600 }), x, y, 0);
  const caption = (text, x, y) => add(createText(text, { size: 0.36, color: COLORS.mutedText }), x, y, 0);
  /** Yellow band over a whole file or rank. */
  const band = (isFile, i) => {
    const mesh = add(createFlat(unitPlane, COLORS.highlight), isFile ? i - 3.5 : 0, isFile ? 0 : i - 3.5, 0.03);
    mesh.scale.set(isFile ? 1 : 8, isFile ? 8 : 1, 1);
    return mesh;
  };

  const tl = createTimeline();
  /** Writes a text on every square, along each rank and up the board. Returns the texts. */
  const fillBoard = (textOf, start) => Array.from({ length: 64 }, (_, sq) => {
    const at = start + fillTime(sq);
    const { x, y } = squareToWorld(sq);
    const text = createText(textOf(sq), { size: 0.56, color: COLORS.blackLetter.fill, weight: 600 });
    fade(tl, add(text, x, y, LAYER.pieces), 0.8, 0.12, at);
    const flash = createMark(board, sq);
    fade(tl, flash, 0.7, 0.08, at);
    fade(tl, flash, 0, 0.4, at + 0.12);
    return text;
  });

  // The files a to h, then the ranks 1 to 8. Each label lights up its squares
  for (const [isFile, texts, start] of [[true, FILES, FILES_START], [false, RANKS, RANKS_START]]) {
    fade(tl, isFile ? caption("file", 4.55, -LABEL_EDGE) : caption("rank", -LABEL_EDGE, 4.3), 1, 0.3, start);
    [...texts].forEach((text, i) => {
      const at = start + i * LABEL_STEP;
      popIn(tl, isFile ? label(text, i - 3.5, -LABEL_EDGE) : label(text, -LABEL_EDGE, i - 3.5), at);
      const mesh = band(isFile, i);
      fade(tl, mesh, 0.6, 0.1, at);
      fade(tl, mesh, 0, 0.35, at + 0.12);
    });
  }

  // File and rank together are the name of a square: a1, b1, ... h8
  fillBoard(squareName, NAMES_START);

  // Labels and names leave, so that the index starts on a clean board
  for (const mesh of group.children) fade(tl, mesh, 0, 0.4, CLEAR_START);

  // The index counts the squares from 0 to 63
  const numbers = fillBoard(String, INDEX_START);

  // The numbers leave, and the pieces appear for the next scene
  for (const mesh of numbers) fade(tl, mesh, 0, 0.4, END_START);
  for (const piece of board.pieces) if (piece) fade(tl, piece, 1, 0.5, END_START + 0.3);

  hold(tl, 0.2);
  return tl;
}
