// Scene 5: meta = [bits, ep, halfmove, repetition]. It starts with the castling rights behind
// bits: the string "KQkq" of core/board.py, one letter per castling move that is still possible.
//
// Uses:  board, codes, codesArray
// Adds:  meta      see lib/meta.js
//        castling  { group, rows, heading, note }, with rows keyed by letter: { tile, letter, text, inString }
// Hides: the knights, bishops and queens, which stay hidden at the end
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, squareToWorld } from "../lib/board.js";
import { createFlat, createGlyph, createText, letterTextures, placeText, unitPlane } from "../lib/shapes.js";
import { LEGEND_BOARD_X } from "../lib/legend.js";
import { createMeta, focusSlot, PANEL } from "../lib/meta.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

export const STRING_SPACING = 0.02;  // between the letters of "KQkq"

// from and to squares of the king and the rook, a1 = 0
const CASTLING = [
  { letter: "K", text: "White, king side", king: [4, 6], rook: [7, 5] },
  { letter: "Q", text: "White, queen side", king: [4, 2], rook: [0, 3] },
  { letter: "k", text: "Black, king side", king: [60, 62], rook: [63, 61] },
  { letter: "q", text: "Black, queen side", king: [60, 58], rook: [56, 59] },
];

const META_START = 1.5;
const FOCUS_START = 2.9;
const ROWS_START = 4.2, ROW_STEP = 3;
const END_START = ROWS_START + CASTLING.length * ROW_STEP + 0.2;

export function castlingScene(world) {
  const { board, codes, codesArray } = world;
  const { pieces } = board;

  const meta = world.meta = createMeta();
  const castling = world.castling = createCastlingRights();
  world.scene.add(meta.group, castling.group);

  const tl = createTimeline();

  // The codes array leaves, and the board shows its pieces again
  for (const mesh of [...codesArray.labels, ...codesArray.slots]) fade(tl, mesh, 0, 0.4, 0);
  for (const { tile, code } of codesArray.cells) {
    fade(tl, tile, 0, 0.4, 0);
    fade(tl, code, 0, 0.4, 0);
  }
  tl.to(board.root.position, { x: LEGEND_BOARD_X, duration: 1, ease: "power3.inOut" }, 0.2);
  tl.to(board.root.scale, { x: 1, y: 1, duration: 1, ease: "power3.inOut" }, 0.2);
  for (const mesh of codes) fade(tl, mesh, 0, 0.3, 0.8);
  for (const piece of pieces.filter(Boolean)) {
    const { x, y } = piece.scale;
    fade(tl, piece, 1, 0.3, 0.9);
    tl.to(piece.scale, { x, y, duration: 0.4, ease: "power2.out" }, 0.9);
  }

  // The four values of meta, then only the first one
  fade(tl, meta.title, 1, 0.4, META_START);
  fade(tl, meta.type, 1, 0.4, META_START);
  Object.values(meta.slots).forEach(({ label, tile }, i) => {
    fade(tl, label, 1, 0.3, META_START + 0.2 + i * 0.15);
    fade(tl, tile, 1, 0.3, META_START + 0.2 + i * 0.15);
  });
  focusSlot(tl, meta, "bits", FOCUS_START);
  for (const mesh of castling.heading) fade(tl, mesh, 1, 0.4, FOCUS_START + 0.4);

  // Clear the squares between the kings and the rooks. They stay empty for the next scene
  const blockers = pieces.filter((piece) => piece && "NBQnbq".includes(piece.userData.letter));
  for (const piece of blockers) fade(tl, piece, 0, 0.4, FOCUS_START + 0.4);

  // Each letter is one castling move: play it, add the letter to the string, take the move back
  CASTLING.forEach(({ letter: ch, king, rook }, i) => {
    const at = ROWS_START + i * ROW_STEP;
    const { tile, letter, text, inString } = castling.rows[ch];
    fade(tl, tile, 1, 0.25, at);
    popIn(tl, letter, at + 0.05);
    fade(tl, text, 1, 0.3, at + 0.2);

    const marks = king.map((sq) => createMark(board, sq));
    marks.forEach((mark, n) => fade(tl, mark, 0.6, 0.2, at + 0.5 + n * 0.2));
    for (const [[from, to], start] of [[king, at + 0.6], [rook, at + 0.95]]) {
      const { position } = pieces[from];
      tl.to(position, { x: squareToWorld(to).x }, start);
      tl.to(position, { x: squareToWorld(from).x, duration: 0.5 }, at + 2.35);
    }
    for (const mark of marks) fade(tl, mark, 0, 0.3, at + 2.35);

    const { x, y } = inString.position;
    tl.set(inString.material, { opacity: 1 }, at + 1.6);
    tl.fromTo(inString.position,
      { x: letter.position.x, y: letter.position.y },
      { x, y, duration: 0.6, immediateRender: false }, at + 1.6);
  });

  fade(tl, castling.note, 1, 0.4, END_START);

  hold(tl, 2.5);
  return tl;
}

function createCastlingRights() {
  const group = new THREE.Group();
  const rows = {};
  const add = (mesh) => {
    group.add(mesh);
    return mesh;
  };

  // castling = "KQkq", where the letters arrive one by one
  const style = { size: 0.52, weight: 600 };
  const heading = [];
  const headingY = 1.2;
  let x = PANEL.left;
  const append = (text, color) => {
    const mesh = add(createText(text, { ...style, color }));
    x = placeText(mesh, x, headingY) + STRING_SPACING;
    return mesh;
  };
  heading.push(append("castling =", COLORS.text));
  x += 0.15;
  heading.push(append('"', COLORS.mutedText));
  const inString = CASTLING.map(({ letter }) => append(letter, COLORS.text));
  heading.push(append('"', COLORS.mutedText));

  CASTLING.forEach(({ letter: ch, text }, i) => {
    const size = 0.86;
    const y = 0.3 - i * 1;
    const isWhite = ch === ch.toUpperCase();
    const tile = add(createFlat(unitPlane, isWhite ? COLORS.darkSquare : COLORS.lightSquare));
    tile.position.set(PANEL.left + size / 2, y, LAYER.squares);
    tile.scale.setScalar(size);
    const letter = add(createGlyph(letterTextures[ch]));
    letter.position.set(PANEL.left + size / 2, y, LAYER.letters);
    const label = add(createText(text, { size: 0.46, color: COLORS.text }));
    placeText(label, PANEL.left + size + 0.3, y);
    inString[i].position.z = LAYER.flying;
    rows[ch] = { tile, letter, text: label, inString: inString[i] };
  });

  const note = add(createText("A letter is lost once its king or rook moves", { size: 0.38, color: COLORS.mutedText }));
  placeText(note, PANEL.left, -3.65);
  return { group, rows, heading, note };
}
