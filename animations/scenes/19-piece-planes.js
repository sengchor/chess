// Scene 19: an encoded position becomes the input of the network, 19 planes. They are made from two of
// the saved arrays, codes and meta. The first 12 are for the pieces: one plane for each kind of piece,
// with a 1 where it stands and a 0 on all other squares.
//
//   0-5   mine      P N B R Q K
//   6-11  opponent  p n b r q k
//
// This is to_planes() in ml/encoding.py, which works on the codes. They go back to their squares and
// become the board, because it is easier to read. White is to move, so mine is White. The first row of a plane is
// rank 1, drawn at the bottom like on the board. The planes are checked with to_planes().
//
// Uses:  pgn, split
// Adds:  piecePlanes  { group, planes }, planes are { letter, squares, mesh, label, ... }
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS, LAYER, PIECE_LETTERS, pieceCode, ZERO_OPACITY } from "../lib/config.js";
import { createPiece, positionTexture, squareToWorld } from "../lib/board.js";
import { BOARD, cellTexture, PLANE, planeTexture, TITLE_Y } from "../lib/planes.js";
import { createFlat, createGlyph, createText, placeText, slotTextures, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const POSITION = 12;  // the 13th of the game, as in scene 16
/** The encoded position, as in scene 16. */
const META = [["bits", 12], ["ep", 64], ["halfmove", 2], ["repetition", 0]];
const ENCODED = { left: -7.5, columns: 16, slot: 0.46, tile: 0.435, codesY: 1.95, metaY: -0.95 };
const ARROW_X = 0.95;
/** The empty planes, one behind the other. x and y are the centre of the one in front. */
const EMPTY = { count: 19, x: 4.15, y: -0.75, size: 3.3, step: 0.085, edge: 0.05 };
const HEADING_Y = 3.1;
const GROUPS = ["Pieces: mine", "Pieces: opponent"];

/** All planes in one row while they are filled, and then in two rows. */
const ROW = { size: 1.05, step: 1.24, gap: 0.5, y: -3, headingY: -2.1, labelY: -3.85 };
const END = { size: 2.2, step: 2.55, y: [1.9, -2.05], headingY: 1.6, labelY: -1.42 };  // the last two from the centre of a plane

const FLY = 0.7, STAGGER = 0.03, ONE_FADE = 0.12;
/** Seconds for each plane: the first ones slowly. */
const planeTime = (k) => [3.6, 2.8, 2.1][k] ?? 1.55;

export function piecePlanesScene(world) {
  const { pgn, split } = world;
  const { letters } = pgn.positions[POSITION];

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 600 } = {}) => add(createText(value, { size, color, weight }), x, y);
  const picture = (texture, { x, y, size }, z) => {
    const mesh = add(createGlyph(texture), x, y, z);
    mesh.scale.setScalar(size);
    return mesh;
  };

  const curtain = add(createFlat(unitPlane, COLORS.background), 0, 0, -1);
  curtain.scale.set(60, 60, 1);
  const boardTitle = text("White to move", 0.55, BOARD.x, TITLE_Y);
  const board = picture(positionTexture(letters, [], 768), BOARD, 0);
  const cell = BOARD.size / 8;
  const onBoard = (sq, { x, y }) => {
    const place = squareToWorld(sq).multiplyScalar(cell);
    return { x: x + place.x, y: y + place.y };
  };

  // The two arrays with this position
  const codesWidth = ENCODED.columns * ENCODED.slot;
  const heading = (name, y) => {
    const mesh = text(name, 0.5, 0, 0);
    placeText(mesh, ENCODED.left, y);
    return mesh;
  };
  const codes = letters.map((letter, i) => {
    const tile = new THREE.Group();
    const isLight = (i % 8 + Math.floor(i / 8)) % 2 === 1;
    const square = createFlat(unitPlane, isLight ? COLORS.lightSquare : COLORS.darkSquare);
    const code = createGlyph(slotTextures[letter ? pieceCode(letter) : 0]);
    code.position.z = 0.0005;
    tile.add(square, code);
    tile.scale.set(ENCODED.tile, ENCODED.tile, 1);
    add(tile, ENCODED.left + (i % ENCODED.columns + 0.5) * ENCODED.slot,
      ENCODED.codesY - 0.62 - Math.floor(i / ENCODED.columns) * ENCODED.slot, -0.5 + i * 0.001);
    return { tile, square, code, opacity: letter ? 1 : ZERO_OPACITY };
  });
  const metaStep = codesWidth / META.length;
  const meta = META.flatMap(([name, value], i) => {
    const x = ENCODED.left + (i + 0.5) * metaStep, y = ENCODED.metaY - 1.13;
    const slot = add(createFlat(unitPlane, COLORS.emptySlot), x, y, -0.1);
    slot.scale.set(metaStep - 0.06, 0.62, 1);
    return [slot, text(name, 0.34, x, y + 0.53, { weight: 400 }), text(String(value), 0.52, x, y)];
  });
  const arrayTexts = [heading("codes", ENCODED.codesY), heading("meta", ENCODED.metaY)];
  const depth = (EMPTY.count - 1) * EMPTY.step;  // how far the last plane is from the one in front
  const encodedTitle = text("Encoded position", 0.6, ENCODED.left + codesWidth / 2, HEADING_Y);
  const planesTitle = text(`${EMPTY.count} planes`, 0.6, EMPTY.x + depth / 2, HEADING_Y);
  const arrow = text("→", 1.1, ARROW_X, 0);
  /** The first one is in front. It is the plane that is filled later. */
  const empty = Array.from({ length: EMPTY.count }, (_, i) => {
    const plane = picture(planeTexture([]), { x: EMPTY.x + i * EMPTY.step, y: EMPTY.y + i * EMPTY.step, size: EMPTY.size }, -0.01 * i);
    const edge = createFlat(unitPlane, COLORS.mutedText);
    edge.scale.setScalar(1 + EMPTY.edge / EMPTY.size);
    edge.position.z = -0.001;  // in front of the next plane, also when the plane is large
    plane.add(edge);
    return { plane, edge };
  });
  const zeros = empty[0].plane;

  const rowWidth = 11 * ROW.step + ROW.gap;
  const rowX = (k) => k * ROW.step + (k > 5 ? ROW.gap : 0) - rowWidth / 2;
  const endX = (k) => (k % 6 - 2.5) * END.step;
  const headings = GROUPS.map((name, g) => text(name, 0.42, (rowX(g * 6) + rowX(g * 6 + 5)) / 2, ROW.headingY));
  const endHeadings = GROUPS.map((name, g) => text(name, 0.55, 0, END.y[g] + END.headingY));

  const planes = [...PIECE_LETTERS].map((letter, k) => {
    const squares = letters.flatMap((one, sq) => (one === letter ? [sq] : []));
    return {
      letter, squares,
      mesh: picture(planeTexture(squares), PLANE, 0.1 + k * 0.001),
      marked: picture(positionTexture(letters, squares, 768), BOARD, 0.01 + k * 0.001),
      title: text(`${k}: ${letter}`, 0.55, PLANE.x, TITLE_Y),
      label: text(`${k}: ${letter}`, 0.36, rowX(k), ROW.labelY),
      slot: add(createFlat(unitPlane, COLORS.emptySlot), rowX(k), ROW.y, -0.1),
      flying: squares.map((sq) => {
        const { x, y } = onBoard(sq, BOARD);
        const piece = add(createPiece(letter), x, y, LAYER.flying);
        piece.scale.multiplyScalar(cell);
        piece.material.opacity = 0;
        const target = onBoard(sq, PLANE);
        const one = add(createGlyph(cellTexture()), target.x, target.y, 0.05);
        one.scale.setScalar(cell);
        return { piece, one, target };
      }),
    };
  });
  for (const { slot } of planes) slot.scale.setScalar(ROW.size);

  const tl = createTimeline();

  // 1. The stacks leave, and the encoded position appears. Planes are made from it
  for (const mesh of split.group.children) if (mesh.material) fade(tl, mesh, 0, 0.4, 0);
  fade(tl, curtain, 1, 0.5, 0);
  tl.set(space, { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);
  for (const mesh of [encodedTitle, ...arrayTexts, ...meta]) fade(tl, mesh, 1, 0.4, 0.7);
  for (const { square, code, opacity } of codes) {
    fade(tl, square, 1, 0.4, 0.7);
    fade(tl, code, opacity, 0.4, 0.7);
  }
  popIn(tl, arrow, 2.2);
  fade(tl, planesTitle, 1, 0.3, 2.5);
  empty.forEach(({ plane, edge }, i) => {  // the last one first
    const start = 2.5 + (EMPTY.count - 1 - i) * 0.04;
    for (const mesh of [plane, edge]) fade(tl, mesh, 1, 0.15, start);
  });
  let at = 5.6;

  // 2. The codes go back to their squares and become the pieces. The planes close, all still empty
  for (const mesh of [encodedTitle, planesTitle, arrow, ...arrayTexts, ...meta]) fade(tl, mesh, 0, 0.3, at);
  codes.forEach(({ tile }, sq) => {
    tl.to(tile.position, { ...onBoard(sq, BOARD), duration: 0.9 }, at + 0.2 + sq * 0.006);
    tl.to(tile.scale, { x: cell, y: cell, duration: 0.9 }, at + 0.2 + sq * 0.006);
  });
  empty.forEach(({ plane, edge }, i) => {
    tl.to(plane.position, { x: PLANE.x, y: PLANE.y, duration: 1 }, at + 0.2);
    tl.to(plane.scale, { x: PLANE.size, y: PLANE.size, duration: 1 }, at + 0.2);
    fade(tl, edge, 0, 0.3, at + 0.1);  // before they are so close that they become one grey surface
    if (i > 0) tl.set(plane.material, { opacity: 0 }, at + 1.25);
  });
  at += 2;
  fade(tl, board, 1, 0.5, at);
  fade(tl, boardTitle, 1, 0.4, at);
  for (const { square, code } of codes) tl.set([square.material, code.material], { opacity: 0 }, at + 0.55);
  for (const { slot } of planes) fade(tl, slot, 0.6, 0.4, at + 0.3);
  at += 1.3;

  // 3. One plane for each kind of piece
  planes.forEach(({ mesh, marked, title, label, flying }, k) => {
    const time = planeTime(k), pause = k < 2 ? 0.6 : 0.2;
    if (k % 6 === 0) popIn(tl, headings[k / 6], at);
    fade(tl, marked, 1, 0.15, at);
    popIn(tl, title, at);
    flying.forEach(({ piece, one, target }, i) => {
      const start = at + pause + i * STAGGER;
      tl.set(piece.material, { opacity: 1 }, start);
      tl.to(piece.position, { ...target, duration: FLY }, start);
      fade(tl, piece, 0, 0.15, start + FLY);
      fade(tl, one, 1, ONE_FADE, start + FLY - 0.02);
    });
    // The full plane goes to its place in the row, and the zeros stay for the next one
    // Not before the last 1 is there: its fade would go on afterwards, and the 1 would stay on screen
    const filled = at + pause + (flying.length - 1) * STAGGER + FLY + ONE_FADE;
    const leave = Math.max(at + time - 0.35, filled + 0.2);
    tl.set(mesh.material, { opacity: 1 }, leave);
    for (const { one } of flying) tl.set(one.material, { opacity: 0 }, leave);
    tl.to(mesh.position, { x: rowX(k), y: ROW.y, duration: 0.55 }, leave);
    tl.to(mesh.scale, { x: ROW.size, y: ROW.size, duration: 0.55 }, leave);
    fade(tl, label, 1, 0.2, leave + 0.4);
    fade(tl, title, 0, 0.15, leave + 0.1);
    fade(tl, marked, 0, 0.15, leave + 0.2);
    at = leave + 0.35;
  });
  at += 0.9;

  // 4. All 12 planes, large
  for (const mesh of [board, boardTitle, zeros, ...headings, ...planes.map(({ slot }) => slot)]) fade(tl, mesh, 0, 0.35, at);
  const grow = { duration: 1 };
  at += 0.2;
  for (const heading of endHeadings) fade(tl, heading, 1, 0.3, at + 0.9);
  planes.forEach(({ mesh, label }, k) => {
    const x = endX(k), y = END.y[Math.floor(k / 6)];
    tl.to(mesh.position, { x, y, ...grow }, at);
    tl.to(mesh.scale, { x: END.size, y: END.size, ...grow }, at);
    tl.to(label.position, { x, y: y + END.labelY, ...grow }, at);
    tl.to(label.scale, { x: label.scale.x * 1.25, y: label.scale.y * 1.25, ...grow }, at);
  });

  world.piecePlanes = { group, planes };
  hold(tl, 6);
  return tl;
}
