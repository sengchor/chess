// Scene 20: the next 4 planes are for castling, one for each of the four rights. A right belongs to
// the whole position and not to one square, so the whole plane is 1 when it is still there, or 0.
//
//   12-13  mine      K Q
//   14-15  opponent  k q
//
// This is to_planes() in ml/encoding.py: plane 12 + i is bit i of the castling bits, and K is bit 0
// as in scene 6. In this position White has castled and Black still can, on both sides. The planes
// are checked with to_planes().
//
// Uses:  pgn, piecePlanes
// Adds:  castlingPlanes  { group, planes }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { positionTexture, squareToWorld } from "../lib/board.js";
import { BOARD, cellTexture, PLANE, planeTexture, TITLE_Y } from "../lib/planes.js";
import { createArrow, createFlat, createGlyph, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const POSITION = 12;  // the 13th of the game, as in scene 19
const ALL = Array.from({ length: 64 }, (_, sq) => sq);
/** marks: the king and the rook, a1 = 0. The white king has castled, so it stands on g1. */
const PLANES = [
  { letter: "K", marks: [6], isPossible: false, caption: "White has castled: K = 0" },
  { letter: "Q", marks: [6], isPossible: false, caption: "White has castled: Q = 0" },
  { letter: "k", marks: [60, 63], to: 62, isPossible: true, caption: "Black can still castle kingside: k = 1" },
  { letter: "q", marks: [60, 56], to: 58, isPossible: true, caption: "Black can still castle queenside: q = 1" },
];
const FIRST_INDEX = 12;
const GROUPS = ["Castling: mine", "Castling: opponent"];

const CAPTION_Y = -1.95;
/** The four planes in one row while they are filled, and then large. x is the centre of a plane. */
const ROW = { size: 1, x: [-4.62, -3.38, 3.38, 4.62], y: -3.2, labelY: -4.02, headingX: [-4, 4], headingY: -2.47 };
const END = { size: 3.2, x: [-5.7, -2.2, 2.2, 5.7], y: 0, labelY: -2.05, headingX: [-3.95, 3.95], headingY: 2.25 };

const FILL_STEP = 0.07, ONE_FADE = 0.12;  // the ones spread from the king
const READ = 1.5;  // time for the caption before the plane is filled
const SHOW = 1.2;  // and for the plane afterwards

export function castlingPlanesScene(world) {
  const { pgn, piecePlanes } = world;
  const { letters } = pgn.positions[POSITION];

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 600) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  const picture = (texture, { x, y, size }, z) => {
    const mesh = add(createGlyph(texture), x, y, z);
    mesh.scale.setScalar(size);
    return mesh;
  };
  const cell = BOARD.size / 8;
  const onBoard = (sq, { x, y }) => {
    const place = squareToWorld(sq).multiplyScalar(cell);
    return { x: x + place.x, y: y + place.y };
  };

  const boardTitle = text("White to move", 0.55, BOARD.x, TITLE_Y);
  const board = picture(positionTexture(letters, [], 768), BOARD, 0);
  const zerosTexture = planeTexture([]), onesTexture = planeTexture(ALL);
  const zeros = picture(zerosTexture, PLANE, 0);
  const headings = GROUPS.map((name, g) => text(name, 0.42, ROW.headingX[g], ROW.headingY));
  const endHeadings = GROUPS.map((name, g) => text(name, 0.55, END.headingX[g], END.headingY));

  const planes = PLANES.map(({ letter, marks, to, isPossible, caption }, k) => {
    const name = `${FIRST_INDEX + k}: ${letter}`;
    const [king] = marks;
    let arrow = null;
    if (to !== undefined) {  // the way of the king
      arrow = createArrow(COLORS.hint, 0.35);
      arrow.place(onBoard(king, BOARD), onBoard(to, BOARD));
      arrow.group.position.z = LAYER.flying;
      group.add(arrow.group);
    }
    const slot = add(createFlat(unitPlane, COLORS.emptySlot), ROW.x[k], ROW.y, -0.1);
    slot.scale.setScalar(ROW.size);
    return {
      isPossible, slot,
      mesh: picture(isPossible ? onesTexture : zerosTexture, PLANE, 0.1 + k * 0.001),
      marked: picture(positionTexture(letters, marks, 768), BOARD, 0.01 + k * 0.001),
      arrow: arrow ? arrow.meshes : [],
      title: text(name, 0.55, PLANE.x, TITLE_Y),
      caption: text(caption, 0.4, BOARD.x, CAPTION_Y, 400),
      label: text(name, 0.36, ROW.x[k], ROW.labelY),
      ones: !isPossible ? [] : ALL.map((sq) => {
        const { x, y } = onBoard(sq, PLANE);
        const mesh = add(createGlyph(cellTexture()), x, y, 0.05);
        mesh.scale.setScalar(cell);
        const distance = Math.max(Math.abs(sq % 8 - king % 8), Math.abs((sq >> 3) - (king >> 3)));
        return { mesh, delay: distance * FILL_STEP };
      }),
    };
  });

  const tl = createTimeline();

  // 1. The planes of the pieces leave, and the position is back
  for (const mesh of piecePlanes.group.children) if (mesh.material) fade(tl, mesh, 0, 0.4, 0);
  for (const mesh of [board, boardTitle]) fade(tl, mesh, 1, 0.4, 0.5);
  fade(tl, zeros, 1, 0.4, 0.8);
  for (const { slot } of planes) fade(tl, slot, 0.6, 0.4, 0.8);

  // 2. One plane for each right
  let at = 1.8;
  planes.forEach(({ mesh, marked, arrow, title, caption, label, ones }, k) => {
    if (k % 2 === 0) popIn(tl, headings[k / 2], at);
    popIn(tl, title, at);
    for (const one of [marked, caption]) fade(tl, one, 1, 0.2, at);
    for (const one of arrow) fade(tl, one, 1, 0.2, at + 0.3);
    const fillAt = at + READ;
    for (const { mesh: one, delay } of ones) fade(tl, one, 1, ONE_FADE, fillAt + delay);
    const filled = fillAt + Math.max(0, ...ones.map(({ delay }) => delay + ONE_FADE));

    // The plane goes to its place in the row, and the zeros stay for the next one
    const leave = filled + SHOW;
    tl.set(mesh.material, { opacity: 1 }, leave);
    for (const { mesh: one } of ones) tl.set(one.material, { opacity: 0 }, leave);
    tl.to(mesh.position, { x: ROW.x[k], y: ROW.y, duration: 0.55 }, leave);
    tl.to(mesh.scale, { x: ROW.size, y: ROW.size, duration: 0.55 }, leave);
    fade(tl, label, 1, 0.2, leave + 0.4);
    for (const one of [title, caption, marked, ...arrow]) fade(tl, one, 0, 0.15, leave + 0.1);
    at = leave + 0.5;
  });
  at += 0.6;

  // 3. All 4 planes, large
  for (const mesh of [board, boardTitle, zeros, ...headings, ...planes.map(({ slot }) => slot)]) fade(tl, mesh, 0, 0.35, at);
  at += 0.2;
  const grow = { duration: 1 };
  planes.forEach(({ mesh, label }, k) => {
    tl.to(mesh.position, { x: END.x[k], y: END.y, ...grow }, at);
    tl.to(mesh.scale, { x: END.size, y: END.size, ...grow }, at);
    tl.to(label.position, { x: END.x[k], y: END.y + END.labelY, ...grow }, at);
    tl.to(label.scale, { x: label.scale.x * 1.4, y: label.scale.y * 1.4, ...grow }, at);
  });
  for (const heading of endHeadings) fade(tl, heading, 1, 0.3, at + 0.9);

  world.castlingPlanes = { group, planes };
  hold(tl, 5);
  return tl;
}
