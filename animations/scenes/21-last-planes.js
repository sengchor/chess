// Scene 21: the last 3 planes, for the same position as in scenes 19 and 20.
//
//   16  ep               a 1 on the square where a pawn can capture en passant, here there is none
//   17  half-move clock  the whole plane is the clock / 100
//   18  repetition       the whole plane is 1 when the position was on the board before, here it was not
//
// This is to_planes() in ml/encoding.py. The meta of this position is 12, 64, 2, 0 as in scene 16:
// 64 is no en passant, the clock is 2 and there is no repetition.
//
// Uses:  pgn, castlingPlanes
// Adds:  lastPlanes  { group, planes }
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { positionTexture, squareToWorld } from "../lib/board.js";
import { BOARD, cellTexture, PLANE, planeTexture, TITLE_Y } from "../lib/planes.js";
import { createFlat, createGlyph, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const POSITION = 12;  // the 13th of the game, as in scenes 19 and 20
const ALL = Array.from({ length: 64 }, (_, sq) => sq);
/** value: the number on the whole plane, nothing for 0. */
const PLANES = [
  { name: "16: ep", caption: "No en passant capture = 0" },
  { name: "17: half-move clock", caption: "2 half-moves / 100 = 0.02", value: "0.02" },
  { name: "18: repetition", caption: "First time on the board = 0" },
];

const CAPTION_Y = -1.95;
/** The three planes in one row while they are filled, and then large. x is the centre of a plane. */
const ROW = { size: 1, x: [-3.8, 0, 3.8], y: -3.2, labelY: -4.02 };
const END = { size: 4.2, x: [-5.1, 0, 5.1], y: 0.35, labelY: -2.6 };

const FILL_STEP = 0.1, ONE_FADE = 0.12;  // the numbers spread from the middle
const READ = 1.5;  // time for the caption before the plane is filled
const SHOW = 1.2;  // and for the plane afterwards

export function lastPlanesScene(world) {
  const { pgn, castlingPlanes } = world;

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
  const cell = PLANE.size / 8;

  const boardTitle = text("White to move", 0.55, BOARD.x, TITLE_Y);
  const board = picture(positionTexture(pgn.positions[POSITION].letters, [], 768), BOARD, 0);
  const zerosTexture = planeTexture([]);
  const zeros = picture(zerosTexture, PLANE, 0);

  const planes = PLANES.map(({ name, caption, value }, k) => {
    const slot = add(createFlat(unitPlane, COLORS.emptySlot), ROW.x[k], ROW.y, -0.1);
    slot.scale.setScalar(ROW.size);
    return {
      slot,
      mesh: picture(value ? planeTexture(ALL, value) : zerosTexture, PLANE, 0.1 + k * 0.001),
      title: text(name, 0.55, PLANE.x, TITLE_Y),
      caption: text(caption, 0.4, BOARD.x, CAPTION_Y, 400),
      label: text(name, 0.36, ROW.x[k], ROW.labelY),
      cells: !value ? [] : ALL.map((sq) => {
        const { x, y } = squareToWorld(sq).multiplyScalar(cell);
        const mesh = add(createGlyph(cellTexture(value)), PLANE.x + x, PLANE.y + y, 0.05);
        mesh.scale.setScalar(cell);
        const distance = Math.max(Math.abs(sq % 8 - 3.5), Math.abs((sq >> 3) - 3.5)) - 0.5;
        return { mesh, delay: distance * FILL_STEP };
      }),
    };
  });

  const tl = createTimeline();

  // 1. The castling planes leave, and the position is back
  for (const mesh of castlingPlanes.group.children) if (mesh.material) fade(tl, mesh, 0, 0.4, 0);
  for (const mesh of [board, boardTitle]) fade(tl, mesh, 1, 0.4, 0.5);
  fade(tl, zeros, 1, 0.4, 0.8);
  for (const { slot } of planes) fade(tl, slot, 0.6, 0.4, 0.8);

  // 2. One plane after the other
  let at = 1.8;
  planes.forEach(({ mesh, title, caption, label, cells }, k) => {
    popIn(tl, title, at);
    fade(tl, caption, 1, 0.2, at);
    const fillAt = at + READ;
    for (const { mesh: one, delay } of cells) fade(tl, one, 1, ONE_FADE, fillAt + delay);
    const filled = fillAt + Math.max(0, ...cells.map(({ delay }) => delay + ONE_FADE));

    // The plane goes to its place in the row, and the zeros stay for the next one
    const leave = filled + SHOW;
    tl.set(mesh.material, { opacity: 1 }, leave);
    for (const { mesh: one } of cells) tl.set(one.material, { opacity: 0 }, leave);
    tl.to(mesh.position, { x: ROW.x[k], y: ROW.y, duration: 0.55 }, leave);
    tl.to(mesh.scale, { x: ROW.size, y: ROW.size, duration: 0.55 }, leave);
    fade(tl, label, 1, 0.2, leave + 0.4);
    for (const one of [title, caption]) fade(tl, one, 0, 0.15, leave + 0.1);
    at = leave + 0.5;
  });
  at += 0.6;

  // 3. All 3 planes, large
  for (const mesh of [board, boardTitle, zeros, ...planes.map(({ slot }) => slot)]) fade(tl, mesh, 0, 0.35, at);
  at += 0.2;
  const grow = { duration: 1 };
  planes.forEach(({ mesh, label }, k) => {
    tl.to(mesh.position, { x: END.x[k], y: END.y, ...grow }, at);
    tl.to(mesh.scale, { x: END.size, y: END.size, ...grow }, at);
    tl.to(label.position, { x: END.x[k], y: END.y + END.labelY, ...grow }, at);
    tl.to(label.scale, { x: label.scale.x * 1.4, y: label.scale.y * 1.4, ...grow }, at);
  });

  world.lastPlanes = { group, planes };
  hold(tl, 5);
  return tl;
}
