// Scene 22: the position and all its 19 planes, which are then stacked. This is the input of the network, 19 x 8 x 8.
//
//   0-11   pieces    P N B R Q K p n b r q k
//   12-15  castling  K Q k q
//   16-18  other     ep, half-move clock, repetition
//
// The order is that of to_planes() in ml/encoding.py, with plane 0 on top.
//
// Uses:  pgn, piecePlanes, castlingPlanes, lastPlanes
// Adds:  networkInput  { group, planes }
import * as THREE from "three";
import { COLORS, GROUP_COLORS, PIECE_LETTERS } from "../lib/config.js";
import { positionTexture } from "../lib/board.js";
import { TITLE_Y } from "../lib/planes.js";
import { canvasTexture, createFlat, createGlyph, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const POSITION = 12;  // the 13th of the game, as in the last three scenes
const NAMES = [...PIECE_LETTERS, ..."KQkq", "ep", "clock", "repetition"];
const GROUPS = [
  { name: "Pieces", first: 0, last: 11, color: GROUP_COLORS.blue },
  { name: "Castling", first: 12, last: 15, color: GROUP_COLORS.green },
  { name: "Other", first: 16, last: 18, color: GROUP_COLORS.red },
];

/** First the board is on the left, and the planes stand in rows on the right. */
const BOARD = { x: -4.2, y: 0, size: 5.6 };
const ROWS = [
  { first: 0, count: 6, step: 1.28 },
  { first: 6, count: 6, step: 1.28 },
  { first: 12, count: 4, step: 1.28 },
  { first: 16, count: 3, step: 2.1 },
];
const GRID = { size: 1.12, x: 1, y: 3.3, rowStep: 2.05, labelY: -0.78, left: 8.1 };  // left: how far the rows move when the board is gone

/** Then they lie on each other. turn and tilt: how a plane lies. */
const STACK = { size: 3.7, x: 1.5, top: 2.2, step: 0.288, turn: Math.PI / 6, tilt: -1.16 };
const EDGE = { color: 0x8c8c8c, size: 1.03 };  // a thin line around each plane, or planes that overlap look like one surface
const TINT = 0.22;  // how strong the colour of a group is on its planes
const SIDE = 2.7;  // the stack is built this far to the right, beside the rows, and then moves to the middle
const BRACE = { width: 0.35, margin: 0.08 };  // margin: above and below the planes of a group

const ROWS_START = 1.3, ROW_TIME = 0.35;  // between the rows, when they appear
const FLY = 0.8, FLY_STEP = 0.14;
const GROUP_TIME = 0.9;  // between the braces

const stackY = (k) => STACK.top - k * STACK.step;
const css = (color) => `#${new THREE.Color(color).getHexString()}`;

/** A brace { that is `height` high. */
function braceTexture(width, height, color) {
  const px = 160, line = 9;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * px);
  canvas.height = Math.round(height * px);
  const ctx = canvas.getContext("2d");
  const right = canvas.width - line, left = line, middle = canvas.width / 2;
  const top = line, bottom = canvas.height - line, center = canvas.height / 2;
  const radius = middle - left;
  ctx.lineWidth = line;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.strokeStyle = css(color);
  ctx.moveTo(right, top);
  ctx.quadraticCurveTo(middle, top, middle, top + radius);
  ctx.lineTo(middle, center - radius);
  ctx.quadraticCurveTo(middle, center, left, center);
  ctx.quadraticCurveTo(middle, center, middle, center + radius);
  ctx.lineTo(middle, bottom - radius);
  ctx.quadraticCurveTo(middle, bottom, right, bottom);
  ctx.stroke();
  return canvasTexture(canvas);
}

export function networkInputScene(world) {
  const { pgn, piecePlanes, castlingPlanes, lastPlanes } = world;

  const group = new THREE.Group();
  const start = SIDE + GRID.left;  // everything moves with the group
  group.position.x = start;
  world.scene.add(group);
  const add = (mesh, x, y) => {
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 600 } = {}) => add(createText(value, { size, color, weight }), x, y);

  const board = add(createGlyph(positionTexture(pgn.positions[POSITION].letters, [], 768)), BOARD.x - start, BOARD.y);
  board.scale.setScalar(BOARD.size);

  // The same pictures as in the last three scenes
  const textures = [piecePlanes, castlingPlanes, lastPlanes].flatMap(({ planes }) => planes.map(({ mesh }) => mesh.material.map));
  const planes = textures.map((texture, k) => {
    const row = ROWS.findIndex(({ first, count }) => k < first + count);
    const x = GRID.x - start + (k - ROWS[row].first) * ROWS[row].step, y = GRID.y - row * GRID.rowStep;
    const mesh = add(createGlyph(texture), x, y);
    mesh.scale.setScalar(GRID.size);
    mesh.renderOrder = textures.length - k;  // plane 0 is on top
    const edge = createFlat(unitPlane, EDGE.color);
    edge.scale.setScalar(EDGE.size);
    edge.renderOrder = mesh.renderOrder - 0.5;  // behind its own plane, in front of the next one
    const tint = createFlat(unitPlane, GROUPS.find(({ last }) => k <= last).color);
    tint.renderOrder = mesh.renderOrder + 0.25;  // over its own plane
    mesh.add(edge, tint);
    return { mesh, edge, tint, row, label: text(`${k}: ${NAMES[k]}`, 0.3, x, y + GRID.labelY) };
  });

  // The braces are beside the left corner of the planes
  const { size, turn, tilt } = STACK;
  const corner = {
    x: STACK.x - size / 2 * (Math.cos(turn) + Math.sin(turn)),
    y: size / 2 * (Math.cos(turn) - Math.sin(turn)) * Math.cos(tilt),
  };
  const braces = GROUPS.map(({ name, first, last, color }) => {
    const top = stackY(first) + corner.y + BRACE.margin, bottom = stackY(last) + corner.y - BRACE.margin;
    const x = corner.x - 0.4, y = (top + bottom) / 2;
    const mesh = add(createGlyph(braceTexture(BRACE.width, top - bottom, color)), x, y);
    mesh.scale.set(BRACE.width, top - bottom, 1);
    return {
      mesh, color,
      members: planes.slice(first, last + 1),
      label: text(name, 0.5, x - 1.5, y + 0.2, { color: css(color) }),
      count: text(`${last - first + 1} planes`, 0.36, x - 1.5, y - 0.26, { color: COLORS.mutedText, weight: 400 }),
    };
  });
  const title = text(`Network input: ${textures.length} × 8 × 8`, 0.55, 0, TITLE_Y);

  const tl = createTimeline();

  // 1. The position, and all its planes in rows
  for (const mesh of lastPlanes.group.children) if (mesh.material) fade(tl, mesh, 0, 0.4, 0);
  fade(tl, board, 1, 0.4, 0.5);
  for (const { mesh, edge, label, row } of planes) for (const one of [mesh, edge, label]) fade(tl, one, 1, 0.3, ROWS_START + row * ROW_TIME);

  // 2. The board leaves, the planes move to the left and then go on the stack, the last one first
  let at = ROWS_START + ROWS.length * ROW_TIME + 2;
  fade(tl, board, 0, 0.4, at);
  tl.to(group.position, { x: SIDE, duration: 0.9 }, at + 0.3);
  at += 1.5;
  planes.toReversed().forEach(({ mesh, label }, i) => {
    const leave = at + i * FLY_STEP, fly = { duration: FLY };
    fade(tl, label, 0, 0.2, leave);
    tl.to(mesh.position, { x: STACK.x, y: stackY(planes.length - 1 - i), ...fly }, leave);
    tl.to(mesh.scale, { x: size, y: size, ...fly }, leave);
    tl.to(mesh.rotation, { x: tilt, z: turn, ...fly }, leave);
  });
  at += (planes.length - 1) * FLY_STEP + FLY + 0.2;
  tl.to(group.position, { x: 0, duration: 0.8 }, at);
  at += 0.9;

  // 3. What is in the stack: each group gets its colour
  for (const { mesh, label, count, color, members } of braces) {
    const { r, g, b } = new THREE.Color(color);
    for (const { edge, tint } of members) {
      tl.to(edge.material.color, { r, g, b, duration: 0.3 }, at);
      fade(tl, tint, TINT, 0.3, at);
    }
    fade(tl, mesh, 1, 0.3, at);
    popIn(tl, label, at + 0.15);
    fade(tl, count, 1, 0.3, at + 0.3);
    at += GROUP_TIME;
  }
  popIn(tl, title, at + 0.2);

  world.networkInput = { group, planes };
  hold(tl, 6);
  return tl;
}
