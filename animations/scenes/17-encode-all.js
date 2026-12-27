// Scene 17: one encoded position is not enough. Every position of the game becomes a row of the
// arrays, and then every position of every game in the file: each encoded game is a green box.
//
// The rows are checked with encode_games() in ml/prepare_data.py. With Black to move the codes are
// those of the mirrored board, and the value has the other sign. (By default prepare_data.py skips
// the first 8 half-moves of a game, and takes only games of strong players that are not too short.)
//
// Uses:  pgn, encoded
// Adds:  dataset  { group, stack }
// The 3D stage is on after this scene, with the stack of boxes.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { positionTexture } from "../lib/board.js";
import { createBoxStack } from "../lib/boxes.js";
import { FILE_GAMES } from "../lib/games.js";
import { canvasTexture, createFlat, createGlyph, createRunningText, createText, FONT, unitPlane } from "../lib/shapes.js";
import { aim, shadows, space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { LAYOUT } from "./16-encode-position.js";

const FIRST = 12;  // the 13th position, which the last scene encoded
/** One row per position: the first 8 codes, the 4 numbers of meta, and the move. */
const ROWS = [
  "42356324 15 64 0 0 796", "42356324 15 64 0 0 796", "42356324 15 64 0 0 405", "42356324 15 64 1 0 82",
  "42356304 15 64 2 0 353", "40356324 15 64 3 0 528", "42356004 15 64 0 0 2136", "40356324 15 64 1 0 405",
  "42356004 15 64 2 0 1578", "40356304 15 64 0 0 722", "42356004 15 64 0 0 262", "40356304 3 64 1 0 339",
  "42350460 12 64 2 0 731", "40356004 3 64 0 0 204", "42350460 12 64 1 0 983", "40306004 3 64 0 0 139",
  "42350460 12 64 1 0 666", "40006004 3 64 0 0 1178", "42350460 12 64 0 0 1764", "40006004 3 64 0 0 1244",
  "42350460 12 64 0 0 1380", "40006004 3 64 0 0 796", "42350460 12 64 0 0 82", "40006004 3 64 1 0 258",
  "40350460 0 64 2 0 209", "00640004 0 64 3 0 1380", "40300460 0 64 0 0 324", "00640004 0 64 1 0 861",
  "40304060 0 64 0 0 853", "00640004 0 64 0 0 1838", "40304060 0 64 1 0 148", "00640004 0 64 2 0 2346",
  "40004060 0 64 0 0 594", "00640004 0 64 0 0 1893", "40004060 0 64 0 0 1314", "00640004 0 64 0 0 751",
  "40004060 0 64 0 0 268", "00640004 0 64 1 0 452", "40000060 0 64 2 0 2189", "00644000 0 64 3 0 2998",
];
const RESULT = -1;  // for White: Black wins
const SCORE = -32768;

const TABLE = { top: 2.95, step: 0.5, visible: 13, numberWidth: 0.6 };
const COLUMNS = [  // x is the centre, from the left end of the table
  { name: "codes", x: 1.45 }, { name: "meta", x: 3.95 }, { name: "moves", x: 5.55 }, { name: "values", x: 6.75 }, { name: "scores", x: 7.98 },
];
const META_STEP = 0.48;  // between the four numbers of meta
const LAYER = { row: 1, flash: 2, cover: 3, header: 4 };  // the rows scroll away under the cover

/** Seconds until the next position: slowly at first, then faster and faster. */
const stepTime = (i) => Math.max(0.16, 0.95 * 0.86 ** i);
const TABLE_HOLD = 3, STACKING = 7;

const STACK = { columns: 16, rows: 14, layers: 16 };
const CAMERA = {
  start: { azimuth: 32, elevation: 24, distance: 20 },
  end: { azimuth: 32, elevation: 18, distance: 116 },
  lookAt: 0.56,  // part of the height of the stack
  time: 4.5,  // shorter than STACKING, so that the first layer stays in the picture
};

const signed = (value) => String(value).replace("-", "−");

export function encodeAllScene(world) {
  const { pgn, encoded } = world;
  const { board: boardLayout, panel } = LAYOUT;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0, parent = group) => {
    mesh.position.set(x, y, z);
    parent.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400, z = 0 } = {}) =>
    add(createText(value, { size, color, weight }), x, y, z);
  const running = (options, x, y, z = 0) => {
    const counter = createRunningText({ color: COLORS.text, weight: 600, ...options });
    add(counter.mesh, x, y, z);
    return counter;
  };

  // The board beside the table: one picture per position
  const pictures = pgn.positions.map(({ letters, marks }, i) => {
    const mesh = add(createGlyph(positionTexture(letters, marks, 512)), boardLayout.x, 0, 0.1 + i * 0.001);
    mesh.scale.setScalar(boardLayout.size);
    return mesh;
  });
  const boardTitle = running({ size: 0.6, digits: 14, start: FIRST + 1, format: (n) => `Position ${n} / ${ROWS.length}` },
    boardLayout.x, LAYOUT.titleY);

  // The table. Rows are in a group that scrolls up, and the first ones leave under the cover
  const table = new THREE.Group();
  group.add(table);
  const centre = panel.left + panel.width / 2;
  const rowY = (i) => TABLE.top - i * TABLE.step;
  const rows = ROWS.map((row, i) => {
    const y = rowY(i);
    const tile = add(createFlat(unitPlane, COLORS.emptySlot), centre, y, LAYER.row, table);
    tile.scale.set(panel.width, TABLE.step - 0.05, 1);
    const flash = add(createFlat(unitPlane, COLORS.highlight), centre, y, LAYER.flash, table);
    flash.scale.copy(tile.scale);
    const width = panel.width + TABLE.numberWidth;
    const content = add(createGlyph(rowTexture(row, i, width)), centre - TABLE.numberWidth / 2, y, LAYER.row + 0.1, table);
    content.scale.set(width, TABLE.step, 1);
    return { tile, flash, content };
  });
  const COVER = 20, coverBottom = TABLE.top + TABLE.step / 2;
  const cover = add(createFlat(unitPlane, COLORS.background), centre, coverBottom + COVER / 2, LAYER.cover);
  cover.scale.set(panel.width + 2 * TABLE.numberWidth, COVER, 1);
  const headers = COLUMNS.map(({ name, x }) => text(name, 0.42, panel.left + x, coverBottom + 0.3, { weight: 600, z: LAYER.header }));

  const everyPosition = text("Every position is encoded", 0.42, boardLayout.x, LAYOUT.captionY);
  const gameTotal = text("Encoded 1 game", 0.6, centre, -4.05, { weight: 600 });

  const tl = createTimeline();

  // 1. The arrays of the 13th position become one row, and the other rows are still empty
  const start = pictures[FIRST];
  fade(tl, start, 1, 0.2, 0);
  encoded.group.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0.2); });
  fade(tl, boardTitle.mesh, 1, 0.3, 0.4);
  fade(tl, cover, 1, 0.01, 0.65);
  for (const mesh of headers) fade(tl, mesh, 1, 0.3, 0.7);
  rows.slice(0, TABLE.visible).forEach(({ tile }, i) => fade(tl, tile, 1, 0.3, 0.7 + i * 0.03));
  const flashRow = ({ flash }, at) => {
    fade(tl, flash, 0.6, 0.06, at);
    fade(tl, flash, 0, 0.35, at + 0.08);
  };
  fade(tl, rows[FIRST].content, 1, 0.2, 1.4);
  flashRow(rows[FIRST], 1.4);

  // 2. The game from the start: every position gets its row
  let at = 3.6;
  fade(tl, everyPosition, 1, 0.3, at);
  tl.set(start.material, { opacity: 0 }, at);
  ROWS.forEach((_, i) => {
    const step = stepTime(i);
    tl.set(boardTitle, { value: i + 1 }, at);
    tl.set(pictures[i].material, { opacity: 1 }, at);
    if (i > 0) tl.set(pictures[i - 1].material, { opacity: 0 }, at);
    if (i >= TABLE.visible) {
      tl.to(table.position, { y: (i - TABLE.visible + 1) * TABLE.step, duration: step * 0.8, ease: "power1.out" }, at);
      tl.set(rows[i].tile.material, { opacity: 1 }, at);
    }
    if (i !== FIRST) fade(tl, rows[i].content, 1, 0.1, at + step * 0.25);
    flashRow(rows[i], at + step * 0.25);
    at += step;
  });
  popIn(tl, gameTotal, at + 0.5);
  at += 0.5 + TABLE_HOLD;

  // 3. The same for every game: the encoded games are stacked, and the first box is the game above
  const curtain = add(createFlat(unitPlane, COLORS.background), 0, 0, -1);
  curtain.scale.set(60, 60, 1);
  const gameCounter = running({
    size: 0.7, digits: 24, start: 1, format: (n) => `${n.toLocaleString("en-US")} encoded ${n === 1 ? "game" : "games"}`,
  }, 0, LAYOUT.titleY);
  const stack = createBoxStack(pgn.field, STACK);
  space.add(stack.mesh);
  const { x, y, z } = stack.place(0);
  aim(tl, { ...CAMERA.start, x, y: y + 1, z }, at, 0.01);
  tl.set(shadows, { intensity: 0 }, at);
  for (const mesh of [pgn.box.group, pgn.label, ...pgn.boards]) tl.set(mesh, { visible: false }, at);
  fade(tl, curtain, 1, 0.01, at);
  tl.set(space, { visible: true }, at + 0.05);
  const scrolledOut = rows.splice(0, rows.length - TABLE.visible);  // under the cover, which leaves too
  for (const { tile, content } of scrolledOut) for (const { material } of [tile, content]) tl.set(material, { opacity: 0 }, at);
  for (const mesh of [boardTitle.mesh, everyPosition, gameTotal, cover, ...headers, pictures.at(-1),
    ...rows.flatMap(({ tile, content }) => [tile, content])]) fade(tl, mesh, 0, 0.4, at);
  fade(tl, curtain, 0, 0.4, at + 0.4);
  tl.to(stack, { progress: 1, duration: 0.6, ease: "none" }, at + 0.8);
  popIn(tl, gameCounter.mesh, at + 1.3);
  at += 3.4;  // one box alone, as long as the title says 1
  tl.to(stack, { progress: stack.end, duration: STACKING, ease: "power2.in" }, at);
  // The second box appears at once, so the count goes on from 2
  tl.fromTo(gameCounter, { value: 2 }, { value: FILE_GAMES, duration: STACKING, ease: "power3.in", immediateRender: false }, at);
  aim(tl, { ...CAMERA.end, x: 0, y: stack.size.y * CAMERA.lookAt, z: 0 }, at, CAMERA.time);
  at += STACKING;

  world.dataset = { group, stack };
  hold(tl, 3);
  return tl;
}

/** The numbers of one row, with the number of the position in front of the table. */
function rowTexture(row, i, width) {
  const [codes, bits, ep, halfmove, repetition, move] = row.split(" ");
  const value = i % 2 ? -RESULT : RESULT;  // for the side to move
  const cells = [`${[...codes].join(" ")} …`, null, move, signed(value), signed(SCORE)];
  const pixels = 128;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * pixels);
  canvas.height = Math.round(TABLE.step * pixels);
  const ctx = canvas.getContext("2d");
  ctx.scale(pixels, pixels);
  ctx.textAlign = "center";
  const baseline = TABLE.step / 2 + 0.11;
  ctx.font = `400 0.24px ${FONT}`;
  ctx.fillStyle = COLORS.mutedText;
  ctx.fillText(String(i + 1), TABLE.numberWidth / 2, baseline);
  ctx.font = `600 0.3px ${FONT}`;
  ctx.fillStyle = "#ffffff";
  const write = (cell, x) => ctx.fillText(cell, TABLE.numberWidth + x, baseline);
  cells.forEach((cell, k) => { if (cell !== null) write(cell, COLUMNS[k].x); });
  [bits, ep, halfmove, repetition].forEach((number, k) => write(number, COLUMNS[1].x + (k - 1.5) * META_STEP));
  return canvasTexture(canvas);
}
