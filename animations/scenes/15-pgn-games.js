// Scene 15, in 3D: the Lichess PGN file holds millions of games. Each game is a cardboard box.
// One box opens, and the positions of its game come out as chess boards.
//
// The number of games is counted in the file of 2016-02. The three games on the page are in it too.
//
// Uses:  board, scores
// Adds:  pgn  { group, box, label, field, boards, fieldView, positions, gridPlace, closeUp }
// The flat board is off the screen after this scene, and the 3D stage is on.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { positionTexture } from "../lib/board.js";
import { BOX, createBoxField, createOpenableBox, LABEL } from "../lib/boxes.js";
import { FILE_GAMES, LICHESS_GAME, positionsBeforeMoves } from "../lib/games.js";
import { canvasTexture, createRunningText, createGlyph, createText, FONT } from "../lib/shapes.js";
import { aim, screenPlane, shadows, space, STAGE_DISTANCE } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const PAGE_GAMES = [
  { event: "Rated Blitz game", result: "0-1", white: 2010, black: 2058,
    moves: ["1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6", "5. Bxc6 dxc6 6. O-O Bd6 7. d4 Qe7 …"] },
  { event: "Rated Classical game", result: "1-0", white: 1844, black: 1605,
    moves: ["1. Nf3 d5 2. c4 dxc4 3. Nc3 g6 4. e4 Bg7", "5. Bxc4 Nh6 6. d4 Bg4 7. Bxh6 Bxh6 …"] },
  { event: "Rated Blitz game", result: "0-1", white: 1909, black: 1747,
    moves: ["1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6", "5. O-O Bd6 6. d4 Bg4 7. dxe5 Bxf3 …"] },
];

const PAGE = { x: -6, y: 3.35, z: -1.2, width: 4.9, height: 6.4, corner: 0.5 };
const ENTRY = { width: 4.3, height: 1.86, top: 0.5, step: 1.95 };  // one game on the page
const FIELD_RADIUS = 95;

// Camera positions, see lib/space.js
const VIEWS = {
  page: { azimuth: 0, elevation: 0, distance: STAGE_DISTANCE, x: PAGE.x, y: PAGE.y + 0.4, z: PAGE.z },
  firstBox: { azimuth: 16, elevation: 17, distance: 17, x: -2.7, y: 3.3, z: 0 },
  field: { azimuth: 32, elevation: 21, distance: 56, x: 0, y: 2, z: 0 },
  box: { azimuth: 30, elevation: 38, distance: 9.5, x: 0, y: 1.3, z: 0 },
  boards: { azimuth: 0, elevation: 32, distance: 15, x: 0, y: 5.3, z: 0 },
};

const BOARD = { size: 2, thickness: 0.034 };  // they lie in the box as a stack
const GRID = { columns: 10, step: 1.53, tile: 1.43, top: 2.25, depth: 11 };  // on the flat stage
const LARGE = { y: -0.1, tile: 6 };
const LARGE_TIMES = [2.6, 1.7, 1.5];  // the first boards are shown large, for this long

/** 1 -> "1st", 2 -> "2nd", 11 -> "11th", 21 -> "21st" */
function ordinal(n) {
  const isTeen = n % 100 >= 11 && n % 100 <= 13;
  return n + ((!isTeen && { 1: "st", 2: "nd", 3: "rd" }[n % 10]) || "th");
}

/** Runs draw(ctx) on a new canvas, in world units with y down. */
function drawTexture(width, height, pixels, draw) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * pixels);
  canvas.height = Math.round(height * pixels);
  const ctx = canvas.getContext("2d");
  ctx.scale(pixels, pixels);
  draw(ctx);
  const texture = canvasTexture(canvas);
  texture.anisotropy = 8;
  return texture;
}

function drawGame(ctx, { event, result, white, black, moves }) {
  const lines = [`[Event "${event}"]`, `[Result "${result}"]`, `[WhiteElo "${white}"]`, `[BlackElo "${black}"]`, ...moves];
  ctx.fillStyle = "#262626";
  lines.forEach((line, i) => {
    ctx.font = `${i < 4 ? 400 : 600} 0.2px ${FONT}`;
    ctx.fillText(line, 0.1, 0.32 + i * 0.28);
  });
}

/** A sheet of paper with a folded corner and the first games of the file. */
const pageTexture = () => drawTexture(PAGE.width, PAGE.height, 240, (ctx) => {
  const { width, height, corner } = PAGE;
  const shape = (color, points) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    for (const [x, y] of points) ctx.lineTo(x, y);
    ctx.fill();
  };
  shape("#f5f5f5", [[0, 0], [width - corner, 0], [width, corner], [width, height], [0, height]]);
  shape("#c4c4c4", [[width - corner, 0], [width, corner], [width - corner, corner]]);
  PAGE_GAMES.forEach((game, i) => {
    ctx.save();
    ctx.translate((width - ENTRY.width) / 2, ENTRY.top + i * ENTRY.step);
    drawGame(ctx, game);
    ctx.restore();
  });
});

export function pgnGamesScene(world) {
  const { board, scores } = world;
  const tl = createTimeline();

  // Titles, on the flat stage
  const group = new THREE.Group();
  world.scene.add(group);
  const title = (value, size, y) => {
    const mesh = createText(value, { size, color: COLORS.text, weight: 600 });
    mesh.position.set(0, y, 0);
    group.add(mesh);
    return mesh;
  };
  const TITLE_Y = 3.85;
  const pageTop = PAGE.y + PAGE.height / 2 - VIEWS.page.y;  // on the flat stage
  const fileTitle = title("Lichess PGN file", 0.6, pageTop + 0.5);
  const boxTitle = title("1 box = 1 game", 0.6, TITLE_Y);
  /** A title with a number that changes. format: number -> text. */
  const countingTitle = (size, digits, start, format) => {
    const counter = createRunningText({ start, format, size, color: COLORS.text, digits, weight: 600 });
    counter.mesh.position.set(0, TITLE_Y, 0);
    group.add(counter.mesh);
    return counter;
  };
  const gameCounter = countingTitle(0.7, 16, 1, (count) => `${count.toLocaleString("en-US")} games`);
  const positionCounter = countingTitle(0.6, 16, 1, (count) => `${ordinal(count)} position`);

  // The page, and a copy of its first game that becomes the label of the box
  const page = createGlyph(pageTexture());
  page.scale.set(PAGE.width, PAGE.height, 1);
  page.position.set(PAGE.x, PAGE.y, PAGE.z);
  const label = createGlyph(drawTexture(ENTRY.width, ENTRY.height, 320, (ctx) => {
    ctx.fillStyle = "#f5f5f5";
    ctx.fillRect(0, 0, ENTRY.width, ENTRY.height);
    drawGame(ctx, PAGE_GAMES[0]);
  }));
  label.scale.set(ENTRY.width, ENTRY.height, 1);
  label.position.set(PAGE.x, PAGE.y + PAGE.height / 2 - ENTRY.top - ENTRY.height / 2, PAGE.z + 0.02);
  label.material.polygonOffset = true;  // it lies flat on the box
  label.material.polygonOffsetFactor = -2;
  for (const mesh of [page, label]) mesh.material.fog = false;

  const box = createOpenableBox();
  const field = createBoxField(FIELD_RADIUS, label.material.map.image);
  space.add(page, label, box.group, field.mesh);

  // The positions lie in the box, the first one on top
  const positions = positionsBeforeMoves(LICHESS_GAME);
  const slab = new THREE.BoxGeometry(BOARD.size, BOARD.thickness, BOARD.size);
  const slabSides = [0x5d7a43, 0x3d512c].map((color) => new THREE.MeshBasicMaterial({ color, fog: false }));
  const boards = positions.map(({ letters, marks }, i) => {
    const face = new THREE.MeshBasicMaterial({
      map: positionTexture(letters, marks, i < LARGE_TIMES.length ? 1024 : 512), color: 0xb8b8b8, fog: false,
    });
    const side = slabSides[i % 2];  // to see the single boards in the stack
    const mesh = new THREE.Mesh(slab, [side, side, face, side, side, side]);
    mesh.position.y = 0.08 + (positions.length - 1 - i) * BOARD.thickness;
    space.add(mesh);
    return mesh;
  });

  // 1. The flat board leaves, and the file appears
  for (const mesh of scores.group.children) fade(tl, mesh, 0, 0.4, 0);
  scores.game.clear(tl, 0);
  tl.to(board.root.position, { x: -22, duration: 0.9, ease: "power2.in" }, 0.1);
  tl.set(board.root, { visible: false }, 1);
  aim(tl, VIEWS.page, 0, 0.01);
  tl.set(shadows, { intensity: 1 }, 0);
  tl.set(box.group, { visible: false }, 0);
  for (const mesh of boards) tl.set(mesh, { visible: false }, 0);
  tl.set(space, { visible: true }, 0.8);
  fade(tl, page, 1, 0.3, 0.9);
  tl.from(page.position, { y: PAGE.y - 1.2, duration: 0.7, ease: "power2.out", immediateRender: false }, 0.9);
  fade(tl, fileTitle, 1, 0.4, 1.3);

  // 2. One game of the file becomes a box
  let at = 5;
  const highlight = new THREE.Color(COLORS.highlight);
  tl.set(label.material, { opacity: 1 }, at);
  tl.to(label.material.color, { r: highlight.r, g: highlight.g, b: highlight.b, duration: 0.3 }, at);
  at += 1;
  fade(tl, fileTitle, 0, 0.3, at);
  aim(tl, VIEWS.firstBox, at, 1.6);
  tl.set(box.group, { visible: true }, at + 0.5);
  tl.fromTo(box.group.position, { y: 9 }, { y: 0, duration: 1.1, ease: "bounce.out", immediateRender: false }, at + 0.5);
  at += 1.7;
  const labelScale = LABEL.width / ENTRY.width;
  tl.to(label.position, { z: 3.4, y: 2.6, duration: 0.6, ease: "power2.in" }, at);
  tl.to(label.position, { x: LABEL.x, duration: 1.2 }, at);
  tl.to(label.position, { z: BOX.depth / 2 + 0.004, y: LABEL.y, duration: 0.6, ease: "power2.out" }, at + 0.6);
  tl.to(label.scale, { x: LABEL.width, y: ENTRY.height * labelScale, duration: 1.2 }, at);
  tl.to(label.material.color, { r: 0.9, g: 0.9, b: 0.9, duration: 0.4 }, at + 1);
  popIn(tl, boxTitle, at + 1.2);

  // 3. All games of the file
  at += 4.4;
  for (const mesh of [page, boxTitle]) fade(tl, mesh, 0, 0.4, at);
  aim(tl, VIEWS.field, at, 4.2);
  tl.to(shadows, { intensity: 0, duration: 0.8 }, at + 0.3);
  tl.to(field, { reveal: 1, duration: 4, ease: "power1.in" }, at + 0.9);
  fade(tl, gameCounter.mesh, 1, 0.3, at + 0.8);
  tl.fromTo(gameCounter, { value: 1 }, { value: FILE_GAMES, duration: 4.1, ease: "power2.in", immediateRender: false }, at + 0.8);

  // 4. Back to one box, which opens
  at += 8;
  aim(tl, VIEWS.box, at, 3.4);
  fade(tl, gameCounter.mesh, 0, 0.4, at + 0.4);
  tl.to(shadows, { intensity: 1, duration: 0.8 }, at + 2.4);
  tl.to(field.mesh.material.color, { r: 0.3, g: 0.3, b: 0.3, duration: 1.4 }, at + 2);
  for (const mesh of boards) tl.set(mesh, { visible: true }, at + 3);
  box.open(tl, at + 3.5);

  // 5. The first boards come out one by one and large, the others quickly
  at += 6.4;
  aim(tl, VIEWS.boards, at, 1.6);
  fade(tl, field.mesh, 0, 1.2, at + 0.2);  // only this game matters now
  tl.set(field.mesh, { castShadow: false }, at + 0.8);
  tl.set(field, { reveal: 0 }, at + 1.5);
  const large = screenPlane(VIEWS.boards, 10.5), grid = screenPlane(VIEWS.boards, GRID.depth);
  const upright = { x: THREE.MathUtils.degToRad(90 - VIEWS.boards.elevation) };
  const move = (mesh, plane, x, y, tile, start, duration) => {
    const { x: px, y: py, z: pz } = plane.at(x, y);
    const scale = tile * plane.scale / BOARD.size;
    tl.to(mesh.position, { x: px, y: py, z: pz, duration }, start);
    tl.to(mesh.scale, { x: scale, y: scale, z: scale, duration }, start);
    tl.to(mesh.rotation, { ...upright, duration }, start);
  };
  /** Where board i ends, on the flat stage. */
  const gridPlace = (i) => ({
    x: (i % GRID.columns - (GRID.columns - 1) / 2) * GRID.step, y: GRID.top - Math.floor(i / GRID.columns) * GRID.step, tile: GRID.tile,
  });
  const toGrid = (i, start, duration) => {
    const { x, y, tile } = gridPlace(i);
    move(boards[i], grid, x, y, tile, start, duration);
  };
  /** Camera values that show board i of the grid in the centre, `size` stage units large. */
  const closeUp = (i, size) => {
    const { x, y, tile } = gridPlace(i);
    const front = BOARD.thickness / 2 * tile * grid.scale / BOARD.size;  // its face is in front of its centre
    const { x: px, y: py, z: pz } = grid.at(x, y);
    return { x: px, y: py, z: pz, distance: GRID.depth * tile / size + front };
  };
  const leaveBox = (i, start, duration) => {  // straight up first, not through the sides
    tl.to(boards[i].position, { y: BOX.height + 1.2, duration, ease: "power1.in" }, start);
    tl.to(boards[i].material[2].color, { r: 1, g: 1, b: 1, duration }, start);
    return start + duration;
  };
  LARGE_TIMES.forEach((time, i) => {
    const out = leaveBox(i, at, 0.45);
    move(boards[i], large, 0, LARGE.y, LARGE.tile, out, 0.9);
    if (i === 0) popIn(tl, positionCounter.mesh, out + 0.2);
    else tl.set(positionCounter, { value: i + 1 }, at);  // as soon as the board leaves the box
    at = out + 0.9 + time;
    toGrid(i, at, 0.8);
  });
  at += 0.3;
  for (let i = LARGE_TIMES.length; i < boards.length; i++) {
    toGrid(i, leaveBox(i, at, 0.3), 0.8);
    tl.set(positionCounter, { value: i + 1 }, at);
    at += Math.max(0.1, 0.3 - (i - LARGE_TIMES.length) * 0.03);
  }
  at += 1.2;
  const total = title(`This 1st game has ${boards.length} positions`, 0.6, TITLE_Y);  // other games are longer or shorter
  fade(tl, positionCounter.mesh, 0, 0.15, at);
  popIn(tl, total, at + 0.1);

  world.pgn = { group, box, label, field, boards, fieldView: VIEWS.field, positions, gridPlace, closeUp };
  hold(tl, 4);
  return tl;
}
