// Scene 10: move_to_index() turns from_sq and to_sq into one integer, from_sq * 64 + to_sq.
// The grid has a row for every from_sq and a column for every to_sq, so every move has its own cell.
//
// At the end all 4096 pairs run through: one from_sq reaches 64 squares and fills one row of the
// grid, and then the other 63 follow faster and faster.
//
// First it shows that there are two kinds of moves for the index. This scene is about normal moves and
// queen promotions, with White to move: both give 0 to 4095. Underpromotions come in scene 11 and 12.
// The values are checked with move_to_index().
//
// Uses:  board, meta, ep.indices, repetition
// Adds:  moveIndex  { group, marks, queen }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createMark, createPiece, playMove, resetPieces, squareToWorld } from "../lib/board.js";
import { createArrow, createCounter, createFlat, createGlyph, createText, gridTexture, placeText, unitPlane } from "../lib/shapes.js";
import { LEGEND_BOARD_X } from "../lib/legend.js";
import { PANEL } from "../lib/meta.js";
import { TILE } from "../lib/panel.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

/** piece: the square where it stands at the start of the game, a1 = 0. */
const EXAMPLES = [
  { name: "e2 → e4", piece: 12, from: 12, to: 28 },
  { name: "g1 → f3", piece: 6, from: 6, to: 21 },
  { name: "a7 → a8 = Q", piece: 8, from: 48, to: 56, promotes: true },
];
/** The two kinds of moves, shown first. Their names are the titles of this scene and of scene 12. */
const KINDS = [
  { name: "move (normal + q promotion)", y: 2.35, at: 1.1, tiles: [["P", "normal"], ["Q", "queen"]] },
  { name: "move (underpromotions)", y: -0.85, at: 2.3, tiles: [["N", "knight"], ["B", "bishop"], ["R", "rook"]] },
];
const KIND = { size: 1.1, step: 1.45, tileY: -1.05, labelY: -1.85 };  // y from the name
const TITLE_Y = 3.6;
const INTRO_END = 5.6;  // the first kind becomes the title
const FIRST_START = INTRO_END + 1.6;
const RESULT_HOLD = 3;  // how long an index stays before the next example
/** The run through all moves: until which from_sq, and in how many seconds. */
const SWEEP = [
  { rows: 1, time: 7, ease: "power1.in", pause: 1.8 },  // a1 to every square, one by one
  { rows: 2, time: 3, ease: "none", pause: 0.3 },
  { rows: 3, time: 1.6, ease: "none", pause: 0 },
  { rows: 64, time: 9, ease: "none", pause: 0 },        // all the others
];
const FAST_FROM = 3;  // the first from_sq of the last part, where the board stays yellow
const BLACK_ROOK = 56, BLACK_PAWN = 48;  // make room for the promotion

const NAME_Y = 2.97, LABEL_Y = 2.37, SLOT_Y = 1.72;
const SLOTS = {
  from_sq: { x: PANEL.left + 0.65, width: 1.3 },
  to_sq: { x: PANEL.left + 3.45, width: 1.3 },
  index: { x: PANEL.left + 5.6, width: 1.6 },
};
const GRID = { left: 2.5, top: 0.2, size: 4.2 };
const CELL = GRID.size / 64;
const INDEX_OPACITY = 0.5;  // square numbers on the board

export function moveIndexScene(world) {
  const { board, meta, ep, repetition } = world;
  const { pieces } = board;

  const group = new THREE.Group();
  const queen = createPiece("Q");
  queen.material.opacity = 0;
  board.root.add(queen);
  world.scene.add(group);
  const moveIndex = world.moveIndex = { group, queen, marks: [] };

  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400, z = 0 } = {}) =>
    add(createText(value, { size, color, weight }), x, y, z);

  const kindsTitle = text("2 kinds of moves", 0.6, 0, 0, { weight: 600 });
  placeText(kindsTitle, PANEL.left, TITLE_Y);
  const kinds = KINDS.map(({ name, y, at, tiles }) => {
    const heading = text(name, 0.6, 0, 0, { weight: 600 });
    placeText(heading, PANEL.left, y);
    const others = tiles.flatMap(([letter, label], i) => {
      const x = PANEL.left + KIND.size / 2 + i * KIND.step;
      const tile = add(createFlat(unitPlane, COLORS.darkSquare), x, y + KIND.tileY);
      tile.scale.setScalar(KIND.size);
      const icon = add(createPiece(letter), x, y + KIND.tileY, LAYER.pieces);
      icon.scale.multiplyScalar(KIND.size);
      icon.material.opacity = 0;
      return [tile, icon, text(label, 0.36, x, y + KIND.labelY)];
    });
    return { heading, others, at };
  });
  const title = kinds[0].heading;
  const slots = Object.entries(SLOTS).map(([name, { x, width }]) => {
    const tile = add(createFlat(unitPlane, COLORS.emptySlot), x, SLOT_Y);
    tile.scale.set(width, 0.8, 1);
    return { tile, label: text(name, 0.38, x, LABEL_Y) };
  });
  const times = text("× 64", 0.56, 3.05, SLOT_Y), plus = text("+", 0.56, 3.75, SLOT_Y);
  const equals = text("=", 0.56, 5.65, SLOT_Y);

  const axes = [text("from_sq", 0.38, 1.45, GRID.top - GRID.size / 2), text("to_sq", 0.38, GRID.left + GRID.size / 2, 0.95)];
  axes[0].rotation.z = Math.PI / 2;
  const background = add(createFlat(unitPlane, COLORS.emptySlot), GRID.left + GRID.size / 2, GRID.top - GRID.size / 2);
  const lines = add(createGlyph(gridTexture()), background.position.x, background.position.y, 0.03);
  background.scale.setScalar(GRID.size);
  lines.scale.setScalar(GRID.size);
  const total = text("64 × 64 = 4096 moves", 0.42, background.position.x, -4.3);

  const oneRow = text("1 from_sq = 64 moves", 0.42, background.position.x, -4.3);

  /** Light band over a whole row or column of the grid. */
  const band = (isRow, i) => {
    const offset = (i + 0.5) * CELL;
    const mesh = add(createFlat(unitPlane, COLORS.highlight),
      isRow ? background.position.x : GRID.left + offset, isRow ? GRID.top - offset : background.position.y, 0.04);
    mesh.scale.set(isRow ? GRID.size : CELL, isRow ? CELL : GRID.size, 1);
    return mesh;
  };

  const tl = createTimeline();

  // The meta array and the repetition panel leave. The board already shows the start position
  for (const mesh of [...meta.group.children, ...repetition.group.children]) fade(tl, mesh, 0, 0.4, 0);
  for (const mesh of ep.indices) fade(tl, mesh, INDEX_OPACITY, 0.4, 0.5);

  // Two kinds of moves. The first one is explained now
  fade(tl, kindsTitle, 1, 0.4, 0.5);
  for (const { heading, others, at } of kinds) {
    fade(tl, heading, 1, 0.3, at);
    others.forEach((mesh, i) => fade(tl, mesh, 1, 0.3, at + 0.3 + Math.floor(i / 3) * 0.15));  // tile by tile
  }
  for (const mesh of [kindsTitle, ...kinds[0].others, kinds[1].heading, ...kinds[1].others]) fade(tl, mesh, 0, 0.3, INTRO_END);
  tl.to(title.position, { y: TITLE_Y, duration: 0.6 }, INTRO_END + 0.1);

  slots.forEach(({ tile, label }, i) => {
    if (i === 2) return;  // the index comes with the first result
    fade(tl, tile, 1, 0.4, INTRO_END + 0.7);
    fade(tl, label, 1, 0.4, INTRO_END + 0.7);
  });

  /** A square's number appears on the board on a dark tile, and flies to its slot. */
  const flyFromBoard = (sq, slot, at) => {
    const { x, y } = squareToWorld(sq);
    const target = { x: slot.x, y: SLOT_Y, duration: 0.8 };
    const tile = add(createFlat(unitPlane, COLORS.emptySlot), x + LEGEND_BOARD_X, y, LAYER.flying);
    tile.scale.setScalar(TILE);
    const number = text(String(sq), 0.66, x + LEGEND_BOARD_X, y, { weight: 600, z: LAYER.flying + 0.01 });
    fade(tl, tile, 1, 0.15, at);
    popIn(tl, number, at);
    tl.to(tile.position, target, at + 0.6);
    tl.to(number.position, target, at + 0.6);
    tl.to(tile.scale, { y: 0.8, duration: 0.8 }, at + 0.6);
    fade(tl, tile, 0, 0.1, at + 1.4);
    return number;
  };

  let shown = [];  // what belongs to the current example only
  let at = FIRST_START;
  EXAMPLES.forEach(({ name, piece, from, to, promotes }, i) => {
    if (i > 0) {
      // The last example leaves, and the board is set up for the next one
      for (const mesh of [...shown, ...moveIndex.marks]) fade(tl, mesh, 0, 0.3, at - 0.9);
      resetPieces(tl, board, at - 0.9);
      if (promotes) {
        const start = at + 0.1;
        for (const sq of [BLACK_ROOK, BLACK_PAWN, piece]) fade(tl, pieces[sq], 0, 0.25, start);
        const { x, y } = squareToWorld(from);
        tl.set(pieces[piece].position, { x, y }, start + 0.3);
        fade(tl, pieces[piece], 1, 0.25, start + 0.35);
      }
    }

    const moveAt = at + (promotes ? 0.9 : 0);
    const nameText = text(name, 0.5, 0, 0, { color: COLORS.mutedText });
    placeText(nameText, PANEL.left, NAME_Y);
    fade(tl, nameText, 1, 0.3, moveAt);
    moveIndex.marks = playMove(tl, board, pieces[piece], from, to, moveAt);
    if (promotes) {
      const { x, y } = squareToWorld(to);
      queen.position.set(x, y, LAYER.pieces);
      fade(tl, pieces[piece], 0, 0.2, moveAt + 0.7);
      fade(tl, queen, 1, 0.2, moveAt + 0.7);
    }
    const fromNumber = flyFromBoard(from, SLOTS.from_sq, moveAt + 1);
    const toNumber = flyFromBoard(to, SLOTS.to_sq, moveAt + 1.4);

    // The grid, only once
    let cellAt = moveAt + 3;
    if (i === 0) {
      for (const mesh of [background, lines, ...axes]) fade(tl, mesh, 1, 0.4, cellAt);
      cellAt += 0.8;
    }

    // The row of from_sq and the column of to_sq
    const rowY = GRID.top - (from + 0.5) * CELL, columnX = GRID.left + (to + 0.5) * CELL;
    const rowLabel = text(String(from), 0.42, GRID.left - 0.36, rowY, { weight: 600 });
    const columnLabel = text(String(to), 0.42, columnX, GRID.top + 0.27, { weight: 600 });
    [[rowLabel, band(true, from), times], [columnLabel, band(false, to), plus]].forEach(([label, mesh, sign], step) => {
      const bandAt = cellAt + step * 0.7;
      popIn(tl, label, bandAt);
      fade(tl, mesh, 0.35, 0.25, bandAt);
      fade(tl, mesh, 0, 0.4, cellAt + 2);
      if (i === 0) fade(tl, sign, 1, 0.3, bandAt);
    });

    // They cross at the cell of the move
    const cell = add(createFlat(unitPlane, COLORS.highlight), columnX, rowY, 0.05);
    cell.scale.setScalar(CELL * 2.4);
    popIn(tl, cell, cellAt + 1.4);
    const resultAt = cellAt + 1.6;
    const index = text(String(from * 64 + to), 0.66, SLOTS.index.x, SLOT_Y, { weight: 600, z: LAYER.flying });
    if (i === 0) for (const mesh of [equals, slots[2].tile, slots[2].label]) fade(tl, mesh, 1, 0.3, cellAt + 1.4);
    popIn(tl, index, resultAt);

    shown = [nameText, fromNumber, toNumber, rowLabel, columnLabel, cell, index];
    at = resultAt + RESULT_HOLD + 0.9;
  });

  // All moves in fast motion, on an empty board
  const sweepAt = at + 0.1;
  for (const mesh of [...shown, ...moveIndex.marks, queen, ...pieces.filter(Boolean)]) fade(tl, mesh, 0, 0.4, at - 0.9);
  const sweep = createSweep(board, add);
  for (const mesh of sweep.counters) fade(tl, mesh, 1, 0.1, sweepAt);
  let endAt = sweepAt + 0.3;
  SWEEP.forEach(({ rows, time, ease, pause }, i) => {
    tl.to(sweep, { progress: rows * 64, duration: time, ease }, endAt);
    endAt += time;
    if (i === 0) fade(tl, oneRow, 1, 0.3, endAt);
    endAt += pause;
  });

  // The grid is full, and the board goes back to the start position
  fade(tl, oneRow, 0, 0.2, endAt);
  fade(tl, total, 1, 0.4, endAt + 0.3);
  tl.to(sweep, { boardOpacity: 0, duration: 0.5, ease: "none" }, endAt + 0.4);
  resetPieces(tl, board, endAt + 0.4);

  hold(tl, 2.5);
  return tl;
}

/**
 * Runs through all moves in the order of their index. A timeline changes two values:
 *   progress      number of moves done, 0 to 4096
 *   boardOpacity  of the marks on the board
 * Everything is drawn from these two, so it also works when the timeline jumps or runs backwards.
 */
function createSweep(board, add) {
  // Filled cells of the grid, growing from the top left corner
  const corner = new THREE.PlaneGeometry(1, 1).translate(0.5, -0.5, 0);
  const [fullRows, lastRow] = [0, 1].map(() => {
    const mesh = add(createFlat(corner, COLORS.highlight), GRID.left, GRID.top, 0.01);
    mesh.material.opacity = 0.85;
    return mesh;
  });

  const counters = Object.values(SLOTS).map(({ x }, i) => {
    const counter = createCounter({ size: 0.66, color: COLORS.text, weight: 600, digits: i === 2 ? 4 : 2 });
    add(counter.mesh, x, SLOT_Y, LAYER.flying);
    return counter;
  });

  // On the board: a mark on every square reached so far, and an arrow between the centres of the two
  // squares. "from" stands at the bottom and "to" at the top, clear of the arrow, which points up
  const marks = board.squares.map((_, sq) => createMark(board, sq));
  const [fromLabel, toLabel] = [["from", -0.27], ["to", 0.27]].map(([word, offset]) => {
    const tile = createFlat(unitPlane, COLORS.emptySlot);
    const label = createText(word, { size: 0.42, color: "#ffffff", weight: 600 });
    tile.scale.set(TILE, 0.36, 1);
    board.root.add(tile, label);
    return (sq, opacity) => {
      const { x, y } = squareToWorld(sq);
      tile.position.set(x, y + offset, LAYER.letters);
      label.position.set(x, y + offset + 0.02, LAYER.letters + 0.01);
      tile.material.opacity = label.material.opacity = opacity;
    };
  });
  const arrow = createArrow(COLORS.hint);
  arrow.group.position.z = LAYER.pieces;
  board.root.add(arrow.group);

  let progress = 0, boardOpacity = 1;
  const draw = () => {
    const done = Math.floor(progress), started = done > 0;
    const index = Math.max(done - 1, 0), from = index >> 6, to = index & 63;
    const isFast = from >= FAST_FROM;  // the numbers keep running, but the board would only flicker

    fullRows.visible = from > 0;
    fullRows.scale.set(GRID.size, from * CELL, 1);
    lastRow.visible = started;
    lastRow.position.y = GRID.top - from * CELL;
    lastRow.scale.set((to + 1) * CELL, CELL, 1);
    [from, to, index].forEach((value, i) => counters[i].set(value));

    marks.forEach((mark, sq) => { mark.material.opacity = started && (isFast || sq <= to) ? 0.6 * boardOpacity : 0; });
    const toOpacity = started && !isFast && to !== from ? boardOpacity : 0;
    fromLabel(from, started ? boardOpacity : 0);
    toLabel(to, toOpacity);
    arrow.place(squareToWorld(from), squareToWorld(to));
    for (const mesh of arrow.meshes) mesh.material.opacity = toOpacity;
  };
  draw();

  return {
    counters: counters.map(({ mesh }) => mesh),
    get progress() { return progress; },
    set progress(value) { progress = value; draw(); },
    get boardOpacity() { return boardOpacity; },
    set boardOpacity(value) { boardOpacity = value; draw(); },
  };
}
