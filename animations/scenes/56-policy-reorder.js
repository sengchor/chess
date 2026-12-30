// Scene 56: Reorder. The numbers of the list get the indices of scenes 10 and 12. The list folds into a table with 64 numbers
// in a row: a row is a plane, so it is to_sq, and a column is from_sq. In move_to_index() it is the other way round. So each
// column becomes a row of the new table, which looks as the one at the end of scene 12. The planes for underpromotions have
// a number for every from_sq, but a pawn can only promote from the 7th rank. A board shows it, in the place of the numbers
// that are done. These 72 numbers go to the end, and the other 504 are dropped. Then both tables are there again.
//
// This is .index_select(1, self.policy_index) in forward() of ChessNet, and policy_gather_index(), in ml/model.py.
//
// Uses:  policyFilter, policyOutput, policyFlatten
// Adds:  policyReorder  { group, table, logits, names }, table: the mesh of the new table, logits: its 4168 numbers,
//        names: { titles, axes, borders } of the new table
import * as THREE from "three";
import { createMark, createPiece, positionTexture, squareToWorld } from "../lib/board.js";
import { COLORS, GROUP_COLORS, LAYER } from "../lib/config.js";
import { BEHIND } from "../lib/convolution.js";
import { createState, part } from "../lib/numbers3d.js";
import { createArrow, createFlat, createGlyph, createText, outlineGeometry, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { COORDINATE, TITLE } from "./52-policy-planes.js";
import { BRIGHTEST, cellColor } from "./53-policy-filter.js";
import { COUNT, LIST, numberAt } from "./55-policy-flatten.js";

const NORMAL = 64 * 64, MOVES = NORMAL + 72;
/** Both tables. x: the centre, top: the upper edge. gap: before the underpromotions. */
const LEFT = { x: -3.75, rows: 73 };
export const RIGHT = { x: 4.05, rows: 66 };
export const TABLE = { top: 2.62, cell: 0.0735, gap: 0.1 }, WIDTH = 64 * TABLE.cell;
export const AXIS = { size: 0.34, opacity: 0.7, top: 0.48, side: 0.7, names: 0.24, z: 0.7 };  // from the edges of a table. names: of single squares
export const TEXT = { size: 0.38, y: -3.4 };
export const MARK = { color: GROUP_COLORS.blue, width: 0.025, z: 0.6 };
/** The board with the pawns that promote. It is a bit smaller than the table, so that a to h fit below it. */
const BOARD = { size: 4.32, z: 0.3 };
const RANK_7 = 48;
/** For what is not used, here and in scene 57. */
export const RED = 0xe05a4f;
const DROPPED = 0.35;  // opacity over the numbers that are dropped

const FOLD_TIME = 3.5, FOLD_WAVE = 0.3;
const FIRST_TIME = 2.2, OTHERS_TIME = 7.5, PROMOTION_TIME = 3.2;
/** How long one number flies, as a part of the time. A stripe is short on its way, so that the blue frames stay close to it. */
const WAVE = { others: 0.1, promotions: 0.4 };
const LANDED = 0.8;  // the part of the way after which a stripe is seen in its row

const { lerp } = THREE.MathUtils;
/** The centre of a cell. */
export const cellAt = ({ x }, row, col) => ({
  x: x + (col - 31.5) * TABLE.cell, y: TABLE.top - (row + 0.5) * TABLE.cell - (row >= 64 ? TABLE.gap : 0),
});
export const nameOf = (sq) => `${"abcdefgh"[sq % 8]}${Math.floor(sq / 8) + 1}`;

/** For each move index its place in the list, as policy_gather_index(). */
const ORDER = Array.from({ length: MOVES }, (_, index) => {
  if (index < NORMAL) return (index % 64) * 64 + Math.floor(index / 64);
  const rest = index - NORMAL;
  return (64 + rest % 9) * 64 + 48 + Math.floor(rest / 9);
});

export function policyReorderScene(world) {
  const { values } = world.policyFilter;
  const numbers = Array.from({ length: COUNT }, (_, i) => numberAt(values, i)), logits = ORDER.map((i) => numbers[i]);

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text } = {}) => add(createText(value, { size, color, weight }), x, y);
  const css = (color) => `#${new THREE.Color(color).getHexString()}`;

  /** Many squares in one mesh. list: their numbers, order: which one is drawn first. */
  const color = new THREE.Color(), matrix = new THREE.Matrix4(), size = new THREE.Vector3();
  const createSquares = (list, order) => {
    const mesh = add(new THREE.InstancedMesh(unitPlane, createFlat(unitPlane, 0xffffff).material, list.length), 0, 0);
    mesh.frustumCulled = false;
    order.forEach((i, slot) => mesh.setColorAt(slot, color.set(cellColor(list[i], BRIGHTEST.output))));
    return {
      mesh,
      /** place(i) gives { x, y, z, w, h, angle }. */
      draw(place) {
        order.forEach((i, slot) => {
          const { x, y, z, w, h, angle = 0 } = place(i);
          mesh.setMatrixAt(slot, matrix.makeRotationZ(angle).scale(size.set(w, h, 1)).setPosition(x, y, z));
        });
        mesh.instanceMatrix.needsUpdate = true;
      },
    };
  };
  const indexes = numbers.map((_, i) => i);
  const old = createSquares(numbers, indexes.toSorted((a, b) => numbers[a] - numbers[b]));  // the bright ones last, as in scene 55
  const next = createSquares(logits, indexes.slice(0, MOVES));

  // The titles, the names of the rows and columns, and the borders
  const createTable = (table, { title, size, top, side, formula }) => {
    const { x, rows } = table, left = x - WIDTH / 2, middle = TABLE.top - WIDTH / 2;
    const sideName = text(side, AXIS.size, left - AXIS.side, middle);
    sideName.rotation.z = Math.PI / 2;
    const border = (from, to, columns = 64) => {
      const height = (to - from) * TABLE.cell, { y } = cellAt(table, from, 0);
      return add(createFlat(outlineGeometry(columns * TABLE.cell + 0.04, height + 0.04, 0.02), BEHIND.color),
        x - (64 - columns) / 2 * TABLE.cell, y + TABLE.cell / 2 - height / 2, 0.3);
    };
    return {
      titles: [text(title, TITLE.size, x, PLANES.titleY, { weight: 600 }), text(size, TITLE.noteSize, x, PLANES.sizeY)],
      axes: [text(top, AXIS.size, x, TABLE.top + AXIS.top), sideName],
      borders: [border(0, 64), border(64, rows)],
      formula: text(formula, TEXT.size, x, TEXT.y),
    };
  };
  const before = createTable(LEFT, { title: "Flatten", size: "4672", top: "from_sq", side: "to_sq", formula: "index = to_sq × 64 + from_sq" });
  const after = createTable(RIGHT, { title: "Reorder", size: "4168", top: "to_sq", side: "from_sq", formula: "index = from_sq × 64 + to_sq" });

  // A row and a column of a table, with the names of their squares
  const createFrame = ({ x }, row, col, rows, columns) => {
    const { x: left, y: top } = cellAt({ x }, row, col), width = columns * TABLE.cell, height = rows * TABLE.cell;
    return add(createFlat(outlineGeometry(width + 2 * MARK.width, height + 2 * MARK.width, MARK.width), MARK.color),
      left + (width - TABLE.cell) / 2, top - (height - TABLE.cell) / 2, MARK.z);
  };
  const topName = ({ x }, col, name) => text(name, AXIS.size, cellAt({ x }, 0, col).x, TABLE.top + AXIS.names - 0.04, { weight: 600 });
  const sideName = ({ x }, row, name) => text(name, AXIS.size, x - WIDTH / 2 - AXIS.names, cellAt({ x }, row, 0).y, { weight: 600 });

  // The column and the row in use
  const column = createFrame(LEFT, 0, 0, 64, 1), row = createFrame(RIGHT, 0, 0, 1, 64);
  const starts = [column.position.x, row.position.y];
  const firstNames = [topName(LEFT, 0, "a1"), sideName(RIGHT, 0, "a1")];
  for (const { position } of [...firstNames, ...before.axes, ...after.axes]) position.z = AXIS.z;  // above the numbers that fly

  // The underpromotions: only the columns of the 7th rank are used
  const used = createFrame(LEFT, 64, 48, 9, 8), result = createFrame(RIGHT, 64, 0, 2, 64);
  const unused = [[0, 48], [56, 8]].map(([col, columns]) => {
    const { x, y } = cellAt(LEFT, 68, col), cover = add(createFlat(unitPlane, RED), x + (columns - 1) / 2 * TABLE.cell, y, 0.25);
    cover.scale.set(columns * TABLE.cell, 9 * TABLE.cell, 1);
    return cover;
  });
  const underTitles = [text("Underpromotions", TITLE.size, LEFT.x, PLANES.titleY, { weight: 600 }), text("9 planes × 8 squares", TITLE.noteSize, LEFT.x, PLANES.sizeY)];
  const promotion = text("Pawns promote from the 7th rank: 9 × 8 = 72", TEXT.size, LEFT.x, TEXT.y);
  const dropped = text("The other 504 numbers are dropped", TEXT.size, LEFT.x, TEXT.y);
  const total = [["4096", css(COLORS.highlight)], [" + ", COLORS.text], ["72", css(COLORS.added)], [" = 4168 moves", COLORS.text]]
    .map(([value, textColor]) => createText(value, { size: TEXT.size, color: textColor, weight: 600 }));
  let x = RIGHT.x - total.reduce((sum, mesh) => sum + textWidth(mesh), 0.12) / 2;
  for (const mesh of total) {
    x = placeText(mesh, x, TEXT.y) + 0.04;
    group.add(mesh);
  }

  // The board: a pawn on each square of the 7th rank. In its group a square is 1 wide
  const root = add(new THREE.Group(), LEFT.x, TABLE.top - BOARD.size / 2, BOARD.z), step = BOARD.size / 8;
  root.scale.set(step, step, 1);
  const squares = createGlyph(positionTexture(new Array(64).fill(null), [], 512));
  squares.scale.setScalar(8);
  root.add(squares);
  const pawns = Array.from({ length: 8 }, (_, file) => {
    const sq = RANK_7 + file, pawn = createPiece("P"), arrow = createArrow(COLORS.pickerHover, 0.3);
    squareToWorld(sq, pawn.position).z = LAYER.flying;  // above the arrows
    pawn.material.opacity = 0;
    arrow.place(squareToWorld(sq).clone(), squareToWorld(sq + 8).clone());
    arrow.group.position.z = LAYER.letters;
    root.add(pawn, arrow.group);
    return { pawn, arrow, mark: createMark({ root }, sq, COLORS.added) };
  });
  const [files, ranks] = [
    (i) => [LEFT.x + (i - 3.5) * step, TABLE.top - BOARD.size - COORDINATE.gap],
    (i) => [LEFT.x - BOARD.size / 2 - COORDINATE.gap, TABLE.top - (7.5 - i) * step],
  ].map((place, side) => Array.from({ length: 8 }, (_, i) => text(["abcdefgh", "12345678"][side][i], COORDINATE.size, ...place(i))));

  /** done: the list becomes a table, from 0 to 1. At 0 it is the list at the end of scene 55. normal: the size of the first 4096. */
  const fold = createState({ done: 0, normal: 1 }, ({ done, normal }) => {
    const step = LIST.width / COUNT;
    old.draw((i) => {
      const way = part(done * (1 + FOLD_WAVE), i / COUNT, FOLD_WAVE), target = cellAt(LEFT, Math.floor(i / 64), i % 64);
      const size = i < NORMAL ? normal : 1;
      return {
        x: lerp(LIST.x + (i + 0.5) * step, target.x, way), y: lerp(LIST.y, target.y, way), z: way > 0 && way < 1 ? 0.4 : 0.2,
        w: size * lerp(LIST.thinnest, TABLE.cell, way), h: size * lerp(LIST.height, TABLE.cell, way),
      };
    });
  });
  /** How much of the new table is done, each from 0 to 1. first: column a1, others: the 63 others, promotions: the last 72. */
  const wayOf = (promotions, rest) => part(promotions * (1 + WAVE.promotions), rest / 72, WAVE.promotions);
  const blue = new THREE.Color(COLORS.added);
  const work = createState({ first: 0, others: 0, promotions: 0 }, ({ first, others, promotions }) => {
    next.draw((index) => {
      const i = ORDER[index], square = Math.floor(index / 64), rest = index - NORMAL;
      if (rest < 0) {  // the whole column flies as one strip, and turns on its way
        const way = square === 0 ? first : part(others * (1 + WAVE.others), startOf(square), WAVE.others);
        const from = cellAt(LEFT, 31.5, square), to = cellAt(RIGHT, square, 31.5);
        const angle = way * Math.PI / 2, along = (index % 64 - 31.5) * TABLE.cell, size = way === 0 ? 0 : TABLE.cell;
        return {
          x: lerp(from.x, to.x, way) + along * Math.sin(angle), y: lerp(from.y, to.y, way) - along * Math.cos(angle), z: way < 1 ? 0.5 : 0.2,
          w: size, h: size, angle,
        };
      }
      const way = wayOf(promotions, rest), size = way === 0 ? 0 : TABLE.cell;
      const source = cellAt(LEFT, Math.floor(i / 64), i % 64), target = cellAt(RIGHT, square, index % 64);
      return { x: lerp(source.x, target.x, way), y: lerp(source.y, target.y, way), z: way < 1 ? 0.5 : 0.2, w: size, h: size };
    });
    // Nearly all numbers of the underpromotions are dark. They are blue on their way, so that they can be seen
    for (let rest = 0; rest < 72; rest++) {
      const tint = Math.sin(wayOf(promotions, rest) * Math.PI) ** 0.5;
      next.mesh.setColorAt(NORMAL + rest, color.set(cellColor(logits[NORMAL + rest], BRIGHTEST.output)).lerp(blue, tint));
    }
    next.mesh.instanceColor.needsUpdate = true;
    // The column that leaves, and the row where a stripe lands
    const [leaving, landing] = [0, LANDED * WAVE.others].map((delay) => {
      let square = 0;
      while (others > 0 && square < 63 && startOf(square + 1) + delay <= others * (1 + WAVE.others)) square++;
      return square;
    });
    column.position.x = starts[0] + leaving * TABLE.cell;
    row.position.y = starts[1] - landing * TABLE.cell;
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };
  const showTitles = ([title, size], at) => {
    fade(tl, title, 1, 0.3, at);
    fade(tl, size, 0.5, 0.3, at + 0.1);
  };

  // 1. Only the list stays. It folds into rows of 64 numbers: one row for each plane
  tl.set(old.mesh.material, { opacity: 1 }, 0);
  tl.set(world.policyFlatten.list.material, { opacity: 0 }, 0);
  for (const { group: last } of [world.policyPlanes, world.policyFilter, world.policyOutput, world.policyFlatten]) {
    last.traverse((mesh) => { if (mesh.material && mesh !== world.policyFlatten.list) fade(tl, mesh, 0, 0.4, 0); });
  }
  let at = 0.6;
  tl.to(fold, { done: 1, duration: FOLD_TIME, ease: "none" }, at);
  showTitles(before.titles, at);
  at += FOLD_TIME + 0.1;
  showAll(before.borders, 1, at);
  showAll(before.axes, AXIS.opacity, at + 0.2);
  fade(tl, before.formula, AXIS.opacity, 0.3, at + 0.5);
  at += 1.6;

  // 2. The new table, with the index the other way round
  showTitles(after.titles, at);
  showAll(after.borders, 1, at);
  showAll(after.axes, AXIS.opacity, at + 0.2);
  fade(tl, after.formula, AXIS.opacity, 0.3, at + 0.5);
  at += 1.8;

  // 3. Each column becomes a row: first all moves from a1, then the others
  tl.set(next.mesh.material, { opacity: 1 }, at);
  showAll([column, row, ...firstNames], 1, at);
  at += 0.7;
  tl.to(work, { first: 1, duration: FIRST_TIME, ease: "power1.inOut" }, at);
  at += FIRST_TIME + 0.8;
  showAll(firstNames, 0, at);
  tl.to(work, { others: 1, duration: OTHERS_TIME, ease: "none" }, at);
  at += OTHERS_TIME + 0.2;
  showAll([column, row], 0, at);
  at += 3;  // time to look at both tables

  // 4. The underpromotions. The other numbers are done, so a board takes their place
  showAll([...before.titles, ...before.axes, before.borders[0], before.formula, after.formula], 0, at);
  tl.to(fold, { normal: 0, duration: 0.5 }, at);
  at += 1.5;  // first only the 9 planes are there
  showTitles(underTitles, at);
  fade(tl, squares, 1, 0.4, at);
  showAll([...files, ...ranks], COORDINATE.opacity, at + 0.1);
  at += 1;
  fade(tl, ranks[6], 1, 0.3, at);
  pawns.forEach(({ pawn, mark, arrow }, file) => {
    const start = at + file * 0.08;
    fade(tl, mark, 0.75, 0.3, start);
    fade(tl, pawn, 1, 0.3, start);
    showAll(arrow.meshes, 1, start + 1.1);
  });
  at += 2.4;
  // Only these 8 squares are used in the 9 planes
  fade(tl, promotion, 1, 0.3, at);
  fade(tl, used, 1, 0.3, at);
  at += 1.8;
  tl.to(work, { promotions: 1, duration: PROMOTION_TIME, ease: "none" }, at);
  at += PROMOTION_TIME + 0.4;
  fade(tl, result, 1, 0.3, at - 0.3);
  fade(tl, promotion, 0, 0.3, at);
  at += 0.4;
  showAll(unused, DROPPED, at, 0.5);
  fade(tl, dropped, 1, 0.3, at);
  at += 2.6;

  // 5. The board leaves, and both tables are there again
  showAll([squares, ...files, ...ranks, ...underTitles, dropped], 0, at);
  for (const { pawn, mark, arrow } of pawns) showAll([pawn, mark, ...arrow.meshes], 0, at);
  at += 0.5;
  tl.to(fold, { normal: 1, duration: 0.5 }, at);
  showTitles(before.titles, at);
  fade(tl, before.borders[0], 1, 0.3, at);
  showAll(before.axes, AXIS.opacity, at + 0.2);
  at += 1.4;
  showAll(total, 1, at);

  world.policyReorder = { group, table: next.mesh, logits, names: after };
  hold(tl, 5);
  return tl;
}

/** When the row of a square starts, from 0 to 1: slow at first, then faster. */
function startOf(square) {
  return ((square - 1) / 63) ** 0.6;
}
