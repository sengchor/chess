// Scene 57: the policy logits, the end of the policy head. The table of the last scene has a score for each of the 4168
// moves. The five highest are read from it: the row is from_sq, the column is to_sq, and the board shows the move. One of
// them is not legal, because the network scores every move. The legal ones are chosen later, in ml/agent.py.
//
// These are the logits that forward() of ChessNet in ml/model.py returns. There is no softmax in the network.
//
// Uses:  policyReorder
// Adds:  policyLogits  { group, best }, best: the five moves, { from, to, score, legal }
import * as THREE from "three";
import { createMark, parsePlacement, positionTexture, squareToWorld } from "../lib/board.js";
import { COLORS, LAYER } from "../lib/config.js";
import { POSITION } from "../lib/convolution.js";
import { createArrow, createFlat, createGlyph, createText, outlineGeometry, placeText, textWidth } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { format } from "./36-block-convolution.js";
import { TITLE } from "./52-policy-planes.js";
import { AXIS, cellAt, MARK, nameOf, RED, RIGHT, TABLE, TEXT } from "./56-policy-reorder.js";

const WIDTH = 64 * TABLE.cell;
const LOGITS = { x: -4.85 };  // the table
const BOARD = { x: 0.55, y: TABLE.top - WIDTH / 2, size: WIDTH };
/** The list of the best moves. barX: where the bars start, longest: the bar of the highest score. */
const LIST = { x: 3.6, y: 2.15, step: 0.95, size: 0.42, barX: 5.15, longest: 1.65, height: 0.3, gap: 0.14, noteSize: 0.3 };
const COUNT = 5;

const MOVE_TIME = 1.1, FRAME_TIME = 0.6;
const STEPS = [3, 2, 2, 2.8, 2];  // how long each move is shown

export function policyLogitsScene(world) {
  const { group: lastGroup, table, logits, names } = world.policyReorder, letters = parsePlacement(POSITION);
  const best = logits.map((score, index) => ({ score, index })).sort((a, b) => b.score - a.score).slice(0, COUNT).map(({ score, index }) => {
    const from = Math.floor(index / 64), to = index % 64, target = letters[to];
    return { from, to, score, legal: !target || target !== target.toUpperCase() };  // these five are only wrong when a white piece is on to_sq
  });

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { weight = 400, color = COLORS.text } = {}) => add(createText(value, { size, color, weight }), x, y);
  const title = text("Policy logits", TITLE.size, LOGITS.x, PLANES.titleY, { weight: 600 });
  const boardTitle = text("White to move", TITLE.noteSize, BOARD.x, TABLE.top + AXIS.top);
  const listTitle = text("Highest scores", TITLE.size, 0, PLANES.titleY, { weight: 600 });
  listTitle.position.x = LIST.x + textWidth(listTitle) / 2;
  const caption = text("A logit is a raw score: higher means a better move", TEXT.size, 0, TEXT.y);

  // The board. In its group a square is 1 wide
  const root = add(new THREE.Group(), BOARD.x, BOARD.y);
  root.scale.set(BOARD.size / 8, BOARD.size / 8, 1);
  const pictures = [positionTexture(letters.map(() => null), [], 1024), positionTexture(letters, [], 1024, null)].map((texture, i) => {
    const picture = createGlyph(texture);
    picture.scale.setScalar(8);
    picture.position.z = [LAYER.squares, LAYER.pieces][i];  // the marks are between them
    root.add(picture);
    return picture;
  });

  // The frames around the row and the column of a move. They go from one move to the next
  const frame = (width, height) => add(createFlat(outlineGeometry(width + 2 * MARK.width, height + 2 * MARK.width, MARK.width), MARK.color), LOGITS.x, BOARD.y, MARK.z);
  const row = frame(WIDTH, TABLE.cell), column = frame(TABLE.cell, WIDTH);

  const moves = best.map(({ from, to, score, legal }, i) => {
    const y = LIST.y - i * LIST.step, cell = cellAt(LOGITS, from, to), color = legal ? COLORS.text : `#${new THREE.Color(RED).getHexString()}`;
    const name = createText(`${nameOf(from)} → ${nameOf(to)}`, { size: LIST.size, color, weight: 600 });
    placeText(name, LIST.x, y);
    const bar = createFlat(new THREE.PlaneGeometry(1, 1).translate(0.5, 0, 0), legal ? COLORS.highlight : RED);
    bar.position.set(LIST.barX, y, 0);
    const length = score / best[0].score * LIST.longest, value = createText(format(score), { size: LIST.size, color: COLORS.text, weight: 600 });
    bar.scale.set(0.001, LIST.height, 1);
    placeText(value, LIST.barX + length + LIST.gap, y);
    group.add(name, bar, value);
    let note = null;
    if (!legal) {
      note = createText("not legal: own pawn on d5", { size: LIST.noteSize, color, weight: 400 });
      placeText(note, LIST.x, y - 0.38);
      group.add(note);
    }
    const arrow = createArrow(legal ? COLORS.pickerHover : RED, 0.35);
    arrow.place(squareToWorld(from).clone(), squareToWorld(to).clone());
    arrow.group.position.z = LAYER.letters;
    root.add(arrow.group);
    const names = [
      text(nameOf(from), AXIS.size, LOGITS.x - WIDTH / 2 - AXIS.names, cell.y, { weight: 600 }), text(nameOf(to), AXIS.size, cell.x, TABLE.top + AXIS.names - 0.04, { weight: 600 }),
    ];
    return { cell, name, bar, length, value, note, names, arrow, marks: [from, to].map((sq) => createMark({ root }, sq)) };
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes) fade(tl, mesh, opacity, duration, at); };

  // 1. The new table goes to the left. It has the name of the last box of the policy head
  const kept = new Set([table, names.titles[1], ...names.axes, ...names.borders]);
  lastGroup.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.5;
  const shift = LOGITS.x - RIGHT.x;
  for (const { position } of kept) tl.to(position, { x: position.x + shift, duration: MOVE_TIME }, at);
  at += MOVE_TIME;
  fade(tl, title, 1, 0.3, at);
  fade(tl, caption, AXIS.opacity, 0.4, at + 0.8);
  at += 2.4;

  // 2. The board of the position
  showAll(pictures, 1, at, 0.4);
  fade(tl, boardTitle, 0.5, 0.3, at + 0.2);
  at += 1;

  // 3. The five highest scores
  fade(tl, listTitle, 1, 0.3, at);
  const show = ({ names: squares, arrow, marks }, on, time) => {
    showAll([...squares, ...arrow.meshes], on ? 1 : 0, time, 0.25);
    showAll(marks, on ? 0.6 : 0, time, 0.25);
  };
  const goTo = ({ cell }, time, duration) => {
    tl.to(row.position, { y: cell.y, duration }, time);
    tl.to(column.position, { x: cell.x, duration }, time);
  };
  moves.forEach((move, i) => {
    if (i === 0) {
      tl.set(row.position, { y: move.cell.y }, at);
      tl.set(column.position, { x: move.cell.x }, at);
      showAll([row, column], 1, at + 0.01);
    } else {
      show(moves[i - 1], false, at);
      goTo(move, at, FRAME_TIME);
    }
    const start = at + (i === 0 ? 0.3 : FRAME_TIME - 0.1);
    show(move, true, start);
    fade(tl, move.name, 1, 0.3, start + 0.4);
    tl.set(move.bar.material, { opacity: 1 }, start + 0.6);
    tl.to(move.bar.scale, { x: move.length, duration: 0.5 }, start + 0.6);
    fade(tl, move.value, 1, 0.2, start + 1);
    if (move.note) fade(tl, move.note, 1, 0.3, start + 1.1);
    at += STEPS[i] + (i === 0 ? 0 : 0.4);
  });

  // 4. Back to the best one
  show(moves[COUNT - 1], false, at);
  goTo(moves[0], at, FRAME_TIME);
  show(moves[0], true, at + FRAME_TIME - 0.1);

  world.policyLogits = { group, best };
  hold(tl, 5);
  return tl;
}
