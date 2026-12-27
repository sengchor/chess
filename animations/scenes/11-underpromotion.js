// Scene 11: a pawn on the last rank becomes a queen, knight, bishop or rook. The last three are
// underpromotions. All four have the same from_sq and to_sq, so from_sq * 64 + to_sq cannot tell
// them apart, and move_to_index() gives the underpromotions their own indices.
//
// Only the pawn is on the board. The choice looks like in the game, see lib/picker.js.
//
// Uses:  board, ep.indices (still on the board), moveIndex
// Adds:  underpromotion  { group, options, marks, notes }, options are { letter, tile, icon, value, slot }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createPiece, playMove, squareToWorld } from "../lib/board.js";
import { createFlat, createText, placeText, unitPlane } from "../lib/shapes.js";
import { LEGEND_BOARD_X } from "../lib/legend.js";
import { PANEL } from "../lib/meta.js";
import { CHOICES, createPicker, openPicker } from "../lib/picker.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

const D2 = 11, D7 = 51, D8 = 59;
/** The order of the last three is UNDERPROMOTIONS in ml/encoding.py. */
const OPTIONS = [
  { letter: "Q", x: PANEL.left + 0.7 },
  { letter: "N", x: PANEL.left + 2.8 },
  { letter: "B", x: PANEL.left + 4.25 },
  { letter: "R", x: PANEL.left + 5.7 },
];
const OPTION_SIZE = 1.3;
const ICON_Y = 1.9, NAME_Y = 0.7, SUM_Y = -0.5, INDEX_Y = -1.35, NOTE_Y = -2.45;

const MOVE_START = 1.8;
const PICKER_START = 2.7;
const CHOICES_START = 3.3, CHOICE_STEP = 1.1;
const NAME_START = CHOICES_START + CHOICES.length * CHOICE_STEP + 0.2;
const INDEX_START = NAME_START + 2.2;
const VALUES_START = INDEX_START + 0.8, VALUE_STEP = 0.8;
const NOTE_START = VALUES_START + OPTIONS.length * VALUE_STEP;
const OWN_START = NOTE_START + 2.5;

export function underpromotionScene(world) {
  const { board, moveIndex } = world;
  const { pieces } = board;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400 } = {}) =>
    add(createText(value, { size, color, weight }), x, y);
  const textFrom = (value, size, x, y, style) => {  // starts at x
    const mesh = text(value, size, 0, 0, style);
    placeText(mesh, x, y);
    return mesh;
  };

  const title = text("promotion", 0.6, 0, 0, { weight: 600 });
  const moveName = textFrom("d7 → d8", 0.6, placeText(title, PANEL.left, 3.6) + 0.25, 3.57, { color: COLORS.mutedText });

  const last = squareToWorld(D8).clone();
  const options = OPTIONS.map(({ letter, x }) => {
    const frame = add(createFlat(unitPlane, COLORS.highlight), x, ICON_Y);
    frame.scale.setScalar(OPTION_SIZE + 0.14);
    const tile = add(createFlat(unitPlane, COLORS.darkSquare), x, ICON_Y, 0.01);
    tile.scale.setScalar(OPTION_SIZE);
    const icon = add(createPiece(letter), x, ICON_Y, LAYER.pieces);
    icon.scale.setScalar(OPTION_SIZE * 0.95);
    const slot = add(createFlat(unitPlane, COLORS.emptySlot), x, INDEX_Y);
    slot.scale.set(OPTION_SIZE, 0.8, 1);
    const piece = createPiece(letter);  // the one on d8
    piece.position.set(last.x, last.y, LAYER.pieces);
    board.root.add(piece);
    icon.material.opacity = piece.material.opacity = 0;
    const value = text(String(D7 * 64 + D8), 0.6, x, INDEX_Y, { weight: 600 });
    value.position.z = LAYER.letters;
    return { letter, x, frame, tile, icon, slot, piece, value };
  });
  const under = options.slice(1), middle = under[1].x;

  const queenName = text("queen", 0.46, options[0].x, NAME_Y);
  const underName = text("underpromotions", 0.46, middle, NAME_Y, { weight: 600 });
  const underLine = add(createFlat(unitPlane, COLORS.highlight), middle, 1.05);
  underLine.scale.set(under[2].x - under[0].x + OPTION_SIZE, 0.06, 1);
  const sum = textFrom(`${D7} × 64 + ${D8}`, 0.46, PANEL.left, SUM_Y);
  const notes = ["Same squares = same index", "Each needs its own index"]
    .map((note) => textFrom(note, 0.46, PANEL.left, NOTE_Y));

  const picker = createPicker(board, D8);

  const tl = createTimeline();

  // The move panel and all pieces leave, and a White pawn appears on d7
  for (const mesh of moveIndex.group.children) fade(tl, mesh, 0, 0.4, 0);
  for (const piece of pieces) if (piece) fade(tl, piece, 0, 0.4, 0);
  const pawn = pieces[D2];
  const { x, y } = squareToWorld(D7);
  tl.set(pawn.position, { x, y }, 0.5);
  fade(tl, pawn, 1, 0.3, 0.6);
  fade(tl, title, 1, 0.4, 0.6);

  // It reaches the last rank, and the picker opens
  fade(tl, moveName, 1, 0.3, MOVE_START);
  const marks = playMove(tl, board, pawn, D7, D8, MOVE_START);
  openPicker(tl, picker, PICKER_START);

  // Every choice is copied to its place in the panel
  picker.choices.forEach(({ letter, hover, icon }, i) => {
    const at = CHOICES_START + i * CHOICE_STEP;
    fade(tl, hover, 1, 0.1, at);
    fade(tl, hover, 0, 0.1, at + CHOICE_STEP - 0.1);
    const option = options.find((one) => one.letter === letter);
    const { x, y } = option.icon.scale;
    option.icon.position.set(icon.position.x + LEGEND_BOARD_X, icon.position.y, LAYER.flying);
    option.icon.scale.copy(icon.scale);
    tl.set(option.icon.material, { opacity: 1 }, at + 0.25);
    tl.to(option.icon.position, { x: option.x, y: ICON_Y, duration: 0.7 }, at + 0.25);
    tl.to(option.icon.scale, { x, y, duration: 0.7 }, at + 0.25);
    fade(tl, option.tile, 1, 0.3, at + 0.55);
  });

  // Everything except the queen is an underpromotion
  fade(tl, queenName, 1, 0.3, NAME_START);
  fade(tl, underLine, 1, 0.3, NAME_START + 0.4);
  fade(tl, underName, 1, 0.3, NAME_START + 0.4);
  for (const { letter, hover } of picker.choices) if (letter !== "Q") fade(tl, hover, 1, 0.2, NAME_START + 0.4);

  // The picker closes. All four make the same move, so the index of the last scene is the same
  for (const mesh of picker.meshes) fade(tl, mesh, 0, 0.3, INDEX_START);
  fade(tl, sum, 1, 0.3, INDEX_START + 0.3);
  options.forEach(({ frame, slot, value, piece }, i) => {
    const at = VALUES_START + i * VALUE_STEP;
    fade(tl, i === 0 ? pawn : options[i - 1].piece, 0, 0.15, at);
    fade(tl, piece, 1, 0.15, at);
    fade(tl, frame, 1, 0.1, at);
    fade(tl, frame, 0, 0.15, at + VALUE_STEP);
    fade(tl, slot, 1, 0.2, at);
    popIn(tl, value, at + 0.1);
  });
  fade(tl, notes[0], 1, 0.4, NOTE_START);

  // The queen keeps it, the others need another one
  swap(tl, notes[0], notes[1], OWN_START);
  under.forEach((option, i) => {
    const question = text("?", 0.6, option.x, INDEX_Y, { weight: 600 });
    question.position.z = LAYER.letters;
    swap(tl, option.value, question, OWN_START + i * 0.15);
    option.value = question;
  });

  world.underpromotion = { group, options, marks, notes };
  hold(tl, 3);
  return tl;
}
