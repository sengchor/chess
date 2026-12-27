// Scene 14: a score is the engine's evaluation of a position in centipawns, 100 for one pawn, seen
// from the side to move. Mate in n is 10000 - n, and a position without an evaluation is NO_SCORE.
//
// The evaluations are real: this game is in the Lichess file of 2016-02, with these numbers after
// each move. The scores are checked with encode_games() in ml/prepare_data.py.
//
// Uses:  board, values
// Adds:  scores  { group, game, bar }
import * as THREE from "three";
import { COLORS, LAYER } from "../lib/config.js";
import { createPiece, resetPieces } from "../lib/board.js";
import { createGame, SCHOLARS_MATE } from "../lib/games.js";
import { createFlat, createText, placeText, unitPlane } from "../lib/shapes.js";
import { PANEL } from "../lib/meta.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

/**
 * One entry per position, before each move of the game. engine: the evaluation for White, as text.
 * pawns: the same as a number for the bar. rules: the lines that explain this score.
 */
const POSITIONS = [
  { engine: "none", score: -32768, rules: [0] },
  { engine: "+0.24", pawns: 0.24, score: -24, rules: [1, 2] },
  { engine: "+0.31", pawns: 0.31, score: 31, rules: [1] },
  { engine: "+0.19", pawns: 0.19, score: -19, rules: [1, 2] },
  { engine: "+0.10", pawns: 0.10, score: 10, rules: [1] },
  { engine: "−0.12", pawns: -0.12, score: 12, rules: [1, 2] },
  { engine: "mate in 1", pawns: Infinity, score: 9999, rules: [3] },
];
const RULES = ["No evaluation = −32768", "1 pawn = 100", "Black to move = opposite sign", "Mate in 1 = 10000 − 1"];
const EVAL_SLOPE = 0.00368208;  // centipawns -> how likely White wins, see ml/dataset.py

const SLOTS = {
  "engine": { x: 2.15, width: 1.9 },
  "side to move": { x: 4.75, width: 0.8 },
  "score": { x: 6.7, width: 1.8 },
};
const LABEL_Y = 2.95, SLOT_Y = 2.3;
const ruleY = (i) => 1.1 - i * 0.65;
const STRIP_Y = -2.6, STRIP_SIDE_Y = -3.4, STRIP_STEP = 0.92, STRIP_TILE = 0.84;
const BAR = { x: 0.8, width: 0.3, height: 8 };
const START = 1.4, RESULT_HOLD = 3, DIMMED = 0.3;

const signed = (value) => String(value).replace("-", "−");

export function scoresScene(world) {
  const { board, values } = world;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 400, z = 0 } = {}) =>
    add(createText(value, { size, color, weight }), x, y, z);
  const textFrom = (value, size, x, y, style) => {
    const mesh = text(value, size, 0, 0, style);
    return [mesh, placeText(mesh, x, y)];
  };
  const box = (x, y, width, height, color = COLORS.emptySlot, z = 0) => {
    const mesh = add(createFlat(unitPlane, color), x, y, z);
    mesh.scale.set(width, height, 1);
    return mesh;
  };
  /** Returns [tile, king]. */
  const king = (letter, x, y, size) => {
    const mesh = add(createPiece(letter), x, y, LAYER.pieces);
    mesh.scale.setScalar(size * 0.95);
    mesh.material.opacity = 0;
    return [box(x, y, size, size, COLORS.darkSquare, 0.01), mesh];
  };

  const [title, titleEnd] = textFrom("scores", 0.6, PANEL.left, 3.6, { weight: 600 });
  const [type] = textFrom("int16", 0.4, titleEnd + 0.17, 3.57, { color: COLORS.mutedText });
  const slots = Object.entries(SLOTS).flatMap(([name, { x, width }]) =>
    [text(name, 0.38, x, LABEL_Y), box(x, SLOT_Y, width, 0.8)]);
  const times = text("× 100", 0.46, 3.7, SLOT_Y), equals = text("=", 0.56, 5.45, SLOT_Y);
  const rules = RULES.map((rule, i) => textFrom(rule, 0.46, PANEL.left, ruleY(i))[0]);

  // The bar beside the board: the more White, the better for White
  const blackBar = box(BAR.x, 0, BAR.width, BAR.height, 0x403d39);
  const whiteBar = add(createFlat(new THREE.PlaneGeometry(1, 1).translate(0, 0.5, 0), 0xf5f5f5), BAR.x, -BAR.height / 2, 0.01);
  whiteBar.scale.set(BAR.width, BAR.height / 2, 1);

  const tl = createTimeline();
  const game = createGame(board);

  // The values panel leaves, and the game starts again
  for (const mesh of values.group.children) fade(tl, mesh, 0, 0.4, 0);
  values.game.clear(tl, 0);
  resetPieces(tl, board, 0.2);
  for (const mesh of [title, type]) fade(tl, mesh, 1, 0.4, 0.5);
  for (const mesh of [...slots, equals]) fade(tl, mesh, 1, 0.4, 0.8);

  let at = START;
  let last = [];  // what the slots show
  const shownRules = new Set();
  POSITIONS.forEach(({ engine, pawns, score, rules: used }, i) => {
    const side = "Kk"[i % 2];
    for (const mesh of last) fade(tl, mesh, 0, 0.15, at);

    // The engine's number, and the bar follows it
    const engineText = text(engine, pawns === Infinity || pawns === undefined ? 0.5 : 0.66, SLOTS.engine.x, SLOT_Y, { weight: 600, z: LAYER.flying });
    popIn(tl, engineText, at + 0.1);
    fade(tl, times, used.includes(1) ? 1 : 0, 0.2, at + 0.2);
    if (pawns !== undefined) {
      if (i === 1) for (const mesh of [blackBar, whiteBar]) fade(tl, mesh, 1, 0.3, at);
      const share = 1 / (1 + Math.exp(-EVAL_SLOPE * 100 * pawns));
      tl.to(whiteBar.scale, { y: BAR.height * share, duration: 0.6 }, at + 0.2);
    }
    const sideKing = king(side, SLOTS["side to move"].x, SLOT_Y, 0.8);
    for (const mesh of sideKing) fade(tl, mesh, 1, 0.2, at + 0.4);

    // The rules that make the score out of it
    rules.forEach((rule, k) => {
      if (used.includes(k)) {
        fade(tl, rule, 1, 0.3, at + 0.6 + used.indexOf(k) * (shownRules.has(k) ? 0 : 0.9));
      } else if (shownRules.has(k)) fade(tl, rule, DIMMED, 0.3, at + 0.3);
    });
    const slow = used.filter((k) => !shownRules.has(k)).length * 0.8;  // time to read a new rule
    used.forEach((k) => shownRules.add(k));

    // The score, and its place in the array
    const scoreAt = at + 0.9 + slow;
    const scoreText = (size, x, y) => text(signed(score), size, x, y, { color: "#ffffff", weight: 600, z: LAYER.flying });
    const inSlot = scoreText(0.62, SLOTS.score.x, SLOT_Y);
    popIn(tl, inSlot, scoreAt);
    const x = PANEL.left + STRIP_TILE / 2 + i * STRIP_STEP;
    for (const mesh of [box(x, STRIP_Y, STRIP_TILE, 0.8), ...king(side, x, STRIP_SIDE_Y, 0.6)]) fade(tl, mesh, 1, 0.2, scoreAt + 0.5);
    const copy = scoreText(Math.abs(score) > 9999 ? 0.29 : 0.42, x, STRIP_Y);
    const size = { x: copy.scale.x, y: copy.scale.y };
    copy.position.set(SLOTS.score.x, SLOT_Y, LAYER.flying);
    copy.scale.set(inSlot.userData.fullScale.x, inSlot.userData.fullScale.y, 1);
    tl.set(copy.material, { opacity: 1 }, scoreAt + 0.5);
    tl.to(copy.position, { x, y: STRIP_Y }, scoreAt + 0.5);
    tl.to(copy.scale, { ...size, duration: 0.6 }, scoreAt + 0.5);

    last = [engineText, inSlot, ...sideKing];
    game.play(tl, SCHOLARS_MATE[i], scoreAt + RESULT_HOLD - 0.75);
    at = scoreAt + RESULT_HOLD;
  });
  game.showBadges(tl, ["win", "lose"], at + 0.1);

  world.scores = { group, game, bar: [blackBar, whiteBar] };
  hold(tl, 3);
  return tl;
}
