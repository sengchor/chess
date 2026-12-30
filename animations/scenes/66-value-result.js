// Scene 66: what the value means: -1 is a loss, 0 a draw and 1 a win for the side to move, as in scene 13. The value of the
// position is a point on the line between them.
//
// Uses:  valueTanh
// Adds:  valueResult  { group }
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { COLOR, format } from "../lib/numbers3d.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { TITLE } from "./52-policy-planes.js";

/** half: from the middle of the line to an end. The numbers are above the line, the results below it. */
const LINE = { y: 0, half: 5, width: 0.05, tick: 0.36, numberY: 0.75, resultY: -0.8 };
const SIZE = { number: 0.6, result: 0.65 };
const RESULTS = [
  { value: -1, number: "−1", result: "Loss", color: COLOR.negative },
  { value: 0, number: "0", result: "Draw", color: COLORS.text },
  { value: 1, number: "1", result: "Win", color: COLOR.positive },
];
const POINT = 0.17;
const CAPTION = { y: -2.6, size: 0.45 };

export function valueResultScene(world) {
  const { group: before, value } = world.valueTanh;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (label, size, x, y, { weight = 600, color = COLORS.text } = {}) => (
    add(createText(label, { size, color: `#${new THREE.Color(color).getHexString()}`, weight }), x, y));
  const bar = (width, height, x) => {
    const mesh = add(createFlat(unitPlane, COLORS.mutedText), x, LINE.y);
    mesh.scale.set(width, height, 1);
    return mesh;
  };

  const title = text("Value", TITLE.size, 0, PLANES.titleY), note = text("for the side to move", TITLE.noteSize, 0, PLANES.sizeY, { weight: 400 });
  const line = bar(2 * LINE.half, LINE.width, 0);
  const marks = RESULTS.map(({ value: place, number, result, color }) => {
    const x = place * LINE.half;
    return [bar(LINE.width, LINE.tick, x), text(number, SIZE.number, x, LINE.numberY), text(result, SIZE.result, x, LINE.resultY, { color })];
  });
  const x = value * LINE.half;
  const point = add(createFlat(new THREE.CircleGeometry(POINT, 48), COLORS.highlight), 0, LINE.y, 0.1);
  const pointText = text(format(value), SIZE.number, x, LINE.numberY, { color: COLORS.highlight });
  const caption = text(`${format(value)} means a little better chance to win`, CAPTION.size, 0, CAPTION.y, { weight: 400 });

  const tl = createTimeline();
  before.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.5;
  fade(tl, title, 1, 0.3, at);
  fade(tl, note, 0.5, 0.3, at + 0.1);
  fade(tl, line, 1, 0.3, at + 0.3);
  at += 0.7;
  for (const meshes of marks) {  // loss, draw, win
    for (const mesh of meshes) fade(tl, mesh, 1, 0.3, at);
    at += 0.7;
  }
  at += 0.8;
  popIn(tl, point, at);
  tl.to(point.position, { x, duration: 1 }, at + 0.5);
  fade(tl, pointText, 1, 0.3, at + 1.4);
  fade(tl, caption, 1, 0.3, at + 2);

  world.valueResult = { group };
  hold(tl, 4);
  return tl;
}
