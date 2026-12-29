// Scene 34: one of the 6 residual blocks of the tower, as a diagram in the style of scene 26. The 64 feature maps
// x go through two convolutions, which give F(x): what to change in x. The skip connection takes x past
// them, unchanged, and both are added.
//
// This is ResidualBlock in ml/model.py, where F(x) is y. The second batch norm has no ReLU after it, so F(x)
// can be negative and make numbers smaller too. Its scale (weight) is 0 before the training, so F(x) is 0 and the
// block starts by giving x back.
//
// Uses:  stem3d
// Adds:  residualBlock  { group, title, input, output, inside }, input, output: the boxes of x and
//        the result { x, y, width, meshes }, the first mesh is the tint. inside: all between them [{ mesh, opacity }]
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BORDER, GROW, growArrow, LINE, NEXT, PART, popBox, TINT } from "../lib/diagram.js";
import { createFlat, createText, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const WHITE = 0xffffff;
const CONV = { name: "Conv 3×3", note: "64 → 64 channels", width: 1.95, color: GROUP_COLORS.purple };
const NORM = { name: "BatchNorm", width: 1.65 };
const RELU = { name: "ReLU", width: 0.9 };
/** From left to right. note: a smaller line under the name, below: a text under the box. The steps from `first` to `last` are F(x). */
const STEPS = [
  { name: "Input x", note: "64×8×8", width: 1.3 },
  CONV, NORM, RELU, CONV, { ...NORM, below: "scale starts at 0" },
  { isSum: true, width: 0.66 },
  RELU,
  { name: "Out", note: "64×8×8", width: 1.3 },
];
const INPUT = 0, CHANGE = { first: 1, last: 5 }, SUM = 6;
const ROW = { y: 0.3, height: 1 };
const GAP = 0.44, WIDE_GAP = 0.66;  // between two steps. It is wide where the arrow goes through the frame of F(x)

const FRAME = { padX: 0.2, padY: 0.8, dash: 0.13, space: 0.1 };  // the dashed line around F(x)
const SKIP = { y: -1.85, width: 0.06, head: { length: 0.24, width: 0.28 }, color: GROUP_COLORS.green, time: 0.9 };
const PLUS = { arm: 0.13, thick: 0.045 };
const TITLE = { y: 3.8, size: 0.45 };  // lower than in the last scenes, closer to the diagram
const TEXT = { name: 0.36, note: 0.255, step: 0.34, below: 0.28, label: 0.36 };

/** The border of a rectangle as a dashed line, with a dash around each corner. */
function dashedGeometry(width, height) {
  const shapes = [];
  const addDashes = (length, place) => {
    const count = Math.round(length / (FRAME.dash + FRAME.space)), step = length / count;
    for (let i = 0; i <= count; i++) {
      const middle = i * step - length / 2, half = length / 2 + BORDER / 2;
      const from = Math.max(middle - FRAME.dash / 2, -half), to = Math.min(middle + FRAME.dash / 2, half);
      shapes.push(new THREE.Shape(place(from, to).map(([x, y]) => new THREE.Vector2(x, y))));
    }
  };
  for (const side of [-1, 1]) {
    const inner = (size) => side * size / 2 - BORDER / 2, outer = (size) => side * size / 2 + BORDER / 2;
    addDashes(width, (from, to) => [[from, inner(height)], [to, inner(height)], [to, outer(height)], [from, outer(height)]]);
    addDashes(height, (from, to) => [[inner(width), from], [outer(width), from], [outer(width), to], [inner(width), to]]);
  }
  return new THREE.ShapeGeometry(shapes);
}

export function residualBlockScene(world) {
  const { group: stem, flat } = world.stem3d;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 600 } = {}) => add(createText(value, { size, color, weight }), x, y);

  // The place of each step. All of them together are in the middle of the stage
  const gapAfter = (i) => (i === CHANGE.first - 1 || i === CHANGE.last ? WIDE_GAP : GAP);
  let end = 0;
  const steps = STEPS.map((step, i) => {
    const x = end + step.width / 2;
    end += step.width + (i < STEPS.length - 1 ? gapAfter(i) : 0);
    return { ...step, x, y: ROW.y, height: ROW.height };
  });
  for (const step of steps) step.x -= end / 2;
  const left = ({ x, width }) => x - width / 2, right = ({ x, width }) => x + width / 2;

  const tl = createTimeline();

  // 1. The stem leaves
  const curtain = add(createFlat(unitPlane, COLORS.background), 0, 0, -1);  // over the 3D stage
  curtain.scale.set(60, 60, 1);
  flat.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  fade(tl, curtain, 1, 0.5, 0);
  tl.set([space, stem], { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);
  let at = 0.8;
  const title = text("Residual Block", TITLE.size, 0, TITLE.y);
  fade(tl, title, 1, 0.4, at);
  at += PART;

  /** The arrow to step i, and then the step. Its meshes go into step.meshes. */
  const showStep = (i) => {
    const step = steps[i], { x, y, name, note, below, color = COLORS.mutedText } = step;
    if (i > 0) {
      growArrow(tl, group, { x: right(steps[i - 1]) + LINE.gap, y }, { x: left(step) - LINE.gap, y }, at);
      at += GROW;
    }
    if (step.isSum) {
      const radius = step.width / 2;
      step.meshes = [add(createFlat(new THREE.CircleGeometry(radius, 64), SKIP.color), x, y, -0.01)];
      popIn(tl, step.meshes[0], at, TINT);
      popIn(tl, add(createFlat(new THREE.RingGeometry(radius - 1.5 * BORDER, radius, 64), SKIP.color), x, y), at);
      for (const [width, height] of [[2 * PLUS.arm, PLUS.thick], [PLUS.thick, 2 * PLUS.arm]]) {
        popIn(tl, add(createFlat(new THREE.PlaneGeometry(width, height), WHITE), x, y), at);
      }
    } else {
      step.meshes = popBox(tl, group, step, color, at);
      const nameY = note ? y + TEXT.step / 2 : y;
      const texts = [text(name, TEXT.name, x, nameY)];
      if (note) texts.push(text(note, TEXT.note, x, nameY - TEXT.step, { weight: 400 }));
      for (const mesh of texts) popIn(tl, mesh, at);
      step.meshes.push(...texts);
      if (below) fade(tl, text(below, TEXT.below, x, y - ROW.height / 2 - 0.26, { weight: 400 }), 1, 0.3, at + 0.15);
    }
    at += NEXT;
  };

  // 2. x, and the way through the two convolutions
  for (let i = INPUT; i <= CHANGE.last; i++) showStep(i);

  // 3. Together they are F(x)
  const frame = { left: left(steps[CHANGE.first]) - FRAME.padX, right: right(steps[CHANGE.last]) + FRAME.padX };
  const frameX = (frame.left + frame.right) / 2, frameHeight = ROW.height + 2 * FRAME.padY, labelY = ROW.y + frameHeight / 2 + 0.32;
  fade(tl, add(createFlat(dashedGeometry(frame.right - frame.left, frameHeight), COLORS.mutedText), frameX, ROW.y), 1, 0.3, at);
  fade(tl, text("F(x), learned correction", TEXT.label, frameX, labelY), 1, 0.3, at + 0.15);
  at += NEXT + 2 * PART;

  // 4. The skip connection: x goes around F(x) to the sum
  showStep(SUM);
  at += PART;
  const { x: fromX } = steps[INPUT], { x: toX, width: sumWidth } = steps[SUM];
  const line = { color: SKIP.color, width: SKIP.width }, half = SKIP.width / 2;  // half: the corners are closed
  growArrow(tl, group, { x: fromX, y: ROW.y - ROW.height / 2 - LINE.gap }, { x: fromX, y: SKIP.y - half }, at, { ...line, head: null });
  at += GROW;
  growArrow(tl, group, { x: fromX, y: SKIP.y }, { x: toX + half, y: SKIP.y }, at, { ...line, head: null, duration: SKIP.time });
  fade(tl, text("Skip connection: x", TEXT.label, (fromX + toX) / 2, SKIP.y - 0.4), 1, 0.3, at + SKIP.time / 2);
  at += SKIP.time;
  growArrow(tl, group, { x: toX, y: SKIP.y }, { x: toX, y: ROW.y - sumWidth / 2 - LINE.gap }, at, { ...line, head: SKIP.head });
  at += GROW + 0.1;
  fade(tl, text("x + F(x)", TEXT.label, toX, labelY), 1, 0.3, at);
  at += NEXT + PART;

  // 5. ReLU, and the result has the same shape as x
  for (let i = SUM + 1; i < steps.length; i++) showStep(i);

  const input = steps[INPUT], output = steps.at(-1);
  const outside = new Set([curtain, title, ...input.meshes, ...output.meshes]), tints = new Set(steps.map(({ meshes }) => meshes[0]));
  const inside = group.children.filter((mesh) => !outside.has(mesh)).map((mesh) => ({ mesh, opacity: tints.has(mesh) ? TINT : 1 }));
  world.residualBlock = { group, title, input, output, inside };
  hold(tl, 6);
  return tl;
}
