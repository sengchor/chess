// Scene 65: what tanh does. Its curve is drawn, and a point goes along it: 0 stays 0, 1 becomes 0.76, and a number far from 0
// stops before 1 or before -1. So the sum, which can be any number, becomes a value between -1 and 1. At the end the point is
// at the sum of scene 64. What the value means is in scene 66.
//
// This is torch.tanh() in forward() of ChessNet in ml/model.py.
//
// Uses:  valueLinear, valueOutput
// Adds:  valueTanh  { group, value }, value: the value of the position
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { COLOR, createState, format, signColor } from "../lib/numbers3d.js";
import { createCounter, createFlat, createText, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { PLANES } from "./31-batch-norm.js";
import { TITLE } from "./52-policy-planes.js";

/** The graph. x, y: the place of (0, 0). stepX, stepY: the size of 1. end: the largest x. */
export const GRAPH = { x: 0, y: 0.35, stepX: 1.35, stepY: 2.1, end: 4, points: 240 };
export const AXIS = { over: 0.35, width: 0.022, tick: 0.12, numbers: [-3, -2, -1, 1, 2, 3], size: 0.3 };
const CURVE = 0.06;  // how thick it is
const DASH = { length: 0.13, step: 0.24, width: 0.018 };  // the lines at 1 and -1
const SIDE = { x: 6.05, size: 0.36 };  // the values, left of the graph
const FORMULA = { y: -2.8, size: 0.55, number: 0.86, minus: 0.24, space: 0.16 };  // number: its width, minus: that of its sign
const CAPTION = { y: -3.75, size: 0.38, opacity: 0.7 };
const POINT = { radius: 0.11, guide: 0.025, color: GROUP_COLORS.blue };

/** Where the point goes, and what is said about it. time: on the way, stay: time to read. */
const STOPS = [
  { x: 1, time: 1.1, stay: 1.2 },
  { x: 2.5, time: 1.3, stay: 2, caption: "A large sum stops before 1" },
  { x: -2.5, time: 2.4, stay: 2, caption: "A low sum stops before −1" },
];

export const placeOf = (x, y) => ({ x: GRAPH.x + x * GRAPH.stepX, y: GRAPH.y + y * GRAPH.stepY });

/** The curve as a band, blue below 0 and yellow above. Its draw range is how much of it can be seen, 6 for each part. */
export function createCurve() {
  const places = [], colors = [], faces = [], color = new THREE.Color(), { points, end, stepX, stepY } = GRAPH;
  for (let i = 0; i <= points; i++) {
    const x = (i / points * 2 - 1) * end, value = Math.tanh(x), { x: px, y: py } = placeOf(x, value);
    const slope = (1 - value * value) * stepY / stepX, length = Math.hypot(1, slope), half = CURVE / 2;
    color.copy(COLOR.zero).lerp(signColor(value), Math.min(Math.abs(value) * 1.5 + 0.25, 1));
    for (const side of [1, -1]) {
      places.push(px - side * half * slope / length, py + side * half / length, 0);
      colors.push(color.r, color.g, color.b);
    }
    if (i < points) faces.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3);
  }
  const geometry = new THREE.BufferGeometry().setIndex(faces);
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(places, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  const mesh = createFlat(geometry, 0xffffff);
  mesh.material.vertexColors = true;
  mesh.material.side = THREE.DoubleSide;
  return mesh;
}

export function valueTanhScene(world) {
  const { sum } = world.valueOutput, value = Math.tanh(sum);

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (label, size, x, y, { weight = 400, color = COLORS.text } = {}) => add(createText(label, { size, color, weight }), x, y);
  const line = (width, height, color, x, y, z) => {
    const mesh = add(createFlat(unitPlane, color), x, y, z);
    mesh.scale.set(width, height, 1);
    return mesh;
  };

  const title = text("tanh", TITLE.size, 0, PLANES.titleY, { weight: 600 }), note = text("any number → a number between −1 and 1", TITLE.noteSize, 0, PLANES.sizeY);

  // The graph
  const ticks = AXIS.numbers.flatMap((x) => {
    const { x: px, y } = placeOf(x, 0);
    return [line(AXIS.width, AXIS.tick, COLORS.mutedText, px, y), text(format(x).slice(0, -3), AXIS.size, px, y - 0.3, { color: COLORS.mutedText })];
  });
  const sumName = text("sum", AXIS.size, placeOf(GRAPH.end, 0).x + 0.05, GRAPH.y - 0.3, { color: COLORS.mutedText });
  const limits = [1, -1].map((limit) => {
    const { x: right, y } = placeOf(GRAPH.end, limit), dashes = [];
    for (let x = -right; x < right; x += DASH.step) dashes.push(line(DASH.length, DASH.width, COLORS.mutedText, x + DASH.length / 2, y, -0.02));
    return dashes;
  });
  const values = [["1", 1], ["0", 0], ["−1", -1]].map(([label, y]) => text(label, SIDE.size, -SIDE.x, placeOf(0, y).y, { weight: 600 }));
  const curve = add(createCurve(), 0, 0, 0.02);

  // The point, and the lines to both axes
  const point = add(createFlat(new THREE.CircleGeometry(POINT.radius, 48), COLORS.text), 0, 0, 0.1);
  const guides = [0, 1].map(() => line(0, 0, POINT.color, 0, 0, 0.05));

  // tanh(x) = y, always in the middle of the stage
  const { y, size } = FORMULA, counter = () => {
    const { mesh, set } = createCounter({ size, digits: 5, color: COLORS.text, weight: 600 });
    return { mesh: add(mesh, 0, y), set };
  };
  const [open, close, equals] = ["tanh(", ")", "="].map((label) => text(label, size, 0, y)), input = counter(), output = counter();
  const place = (isNegative) => {
    const width = FORMULA.number + (isNegative ? FORMULA.minus : 0), { space } = FORMULA;
    let x = -(textWidth(open) + textWidth(close) + textWidth(equals) + 2 * width + 2 * space) / 2;
    x = placeText(open, x, y);
    input.mesh.position.x = x + width / 2;
    x = placeText(close, x + width, y) + space;
    x = placeText(equals, x, y) + space;
    output.mesh.position.x = x + width / 2;
  };
  const formula = [open, input.mesh, close, equals, output.mesh];

  const work = createState({ x: 0, drawn: 0 }, ({ x: at, drawn }) => {
    curve.geometry.setDrawRange(0, 6 * Math.round(drawn * GRAPH.points));
    const result = Math.tanh(at), { x: px, y: py } = placeOf(at, result);
    point.position.set(px, py, 0.1);
    const [down, across] = guides;  // to the sum, and to the value
    down.position.set(px, (py + GRAPH.y) / 2, 0.05);
    down.scale.set(POINT.guide, Math.abs(py - GRAPH.y), 1);
    across.position.set((px + GRAPH.x) / 2, py, 0.05);
    across.scale.set(Math.abs(px - GRAPH.x), POINT.guide, 1);
    place(format(at).startsWith("\u2212"));
    input.set(format(at));
    output.set(format(result));
  });

  const tl = createTimeline();
  const showAll = (meshes, opacity, at, duration = 0.3) => { for (const mesh of meshes.flat()) fade(tl, mesh, opacity, duration, at); };
  let shown = null;
  const say = (label, at) => {
    if (shown) fade(tl, shown, 0, 0.2, at);
    shown = label && text(label, CAPTION.size, 0, CAPTION.y);
    if (shown) fade(tl, shown, CAPTION.opacity, 0.3, at + 0.2);
  };

  // 1. The calculation leaves
  for (const old of [world.valueOutput.group, world.valueLinear.group]) old.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  let at = 0.5;
  fade(tl, title, 1, 0.3, at);

  // 2. The graph
  const right = placeOf(GRAPH.end, 0).x + AXIS.over, top = placeOf(0, 1).y + AXIS.over, bottom = placeOf(0, -1).y - AXIS.over;
  growArrow(tl, group, { x: -right, y: GRAPH.y }, { x: right, y: GRAPH.y }, at, { width: AXIS.width, duration: 0.7 });
  growArrow(tl, group, { x: GRAPH.x, y: bottom }, { x: GRAPH.x, y: top }, at, { width: AXIS.width, duration: 0.7 });
  showAll([ticks, sumName], 1, at + 0.5);
  at += 1.2;
  tl.set(curve.material, { opacity: 1 }, at);
  tl.to(work, { drawn: 1, duration: 1.8, ease: "sine.inOut" }, at);
  at += 2;
  showAll(limits, 0.6, at);
  showAll([values], 1, at);
  fade(tl, note, 0.5, 0.3, at + 0.2);
  at += 1.8;

  // 3. A point goes along the curve
  popIn(tl, point, at);
  showAll(formula, 1, at);
  at += 1.2;
  showAll(guides, 1, at, 0.2);
  for (const { x: to, time, stay, caption } of STOPS) {
    say(null, at);
    tl.to(work, { x: to, duration: time, ease: "power1.inOut" }, at);
    at += time;
    if (caption) say(caption, at - 0.3);
    at += stay;
  }

  // 4. The sum of this position
  say(null, at);
  tl.to(work, { x: sum, duration: 1.8, ease: "power1.inOut" }, at);
  at += 2.2;

  world.valueTanh = { group, value };
  hold(tl, 4.5);
  return tl;
}
