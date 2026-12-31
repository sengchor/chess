// Scene 72: the derivative of tanh, for the way back through the neuron. It is the slope of the curve of scene 65: how much y changes when the
// sum changes a little. A line that touches the curve goes along it. The slope is 1 in the middle and almost 0 at both ends.
//
// Uses:  loss
// Adds:  tanhSlope  { group, title, cover }, cover: a mesh that hides the neuron. It has opacity 1 after this scene
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { createFormula } from "../lib/formula.js";
import { createState, format } from "../lib/numbers3d.js";
import { createCounter, createFlat, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { changeTitle, createTitle, derivative, PART_COLORS, showAll } from "../lib/training.js";
import { AXIS, createCurve, GRAPH, placeOf } from "./65-value-tanh.js";

const TANGENT = { length: 3, width: 0.05 };
const POINT = 0.13, SLOPE = { x: 4.4, y: -1.35, size: 0.52 };
const SIZE = 0.42;  // of the names at the axes
const FORMULA = { size: 0.68, y: -3.45 };
/** The sums where the point stops. time: on the way, stay: time to read. */
const STOPS = [{ x: 2.2, time: 2, stay: 1.4 }, { x: -2.2, time: 3, stay: 1.4 }, { x: 1, time: 2.2, stay: 0.6 }];

export function tanhSlopeScene(world) {
  const { title: oldTitle, formula: oldFormula } = world.loss;

  const group = new THREE.Group();
  group.position.z = 0.4;  // in front of the neuron, with the cover between them
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const cover = add(createFlat(unitPlane, COLORS.background), 0, 0, -0.2);
  cover.scale.set(60, 60, 1);

  const title = createTitle(group, "Derivative of tanh", "the slope of the curve: how much y changes when Σ changes");

  // The graph
  const right = placeOf(GRAPH.end, 0).x + AXIS.over, top = placeOf(0, 1).y + AXIS.over, bottom = placeOf(0, -1).y - AXIS.over;
  const names = [["Σ", right + 0.35, GRAPH.y], ["y", GRAPH.x - 0.35, top + 0.1], ["1", GRAPH.x - 0.35, placeOf(0, 1).y - 0.05], ["−1", GRAPH.x + 0.4, placeOf(0, -1).y]]
    .map(([name, x, y], i) => add(createText(name, { size: i < 2 ? SIZE : AXIS.size, color: i < 2 ? COLORS.text : COLORS.mutedText, weight: i < 2 ? 600 : 400 }), x, y, 0.01));
  const curve = add(createCurve(), 0, 0, 0.02);
  const tangent = add(createFlat(unitPlane, PART_COLORS.tanh), 0, 0, 0.05), point = add(createFlat(new THREE.CircleGeometry(POINT, 48), COLORS.text), 0, 0, 0.1);
  tangent.scale.set(TANGENT.length, TANGENT.width, 1);
  const slope = createCounter({ size: SLOPE.size, digits: 12, color: PART_COLORS.tanh, weight: 600 });
  add(slope.mesh, SLOPE.x, SLOPE.y, 0.02);
  const work = createState({ x: 0, drawn: 0 }, ({ x, drawn }) => {
    curve.geometry.setDrawRange(0, 6 * Math.round(drawn * GRAPH.points));
    const y = Math.tanh(x), value = 1 - y * y, place = placeOf(x, y);
    point.position.set(place.x, place.y, 0.1);
    tangent.position.set(place.x, place.y, 0.05);
    tangent.rotation.z = Math.atan2(value * GRAPH.stepY, GRAPH.stepX);
    slope.set(`slope = ${format(value)}`);
  });

  const formula = createFormula(group, [
    derivative("y", "Σ", PART_COLORS.tanh), "=", "1", "−", { text: "tanh", power: "2" }, "(Σ)", "=", "1", "−", { text: "y", power: "2" },
  ], FORMULA);

  const tl = createTimeline();

  // 1. The neuron is hidden, and the curve is drawn
  fade(tl, cover, 1, 0.4, 0);
  showAll(tl, oldFormula, 0, 0);
  changeTitle(tl, oldTitle, title, 0);
  let at = 0.7;
  growArrow(tl, group, { x: -right, y: GRAPH.y }, { x: right, y: GRAPH.y }, at, { width: AXIS.width, duration: 0.6 });
  growArrow(tl, group, { x: GRAPH.x, y: bottom }, { x: GRAPH.x, y: top }, at, { width: AXIS.width, duration: 0.6 });
  showAll(tl, names, at + 0.4);
  at += 0.9;
  tl.set(curve.material, { opacity: 1 }, at);
  tl.to(work, { drawn: 1, duration: 1.4, ease: "sine.inOut" }, at);
  at += 1.7;

  // 2. A line touches it, and goes along it
  showAll(tl, [point, tangent, slope.mesh], at);
  at += 1.8;
  for (const { x, time, stay } of STOPS) {
    tl.to(work, { x, duration: time, ease: "power1.inOut" }, at);
    at += time + stay;
  }

  // 3. The formula of this slope
  showAll(tl, formula.slice(0, 2), at);
  showAll(tl, formula.slice(2, 6), at + 0.6);
  showAll(tl, formula.slice(6), at + 2);
  at += 2.3;

  world.tanhSlope = { group, title, cover };
  hold(tl, at - tl.duration() + 4);
  return tl;
}
