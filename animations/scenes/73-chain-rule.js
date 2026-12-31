// Scene 73: the chain rule. The weight changes a little. This changes the sum, the sum changes y, and y changes the loss. Each step has
// its own slope, and the slope of the whole way is the product of all of them.
//
// Uses:  tanhSlope
// Adds:  chainRule  { group, title }, title: the texts at the top. The neuron is still hidden by the cover of scene 72
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { flyAll } from "../lib/fly.js";
import { createFormula } from "../lib/formula.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";
import { changeTitle, createTitle, derivative, PART_COLORS, showAll } from "../lib/training.js";
import { createLight, drawCircle, GAP, growConnection, LETTER, LIGHT_TIME, sendLight } from "./69-single-neuron.js";

const { loss, tanh, input, gradient } = PART_COLORS;
const CIRCLE = { y: 1.1, radius: 0.8 };
const STEPS = [{ name: "w", x: -6 }, { name: "Σ", x: -2, tint: GROUP_COLORS.green }, { name: "y", x: 2 }, { name: "E", x: 6, color: loss }];
/** The slope of each step. */
const SLOPES = [{ top: "Σ", bottom: "w", color: input }, { top: "y", bottom: "Σ", color: tanh }, { top: "E", bottom: "y", color: loss }];
const SLOPE = { up: 0.85, size: 0.56 };  // up: from the arrow
const FORMULA = { size: 0.85, y: -2 };

export function chainRuleScene(world) {
  const { group: graph, title: oldTitle, cover } = world.tanhSlope;

  const group = new THREE.Group();
  group.position.z = 0.4;  // in front of the cover
  world.scene.add(group);
  const text = (value, size, x, y, color = COLORS.text) => {
    const mesh = createText(value, { size, color, weight: 600 });
    mesh.position.set(x, y, 0.02);
    group.add(mesh);
    return mesh;
  };
  const title = createTitle(group, "Chain rule", "how much does E change when w changes a little?");

  const steps = STEPS.map(({ name, x, tint, color }) => ({ circle: drawCircle(group, { x, y: CIRCLE.y }, CIRCLE.radius, tint), name: text(name, LETTER, x, CIRCLE.y, color) }));
  const ways = SLOPES.map(({ top, bottom, color }, i) => {
    const away = CIRCLE.radius + GAP, from = { x: STEPS[i].x + away, y: CIRCLE.y }, to = { x: STEPS[i + 1].x - away, y: CIRCLE.y };
    return { way: { from, to }, slope: createFormula(group, [derivative(top, bottom, color)], { size: SLOPE.size, x: (from.x + to.x) / 2, y: CIRCLE.y + SLOPE.up }) };
  });

  // The product. The last step is written first, as in the next scene
  const formula = createFormula(group, [
    derivative("E", "w", gradient), "=", ...[...SLOPES].reverse().flatMap(({ top, bottom, color }, i) => [...(i > 0 ? ["·"] : []), derivative(top, bottom, color)]),
  ], FORMULA);

  const tl = createTimeline();
  const light = createLight(group);

  // 1. The curve leaves, and the chain comes
  graph.traverse((mesh) => { if (mesh.material && mesh !== cover && !oldTitle.includes(mesh)) fade(tl, mesh, 0, 0.3, 0); });
  changeTitle(tl, oldTitle, title, 0);
  let at = 0.8;
  steps.forEach(({ circle, name }, i) => {
    const start = at + 0.45 * i;
    for (const { mesh, opacity } of circle) popIn(tl, mesh, start, opacity);
    showAll(tl, name, start + 0.1);
    if (i > 0) growConnection(tl, group, ways[i - 1].way, start - 0.2);
  });
  at += 3;

  // 2. A small change goes through it, from one step to the next
  ways.forEach(({ way, slope }) => {
    sendLight(tl, light, way, at);
    showAll(tl, slope, at + 0.4);
    at += LIGHT_TIME + 0.7;
  });
  at += 0.4;

  // 3. All slopes are multiplied. They fly into the product
  showAll(tl, formula.slice(0, 2), at);
  at += 0.7;
  showAll(tl, [formula[3], formula[5]], at + 0.5);
  at = flyAll(tl, ways.map(({ slope }, i) => [slope, formula[6 - 2 * i]]).reverse(), at) + 0.3;

  world.chainRule = { group, title };
  hold(tl, at - tl.duration() + 4.5);
  return tl;
}
