// The graph of a training: the loss of each step as a point, with a line to the next one (scenes 78 and 85).
import * as THREE from "three";
import { COLORS } from "./config.js";
import { growArrow } from "./diagram.js";
import { createFlat, createText, unitPlane } from "./shapes.js";
import { fade, popIn } from "./timeline.js";
import { PART_COLORS, showAll } from "./training.js";

/** x, y: the place of (0, 0). stepX: from one step to the next. top, right: the ends of the axes. */
const GRAPH = { x: 2.9, y: -1.9, stepX: 0.35, top: 2.2, right: 7.6 };
const LINE = 0.05, POINT = 0.09, TICK = 0.32;

/** height: that of a loss of 1. Returns { show(tl, at), step(tl, i, at, time) }: the axes with the first point come, and the line to the point i. */
export function createLossGraph(group, losses, height) {
  const text = (value, size, x, y, color = COLORS.text, weight = 600) => {
    const mesh = createText(value, { size, color, weight });
    mesh.position.set(x, y, 0.02);
    group.add(mesh);
    return mesh;
  };
  const steps = losses.length - 1;
  const names = [text("E", 0.46, GRAPH.x, GRAPH.top + 0.35, PART_COLORS.loss), text("Step", 0.36, GRAPH.x + steps / 2 * GRAPH.stepX, GRAPH.y - 0.85, COLORS.text, 400)];
  const ticks = losses.flatMap((_, step) => (step % 4 ? [] : [text(`${step}`, TICK, GRAPH.x + step * GRAPH.stepX, GRAPH.y - 0.4, COLORS.mutedText, 400)]));
  ticks.push(text("0.5", TICK, GRAPH.x - 0.4, GRAPH.y + 0.5 * height, COLORS.mutedText, 400));

  const places = losses.map((loss, step) => ({ x: GRAPH.x + step * GRAPH.stepX, y: GRAPH.y + loss * height }));
  const points = places.map(({ x, y }) => {
    const mesh = createFlat(new THREE.CircleGeometry(POINT, 32), PART_COLORS.loss);
    mesh.position.set(x, y, 0.04);
    group.add(mesh);
    return mesh;
  });
  const lines = places.slice(1).map(({ x, y }, i) => {
    const from = places[i], turn = new THREE.Group(), mesh = createFlat(unitPlane.clone().translate(0.5, 0, 0), PART_COLORS.loss);
    turn.position.set(from.x, from.y, 0.03);
    turn.rotation.z = Math.atan2(y - from.y, x - from.x);
    mesh.scale.set(0.001, LINE, 1);
    turn.add(mesh);
    group.add(turn);
    return { mesh, length: Math.hypot(x - from.x, y - from.y) };
  });

  return {
    show(tl, at) {
      growArrow(tl, group, { x: GRAPH.x, y: GRAPH.y }, { x: GRAPH.right, y: GRAPH.y }, at, { width: 0.022 });
      growArrow(tl, group, { x: GRAPH.x, y: GRAPH.y }, { x: GRAPH.x, y: GRAPH.top }, at, { width: 0.022 });
      showAll(tl, [names, ticks], at + 0.4);
      popIn(tl, points[0], at + 1.2);
    },
    step(tl, i, at, time) {
      const { mesh, length } = lines[i - 1];
      fade(tl, mesh, 1, 0.01, at);
      tl.to(mesh.scale, { x: length, duration: time, ease: "none" }, at);
      popIn(tl, points[i], at + 0.8 * time);
    },
  };
}
