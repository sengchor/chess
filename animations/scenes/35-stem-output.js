// Scene 35: what x is. The box "Input x" of the residual block opens, and the 64 feature maps after the ReLU of
// the stem come out of it. They are the maps from the end of scene 32. Then only three of them stay, in a column:
// channels 0, 1 and 63, counted from 0 as in the code. The dots stand for the others.
//
// Uses:  relu, residualBlock
// Adds:  stemOutput  { group, column, dots, title, size }, title: "Input x", size: "64×8×8" under it, column: the maps that stay { channel, map, label }, map: of scene 32
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createFlat, createText, placeText, textWidth } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { slotAt } from "./30-feature-maps.js";
import { GRID, PLANES } from "./31-batch-norm.js";

const PLACE = { ...GRID, x: 0 };
const OPEN = 0.9, OPEN_TIME = 1.1, OPEN_STEP = 0.015;  // as fast as the stacks of scene 30
const START_SIZE = 0.1;  // of a map in the box
const LAYER_STEP = 0.004;  // z from one map to the next. More than between the parts of a map, so that all borders are seen

/** The column. y: the centre of each map, and of the dots for channels 2 to 62. */
export const COLUMN = { x: 0, size: 1.9, border: 0.022, z: 0.6, channels: [{ channel: 0, y: 2.3 }, { channel: 1, y: 0.2 }, { channel: 63, y: -3 }] };
export const DOTS = { y: -1.4, step: 0.27, radius: 0.06 };
export const LABEL = { size: 0.42, gap: 0.3 };
const ARRANGE = 5, ARRANGE_TIME = 1.2;

/** Three dots for channels 2 to 62, in a column at x. y: the middle one. */
export function createDots(group, x, y = DOTS.y) {
  return [1, 0, -1].map((i) => {
    const dot = createFlat(new THREE.CircleGeometry(DOTS.radius, 32), COLORS.text);
    dot.position.set(x, y + i * DOTS.step, 0);
    group.add(dot);
    return dot;
  });
}

export function stemOutputScene(world) {
  const { maps } = world.relu;
  const { group: diagram, input } = world.residualBlock;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, y, weight) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(PLACE.x, y, 0);
    group.add(mesh);
    return mesh;
  };
  // One line of two texts, because only the first one stays at the end
  const title = text("Input x", 0.45, PLANES.titleY, 600), titleEnd = text(", result of the stem", 0.45, PLANES.titleY, 600);
  placeText(titleEnd, placeText(title, PLACE.x - (textWidth(title) + textWidth(titleEnd)) / 2, PLANES.titleY), PLANES.titleY);
  const size = text("64×8×8", 0.36, PLANES.sizeY, 400);

  const column = COLUMN.channels.map(({ channel, y }) => {
    const label = text(`Channel ${channel}`, LABEL.size, y, 400);
    label.position.x = COLUMN.x - COLUMN.size / 2 - LABEL.gap - textWidth(label) / 2;
    return { channel, y, map: maps[channel], label };
  });
  const dots = createDots(group, COLUMN.x);

  const tl = createTimeline();

  // 1. Only the box of x stays
  diagram.traverse((mesh) => { if (mesh.material && !input.meshes.includes(mesh)) fade(tl, mesh, 0, 0.4, 0); });

  // 2. The maps come out of it
  for (const mesh of input.meshes) fade(tl, mesh, 0, 0.5, OPEN + 0.2);
  maps.forEach(({ mesh, edge, result }, k) => {
    const at = OPEN + k * OPEN_STEP;
    tl.set(mesh.position, { x: input.x, y: input.y, z: 0.3 - LAYER_STEP * k }, OPEN);
    tl.set(mesh.scale, { x: START_SIZE, y: START_SIZE, z: 1 }, OPEN);  // z: the first map was larger, so its border was further back
    tl.set([mesh, edge, result].map(({ material }) => material), { opacity: 1 }, at);
    tl.to(mesh.position, { ...slotAt(PLACE, k), duration: OPEN_TIME }, at);
    tl.to(mesh.scale, { x: PLACE.size, y: PLACE.size, duration: OPEN_TIME }, at);
  });
  for (const mesh of [title, titleEnd]) fade(tl, mesh, 1, 0.4, OPEN + OPEN_TIME);
  fade(tl, size, 0.5, 0.4, OPEN + OPEN_TIME + 0.2);

  // 3. Three channels make a column, and the others go into the dots between them
  fade(tl, titleEnd, 0, 0.3, ARRANGE);
  tl.to(title.position, { x: COLUMN.x, duration: ARRANGE_TIME }, ARRANGE);
  const edgeSize = 1 + 2 * COLUMN.border / COLUMN.size, arranged = ARRANGE + ARRANGE_TIME;
  for (const { channel, y, map: { mesh, edge }, label } of column) {
    tl.set(mesh.position, { z: COLUMN.z - LAYER_STEP * channel }, ARRANGE);  // in front of the others
    tl.to(mesh.position, { x: COLUMN.x, y, duration: ARRANGE_TIME }, ARRANGE);
    tl.to(mesh.scale, { x: COLUMN.size, y: COLUMN.size, duration: ARRANGE_TIME }, ARRANGE);
    tl.to(edge.scale, { x: edgeSize, y: edgeSize, duration: ARRANGE_TIME }, ARRANGE);
    fade(tl, label, 1, 0.3, arranged);
  }
  const kept = column.map(({ map }) => map);
  for (const map of maps.filter((other) => !kept.includes(other))) {
    const { mesh, edge, result } = map;
    tl.to(mesh.position, { x: COLUMN.x, y: DOTS.y, duration: ARRANGE_TIME }, ARRANGE);
    tl.to(mesh.scale, { x: 2 * DOTS.radius, y: 2 * DOTS.radius, duration: ARRANGE_TIME }, ARRANGE);
    tl.set([mesh, edge, result].map(({ material }) => material), { opacity: 0 }, arranged);
  }
  for (const dot of dots) fade(tl, dot, 1, 0.3, arranged - 0.15);

  world.stemOutput = { group, column, dots, title, size };
  hold(tl, 4);
  return tl;
}
