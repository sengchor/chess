// Scene 45: a residual block does not change the size: 64x8x8 goes in, and 64x8x8 comes out. The output of scene 44 goes
// to the right, and the input x of scene 35 comes back on the left. Only because of the same size, x can be added to
// F(x), and the blocks can follow one after the other.
//
// This is x and the result of ResidualBlock.forward() in ml/model.py.
//
// Uses:  relu, blockMaps
// Adds:  blockSizes  { group }
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { growArrow } from "../lib/diagram.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { slotAt } from "./30-feature-maps.js";
import { GRID, PLANES } from "./31-batch-norm.js";

const OUTPUT = { ...GRID, x: 4.4 }, INPUT = { ...GRID, x: -4.4 };  // room for the arrow between them
const ARROW = { y: GRID.y - 3.5 * GRID.stepY, half: 0.75 };  // y: the middle of the grids
const NAME = { lines: ["Residual", "block"], size: 0.36, y: 0.75, step: 0.42 };  // y: of the first line, above the arrow
const MOVE_TIME = 1.1;

export function blockSizesScene(world) {
  const { maps: inputs } = world.relu, { maps: outputs, title: lastTitle, size: outputSize } = world.blockMaps;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, weight = 400) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const inputTitle = text("Input x", 0.45, INPUT.x, PLANES.titleY, 600), outputTitle = text("Output", 0.45, OUTPUT.x, PLANES.titleY, 600);
  const inputSize = text("64×8×8", 0.36, INPUT.x, PLANES.sizeY);
  const name = NAME.lines.map((line, i) => text(line, NAME.size, 0, ARROW.y + NAME.y - i * NAME.step));

  const tl = createTimeline();

  // 1. The output goes to the right
  fade(tl, lastTitle, 0, 0.3, 0);
  outputs.forEach((parts, k) => {
    for (const { mesh } of parts) tl.to(mesh.position, { x: slotAt(OUTPUT, k).x, duration: MOVE_TIME }, 0.2);
  });
  tl.to(outputSize.position, { x: OUTPUT.x, duration: MOVE_TIME }, 0.2);
  fade(tl, outputTitle, 1, 0.3, 0.2 + MOVE_TIME);
  let at = 0.2 + MOVE_TIME + 0.2;

  // 2. The input x, as in scene 35
  inputs.forEach(({ mesh, edge, result }, k) => {
    tl.set(mesh.position, { ...slotAt(INPUT, k), z: 0 }, at);
    tl.set(mesh.scale, { x: INPUT.size, y: INPUT.size }, at);
    tl.set(edge.scale, { x: INPUT.edge, y: INPUT.edge }, at);
    for (const part of [mesh, edge, result]) fade(tl, part, 1, 0.5, at);
  });
  fade(tl, inputTitle, 1, 0.5, at);
  fade(tl, inputSize, 0.5, 0.5, at);
  at += 0.9;

  // 3. The block between them
  growArrow(tl, group, { x: -ARROW.half, y: ARROW.y }, { x: ARROW.half, y: ARROW.y }, at);
  for (const line of name) fade(tl, line, 1, 0.3, at + 0.2);

  world.blockSizes = { group };
  hold(tl, 4);
  return tl;
}
