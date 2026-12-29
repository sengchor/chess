// Scene 46: the residual tower. The maps go back into the boxes "Input x" and "Out" of the diagram in scene 34. All
// steps between them close into one box, a residual block. Then there are 6 of them, one after the other: the output of
// a block is the input of the next one. Each block has the same steps, but its own weights.
//
// This is self.tower of ChessNet in ml/model.py, with the 6 blocks of the default ModelConfig.
//
// Uses:  relu, residualBlock, blockMaps, blockSizes
// Adds:  residualTower  { group, blocks }, blocks: the place of each box { x, y, width, height }
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BORDER, createTint, GROW, growArrow, LINE, PART, popBox, TINT } from "../lib/diagram.js";
import { createFlat, createText, outlineGeometry, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const WHITE = 0xffffff;
const BLOCKS = 6;
const COLOR = GROUP_COLORS.purple;
const GAP = 0.44, WIDE_GAP = 0.7;  // between two blocks. It is wide where the arrow goes through the frame of the tower
const FRAME = { padX: 0.22, padY: 0.5 };
/** The box around all steps, and the box that it becomes. */
const OPEN = { y: -0.25, width: 13.1, height: 5.3 }, CLOSED = { width: 2.6, height: 1.2 };
const NAME = { size: 0.36, step: 0.4 };

const CLOSE_MAPS = { at: 0.4, time: 1, step: 0.006, size: 0.1 };  // scene 35 the other way round
const LAYER_STEP = 0.004;  // z from one map to the next
const CLOSE_TIME = 1.3, MOVE_TIME = 0.8, BLOCK_STEP = 0.35;

/** A transparent box that can change its size, and its border stays as wide as before. set(x, y, width, height) */
function createBox(group) {
  const tint = createTint(COLOR), sides = Array.from({ length: 4 }, () => createFlat(unitPlane, WHITE));
  group.add(tint, ...sides);
  const set = (x, y, width, height) => {
    tint.position.set(x, y, tint.position.z);
    tint.scale.set(width, height, 1);
    const right = (width - BORDER) / 2, top = (height - BORDER) / 2;  // the border is inside, as in popBox()
    sides.forEach((side, i) => {
      const sign = i % 2 === 0 ? 1 : -1;
      side.position.set(i < 2 ? x : x + sign * right, i < 2 ? y + sign * top : y, 0);
      side.scale.set(i < 2 ? width : BORDER, i < 2 ? BORDER : height, 1);
    });
  };
  return { tint, sides, set };
}

export function residualTowerScene(world) {
  const { maps: inputMaps } = world.relu, { maps: outputMaps, size: lastSize } = world.blockMaps;
  const { title, input, output, inside } = world.residualBlock, rowY = input.y;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y) => {
    const mesh = createText(value, { size, color: COLORS.text, weight: 600 });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };

  // The blocks fill the space between the two boxes
  const start = input.x + input.width / 2, end = output.x - output.width / 2;
  const width = (end - start - 2 * WIDE_GAP - (BLOCKS - 1) * GAP) / BLOCKS;
  const blocks = Array.from({ length: BLOCKS }, (_, i) => {
    const x = start + WIDE_GAP + width / 2 + i * (width + GAP);
    const names = ["Residual", `Block ${i + 1}`].map((line, k) => text(line, NAME.size, x, rowY + (0.5 - k) * NAME.step));
    return { x, y: rowY, width, height: CLOSED.height, names };
  });
  const [first] = blocks, others = blocks.slice(1);

  // The box of the first block has three sizes, from one to the next in `value`: around all steps, one block, block 1
  const sizes = [{ x: 0, ...OPEN }, { x: 0, y: rowY, ...CLOSED }, first];
  const box = createBox(group);
  const shape = {
    current: 0,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const i = Math.min(Math.floor(value), sizes.length - 2), part = value - i;
      box.set(...["x", "y", "width", "height"].map((key) => THREE.MathUtils.lerp(sizes[i][key], sizes[i + 1][key], part)));
    },
  };
  shape.value = 0;
  const closedName = text("Residual Block", NAME.size, 0, rowY);
  const towerTitle = text("Residual Tower", title.scale.y, title.position.x, title.position.y);

  const tl = createTimeline();
  const arrow = (from, to, at, parent = group) => growArrow(tl, parent, { x: from + LINE.gap, y: rowY }, { x: to - LINE.gap, y: rowY }, at);

  // 1. The maps go into the boxes of the diagram
  world.blockSizes.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.3, 0); });
  fade(tl, lastSize, 0, 0.3, 0);
  const arrived = CLOSE_MAPS.at + CLOSE_MAPS.time;
  const closeMap = (k, target, parts, meshes) => {
    const at = CLOSE_MAPS.at + k * CLOSE_MAPS.step;
    for (const { mesh, scale } of parts) {
      tl.to(mesh.position, { x: target.x, y: target.y, duration: CLOSE_MAPS.time }, at);
      tl.to(mesh.scale, { x: CLOSE_MAPS.size * scale, y: CLOSE_MAPS.size * scale, duration: CLOSE_MAPS.time }, at);
    }
    tl.set(meshes.map(({ material }) => material), { opacity: 0 }, at + CLOSE_MAPS.time);
  };
  inputMaps.forEach(({ mesh, edge, result }, k) => {
    tl.set(mesh.position, { z: 0.3 - LAYER_STEP * k }, CLOSE_MAPS.at);
    closeMap(k, input, [{ mesh, scale: 1 }], [mesh, edge, result]);
  });
  outputMaps.forEach((parts, k) => closeMap(k, output, parts, parts.map(({ mesh }) => mesh)));
  for (const { meshes } of [input, output]) meshes.forEach((mesh, i) => fade(tl, mesh, i === 0 ? TINT : 1, 0.4, arrived - 0.2));

  // 2. The diagram is there again
  let at = arrived + 0.4;
  fade(tl, title, 1, 0.4, at);
  const fadeInside = (visible, duration, time) => {
    for (const { mesh, opacity } of inside) {
      mesh.traverse((part) => { if (part.material) fade(tl, part, visible ? opacity : 0, duration, time); });  // an arrow has two parts
    }
  };
  fadeInside(true, 0.5, at);
  at += 0.5 + 2 * PART;

  // 3. All steps close into one box
  for (const side of box.sides) fade(tl, side, 1, 0.4, at);
  fade(tl, box.tint, TINT, 0.4, at);
  at += 0.4 + PART;
  const small = CLOSED.width / OPEN.width;
  for (const { mesh } of inside) {
    const { x, y } = mesh.position, full = mesh.userData.fullScale ?? mesh.scale;  // the size after popIn()
    tl.to(mesh.position, { x: x * small, y: rowY + (y - OPEN.y) * small, duration: CLOSE_TIME }, at);
    tl.to(mesh.scale, { x: full.x * small, y: full.y * small, duration: CLOSE_TIME }, at);
  }
  fadeInside(false, 0.5 * CLOSE_TIME, at + 0.35 * CLOSE_TIME);
  tl.to(shape, { value: 1, duration: CLOSE_TIME }, at);
  at += CLOSE_TIME;
  popIn(tl, closedName, at - 0.2);
  const longArrows = new THREE.Group();
  group.add(longArrows);
  arrow(start, -CLOSED.width / 2, at, longArrows);
  arrow(CLOSED.width / 2, end, at + GROW, longArrows);
  at += 2 * GROW + 1.2;

  // 4. It is the first of 6 blocks
  longArrows.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.3, at); });
  fade(tl, closedName, 0, 0.3, at);
  fade(tl, title, 0, 0.3, at);
  tl.to(shape, { value: 2, duration: MOVE_TIME }, at + 0.1);
  at += 0.1 + MOVE_TIME;
  for (const mesh of first.names) popIn(tl, mesh, at - 0.1);
  fade(tl, towerTitle, 1, 0.4, at);
  arrow(start, first.x - width / 2, at);
  at += GROW;
  others.forEach((block, i) => {
    arrow(blocks[i].x + width / 2, block.x - width / 2, at);
    popBox(tl, group, block, COLOR, at + 0.2);
    for (const mesh of block.names) popIn(tl, mesh, at + 0.2);
    at += BLOCK_STEP;
  });
  arrow(blocks.at(-1).x + width / 2, end, at);
  at += GROW + 0.2;

  // 5. Together they are the tower
  const frame = createFlat(outlineGeometry(end - start - 2 * (WIDE_GAP - FRAME.padX), CLOSED.height + 2 * FRAME.padY, BORDER), COLORS.mutedText);
  frame.position.set((start + end) / 2, rowY, 0);
  group.add(frame);
  fade(tl, frame, 1, 0.4, at);

  world.residualTower = { group, blocks };
  hold(tl, 5);
  return tl;
}
