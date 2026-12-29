// What the scenes about the convolution share: the position, the kernel, and the cells of a feature map.
import * as THREE from "three";
import { COLORS } from "./config.js";
import { planeTexture } from "./planes.js";
import { canvasTexture, createFlat, FONT, outlineGeometry, unitPlane } from "./shapes.js";

// White to move, move 26 of https://lichess.org/gs5g4rwO, a game of the Lichess file of 2016-02
export const POSITION = "rq3r2/2p3bk/1pPp2pp/pn1Pp3/P3Pp1P/1Q3P2/1P3BP1/1K3R1R";

// A simple example, not from the trained network. It is high where pawns protect each other along
// the diagonal from the top left to the bottom right. kernelTexture() can only show 0 and 1
export const WEIGHTS = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

/** Cells of the feature map: a higher result is brighter. 0 looks as in the input. */
export const RESULT_CELLS = [
  { fill: "#2d2d30", text: "#6e6e6e", weight: 400 },
  { fill: "#5c5c3c", text: "#f5f596", weight: 600 },
  { fill: "#a3a367", text: "#262626", weight: 600 },
  { fill: "#f5f596", text: "#262626", weight: 600 },
];
/** size: of the number, relative to the cell. It is an option, so that RESULT_CELLS.map(resultTexture) works. */
export function resultTexture({ fill, text, weight }, result, { size = 0.6 } = {}) {
  const cell = 128, gap = cell * 0.04;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = cell;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = fill;
  ctx.fillRect(gap, gap, cell - 2 * gap, cell - 2 * gap);
  ctx.fillStyle = text;
  ctx.textAlign = "center";
  ctx.font = `${weight} ${cell * size}px ${FONT}`;
  ctx.fillText(String(result), cell / 2, cell * (0.5 + size * 0.22 / 0.6));  // centred
  return canvasTexture(canvas);
}

/**
 * A whole feature map or kernel in one picture. values: from the top left. max: the value of the brightest colour.
 * numbers: also draw the values. texts: draw these texts in the squares, for values that are longer than one digit.
 */
export function mapTexture(values, { size, max = 3, numbers = false, texts = null }) {
  const columns = Math.sqrt(values.length), cell = size / columns, gap = cell * 0.04;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = `#${new THREE.Color(COLORS.background).getHexString()}`;
  ctx.fillRect(0, 0, size, size);
  ctx.textAlign = "center";
  values.forEach((value, i) => {
    const x = (i % columns) * cell, y = Math.floor(i / columns) * cell;
    const { fill, text, weight } = RESULT_CELLS[Math.round(Math.min(value / max, 1) * (RESULT_CELLS.length - 1))];
    ctx.fillStyle = fill;
    ctx.fillRect(x + gap, y + gap, cell - 2 * gap, cell - 2 * gap);
    if (!numbers && !texts) return;
    const textSize = texts ? 0.36 : 0.6;
    ctx.fillStyle = text;
    ctx.font = `${weight} ${cell * textSize}px ${FONT}`;
    ctx.fillText(texts ? texts[i] : String(value), x + cell / 2, y + cell * (0.5 + textSize * 0.22 / 0.6));  // centred
  });
  return canvasTexture(canvas);
}

/** A kernel looks like a part of the input plane: it is the top left corner of a plane. */
export function kernelTexture(weights) {
  const ones = weights.flatMap((row, r) => row.flatMap((weight, c) => (weight ? [(7 - r) * 8 + c] : [])));
  const texture = planeTexture(ones, "1", 1024);
  texture.repeat.setScalar(3 / 8);
  texture.offset.y = 5 / 8;
  return texture;
}

/** Planes behind a front plane. Only their borders are drawn. step: to the right and up, for each plane. */
export const BEHIND = { count: 2, step: 0.12, color: 0x8c8c8c, border: 0.044 };

/** The border of the plane `front`, and the planes behind it, the nearest first. Each one is a list of meshes. */
export function createStack(front) {
  const inner = front.scale.x, outer = inner + 2 * BEHIND.border;
  return Array.from({ length: BEHIND.count + 1 }, (_, i) => {
    const meshes = [createFlat(outlineGeometry(outer, outer, BEHIND.border), BEHIND.color)];
    if (i > 0) {  // a dark inside hides the planes behind it. The front plane has its own inside
      meshes.push(createFlat(unitPlane, COLORS.background));
      meshes[1].scale.setScalar(inner);
    }
    for (const mesh of meshes) mesh.position.set(front.position.x + i * BEHIND.step, front.position.y + i * BEHIND.step, -0.05 * (i + 1));
    return meshes;
  });
}
