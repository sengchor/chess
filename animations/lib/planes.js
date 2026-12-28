// The planes of the network's input, 8 x 8 numbers each, and where they are filled beside the board.
// The first row of a plane is rank 1. It is drawn at the bottom, like on the board.
import * as THREE from "three";
import { COLORS } from "./config.js";
import { canvasTexture, FONT } from "./shapes.js";

export const BOARD = { x: -4, y: 0.95, size: 5 };
export const PLANE = { x: 4, y: 0.95, size: 5 };  // where a plane is filled
export const TITLE_Y = 4;  // of the board and the plane

/** Cells that are not 0. A small number like 0.02 is darker than 1. */
const FULL_CELL = { fill: "#f5f596", text: "#262626", font: 0.6, baseline: 0.72 };
const SMALL_CELL = { fill: "#5c5c3c", text: "#f5f596", font: 0.36, baseline: 0.63 };

/** 64 cells. ones: the squares with `value`, a1 = 0. The others are 0. */
export function planeTexture(ones, value = "1", size = 768, zero = "0") {  // zero: "" leaves the other cells empty
  const { fill, text, font, baseline } = value === "1" ? FULL_CELL : SMALL_CELL;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const cell = size / 8, gap = cell * 0.04;
  ctx.fillStyle = `#${new THREE.Color(COLORS.background).getHexString()}`;  // nothing shows through between the cells
  ctx.fillRect(0, 0, size, size);
  ctx.textAlign = "center";
  for (let sq = 0; sq < 64; sq++) {
    const x = (sq % 8) * cell, y = (7 - Math.floor(sq / 8)) * cell, isOne = ones.includes(sq);
    ctx.fillStyle = isOne ? fill : "#2d2d30";
    ctx.fillRect(x + gap, y + gap, cell - 2 * gap, cell - 2 * gap);
    ctx.fillStyle = isOne ? text : "#6e6e6e";
    ctx.font = `${isOne ? 600 : 400} ${cell * (isOne ? font : 0.6)}px ${FONT}`;
    ctx.fillText(isOne ? value : zero, x + cell / 2, y + cell * (isOne ? baseline : 0.72));
  }
  const texture = canvasTexture(canvas);
  texture.generateMipmaps = true;
  texture.anisotropy = 8;
  return texture;
}

const cellTextures = {};
/** One cell of a plane with this value, the same as in planeTexture(). */
export function cellTexture(value = "1") {
  if (!cellTextures[value]) {
    const { image } = planeTexture([0], value);
    const size = image.width / 8;
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = size;
    canvas.getContext("2d").drawImage(image, 0, 7 * size, size, size, 0, 0, size, size);
    cellTextures[value] = canvasTexture(canvas);
  }
  return cellTextures[value];
}
