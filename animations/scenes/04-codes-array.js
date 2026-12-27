// Scene 4: the 64 numbers are written into the codes array, a1 = index 0 to h8 = index 63.
//
// Uses:  board, legend
// Adds:  codesArray  see createCodesArray()
import * as THREE from "three";
import { COLORS, pieceCode, ZERO_OPACITY } from "../lib/config.js";
import { squareToWorld } from "../lib/board.js";
import { createFlat, createGlyph, createText, slotTextures, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

const BOARD = { x: -4.7, scale: 0.775 };  // the board makes room for the array
const ARRAY = { left: -1, top: 1.35, columns: 16, slot: 0.55, tile: 0.52, rowStep: 1.1 };

const WRITE_START = 2;
const FIRST_RANK_STEP = 0.2, WRITE_STEP = 0.06;

export function codesArrayScene(world) {
  const { board, legend } = world;

  const array = world.codesArray = createCodesArray(board);
  world.scene.add(array.group);

  const tl = createTimeline();

  // The legend leaves and the empty array takes its place
  for (const mesh of legend.group.children) fade(tl, mesh, 0, 0.4, 0);
  tl.to(board.root.position, { x: BOARD.x, duration: 1, ease: "power3.inOut" }, 0.2);
  tl.to(board.root.scale, { x: BOARD.scale, y: BOARD.scale, duration: 1, ease: "power3.inOut" }, 0.2);
  for (const mesh of array.labels) fade(tl, mesh, 1, 0.4, 1);
  array.slots.forEach((mesh, i) => fade(tl, mesh, 1, 0.3, 1 + (i % ARRAY.columns) * 0.02));

  // Every square is copied into its slot: the first rank slowly, then the rest
  array.cells.forEach(({ root, tile, code }, i) => {
    const at = WRITE_START + (i < 8 ? i * FIRST_RANK_STEP : 8 * FIRST_RANK_STEP + 0.6 + (i - 8) * WRITE_STEP);
    const from = squareToWorld(i).multiplyScalar(BOARD.scale);
    const to = slotPosition(i);
    root.position.x = from.x + BOARD.x;
    root.position.y = from.y;
    root.scale.set(BOARD.scale, BOARD.scale, 1);
    tl.set(tile.material, { opacity: 1 }, at);
    tl.set(code.material, { opacity: board.pieces[i] ? 1 : ZERO_OPACITY }, at);
    tl.to(root.position, { x: to.x, y: to.y, duration: 0.7 }, at);
    tl.to(root.scale, { x: ARRAY.tile, y: ARRAY.tile, duration: 0.7 }, at);
  });

  hold(tl, 2);
  return tl;
}

/** The slots are in index order, wrapped after every 16. */
function slotPosition(index) {
  return new THREE.Vector3(
    ARRAY.left + (index % ARRAY.columns + 0.5) * ARRAY.slot,
    ARRAY.top - Math.floor(index / ARRAY.columns) * ARRAY.rowStep,
    0,
  );
}

/**
 * Returns { group, labels, slots, cells }. cells[i] is a copy of square i with its number:
 * { root, tile, code }, where root carries the position and scale.
 */
function createCodesArray(board) {
  const group = new THREE.Group();
  const labels = [], slots = [], cells = [];

  const addText = (text, options, x, y, align = "left") => {
    const mesh = createText(text, options);
    mesh.position.set(align === "left" ? x + mesh.scale.x / 2 : x, y, 0);
    labels.push(mesh);
    group.add(mesh);
    return mesh;
  };
  const title = addText("codes", { size: 0.6, color: COLORS.text, weight: 600 }, ARRAY.left, 2.7);
  addText("64 × uint8", { size: 0.4, color: COLORS.mutedText }, ARRAY.left + title.scale.x + 0.1, 2.67);
  addText("index = rank × 8 + file", { size: 0.4, color: COLORS.mutedText }, ARRAY.left, -2.75);

  for (let i = 0; i < 64; i++) {
    const position = slotPosition(i);
    if (i % 8 === 0 || i === 63) {
      addText(String(i), { size: 0.32, color: COLORS.mutedText }, position.x, position.y + 0.45, "center");
    }
    const slot = createFlat(unitPlane, COLORS.emptySlot);
    slot.position.copy(position);
    slot.scale.setScalar(ARRAY.tile);
    slots.push(slot);

    const letter = board.pieces[i]?.userData.letter;
    const root = new THREE.Group();
    const tile = createFlat(unitPlane, board.squares[i].material.color);
    const code = createGlyph(slotTextures[letter ? pieceCode(letter) : 0]);
    code.position.z = 0.005;
    root.add(tile, code);
    root.position.z = 1 + i * 0.01;  // each copy passes over the ones before it
    cells.push({ root, tile, code });
    group.add(slot, root);
  }
  return { group, labels, slots, cells };
}
