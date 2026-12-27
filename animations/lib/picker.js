// The promotion picker of the game, as in _draw_promotion_picker() of gui/renderer.py: the board
// gets dark, and a column with the four choices covers the promotion square and three more below it.
import { COLORS, LAYER } from "./config.js";
import { createPiece, squareToWorld } from "./board.js";
import { createFlat, unitPlane } from "./shapes.js";
import { fade } from "./timeline.js";

export const CHOICES = "QRBN";  // from the promotion square down, PROMOTIONS in core/movegen.py
const DIM_OPACITY = 140 / 255;  // PROMO_DIM_COLOR in gui/constants.py

/** sq: the promotion square. Returns { dim, column, choices, meshes }, choices are { letter, hover, icon } from the top down. */
export function createPicker(board, sq) {
  const meshes = [];
  const add = (mesh, x, y, z) => {
    mesh.position.set(x, y, LAYER.pieces + z);
    board.root.add(mesh);
    meshes.push(mesh);
    return mesh;
  };
  const { x, y } = squareToWorld(sq);
  const dim = add(createFlat(unitPlane, 0x000000), 0, 0, 0.02);
  dim.scale.setScalar(8);
  const column = add(createFlat(unitPlane, COLORS.pickerColumn), x, y - (CHOICES.length - 1) / 2, 0.03);
  column.scale.set(1, CHOICES.length, 1);
  const choices = [...CHOICES].map((letter, i) => {
    const hover = add(createFlat(unitPlane, COLORS.pickerHover), x, y - i, 0.04);
    const icon = add(createPiece(letter), x, y - i, 0.05);
    icon.material.opacity = 0;
    return { letter, hover, icon };
  });
  return { dim, column, choices, meshes };
}

export function openPicker(tl, picker, at) {
  fade(tl, picker.dim, DIM_OPACITY, 0.2, at);
  fade(tl, picker.column, 1, 0.2, at);
  for (const { icon } of picker.choices) fade(tl, icon, 1, 0.2, at);
}
