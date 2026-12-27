// The explanation under the meta slots: a heading, and rows with a number on a tile and a text.
import * as THREE from "three";
import { COLORS, LAYER } from "./config.js";
import { createFlat, createText, placeText, unitPlane } from "./shapes.js";
import { PANEL } from "./meta.js";

export const TILE = 0.86;

/**
 * rows: [{ value, text }]. Returns { group, heading, rows, addText }, with one { tile, number, text }
 * per row. addText(text, size, x, y, color) adds a line that starts at x.
 */
export function createPanel(title, rows) {
  const group = new THREE.Group();
  const add = (mesh) => {
    group.add(mesh);
    return mesh;
  };
  const addText = (text, size, x, y, color = COLORS.text, weight = 400) => {
    const mesh = add(createText(text, { size, color, weight }));
    placeText(mesh, x, y);
    return mesh;
  };
  return {
    group, addText,
    heading: addText(title, 0.52, PANEL.left, 1.2, COLORS.text, 600),
    rows: rows.map(({ value, text }, i) => {
      const y = 0.3 - i;
      const tile = add(createFlat(unitPlane, COLORS.emptySlot));
      tile.position.set(PANEL.left + TILE / 2, y, LAYER.squares);
      tile.scale.setScalar(TILE);
      const number = add(createText(String(value), { size: 0.62, color: "#ffffff", weight: 600 }));
      number.position.set(tile.position.x, y, LAYER.flying);
      return { tile, number, text: addText(text, 0.46, PANEL.left + TILE + 0.3, y) };
    }),
  };
}
