// A formula in one line, made of parts that can come one after the other.
import { COLORS } from "./config.js";
import { createFlat, createText, placeText, textWidth, unitPlane } from "./shapes.js";

const SMALL = { size: 0.62, down: 0.2, up: 0.3, space: 0.03 };  // an index or a power, compared with the letters
const SPACE = 0.24;  // on both sides of a sign like + and =
const SIGNS = new Set(["=", "+", "−", "×", "·"]);
const FRACTION = { size: 0.86, away: 0.47, side: 0.1, bar: 0.05, down: 0.02 };  // away: from the bar to the middle of both lines

/** A part as { meshes, width, place(x, y) }, x: its left end. */
function createPart(part, size, inherited, weight) {
  const { text, index, power, fraction, color = inherited } = typeof part === "string" ? { text: part } : part;
  if (fraction) {
    const lines = fraction.map((parts) => createRow(parts, size * FRACTION.size, color, weight)), bar = createFlat(unitPlane, color);
    const width = Math.max(...lines.map((line) => line.width)) + 2 * FRACTION.side * size, side = 0.06 * size;
    bar.scale.set(width, FRACTION.bar * size, 1);
    return {
      meshes: [...lines.flatMap(({ items }) => items.flatMap(({ meshes }) => meshes)), bar], width: width + 2 * side,
      place(x, y) {
        const middle = x + side + width / 2;
        bar.position.set(middle, y - FRACTION.down * size, 0);
        lines.forEach((line, i) => line.place(middle - line.width / 2, y + (i === 0 ? 1 : -1) * FRACTION.away * size));
      },
    };
  }
  const letter = createText(text, { size, color, weight }), space = SIGNS.has(text) ? SPACE * size : 0;
  const small = [[index, -SMALL.down], [power, SMALL.up]].filter(([value]) => value)
    .map(([value, up]) => ({ mesh: createText(value, { size: size * SMALL.size, color, weight }), up: up * size }));
  const smallWidth = small.length ? Math.max(...small.map(({ mesh }) => textWidth(mesh))) + SMALL.space * size : 0;
  return {
    meshes: [letter, ...small.map(({ mesh }) => mesh)], width: textWidth(letter) + smallWidth + 2 * space,
    place(x, y) {
      const end = placeText(letter, x + space, y);
      for (const { mesh, up } of small) placeText(mesh, end + SMALL.space * size, y + up);
    },
  };
}

function createRow(parts, size, color, weight) {
  const items = parts.map((part) => createPart(part, size, color, weight));
  return {
    items, width: items.reduce((sum, { width }) => sum + width, 0),
    place(x, y) {
      let at = x;
      for (const item of items) {
        item.place(at, y);
        at += item.width;
      }
    },
  };
}

/**
 * parts: texts, or { text, index, power, color }, index and power: the small texts after it, or { fraction: [parts, parts], color }.
 * x, y: the middle of the line. Returns the meshes of each part, as [[mesh, ...], ...]. They are in `group` and cannot be seen yet.
 */
export function createFormula(group, parts, { size, x = 0, y = 0, z = 0.02, weight = 600, color = COLORS.text }) {
  const row = createRow(parts, size, color, weight);
  row.place(x - row.width / 2, y);
  return row.items.map(({ meshes }) => meshes.map((mesh) => {
    mesh.position.z = z;
    group.add(mesh);
    return mesh;
  }));
}
