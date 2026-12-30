// The scores of the policy head on the 3D stage: the balls of the 73 planes fly into the first table of scene 56, and
// its columns fly on and become the rows of the second table. As in lib/tower3d.js, the graphics card finds the place of
// each ball, so a timeline only moves the few values in `state`.
import { COLOR, createGlow, createState, signColor, strengthOf } from "./numbers3d.js";
import { CELL, createBalls, neuronAt, PLANES } from "./tower3d.js";

const GAP = 0.5;  // between the 64 rows of the normal moves and the underpromotions
const STRIP = 0.11;  // the part of the time that one column flies. It is short, so that each line is seen alone
const RED = 0xe05a4f;  // what is dropped, as in scene 56

/** A place in a table. The rows from 64 on are for the underpromotions. */
const cellAt = (row, col) => ({ y: (31.5 - row) * CELL - (row > 63 ? GAP : 0), z: (col - 31.5) * CELL });
/** Where the score of a move is at the end: the row is from_sq, the column to_sq. */
export const scoreAt = (from, to) => cellAt(from, to);

/**
 * planes: the 73 planes, 64 numbers each, from the wall at `from`. table, x: where the first and the second table are. full: the number with the largest ball.
 * best: { from, to }, the move that lights up. Returns { mesh, state }. state: flatten, from 0 to 1 plane after plane becomes a row
 * of the first table. turn: from 0 to 1 its columns fly one after the other to the second table, and each one becomes a row.
 * promote: from 0 to 1 the 72 underpromotions follow. drop: from 0 to 1 the 504 others get red and leave. mark: from 0 to 1 the best move gets large. pulse: the
 * x that lights up.
 */
export function createScores(planes, { from, table, x, full, best }) {
  const names = { flatten: 0, turn: 0, promote: 0, drop: 0, mark: 0, pulse: -1000 }, float = (value) => value.toFixed(4);
  const red = [16, 8, 0].map((shift) => ((RED >> shift & 255) / 255) ** 2.2).map(float).join(", ");
  return createBalls([{ maps: planes, full }], { startX: table, ...names }, `
    uniform float flatten, turn, promote, drop, mark;
    vec2 cellAt(int row, int col) { return vec2((31.5 - float(row)) * ${float(CELL)} - (row > 63 ? ${float(GAP)} : 0.0), (float(col) - 31.5) * ${float(CELL)}); }
    float random(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

    void main() {
      int plane = gl_VertexID / 64, i = gl_VertexID % 64, square = (7 - i / 8) * 8 + i % 8;  // the planes start at a8, the squares at a1
      float size = radius(stages.x);
      vec3 color = colorOf(stages.x);

      // 1. Each plane becomes a row
      float t = part(flatten, 0.55 * (float(plane) + float(square) / 64.0) / 73.0, 0.45);
      vec3 start = vec3(${float(from)}, neuronAt(gl_VertexID)), place = vec3(startX, cellAt(plane, square));
      place = mix(start, place, t);
      if (t <= 0.0) size = 0.0;  // it is still a neuron of the wall

      if (plane < 64) {
        // 2. The columns fly one after the other, slowly at first, then faster. Each one is a line that turns around its middle
        float way = part(turn, ${float(1 - STRIP)} * pow(float(square) / 63.0, 0.6), ${float(STRIP)}), angle = 0.5 * PI * way;
        float along = (float(plane) - 31.5) * ${float(CELL)}, side = (float(square) - 31.5) * ${float(CELL)};
        if (way > 0.0) place = vec3(mix(startX, ${float(x)}, way), -side * way - along * cos(angle), side * (1.0 - way) + along * sin(angle));
        size *= 1.0 + 0.35 * sin(PI * way);
      } else {
        // 3. Only the 7th rank of these planes is used
        int file = square % 8, rest = file * 9 + plane - 64;
        if (square / 8 == 6) {
          float way = part(promote, 0.6 * float(rest) / 72.0, 0.4);
          place = mix(place, vec3(${float(x)}, cellAt(64 + rest / 64, rest % 64)), way);
        } else {
          color = mix(color, vec3(${red}), part(drop, 0.0, 0.3));
          size *= 1.0 - part(drop, 0.4 + 0.3 * random(float(gl_VertexID)), 0.3);
        }
      }
      if (gl_VertexID == ${best.to * 64 + (7 - Math.floor(best.from / 8)) * 8 + best.from % 8}) size *= 1.0 + 2.2 * mark;
      float glow = pulseAt(place.x, 3.0);
      draw(place, size * (1.0 + 0.35 * glow), color * (1.0 + 0.5 * glow));
    }
  `, PLANES);
}

/**
 * The way of the scores after the 1x1 convolution, for one square at a time: from its neuron in each of the 73 planes to a column of the
 * first table, and on to a row of the second one. from, table, x: as in createScores(). Returns { lines, lights, state }: the two
 * meshes. state: square, and flow, how often the lights went to the second table.
 */
export function createScoreWays(group, planes, { from, table, x, full }) {
  const { count } = PLANES, lines = createGlow(group, { soft: true }).createLines(count * 2), lights = createGlow(group).createLights(count, 0.9);
  const state = createState({ square: 0, flow: 0 }, ({ square, flow }) => {
    const i = Math.min(Math.floor(square), 63), row = Math.floor(i / 8), col = i % 8, sq = (7 - row) * 8 + col;
    planes.forEach((plane, k) => {
      const tint = signColor(plane[i]), strength = 0.12 + 0.6 * strengthOf(plane[i], full), rest = col * 9 + k - 64;
      const points = [{ x: from, ...neuronAt(k, row, col, 1, PLANES) }, { x: table, ...cellAt(k, sq) }];
      // Only the 7th rank of the planes for underpromotions goes on to the second table
      const goesOn = k < 64 || row === 1;
      points.push(!goesOn ? points[1] : k < 64 ? { x, ...cellAt(sq, k) } : { x, ...cellAt(64 + Math.floor(rest / 64), rest % 64) });
      for (let s = 0; s < 2; s++) {
        lines.set((k * 2 + s) * 2, points[s], tint, strength);
        lines.set((k * 2 + s) * 2 + 1, points[s + 1], tint, strength);
      }
      const t = ((flow + k / count) % 1) * 2, s = Math.floor(t), [a, b] = [points[s], points[s + 1]];
      const place = Object.fromEntries(["x", "y", "z"].map((axis) => [axis, a[axis] + (b[axis] - a[axis]) * (t - s)]));
      lights.set(k, place, s === 0 ? COLOR.positive : tint, s === 1 && !goesOn ? 0 : 0.3 + 0.6 * strength);
    });
    lines.update();
    lights.update();
  });
  return { lines: lines.mesh, lights: lights.mesh, state };
}
