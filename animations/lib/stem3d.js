// The stem for the whole model in 3D: the board, its 19 planes and the 64 filters. The wall with the result is the first wall
// of the tower, at x = 0. All is as in scene 33, but as large as the layers of the tower (lib/tower3d.js).
import * as THREE from "three";
import { parsePlacement, positionTexture } from "./board.js";
import { GROUP_COLORS } from "./config.js";
import { POSITION } from "./convolution.js";
import { COLOR, createState, part, squareAt } from "./numbers3d.js";
import { createWays } from "./passes3d.js";
import { createFlat } from "./shapes.js";
import { stemLayer } from "./stem.js";
import { createFilters } from "./tower3d.js";

const COUNT = 19;
const BOARD = { x: -42, size: 15 };
const PLANE = { x: -32, step: 0.95, cell: 1.55, one: 1.25, zero: 0.6, thick: 0.4, thin: 0.06 };  // the squares of a plane: 1 or 0
const FILTERS = { x: -8.9, depth: 0.34, thick: 1.15 };
const FULL = 0.75;  // the number with the brightest line
/** Where the stem starts and where its planes end. */
export const STEM = { start: BOARD.x, board: BOARD.size, planes: PLANE.x + (COUNT - 1) * PLANE.step, middle: PLANE.x + (COUNT - 1) * PLANE.step / 2 };

const { lerp } = THREE.MathUtils;
const planeX = (p) => PLANE.x + p * PLANE.step;
const cellAt = (row, col, cell) => ({ y: (3.5 - row) * cell, z: (col - 3.5) * cell });

/**
 * inputs: the 19 planes, outputs: the 64 maps after the convolution, 64 numbers each. Returns { board, chips, planes, filters, ways, patch }.
 * board, chips: the meshes of the board and of the squares of the planes. planes.spread: from 0 to 1 the planes come out of the board.
 * filters: as from createFilters(), still hidden. ways: as from createWays(). patch: { meshes, state }, the box around the 3 x 3 squares, state: square.
 */
export function createStem(group, inputs, outputs) {
  const light = new THREE.DirectionalLight(0xffffff, 1.1);  // from the camera, so the yellow sides stay yellow
  light.position.set(-8, 2, 10);
  group.add(light);

  const board = createFlat(new THREE.PlaneGeometry(BOARD.size, BOARD.size), 0xffffff);
  board.material.map = positionTexture(parsePlacement(POSITION), [], 1024);
  Object.assign(board.material, { side: THREE.DoubleSide, depthWrite: true, fog: false });  // it hides the planes until they come out
  board.renderOrder = -1;
  board.rotation.y = -Math.PI / 2;
  board.position.x = BOARD.x;
  group.add(board);

  const chips = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ transparent: true, opacity: 0 }), COUNT * 64);
  chips.frustumCulled = false;  // the instances move
  inputs.forEach((plane, p) => plane.forEach((value, i) => chips.setColorAt(p * 64 + i, value ? COLOR.positive : COLOR.zero)));
  group.add(chips);
  const matrix = new THREE.Matrix4();
  const planes = createState({ spread: 0 }, ({ spread }) => {
    inputs.forEach((plane, p) => {
      const t = part(spread, 0.5 * (1 - p / (COUNT - 1)), 0.5);  // the last one goes first
      const x = lerp(BOARD.x + PLANE.thick, planeX(p), t), cell = lerp(BOARD.size / 8, PLANE.cell, t);
      plane.forEach((value, i) => {
        const { y, z } = cellAt(Math.floor(i / 8), i % 8, cell), size = t === 0 ? 0 : value ? PLANE.one : PLANE.zero;
        chips.setMatrixAt(p * 64 + i, matrix.makeScale((value ? PLANE.thick : PLANE.thin) * (t && 1), size, size).setPosition(x, y, z));
      });
    });
    chips.instanceMatrix.needsUpdate = true;
  });

  const filters = createFilters(stemLayer, { x: FILTERS.x, thick: FILTERS.thick, inputs: COUNT, depth: FILTERS.depth });
  filters.mesh.visible = false;  // until it is used
  group.add(filters.mesh);
  const ways = createWays(group, {
    filters: FILTERS.x, end: 0, outputs, full: FULL, inputs: COUNT, from: (map, row, col) => ({ x: planeX(map), ...cellAt(row, col, PLANE.cell) }),
  });

  const box = new THREE.BoxGeometry((COUNT - 1) * PLANE.step + 0.8, 3 * PLANE.cell, 3 * PLANE.cell);
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(box), new THREE.LineBasicMaterial({ color: GROUP_COLORS.orange, transparent: true, opacity: 0, depthWrite: false, fog: false }));
  const fill = createFlat(box, GROUP_COLORS.orange);
  edges.renderOrder = 1;  // after the planes
  edges.add(fill);
  group.add(edges);
  const state = createState({ square: 0 }, ({ square }) => {
    const { row, col } = squareAt(square), { y, z } = cellAt(row, col, PLANE.cell);
    edges.position.set(STEM.middle, y, z);
  });
  return { board, chips, planes, filters, ways, patch: { meshes: [[edges, 1], [fill, 0.12]], state } };
}
