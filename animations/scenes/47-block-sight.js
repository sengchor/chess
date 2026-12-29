// Scene 47: what each block of the tower sees on the chess board, for the numbers of one square, h1. A 3x3 filter only
// sees the next squares. The stem has one, and each block has two more, so after each block h1 can see two squares
// further. h1 is in a corner, where it takes the longest: after block 3 every square can see the whole board. The last
// three blocks see no new squares, but the far ones become more important.
//
// Uses:  residualBlock, residualTower
// Adds:  blockSight  { group }
import * as THREE from "three";
import { parsePlacement, positionTexture } from "../lib/board.js";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { POSITION } from "../lib/convolution.js";
import { createFlat, createGlyph, createText, outlineGeometry, placeText, textWidth } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

/**
 * How much each square of the board changes the numbers of h1 after each block, compared to h1 itself = 1000. The first
 * row is rank 8. Measured with the trained network (runs/sl-6x64/best.pt) on 512 validation positions: the size of the
 * gradient of the 64 channels of h1, for the 19 planes of a square. New weights need new numbers.
 */
const INFLUENCE = [
  [  // block 1
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 56, 60, 91, 90,
    0, 0, 0, 0, 60, 147, 209, 198,
    0, 0, 0, 0, 78, 180, 611, 706,
    0, 0, 0, 0, 106, 184, 737, 1000,
  ],
  [  // block 2
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 28, 20, 15, 21, 30, 37,
    0, 0, 15, 48, 41, 45, 61, 68,
    0, 0, 14, 40, 100, 117, 157, 175,
    0, 0, 16, 37, 111, 249, 309, 310,
    0, 0, 22, 46, 137, 301, 648, 753,
    0, 0, 33, 55, 157, 287, 760, 1000,
  ],
  [  // block 3
    9, 12, 13, 8, 9, 12, 17, 20,
    10, 27, 28, 25, 21, 26, 36, 46,
    6, 25, 54, 54, 48, 55, 75, 83,
    5, 16, 49, 86, 97, 101, 129, 129,
    5, 13, 36, 87, 155, 209, 256, 254,
    7, 15, 40, 84, 195, 375, 472, 455,
    11, 22, 53, 100, 223, 437, 738, 808,
    16, 25, 59, 101, 230, 410, 795, 1000,
  ],
  [  // block 4
    13, 16, 25, 20, 22, 25, 31, 32,
    13, 36, 39, 46, 45, 51, 63, 65,
    12, 33, 66, 77, 84, 98, 120, 114,
    11, 28, 68, 113, 144, 163, 205, 196,
    11, 27, 63, 129, 216, 284, 347, 335,
    15, 31, 70, 136, 268, 474, 569, 552,
    21, 40, 84, 153, 294, 515, 803, 841,
    28, 46, 88, 150, 290, 485, 821, 1000,
  ],
  [  // block 5
    15, 18, 32, 31, 34, 43, 51, 53,
    17, 42, 43, 62, 67, 79, 96, 102,
    16, 43, 78, 89, 113, 136, 166, 161,
    17, 39, 88, 138, 176, 214, 259, 251,
    18, 42, 87, 166, 257, 342, 420, 404,
    23, 47, 100, 182, 328, 527, 639, 606,
    29, 56, 111, 200, 350, 573, 838, 870,
    37, 62, 113, 189, 334, 534, 840, 1000,
  ],
  [  // block 6
    20, 23, 39, 41, 47, 57, 67, 67,
    21, 54, 54, 77, 88, 101, 120, 123,
    24, 53, 98, 109, 141, 167, 197, 190,
    26, 55, 106, 169, 213, 257, 303, 284,
    30, 60, 111, 199, 302, 384, 470, 444,
    35, 67, 129, 221, 370, 575, 691, 642,
    42, 78, 143, 242, 396, 622, 859, 889,
    53, 85, 147, 235, 373, 572, 856, 1000,
  ],
];
const TARGET = { file: 7, rank: 0, name: "h1" };
const RINGS = 8;  // ring 0 is h1, ring 1 the squares next to it, and so on

/** Six boards, in two rows. nameY: of the text above a board, from its centre. */
const BOARDS = { x: [-4.9, 0, 4.9], y: [1.32, -2.3], size: 2.9, nameY: 1.68, nameSize: 0.34, space: 0.14 };
const TITLE = { y: 4.18, size: 0.45, noteY: 3.66, noteSize: 0.34 };
const CAPTION = { y: -4.2, size: 0.32 };
const DARK = 0.78;  // over the squares that a block cannot see
const HEAT = { color: GROUP_COLORS.red, strongest: 0.95 };
const FRAME = 0.1;  // the blue border of h1, in squares

const OPEN_TIME = 1.1, RING_STEP = 0.13;
const BLOCK_TIMES = [2.4, 2.2, 2.2, 1.6, 1.6, 1.6];

/** Squares of the board in one mesh. squares: [{ file, rank, alpha }], the board is 1 x 1. */
function squaresGeometry(squares) {
  const points = [], colors = [], faces = [];
  squares.forEach(({ file, rank, alpha }, i) => {
    for (const [dx, dy] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
      points.push((file + dx) / 8 - 0.5, (rank + dy) / 8 - 0.5, 0);
      colors.push(1, 1, 1, alpha);
    }
    faces.push(4 * i, 4 * i + 1, 4 * i + 2, 4 * i, 4 * i + 2, 4 * i + 3);
  });
  const geometry = new THREE.BufferGeometry().setIndex(faces);
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
  return geometry;
}

export function blockSightScene(world) {
  const { group: tower, blocks } = world.residualTower, { input, output } = world.residualBlock;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, { weight = 400, parent = group } = {}) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    parent.add(mesh);
    return mesh;
  };
  const title = text("What each block sees", TITLE.size, 0, TITLE.y, { weight: 600 });
  const note = text(`Squares that can change the numbers of ${TARGET.name}`, TITLE.noteSize, 0, TITLE.noteY);
  const caption = text(`More red: a stronger effect on ${TARGET.name}, measured in the trained network`, CAPTION.size, 0, CAPTION.y);

  const letters = parsePlacement(POSITION);
  const squaresTexture = positionTexture(letters.map(() => null), [], 512), piecesTexture = positionTexture(letters, [], 768, null);
  const boards = INFLUENCE.map((influence, n) => {
    const x = BOARDS.x[n % 3], y = BOARDS.y[Math.floor(n / 3)];
    const root = new THREE.Group();  // the board is 1 x 1 in it
    group.add(root);
    const add = (mesh, z) => {
      mesh.position.z = z;
      root.add(mesh);
      return mesh;
    };
    const pictures = [add(createGlyph(squaresTexture), 0), add(createGlyph(piecesTexture), 0.02)];
    // For each ring: heat, below the pieces, and dark, over everything
    const rings = Array.from({ length: RINGS }, () => []);
    influence.forEach((value, i) => {
      const file = i % 8, rank = 7 - Math.floor(i / 8), ring = Math.max(TARGET.file - file, rank - TARGET.rank);
      rings[ring].push({ file, rank, value, alpha: HEAT.strongest * Math.sqrt(value / 1000) });  // the root, else small numbers cannot be seen
    });
    const createSquares = (squares, color, z) => {
      const mesh = add(createFlat(squaresGeometry(squares), color), z);
      mesh.material.vertexColors = true;
      return mesh;
    };
    const parts = rings.map((squares) => ({
      seen: squares.some(({ value }) => value > 0),
      heat: createSquares(squares, HEAT.color, 0.01),
      dark: createSquares(squares.map((square) => ({ ...square, alpha: 1 })), COLORS.background, 0.03),
    }));
    const frame = add(createFlat(outlineGeometry(1 / 8, 1 / 8, FRAME / 8), GROUP_COLORS.blue), 0.04);
    frame.position.set((TARGET.file + 0.5) / 8 - 0.5, (TARGET.rank + 0.5) / 8 - 0.5, 0.04);

    // "Block 1" and what it sees, together in the middle
    const side = parts.filter(({ seen }) => seen).length;
    const name = text(`Block ${n + 1}`, BOARDS.nameSize, 0, 0, { weight: 600 });
    const count = text(side === RINGS ? "all 64 squares" : `${side}×${side} squares`, BOARDS.nameSize, 0, 0);
    const left = x - (textWidth(name) + BOARDS.space + textWidth(count)) / 2;
    placeText(count, placeText(name, left, y + BOARDS.nameY) + BOARDS.space, y + BOARDS.nameY);
    return { x, y, root, pictures, parts, frame, name, count };
  });

  const tl = createTimeline();

  // 1. Each block of the tower becomes a board
  tower.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, 0.4, 0); });
  for (const mesh of [...input.meshes, ...output.meshes]) fade(tl, mesh, 0, 0.4, 0);
  let at = 0.2;
  boards.forEach(({ x, y, root, pictures, name }, n) => {
    const box = blocks[n];
    root.position.set(box.x, box.y, 0.05 * n);  // two boards can be over each other on the way
    root.scale.set(box.height, box.height, 1);
    for (const mesh of pictures) fade(tl, mesh, 1, 0.3, at);
    tl.to(root.position, { x, y, duration: OPEN_TIME }, at + 0.3);
    tl.to(root.scale, { x: BOARDS.size, y: BOARDS.size, duration: OPEN_TIME }, at + 0.3);
    fade(tl, name, 1, 0.3, at + 0.3 + OPEN_TIME);
  });
  at += 0.3 + OPEN_TIME;
  fade(tl, title, 1, 0.4, at);
  at += 0.8;

  // 2. The numbers of h1. Nothing is seen yet
  fade(tl, note, 0.6, 0.3, at);
  for (const { frame } of boards) fade(tl, frame, 1, 0.3, at);
  at += 0.8;
  for (const { parts } of boards) for (const { dark } of parts) fade(tl, dark, DARK, 0.5, at);
  at += 0.8;

  // 3. One block after the other, from h1 to the squares that are further away
  boards.forEach(({ parts, count }, n) => {
    parts.filter(({ seen }) => seen).forEach(({ heat, dark }, ring) => {
      fade(tl, dark, 0, 0.35, at + ring * RING_STEP);
      fade(tl, heat, 1, 0.35, at + ring * RING_STEP);
    });
    fade(tl, count, 0.6, 0.3, at + 0.6);
    if (n === 0) fade(tl, caption, 0.6, 0.3, at + 0.8);
    at += BLOCK_TIMES[n];
  });

  world.blockSight = { group };
  hold(tl, 5);
  return tl;
}
