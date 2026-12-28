// Scene 33, in 3D: the whole stem with every weight and every neuron. The numbers are those of the trained
// network for the position of the last scenes (lib/stem.js), not the simple examples.
//
// From left to right (x): the board, its 19 planes, the 64 filters and the wall of 64 feature maps. A number is
// larger when it is further from 0. Positive is yellow, negative is blue. First one filter works alone, then all.
// The batch norm and ReLU change the numbers on the wall.
//
// Uses:  convolution19, batchNorm, relu
// Adds:  stem3d  { group }
// The 3D stage is on after this scene, only with the stem.
import * as THREE from "three";
import { parsePlacement, positionTexture } from "../lib/board.js";
import { createRandom } from "../lib/boxes.js";
import { COLORS, GROUP_COLORS, STAGE } from "../lib/config.js";
import { POSITION } from "../lib/convolution.js";
import { canvasTexture, createFlat, createText, placeText } from "../lib/shapes.js";
import { aim, space } from "../lib/space.js";
import { runStem, stemWeights } from "../lib/stem.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

const COLOR = {
  positive: new THREE.Color(COLORS.highlight), negative: new THREE.Color(0x4a9bf5), zero: new THREE.Color(0x44444a),
  mark: GROUP_COLORS.orange,  // the patch and its neuron
};

// Everything stands upright and faces to the left (-x). z: from the first to the last column
const BOARD = { x: -26, size: 6.6 };
const PLANE = { x: -20, step: 0.75, cell: 0.62, one: 0.5, zero: 0.26, thick: 0.22, thin: 0.04 };  // the squares of a plane: 1 or 0
const FILTER = { x: 0.2, step: 0.34, hero: 3.2 };  // hero: the filter that works alone is wider
const WALL = { x: 11, cell: 0.34, hero: 2.2 };
const TILE = 3.1;  // from one filter or map to the next, in 8 rows and 8 columns
const PLANES = 19, COUNT = 64;

const HERO = 52;         // its map has positive and negative numbers
const HERO_PLACE = 28;   // in the middle of the wall
const FIRST_SQUARE = 29; // where one neuron is explained

/** The size of a number: from `min` for 0 to `max` for `full` and more. */
const WEIGHT = { min: 0.035, max: 0.3, full: 0.6 };
const NEURON = { min: 0.022, max: 0.165 };
const FULL = { convolution: 0.75, batchNorm: 1.7 };

const VIEWS = {
  board: { azimuth: -90, elevation: 0, distance: 17.5, x: BOARD.x, y: 0.2, z: 0 },
  planes: { azimuth: -40, elevation: 15, distance: 27, x: -16, y: 0, z: 0 },
  filter: { azimuth: -34, elevation: 14, distance: 25, x: -2.5, y: 0.7, z: 1 },
  neuron: { azimuth: -40, elevation: 11, distance: 20, x: 4, y: 1.2, z: 1.2 },
  slide: { azimuth: -47, elevation: 12, distance: 25, x: 3, y: 1, z: 1 },
  all: { azimuth: -33, elevation: 17, distance: 59, x: -4, y: 0.2, z: 0 },
  allClose: { azimuth: -45, elevation: 14, distance: 58, x: -3.5, y: 0.2, z: 0 },
  wall: { azimuth: -64, elevation: 5, distance: 56, x: WALL.x, y: 0.6, z: 0 },
  wallClose: { azimuth: -52, elevation: 8, distance: 27, x: WALL.x, y: 0, z: 1 },
  end: { azimuth: -31, elevation: 21, distance: 62, x: -4.5, y: 0.2, z: 0 },
};
const TITLE = { y: 4.18, size: 0.45, lineY: 3.68, lineSize: 0.36 };
const SHADE = { solid: 1.25, soft: 0.8, outside: 3 };  // the background colour behind the texts, over the wall
const LEGEND = { y: -4.15, size: 0.3, dot: 0.1, gap: 0.6 };

const { lerp, clamp } = THREE.MathUtils;
const smooth = (t) => t * t * (3 - 2 * t);
const part = (value, start, length) => smooth(clamp((value - start) / length, 0, 1));
const format = (value) => value.toFixed(2).replace("-", "\u2212");

/** Numbers that a timeline can move. `draw` runs after each change, so every moment can be reached directly. */
function createState(values, draw) {
  const state = {};
  for (const name of Object.keys(values)) {
    Object.defineProperty(state, name, {
      get: () => values[name],
      set: (value) => { values[name] = value; draw(values); },
    });
  }
  draw(values);
  return state;
}

/** A soft round light, for the numbers that travel along the lines. */
function glowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  for (const [stop, alpha] of [[0, 1], [0.25, 0.85], [0.45, 0.25], [1, 0]]) gradient.addColorStop(stop, `rgba(255, 255, 255, ${alpha})`);
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 64, 64);
  return canvasTexture(canvas);
}

export function stem3dScene(world) {
  const inputs = world.convolution19.planes.map(({ squares }) => {
    const plane = new Array(64).fill(0);
    for (const sq of squares) plane[(7 - Math.floor(sq / 8)) * 8 + (sq % 8)] = 1;
    return plane;
  });
  const results = runStem(inputs);

  const group = new THREE.Group();
  group.visible = false;  // other scenes use the 3D stage too
  space.add(group);
  const others = space.children.filter((child) => child !== group && !child.isLight);

  const light = new THREE.DirectionalLight(0xffffff, 1.1);  // from the camera, so the yellow sides stay yellow
  light.position.set(-8, 2, 10);
  group.add(light);

  const matrix = new THREE.Matrix4(), color = new THREE.Color();
  const setInstance = (mesh, i, x, y, z, sx, sy = sx, sz = sx) => {
    matrix.makeScale(sx, sy, sz).setPosition(x, y, z);
    mesh.setMatrixAt(i, matrix);
  };
  const createInstances = (geometry, count) => {
    const mesh = new THREE.InstancedMesh(geometry, new THREE.MeshLambertMaterial({ transparent: true, opacity: 0 }), count);
    mesh.frustumCulled = false;  // the instances move
    for (let i = 0; i < count; i++) mesh.setColorAt(i, COLOR.zero);
    group.add(mesh);
    return mesh;
  };
  /** Lines or lights that add to the colours behind them. A black one cannot be seen. */
  const glowing = { transparent: true, opacity: 0, vertexColors: true, depthWrite: false, fog: false, blending: THREE.AdditiveBlending };
  const createGlowing = (Type, material, count) => {
    const geometry = new THREE.BufferGeometry();
    for (const name of ["position", "color"]) geometry.setAttribute(name, new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    const mesh = new Type(geometry, material);
    mesh.frustumCulled = false;
    group.add(mesh);
    const { position, color: colors } = geometry.attributes;
    return {
      mesh,
      set(i, { x, y, z }, tint, strength) {
        position.setXYZ(i, x, y, z);
        colors.setXYZ(i, tint.r * strength, tint.g * strength, tint.b * strength);
      },
      update() { position.needsUpdate = colors.needsUpdate = true; },
    };
  };
  const createLines = (count) => createGlowing(THREE.LineSegments, new THREE.LineBasicMaterial(glowing), count * 2);
  const lightTexture = glowTexture();
  const createLights = (count, size) => createGlowing(THREE.Points, new THREE.PointsMaterial({ ...glowing, map: lightTexture, size }), count);
  const signColor = (value) => (value < 0 ? COLOR.negative : COLOR.positive);

  // 1. The board, and a plane for each of its 19 kinds of facts
  const board = createFlat(new THREE.PlaneGeometry(BOARD.size, BOARD.size), 0xffffff);
  board.material.map = positionTexture(parsePlacement(POSITION), [], 1024);
  board.material.side = THREE.DoubleSide;
  board.material.depthWrite = true;  // it hides the planes until they come out
  board.renderOrder = -1;
  board.rotation.y = -Math.PI / 2;
  board.position.x = BOARD.x;
  group.add(board);

  const planeX = (p) => PLANE.x + p * PLANE.step;
  const cellAt = (row, col, cell) => ({ y: (3.5 - row) * cell, z: (col - 3.5) * cell });
  const chips = createInstances(new THREE.BoxGeometry(1, 1, 1), PLANES * 64);
  inputs.forEach((plane, p) => plane.forEach((value, i) => chips.setColorAt(p * 64 + i, value ? COLOR.positive : COLOR.zero)));
  /**
   * spread: from 0 to 1 the planes come out of the board, the last one goes first. They start
   * behind the board, so that no square reaches through it.
   */
  const planes = createState({ spread: 0 }, ({ spread }) => {
    inputs.forEach((plane, p) => {
      const t = part(spread, 0.5 * (1 - p / (PLANES - 1)), 0.5);
      const x = lerp(BOARD.x + PLANE.thick, planeX(p), t), cell = lerp(BOARD.size / 8, PLANE.cell, t);
      plane.forEach((value, i) => {
        const { y, z } = cellAt(Math.floor(i / 8), i % 8, cell);
        const size = t === 0 ? 0 : (value ? PLANE.one : PLANE.zero) * cell / PLANE.cell;
        setInstance(chips, p * 64 + i, x, y, z, (value ? PLANE.thick : PLANE.thin) * (t && 1), size, size);
      });
    });
    chips.instanceMatrix.needsUpdate = true;
  });

  // 2. The filters: 64 blocks of 19 x 3 x 3 weights, each one in front of its feature map
  const placeOf = (k) => (k === HERO ? HERO_PLACE : k === HERO_PLACE ? HERO : k);
  const tileAt = (k) => ({ y: (3.5 - Math.floor(placeOf(k) / 8)) * TILE, z: (placeOf(k) % 8 - 3.5) * TILE });
  const random = createRandom(8);
  const delays = Array.from({ length: COUNT }, () => random());
  const cubes = createInstances(new THREE.BoxGeometry(1, 1, 1), COUNT * PLANES * 9);
  const strengthOf = (value, full) => Math.min(Math.abs(value) / full, 1) ** 0.7;
  /** The colour of a number: grey near 0. */
  const colorOf = (value, strength) => new THREE.Color().lerpColors(COLOR.zero, signColor(value), Math.min(0.15 + strength * 1.3, 1));
  stemWeights.forEach((weights, k) => weights.forEach((weight, j) => {
    cubes.setColorAt(k * PLANES * 9 + j, colorOf(weight, strengthOf(weight, WEIGHT.full)));
  }));
  /** The place of weight j. wide: how much wider than normal the filter is. */
  const weightAt = (k, j, wide = 1) => {
    const { y, z } = tileAt(k), i = j % 9;
    return {
      x: FILTER.x + Math.floor(j / 9) * FILTER.step,
      y: y + (1 - Math.floor(i / 3)) * FILTER.step * wide,
      z: z + (i % 3 - 1) * FILTER.step * wide,
    };
  };
  const EXIT = { x: planeX(PLANES - 1) + 0.4, y: 0, z: 0 };
  const drawnFilters = new Array(COUNT).fill(null);
  /** hero, all: from 0 to 1 the weights appear. wide: from 1 to 0 the first filter gets as small as the others. */
  const filters = createState({ hero: 0, all: 0, wide: 1 }, ({ hero, all, wide }) => {
    for (let k = 0; k < COUNT; k++) {
      const grown = k === HERO ? hero : part(all, delays[k] * 0.6, 0.4), width = k === HERO ? lerp(1, FILTER.hero, wide) : 1;
      const key = `${grown} ${width}`;
      if (drawnFilters[k] === key) continue;  // 10,944 cubes are too many to move all of them each time
      drawnFilters[k] = key;
      stemWeights[k].forEach((weight, j) => {
        // The first filter grows plane by plane, the others come from the input
        const t = k === HERO ? part(grown, Math.floor(j / 9) / PLANES * 0.7, 0.3) : grown;
        const to = weightAt(k, j, width);
        const size = t * lerp(WEIGHT.min, WEIGHT.max, strengthOf(weight, WEIGHT.full)), side = size * lerp(1, 2.2, (width - 1) / (FILTER.hero - 1));
        const away = k === HERO ? 1 : t;
        setInstance(cubes, k * PLANES * 9 + j, lerp(EXIT.x, to.x, away), lerp(EXIT.y, to.y, away), lerp(EXIT.z, to.z, away), size, side, side);
      });
    }
    cubes.instanceMatrix.needsUpdate = true;
  });

  // 3. The wall: 64 feature maps with 8 x 8 neurons
  /** wide: how much wider than normal the map is, as for the filters. */
  const neuronAt = (k, row, col, wide = 1) => {
    const { y, z } = tileAt(k), cell = cellAt(row, col, WALL.cell * wide);
    return { x: WALL.x, y: y + cell.y, z: z + cell.z };
  };
  const neurons = createInstances(new THREE.IcosahedronGeometry(1, 2), COUNT * 64);
  const look = (value, full) => {
    const strength = strengthOf(value, full);
    return { size: lerp(NEURON.min, NEURON.max, strength), color: colorOf(value, strength) };
  };
  const nothing = { size: NEURON.min, color: COLOR.zero };
  const looks = results.convolution.flatMap((map, k) => map.map((value, i) => [
    nothing, look(value, FULL.convolution), look(results.batchNorm[k][i], FULL.batchNorm), results.relu[k][i] > 0 ? look(results.relu[k][i], FULL.batchNorm) : nothing,
  ]));
  /**
   * first: 0 to 1, the neuron that is explained. hero, all: 0 to 64, the squares that are done.
   * wide: from 1 to 0 the first map gets as small as the others. others: 0 to 1, they appear.
   * norm, relu: 0 to 1, a wave over the wall.
   */
  const wall = createState({ first: 0, hero: 0, wide: 1, others: 0, all: 0, norm: 0, relu: 0 }, ({ first, hero, wide, others, all, norm, relu }) => {
    for (let k = 0; k < COUNT; k++) {
      const column = placeOf(k) % 8, row = Math.floor(placeOf(k) / 8);
      const wait = 0.7 * (column + row / 2) / 10.5;  // a wave from the left top
      const width = k === HERO ? lerp(1, WALL.hero, wide) : 1, there = k === HERO ? width : part(others, wait, 0.3);
      const normed = part(norm, wait, 0.3), rectified = part(relu, wait, 0.3);
      for (let i = 0; i < 64; i++) {
        const n = k * 64 + i, stages = looks[n];
        const done = k === HERO ? Math.max(part(hero, i, 1), i === FIRST_SQUARE ? first : 0) : part(all, i, 1);
        const [from, to, t] = rectified > 0 ? [2, 3, rectified] : normed > 0 ? [1, 2, normed] : [0, 1, done];
        const size = lerp(stages[from].size, stages[to].size, t) * (1 + 0.5 * Math.sin(Math.PI * t) * (t < 1)) * there;
        const { x, y, z } = neuronAt(k, Math.floor(i / 8), i % 8, width);
        setInstance(neurons, n, x, y, z, size);
        neurons.setColorAt(n, color.lerpColors(stages[from].color, stages[to].color, t));
      }
    }
    neurons.instanceMatrix.needsUpdate = neurons.instanceColor.needsUpdate = true;
  });

  // 4. The patch: a box through all planes, and a frame around the neuron that it gives
  // It is hidden until it is used. Without depthWrite, because the lines would cut black gaps into the planes while they fade
  const markMaterial = new THREE.LineBasicMaterial({ color: COLOR.mark, transparent: true, opacity: 0, depthWrite: false, fog: false });
  const createFrame = (x, y, z) => {
    const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(x, y, z)), markMaterial);
    frame.renderOrder = 1;  // after the planes
    frame.visible = false;
    group.add(frame);
    return frame;
  };
  const patchSize = 3 * PLANE.cell, depth = (PLANES - 1) * PLANE.step + 0.5;
  const patch = createFrame(depth, patchSize, patchSize), targetSize = WALL.cell * WALL.hero, target = createFrame(targetSize, targetSize, targetSize);
  const patchFill = createFlat(new THREE.BoxGeometry(depth, patchSize, patchSize), COLOR.mark);
  patch.add(patchFill);

  /** Where the filter is for a square with a fraction: it rests on a square and then goes on to the next one. */
  const squareAt = (square) => {
    const i = Math.min(Math.floor(square), 63), next = Math.min(i + 1, 63), t = part(square - i, 0.55, 0.45);
    return { i, row: lerp(Math.floor(i / 8), Math.floor(next / 8), t), col: lerp(i % 8, next % 8, t) };
  };

  // 5. One filter: a line from each of the 171 inputs to its weight, and on to the neuron. The light on a line is
  // input x weight, so a line from an empty square is almost dark
  const LINKS = PLANES * 9;
  const heroLines = createLines(LINKS * 2), heroLights = createLights(LINKS, 0.6);
  /** square: where the patch is. reach: 0 to 2, how far the lines go. flow: 0 to 1, the numbers go to the neuron. */
  const hero = createState({ square: FIRST_SQUARE, reach: 0, flow: 0 }, ({ square, reach, flow }) => {
    const { row, col } = squareAt(square), middle = cellAt(row, col, PLANE.cell);
    patch.position.set((planeX(0) + planeX(PLANES - 1)) / 2, middle.y, middle.z);
    const to = neuronAt(HERO, row, col, WALL.hero);
    target.position.copy(to);
    stemWeights[HERO].forEach((weight, j) => {
      const p = Math.floor(j / 9), r = Math.floor(j % 9 / 3) - 1, c = j % 3 - 1;
      const seenRow = Math.round(row) + r, seenCol = Math.round(col) + c;
      const inside = seenRow >= 0 && seenRow < 8 && seenCol >= 0 && seenCol < 8;
      const active = inside && inputs[p][seenRow * 8 + seenCol];
      const from = { x: planeX(p), y: middle.y - r * PLANE.cell, z: middle.z + c * PLANE.cell };
      const through = weightAt(HERO, j, FILTER.hero);
      const point = (a, b, t) => ({ x: lerp(a.x, b.x, t), y: lerp(a.y, b.y, t), z: lerp(a.z, b.z, t) });
      const strength = strengthOf(weight, WEIGHT.full), light = !inside ? 0 : active ? 0.4 + 0.5 * strength : 0.015 + 0.05 * strength;
      const tint = signColor(weight);
      heroLines.set(j * 4, from, active ? COLOR.positive : tint, light);
      heroLines.set(j * 4 + 1, point(from, through, clamp(reach, 0, 1)), active ? COLOR.positive : tint, light);
      heroLines.set(j * 4 + 2, through, tint, light);
      heroLines.set(j * 4 + 3, point(through, to, clamp(reach - 1, 0, 1)), tint, light);
      const t = clamp((flow - 0.3 * p / PLANES) / 0.7, 0, 1) * 2, moving = t > 0 && t < 2 && inside;
      heroLights.set(j, t < 1 ? point(from, through, t) : point(through, to, t - 1), t < 1 ? COLOR.positive : tint, moving ? (active ? 1 : 0.12) : 0);
    });
    heroLines.update();
    heroLights.update();
  });

  // 6. All filters: a line from the patch through each of them to its map
  const TRAIL = 3;  // lights on each line
  const allLines = createLines(COUNT * 3), allLights = createLights(COUNT * TRAIL, 1);
  /** flow: how often the lights went from the input to the wall. */
  const together = createState({ square: 0, flow: 0 }, ({ square, flow }) => {
    const { i, row, col } = squareAt(square), middle = cellAt(row, col, PLANE.cell);
    for (let k = 0; k < COUNT; k++) {
      const tile = tileAt(k);
      const points = [
        { x: EXIT.x, ...middle }, { x: FILTER.x - 0.3, ...tile },
        { x: FILTER.x + (PLANES - 1) * FILTER.step + 0.3, ...tile }, neuronAt(k, row, col),
      ];
      const tint = signColor(results.convolution[k][i]), strength = 0.25 + 0.75 * strengthOf(results.convolution[k][i], FULL.convolution);
      for (let s = 0; s < 3; s++) {
        const lit = s === 0 ? COLOR.positive : tint, light = [0.22, 0.1, strength][s];
        allLines.set((k * 3 + s) * 2, points[s], lit, light);
        allLines.set((k * 3 + s) * 2 + 1, points[s + 1], lit, light);
      }
      for (let n = 0; n < TRAIL; n++) {
        const t = ((flow + delays[k] + n / TRAIL) % 1) * 3, s = Math.floor(t), a = points[s], b = points[s + 1], f = t - s;
        allLights.set(k * TRAIL + n, { x: lerp(a.x, b.x, f), y: lerp(a.y, b.y, f), z: lerp(a.z, b.z, f) }, s === 0 ? COLOR.positive : tint, 0.9);
      }
    }
    allLines.update();
    allLights.update();
  });

  // Flat texts at the top, and what the colours mean
  const flat = new THREE.Group();
  world.scene.add(flat);
  const flatText = (value, options, x, y) => {
    const text = createText(value, { color: COLORS.text, ...options });
    text.position.set(x, y, 0);
    flat.add(text);
    return text;
  };
  const shadeHeight = SHADE.outside + SHADE.solid + SHADE.soft;  // the window can be taller than the stage
  const shades = [1, -1].map((side) => {
    const canvas = document.createElement("canvas");
    canvas.width = 1;
    canvas.height = 128;
    const ctx = canvas.getContext("2d"), gradient = ctx.createLinearGradient(0, side > 0 ? 0 : 128, 0, side > 0 ? 128 : 0);
    gradient.addColorStop((SHADE.outside + SHADE.solid) / shadeHeight, "rgba(255, 255, 255, 1)");
    gradient.addColorStop(1, "rgba(255, 255, 255, 0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 1, 128);
    const shade = createFlat(new THREE.PlaneGeometry(80, shadeHeight), COLORS.background);
    shade.material.map = canvasTexture(canvas);
    shade.position.set(0, side * (STAGE.height / 2 + SHADE.outside - shadeHeight / 2), -0.5);
    flat.add(shade);
    return shade;
  });
  const legend = [];
  const legendTexts = ["positive", "negative", "larger = further from 0"].map((value) => flatText(value, { size: LEGEND.size }, 0, LEGEND.y));
  let end = -3.55;
  legendTexts.forEach((text, i) => {
    if (i < 2) {
      const dot = createFlat(new THREE.CircleGeometry(LEGEND.dot, 32), [COLOR.positive, COLOR.negative][i]);
      dot.position.set(end + LEGEND.dot, LEGEND.y, 0);
      flat.add(dot);
      legend.push({ mesh: dot, opacity: 1 });
      end += 2 * LEGEND.dot + 0.12;
    }
    end = placeText(text, end, LEGEND.y) + LEGEND.gap;
    legend.push({ mesh: text, opacity: 0.6 });
  });

  const tl = createTimeline();
  let shown = [];
  const showTitle = (title, line, at) => {
    for (const mesh of shown) fade(tl, mesh, 0, 0.3, at);
    shown = [flatText(title, { size: TITLE.size, weight: 600 }, 0, TITLE.y), ...(line ? [flatText(line, { size: TITLE.lineSize }, 0, TITLE.lineY)] : [])];
    shown.forEach((mesh, i) => fade(tl, mesh, [1, 0.5][i], 0.4, at + 0.3));
  };
  const move = (view, at, duration, ease = "sine.inOut") => aim(tl, { ...VIEWS[view], ease }, at, duration);
  const go = (state, values, at, duration, ease = "none") => tl.to(state, { ...values, duration, ease }, at);

  // 1. The flat maps leave, and the board is seen from the front
  const leaving = [];
  for (const { group: old } of [world.relu, world.batchNorm]) old.traverse(({ material }) => { if (material) leaving.push(material); });
  tl.to(leaving, { opacity: 0, duration: 0.4, ease: "none" }, 0);
  tl.set(others, { visible: false }, 0.45);
  tl.set([space, group], { visible: true }, 0.45);
  move("board", 0.45, 0.01);
  fade(tl, board, 1, 0.5, 0.6);
  showTitle("Chess position", "", 0.4);

  // 2. The planes come out of it
  let at = 2;
  move("planes", at, 3.2);
  tl.set(chips.material, { opacity: 1 }, at);
  go(planes, { spread: 1 }, at + 0.6, 3);
  showTitle("Input planes", "19\u00d78\u00d78", at + 1.2);

  // 3. One filter and its 171 lines
  at = 6.6;
  move("filter", at, 3);
  fade(tl, neurons, 1, 1, at + 0.6);
  tl.set(cubes.material, { opacity: 1 }, at);
  go(filters, { hero: 1 }, at + 1, 1.8);
  showTitle("One filter", "19\u00d73\u00d73 = 171 weights", at + 1);
  for (const { mesh, opacity } of legend) fade(tl, mesh, opacity, 0.4, at + 1.8);
  tl.set([patch, target], { visible: true }, at + 2.6);
  tl.to(markMaterial, { opacity: 1, duration: 0.4, ease: "none" }, at + 2.6);
  fade(tl, patchFill, 0.1, 0.4, at + 2.6);
  fade(tl, heroLines.mesh, 1, 0.3, at + 3);
  go(hero, { reach: 1 }, at + 3, 1.2, "power1.inOut");

  // 4. Input x weight, and the sum is one neuron
  at += 4.6;
  move("neuron", at, 3.2);
  go(hero, { reach: 2 }, at + 0.4, 0.9, "power1.inOut");
  fade(tl, heroLights.mesh, 1, 0.1, at + 1);
  go(hero, { flow: 1 }, at + 1, 2.4);
  showTitle("One neuron", `171 inputs \u00d7 171 weights, added up = ${format(results.convolution[HERO][FIRST_SQUARE])}`, at + 0.6);
  go(wall, { first: 1 }, at + 3.1, 0.5);

  // 5. The same filter on all squares
  at += 5;
  move("slide", at, 7.5);
  go(hero, { square: 0 }, at, 0.01);
  showTitle("Feature map", "the same filter on all 64 squares", at - 0.3);
  go(hero, { square: 63.5 }, at + 0.8, 6.6);
  go(wall, { hero: 64 }, at + 0.8, 6.65);

  // 6. All 64 filters at the same time
  at += 8;
  for (const mesh of [heroLines.mesh, heroLights.mesh]) fade(tl, mesh, 0, 0.4, at);
  tl.to(markMaterial, { opacity: 0, duration: 0.3, ease: "none" }, at);
  fade(tl, patchFill, 0, 0.3, at);
  move("all", at, 3.4);
  for (const shade of shades) fade(tl, shade, 1, 1, at);
  go(filters, { wide: 0 }, at + 0.4, 1, "power1.inOut");
  go(wall, { wide: 0 }, at + 0.4, 1, "power1.inOut");
  go(wall, { others: 1 }, at + 1.4, 2);
  go(filters, { all: 1 }, at + 0.8, 2.8);
  showTitle("64 filters", "10,944 weights for 64\u00d78\u00d78 = 4,096 neurons", at + 0.6);
  at += 3.8;
  go(hero, { square: 0 }, at - 0.4, 0.01);
  fade(tl, patchFill, 0.14, 0.4, at);
  tl.set(target, { visible: false }, at - 0.1);
  tl.to(markMaterial, { opacity: 1, duration: 0.4, ease: "none" }, at);
  fade(tl, allLines.mesh, 0.8, 0.5, at);
  fade(tl, allLights.mesh, 1, 0.5, at);
  move("allClose", at, 8);
  go(together, { flow: 4 }, at, 8);
  at += 0.6;
  go(hero, { square: 63.5 }, at, 6.6);
  go(together, { square: 63.5 }, at, 6.6);
  go(wall, { all: 64 }, at, 6.65);

  // 7. The batch norm, on the wall alone
  at += 7.2;
  const before = [board, chips, cubes];
  for (const mesh of [allLines.mesh, allLights.mesh, patchFill]) fade(tl, mesh, 0, 0.5, at);
  tl.to(markMaterial, { opacity: 0, duration: 0.5, ease: "none" }, at);
  for (const mesh of before) {
    fade(tl, mesh, 0, 0.9, at + 0.3);
    tl.set(mesh, { visible: false }, at + 1.2);
  }
  move("wall", at + 0.2, 3);
  showTitle("Batch norm", "each channel is moved around 0, to a similar range", at + 0.8);
  at += 4;
  go(wall, { norm: 1 }, at, 3);

  // 8. ReLU
  at += 3.8;
  move("wallClose", at, 2.6);
  showTitle("ReLU", "negative numbers become 0", at + 0.4);
  go(wall, { relu: 1 }, at + 2.4, 3);
  at += 6.4;

  // 9. The whole stem. The numbers go through it again
  move("end", at, 4);
  for (const mesh of before) {
    tl.set(mesh, { visible: true }, at + 0.6);
    fade(tl, mesh, 1, 1.2, at + 0.6);
  }
  showTitle("Stem", "19\u00d78\u00d78 \u2192 64\u00d78\u00d78", at + 0.8);
  tl.set(hero, { square: 0 }, at + 0.5);
  tl.set(together, { square: 0, flow: 0 }, at + 0.5);
  fade(tl, allLines.mesh, 0.5, 0.8, at + 2);
  fade(tl, allLights.mesh, 1, 0.8, at + 2);
  tl.to(markMaterial, { opacity: 1, duration: 0.6, ease: "none" }, at + 2);
  fade(tl, patchFill, 0.14, 0.6, at + 2);
  go(together, { flow: 4 }, at + 2, 10);
  go(hero, { square: 63 }, at + 2.4, 9.6);
  go(together, { square: 63 }, at + 2.4, 9.6);
  move("allClose", at + 4.4, 7.6);

  world.stem3d = { group };
  hold(tl, 3);
  return tl;
}
