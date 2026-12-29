// Scene 44: the result of one residual block, all 64 maps. It is scene 35 the other way round: the three channels go
// to their places in a grid, and the others come out of the dots. Input and output have the same size, so the
// next block can use this result as its input x.
//
// This is what ResidualBlock.forward() in ml/model.py returns. The kernels are examples, not from the trained network.
//
// Uses:  batchNorm, blockConvolution2, blockSum, blockOutput
// Adds:  blockMaps  { group, maps, title, size }, maps: for each channel its meshes [{ mesh, scale }], scale: of the
//        mesh, compared to the map
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { BEHIND, mapTexture } from "../lib/convolution.js";
import { createFlat, createGlyph, createText, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { slotAt } from "./30-feature-maps.js";
import { colorValue, GRID, PLANES } from "./31-batch-norm.js";
import { DOTS } from "./35-stem-output.js";
import { convolve, createKernels, OUTPUT_X, ROWS, stemChannels } from "./36-block-convolution.js";

const PLACE = { ...GRID, x: 0 };  // as in scene 35
/**
 * The hidden channels of the second convolution. FIRST_SEED + channel is the seed of the filter, chosen so that few
 * maps are almost full or empty. HIDDEN_STATS: mean and standard deviation of the channels 2 to 62, measured as in
 * scene 39, so new filters need new numbers.
 */
const FIRST_SEED = 2060;
const HIDDEN_STATS = [
  [1.7, 3.8], [-3.0, 3.0], [2.8, 4.2], [-4.7, 3.5], [3.8, 5.2], [0.4, 3.0], [0.8, 4.2], [3.7, 5.3],
  [-0.7, 2.7], [3.3, 4.5], [-0.8, 5.5], [-1.6, 2.5], [0.0, 2.4], [0.6, 2.4], [1.0, 3.3], [1.0, 5.8],
  [-0.8, 2.6], [-0.9, 2.5], [1.9, 6.4], [-1.0, 3.1], [-2.7, 2.6], [-1.6, 4.4], [0.9, 4.4], [0.3, 2.8],
  [2.0, 4.6], [-1.4, 2.7], [3.8, 4.7], [-2.9, 3.4], [-0.5, 2.7], [-0.8, 4.0], [2.1, 3.6], [1.6, 3.3],
  [4.0, 4.6], [-0.4, 2.6], [-3.8, 2.7], [-3.8, 2.8], [2.4, 3.5], [3.7, 4.3], [0.7, 3.4], [1.2, 4.4],
  [-4.0, 2.1], [-1.6, 4.8], [3.1, 4.8], [0.5, 3.7], [-1.7, 3.3], [-0.2, 3.0], [0.6, 2.5], [-1.1, 3.8],
  [-3.4, 5.0], [2.3, 5.4], [0.1, 2.6], [-2.5, 4.7], [0.0, 4.0], [0.2, 3.5], [-1.4, 2.6], [-1.9, 3.0],
  [-0.9, 2.4], [-0.1, 3.7], [3.0, 2.9], [3.0, 3.8], [-1.9, 3.3],
];

const OPEN = 0.6, OPEN_TIME = 1.2, OPEN_STEP = 0.015;  // as in scene 35
const LAYER_STEP = 0.004;  // z from one map to the next, as in scene 35
const LAYER = { shown: 0.6, others: 0.3 };  // z, the three channels are in front

export function blockMapsScene(world) {
  const { group: lastGroup, outputs, dots, stepNames } = world.blockOutput, { inputs } = world.blockConvolution2;
  const stem = stemChannels(world);

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, y, weight) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(PLACE.x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const title = text("Output, result of one residual block", 0.45, PLANES.titleY, 600);
  const size = text("64×8×8", 0.36, PLANES.sizeY, 400);

  // Each map is a border and a picture. The shown channels have an empty map between them
  const maps = [];
  for (const { channel, tile: [edge, picture], result } of outputs) {
    maps[channel] = [{ mesh: edge, scale: PLACE.edge }, { mesh: picture, scale: 1 }, { mesh: result, scale: 1 }];
  }
  HIDDEN_STATS.forEach(([mean, std], i) => {
    const channel = i + 2;
    // Conv 3x3 -> BN = F(x), then x + F(x) -> ReLU
    const corrections = convolve(inputs, createKernels(FIRST_SEED + channel)).map((value) => (value - mean) / std);
    const values = corrections.map((value, square) => Math.max(stem[channel][square] + value, 0));
    const picture = createGlyph(mapTexture(values.map((value) => (value > 0 ? colorValue(value) : 0)), { size: 256 }));
    const edge = createFlat(unitPlane, BEHIND.color);
    maps[channel] = [{ mesh: edge, scale: PLACE.edge }, { mesh: picture, scale: 1 }];
    maps[channel].forEach(({ mesh, scale }, part) => {  // all of them start in the dots
      mesh.position.set(OUTPUT_X, ROWS.dots, LAYER.others - LAYER_STEP * channel + 0.001 * part);
      mesh.scale.set(2 * DOTS.radius * scale, 2 * DOTS.radius * scale, 1);
      group.add(mesh);
    });
  });
  const shown = outputs.map(({ channel }) => maps[channel]);

  const tl = createTimeline();

  // 1. Only the result stays
  const kept = new Set([...dots, ...shown.flat().map(({ mesh }) => mesh)]);
  for (const root of [lastGroup, world.blockSum.group]) {  // the second one has the left column
    root.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  }
  for (const mesh of stepNames) fade(tl, mesh, 0, 0.4, 0);

  // 2. Every channel goes to its place
  shown.forEach((parts, i) => parts.forEach(({ mesh }, part) => tl.set(mesh.position, { z: LAYER.shown - LAYER_STEP * i + 0.001 * part }, OPEN)));
  for (const dot of dots) fade(tl, dot, 0, 0.3, OPEN + 0.5);
  maps.forEach((parts, k) => {
    const at = OPEN + k * OPEN_STEP;
    for (const { mesh, scale } of parts) {
      if (!shown.includes(parts)) tl.set(mesh.material, { opacity: 1 }, at);
      tl.to(mesh.position, { ...slotAt(PLACE, k), duration: OPEN_TIME }, at);
      tl.to(mesh.scale, { x: PLACE.size * scale, y: PLACE.size * scale, duration: OPEN_TIME }, at);
    }
  });
  const opened = OPEN + OPEN_TIME;
  fade(tl, title, 1, 0.4, opened);
  fade(tl, size, 0.5, 0.4, opened + 0.2);

  world.blockMaps = { group, maps, title, size };
  hold(tl, 4);
  return tl;
}
