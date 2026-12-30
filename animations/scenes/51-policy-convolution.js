// Scene 51: the first step of the policy head: a 3x3 convolution, batch norm and ReLU. These are the steps of scenes 36 to
// 38, so only the result is shown. The first block of the diagram opens into 64 empty maps. Then all 64 filters go over the
// 64 maps of the tower at the same time, and each one fills its new map. There is no skip connection here, so the new
// maps replace the old ones.
//
// This is conv_bn(c, c, 3) and nn.ReLU() in self.policy_head of ChessNet in ml/model.py. The numbers are those of the
// trained network for the position of the last scenes (lib/policy.js), not the simple examples.
//
// Uses:  networkStructure, tower3d
// Adds:  policyConvolution  { group, values, maps, title }, values: the 64 new maps, 64 numbers each. maps: their meshes
//        [{ picture, edge, result }], title: the two texts above them
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { BEHIND, mapTexture } from "../lib/convolution.js";
import { growArrow } from "../lib/diagram.js";
import { runPolicyConvolution } from "../lib/policy.js";
import { createFlat, createGlyph, createText, outlineGeometry, unitPlane } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { slotAt } from "./30-feature-maps.js";
import { GRID, PLANES } from "./31-batch-norm.js";
import { passAt } from "./36-block-convolution.js";
import { SCALE } from "./49-two-heads.js";

const INPUT = { ...GRID, x: -4.4 }, OUTPUT = { ...GRID, x: 4.4 };  // as in scene 45
const ARROW = { y: GRID.y - 3.5 * GRID.stepY, half: 0.75 };  // y: the middle of the grids
const NAME = { y: 0.75, step: 0.42 };  // y: of the first line, above the arrow
/** The numbers with the brightest colour. Only a few are higher. The new numbers have a wider range. */
const BRIGHTEST = { input: 2.4, output: 5 };
const PIXELS = 256;  // of the picture of a small map
const MARK = { color: GROUP_COLORS.blue, width: 0.022, z: 0.8 };

const DIMMED = 0.25;  // how much is left of the other steps, while the first one is in focus
const OPEN = 1.4, OPEN_TIME = 1.1, OPEN_STEP = 0.01;
const START_SIZE = 0.6;  // of a map in the block
const LAYER_STEP = 0.004;  // z from one map to the next, as in scene 35
const INPUT_AT = OPEN + OPEN_TIME + 0.7;
const PASS_TIME = 4;

export function policyConvolutionScene(world) {
  const { tl, ...result } = showHeadConvolution(world, {
    head: world.networkStructure.heads.policy, values: runPolicyConvolution(world.tower3d.output), kernel: 3,
    input: INPUT, output: OUTPUT, arrowX: 0, brightest: BRIGHTEST.output, title: "3×3 conv output", size: "64×8×8",
  });
  world.policyConvolution = result;
  return tl;
}

/**
 * The first step of a head opens into its new maps, and the convolution fills them from the 64 maps of the tower.
 * values: the numbers of the new maps, kernel: the width of the filters. input, output: the grids, as for slotAt().
 * brightest: the number with the brightest colour on the new maps. title, size: the texts above them.
 * Returns { tl, group, values, maps, title }, maps: the new ones [{ picture, edge, result }], title: the two texts.
 */
export function showHeadConvolution(world, { head, values, kernel, input, output, arrowX, brightest, title, size }) {
  const { parts } = world.networkStructure, inputs = world.tower3d.output, [first] = head.steps;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  const inputTitle = text("Tower output", 0.45, input.x, PLANES.titleY, 600), outputTitle = text(title, 0.45, output.x, PLANES.titleY, 600);
  const [inputSize, outputSize] = [[input, "64×8×8"], [output, size]].map(([{ x }, shape]) => text(shape, 0.36, x, PLANES.sizeY));

  /** A map with its border, at its place in a grid. */
  const createMap = (texture, grid, k) => {
    const { x, y } = slotAt(grid, k), z = 0.3 - LAYER_STEP * k;
    const picture = add(createGlyph(texture), x, y, z), edge = createFlat(unitPlane, BEHIND.color);
    picture.scale.setScalar(grid.size);
    edge.scale.setScalar(grid.edge);
    edge.position.z = -0.002;
    picture.add(edge);
    return { picture, edge };
  };
  const inputMaps = inputs.map((map, k) => createMap(mapTexture(map, { size: PIXELS, max: BRIGHTEST.input }), input, k));
  // All new maps fill at the same time, so they share one geometry. Its draw range is how many squares can be seen
  const pixels = output.size > GRID.size ? 2 * PIXELS : PIXELS;
  const emptyMap = mapTexture(values[0].map(() => 0), { size: pixels }), squares = new THREE.PlaneGeometry(1, 1, 8, 8);
  const maps = values.map((map, k) => {
    const { picture, edge } = createMap(emptyMap, output, k), result = createGlyph(mapTexture(map, { size: pixels, max: brightest }));
    result.geometry = squares;
    result.position.z = 0.001;
    picture.add(result);
    return { picture, edge, result };
  });

  // The blue marks: the patch under the filters on every map of the tower, and the square that it gives on every new map
  const material = createFlat(unitPlane, MARK.color).material;
  const [patches, targets] = [[input, inputs.length, kernel], [output, maps.length, 1]].map(([grid, count, cells]) => {
    const cell = grid.size / 8, width = cells * cell + MARK.width, frame = outlineGeometry(width, width, MARK.width);
    const marks = add(new THREE.Group(), 0, 0, MARK.z);
    for (let k = 0; k < count; k++) {
      const { x, y } = slotAt(grid, k), mark = new THREE.Mesh(frame, material);
      mark.position.set(x - 3.5 * cell, y + 3.5 * cell, 0);  // the first square
      marks.add(mark);
    }
    return { cell, position: marks.position };
  });
  /** How many squares are done, from 0 to 64. */
  const work = {
    current: 0,
    get value() { return this.current; },
    set value(value) {
      this.current = value;
      const { row, col, count } = passAt(value);
      for (const { cell, position } of [patches, targets]) Object.assign(position, { x: col * cell, y: -row * cell });
      squares.setDrawRange(0, 6 * count);
    },
  };
  work.value = 0;

  const tl = createTimeline();

  // 1. The first step of the head
  const kept = new Set([...first.box, ...first.texts, first.shape]), inHead = new Set();
  head.group.traverse((mesh) => inHead.add(mesh));
  for (const { mesh, opacity } of parts) {
    if (!inHead.has(mesh) || kept.has(mesh)) continue;
    fade(tl, mesh, DIMMED * opacity, 0.4, 0);
    fade(tl, mesh, 0, 0.4, OPEN);
  }

  // 2. It opens: the maps come out of it
  const [block] = first.box, start = { x: SCALE * (block.position.x - head.x), y: SCALE * (block.position.y - head.y) };
  for (const mesh of [block, first.shape]) fade(tl, mesh, 0, 0.4, OPEN + 0.2);
  for (const mesh of first.texts) fade(tl, mesh, 0, 0.3, OPEN);  // before the maps fly over it
  maps.forEach(({ picture, edge }, k) => {
    const at = OPEN + k * OPEN_STEP;
    tl.set([picture.material, edge.material], { opacity: 1 }, at);
    tl.fromTo(picture.position, start, { ...slotAt(output, k), duration: OPEN_TIME, immediateRender: false }, at);
    tl.fromTo(picture.scale, { x: START_SIZE, y: START_SIZE }, { x: output.size, y: output.size, duration: OPEN_TIME, immediateRender: false }, at);
  });
  fade(tl, outputTitle, 1, 0.4, OPEN + OPEN_TIME + 0.4);
  fade(tl, outputSize, 0.5, 0.4, OPEN + OPEN_TIME + 0.4);

  // 3. The input: what the tower gives
  let at = INPUT_AT;
  fade(tl, inputTitle, 1, 0.4, at);
  fade(tl, inputSize, 0.5, 0.4, at);
  inputMaps.forEach(({ picture, edge }, k) => {
    const start = at + (k % 8 + Math.floor(k / 8)) * 0.03;  // from the left top
    fade(tl, picture, 1, 0.3, start);
    fade(tl, edge, 1, 0.2, start + 0.3);  // a whole square, so it can only come when the map hides its middle
  });
  at += 0.9;
  first.texts.forEach((mesh, i) => {  // the name of the step comes back above the arrow. In the group of the head, places are smaller
    tl.set(mesh.position, { x: arrowX / SCALE + head.x, y: (ARROW.y + NAME.y - i * NAME.step) / SCALE + head.y }, at);
    fade(tl, mesh, 1, 0.3, at + 0.1);
  });
  growArrow(tl, group, { x: arrowX - ARROW.half, y: ARROW.y }, { x: arrowX + ARROW.half, y: ARROW.y }, at);
  at += 0.8;

  // 4. All filters go over the board together
  tl.to(material, { opacity: 1, duration: 0.3, ease: "none" }, at);
  at += 0.7;
  tl.set(maps.map(({ result }) => result.material), { opacity: 1 }, at);
  tl.to(work, { value: 64, duration: PASS_TIME, ease: "none" }, at);
  at += PASS_TIME + 0.3;
  tl.to(material, { opacity: 0, duration: 0.3, ease: "none" }, at);

  hold(tl, 4);
  return { tl, group, values, maps, title: [outputTitle, outputSize] };
}
