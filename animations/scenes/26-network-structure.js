// Scene 26: the structure of the real network, from the board to its two answers: which move to play
// (policy) and who is winning (value).
//
// This is ChessNet in ml/model.py with the default ModelConfig: 6 blocks, 64 channels. Flatten gives
// 73 x 64 = 4672 numbers. Reorder is index_select() with policy_gather_index(): it takes one number for
// each of the 4168 moves. The other 504 are underpromotions from squares that are not on the 7th rank.
//
// Uses:  batches, training
// Adds:  networkStructure  { group }
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { canvasTexture, createFlat, createGlyph, createText, FONT, outlineGeometry, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const WHITE = 0xffffff;
/**
 * The 19 planes of 8 x 8 numbers. Only 8 planes and 6 x 6 cells are drawn, because the picture is small. They face to the right,
 * where the numbers go, so each one is a parallelogram: height is its left and right side, depth is how far
 * it goes to the right and up. length: from the first plane to the last one. x is the centre of them all,
 * titleX that of the texts above.
 */
const INPUT = { x: -7.22, titleX: -7.1, count: 8, cells: 6, length: 0.48, height: 0.98, depth: 0.44, border: 0.014, grid: 0.01 };
/**
 * The frames, x and y are the centre. Everything in a frame is placed from its centre.
 * color: of the blocks. columns: the steps of a head.
 */
const PANEL = { border: 0.018, title: 0.38, rowY: -0.3 };  // title: below the upper border
const STEM = { x: -5.175, y: 0.04, width: 1.42, height: 2.85, color: WHITE };
const TOWER = { x: -1.87, y: 0.04, width: 3.91, height: 2.85, color: WHITE, blocks: 6, step: 0.576 };
const POLICY = { x: 4.425, y: 1.7, width: 7.15, height: 2.85, color: GROUP_COLORS.blue, columns: [-2.795, -1.58, -0.2, 1.295, 2.79] };
const VALUE = { x: 4.425, y: -1.7, width: 7.15, height: 2.85, color: GROUP_COLORS.purple, columns: [-2.795, -1.273, 0.08, 1.45, 2.79] };
const SPLIT_X = 0.4;  // where the line divides

const TITLE = 0.37, STEP = 0.285, SMALL = 0.275, SHAPE = 0.3;  // sizes of the texts
/** A step with only a name: a box around it, always of the same size. tint: how strong its colour is, white: how much white is in it. */
const NAME = { width: 0.97, height: 0.58, tint: 0.2, white: 0.12 };
const TWO_LINES = { size: 0.235, step: 0.22 };  // a name of two lines is smaller, to stay in the box
const LINE = { width: 0.04, gap: 0.06 };  // gap: free space at both ends
const HEAD = { length: 0.17, width: 0.2 };  // of an arrow

const GROW = 0.3, NEXT = 0.45;  // a line grows, and the time from one step to the next
const PART = 0.6;  // time to read before the next part

const headGeometry = new THREE.ShapeGeometry(new THREE.Shape(
  [[-HEAD.length, HEAD.width / 2], [-HEAD.length, -HEAD.width / 2], [0, 0]].map(([x, y]) => new THREE.Vector2(x, y))));

/** Its left and right side are upright. The other two go up to the right, at 45 degrees. */
function parallelogram(width, height) {
  return new THREE.PlaneGeometry(1, 1).applyMatrix4(new THREE.Matrix4().set(
    width, 0, 0, 0,
    width, height, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ));
}

/** A 0 in each of the cells x cells, as on the empty planes of scene 19. Large and wide, because the plane is small. */
function zerosTexture(cells) {
  const cell = 80;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = cells * cell;
  const ctx = canvas.getContext("2d");
  ctx.font = `600 ${cell * 0.8}px ${FONT}`;
  ctx.textAlign = "center";
  ctx.fillStyle = COLORS.text;
  for (let sq = 0; sq < cells * cells; sq++) {
    ctx.setTransform(1.3, 0, 0, 1, (sq % cells + 0.5) * cell, (Math.floor(sq / cells) + 0.79) * cell);
    ctx.fillText("0", 0, 0);
  }
  const texture = canvasTexture(canvas);
  texture.anisotropy = 8;
  return texture;
}

export function networkStructureScene(world) {
  const { batches, training } = world;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, { color = COLORS.text, weight = 600 } = {}) => add(createText(value, { size, color, weight }), x, y);

  const tl = createTimeline();
  let at = 0;

  /** An arrow that grows from one point to another, or only its line. */
  const connect = (from, to, start, hasHead = true) => {
    const length = Math.hypot(to.x - from.x, to.y - from.y), headLength = hasHead ? HEAD.length : 0;
    const arrow = add(new THREE.Group(), from.x, from.y);
    arrow.rotation.z = Math.atan2(to.y - from.y, to.x - from.x);
    const line = createFlat(new THREE.PlaneGeometry(1, 1).translate(0.5, 0, 0), COLORS.mutedText);
    line.scale.set(0.001, LINE.width, 1);
    arrow.add(line);
    tl.set(line.material, { opacity: 1 }, start);
    tl.to(line.scale, { x: length - headLength, duration: GROW }, start);
    if (!hasHead) return;
    const head = createFlat(headGeometry, COLORS.mutedText);
    head.position.x = headLength;  // the point of the arrow
    arrow.add(head);
    tl.set(head.material, { opacity: 1 }, start);
    tl.to(head.position, { x: length, duration: GROW }, start);
  };
  const frame = ({ x, y, width, height }, title, start) => {
    fade(tl, add(createFlat(outlineGeometry(width, height, PANEL.border), WHITE), x, y), 1, 0.3, start);
    fade(tl, text(title, TITLE, x, y + height / 2 - PANEL.title, { color: "#ffffff" }), 1, 0.3, start);
  };
  /** What a layer does, in one or two lines that end above `bottom`. */
  const operation = (lines, x, bottom, start) => lines.forEach((line, i) =>
    fade(tl, text(line, SMALL, x, bottom + 0.22 + (lines.length - 1 - i) * 0.27, { weight: 400 }), 1, 0.25, start));
  const shapeText = (value, x, y, start) => {
    const mesh = text(value, SHAPE, x, y, { color: COLORS.mutedText });
    fade(tl, mesh, 1, 0.25, start);
    return mesh;
  };
  const block = (x, y, width, height, color, start) => {
    const mesh = add(createFlat(unitPlane, color), x, y);
    mesh.scale.set(width, height, 1);
    popIn(tl, mesh, start);
  };

  // 1. The training leaves
  const curtain = add(createFlat(unitPlane, COLORS.background), 0, 0, -1);  // over the 3D stage
  curtain.scale.set(60, 60, 1);
  for (const { group: old } of [training, batches]) {
    old.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  }
  fade(tl, curtain, 1, 0.5, 0);
  tl.set(space, { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);

  // 2. The input. Everything before the heads is in one row
  at = 0.8;
  const rowY = PANEL.rowY;
  const { count, length, height, depth } = INPUT;
  const showPart = (width, tall, color, x, y, order, start) => {
    const mesh = add(createFlat(parallelogram(width, tall), color), x, y);
    mesh.renderOrder = order;
    fade(tl, mesh, 1, 0.15, start);
  };
  for (let i = 0; i < count; i++) {  // the first one is in front, on the right. The last one appears first
    const x = INPUT.x + length / 2 - i * length / (count - 1), order = count - i;
    const start = at + (count - 1 - i) * 0.04;
    // The border is a larger plane behind it
    showPart(depth + 2 * INPUT.border, height + 2 * INPUT.border * Math.SQRT2, WHITE, x, rowY, order - 0.5, start);
    showPart(depth, height, COLORS.emptySlot, x, rowY, order, start);
    if (i > 0) continue;
    const zeros = add(createGlyph(zerosTexture(INPUT.cells)), x, rowY);
    zeros.geometry = parallelogram(depth, height);
    zeros.renderOrder = order + 0.3;
    fade(tl, zeros, 1, 0.15, start);
    for (let line = 1; line < INPUT.cells; line++) {
      const part = line / INPUT.cells - 0.5;
      showPart(INPUT.grid, height, COLORS.mutedText, x + part * depth, rowY + part * depth, order + 0.25, start);
      showPart(depth, INPUT.grid * Math.SQRT2, COLORS.mutedText, x, rowY + part * height, order + 0.25, start);
    }
  }
  const titleY = STEM.y + STEM.height / 2 - PANEL.title;  // as high as the title of the stem
  fade(tl, text("Board Input", TITLE, INPUT.titleX, titleY), 1, 0.3, at);
  shapeText("19×8×8", INPUT.titleX, titleY - 0.4, at + 0.2);
  at += NEXT + PART;

  // 3. The stem
  const left = ({ x, width }) => x - width / 2 - LINE.gap, right = ({ x, width }) => x + width / 2 + LINE.gap;
  connect({ x: INPUT.x + (length + depth) / 2 + LINE.gap, y: rowY }, { x: left(STEM), y: rowY }, at);
  at += GROW;
  frame(STEM, "Stem", at);
  const stemBlock = { width: 0.8, height: 0.95 };
  block(STEM.x, rowY, stemBlock.width, stemBlock.height, STEM.color, at + 0.2);
  operation(["3×3 conv,", "BN, ReLU"], STEM.x, rowY + stemBlock.height / 2, at + 0.2);
  shapeText("64×8×8", STEM.x, rowY - stemBlock.height / 2 - 0.28, at + 0.4);
  at += NEXT + PART;

  // 4. The residual tower, one block after the other
  connect({ x: right(STEM), y: rowY }, { x: left(TOWER), y: rowY }, at);
  at += GROW;
  frame(TOWER, "Residual Tower", at);
  const towerBlock = { width: 0.43, height: 0.55 };
  operation([`${TOWER.blocks} blocks`], TOWER.x, rowY + towerBlock.height / 2 + 0.12, at + 0.2);
  for (let b = 0; b < TOWER.blocks; b++) {
    block(TOWER.x + (b - (TOWER.blocks - 1) / 2) * TOWER.step, rowY, towerBlock.width, towerBlock.height, TOWER.color, at + 0.2);
    at += 0.15;
  }
  shapeText("64×8×8", TOWER.x, rowY - towerBlock.height / 2 - 0.35, at + 0.3);
  at += NEXT + PART;

  // 5. The two heads get the same numbers from the tower
  const split = { x: SPLIT_X, y: rowY };
  connect({ x: right(TOWER), y: rowY }, split, at, false);
  at += GROW;
  const heads = [POLICY, VALUE].map((panel) => ({ panel, y: panel.y + PANEL.rowY }));
  for (const { panel, y } of heads) {
    const half = Math.sign(y - rowY) * LINE.width / 2;  // the corner is closed
    connect(split, { x: SPLIT_X, y: y + half }, at, false);
    connect({ x: SPLIT_X, y }, { x: left(panel), y }, at + GROW);
  }
  at += 2 * GROW;

  /**
   * The steps of a head from left to right. A step is a block with an operation above and a shape below,
   * or a transparent box with a name of one or two lines, and a shape below.
   */
  const showHead = ({ panel, y }, title, steps) => {
    frame(panel, title, at);
    at += 0.3;
    let end = null;  // of the last step
    steps.forEach(({ name, layer, shape, ...size }, i) => {
      const x = panel.x + panel.columns[i];
      const names = (name ?? []).map((line, n) =>
        text(line, name.length > 1 ? TWO_LINES.size : STEP, x, y + ((name.length - 1) / 2 - n) * TWO_LINES.step));
      const { width, height } = layer ? size : NAME;
      const half = width / 2;
      if (end !== null) {
        connect({ x: end + LINE.gap, y }, { x: x - half - LINE.gap, y }, at);
        at += GROW;
      }
      if (layer) {
        block(x, y, width, height, panel.color, at);
        operation(layer, x, y + height / 2, at);
      } else {
        const tint = add(createFlat(unitPlane, new THREE.Color(panel.color).lerp(new THREE.Color(WHITE), NAME.white)), x, y, -0.01);  // behind the name
        tint.scale.set(width, height, 1);
        popIn(tl, tint, at, NAME.tint);
        popIn(tl, add(createFlat(outlineGeometry(width, height, PANEL.border), WHITE), x, y), at);
      }
      for (const mesh of names) popIn(tl, mesh, at);
      shapeText(shape, x, y - height / 2 - 0.28, at + 0.15);
      end = x + half;
      at += NEXT;
    });
    at += PART;
  };
  showHead(heads[0], "Policy Head", [
    { layer: ["3×3 conv,", "BN, ReLU"], shape: "64×8×8", width: 0.64, height: 0.95 },
    { layer: ["1×1 conv"], shape: "73×8×8", width: 0.74, height: 1.1 },
    { name: ["Flatten"], shape: "4672" },
    { name: ["Reorder"], shape: "4168" },
    { name: ["Policy", "Logits"], shape: "4168" },
  ]);
  showHead(heads[1], "Value Head", [
    { layer: ["1×1 conv,", "BN, ReLU"], shape: "8×8×8", width: 0.74, height: 0.95 },
    { name: ["Flatten"], shape: "512" },
    { layer: ["Linear, ReLU"], shape: "128", width: 0.4, height: 1.1 },
    { layer: ["Linear, tanh"], shape: "1", width: 0.4, height: 0.8 },
    { name: ["Value"], shape: "[−1, 1]" },
  ]);

  world.networkStructure = { group };
  hold(tl, 6);
  return tl;
}
