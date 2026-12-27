// Cardboard shipping boxes: one that opens, and a field of thousands.
// All sides are drawn on canvases: cardboard, dark tape with knights, and prints.
import * as THREE from "three";
import { pieceTextures } from "./board.js";
import { canvasTexture } from "./shapes.js";

export const BOX = { width: 3.2, height: 1.7, depth: 2.3 };
const THICKNESS = 0.05;
const CARDBOARD = "#c89b69", INSIDE = 0xb08555, EDGE = 0xdcb88a, TAPE = "#26313f";
/** The colour of a box is multiplied by this when its game is encoded. */
const ENCODED = new THREE.Color(0.42, 1, 0.36);
const VAL = new THREE.Color(1.5, 1.05, 0.3);  // the same for the games of val
const TAPE_WIDTH = 0.44;
export const LABEL = { x: -0.62, y: 0.9, width: 1.72 };  // the shipping label, on the front side

/** Random numbers that are the same in every run. */
export function createRandom(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// The paint functions draw one side with its lower left corner at 0, 0; one unit is one world unit

function paintCardboard(ctx, width, height, seed) {
  const random = createRandom(seed);
  ctx.fillStyle = CARDBOARD;
  ctx.fillRect(0, 0, width, height);
  for (let i = 0; i < 260; i++) {  // paper fibres
    ctx.fillStyle = random() < 0.5 ? "rgba(90, 55, 20, 0.07)" : "rgba(255, 235, 200, 0.08)";
    ctx.fillRect(random() * width, random() * height, 0.1 + random() * 0.5, 0.012);
  }
  ctx.strokeStyle = "rgba(80, 45, 15, 0.35)";
  ctx.lineWidth = 0.035;
  ctx.strokeRect(0, 0, width, height);
}

function drawImage(ctx, image, x, y, size) {
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(1, -1);
  ctx.drawImage(image, -size / 2, -size / 2, size, size);
  ctx.restore();
}

function paintTape(ctx, x, y, width, height) {
  ctx.fillStyle = TAPE;
  ctx.fillRect(x, y, width, height);
}

function paintFront(ctx) {
  paintCardboard(ctx, BOX.width, BOX.height, 1);
  ctx.globalCompositeOperation = "multiply";  // printed on the cardboard
  ctx.globalAlpha = 0.85;
  drawImage(ctx, pieceTextures.n.image, BOX.width - 0.68, 0.85, 1.05);
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
}

function paintSide(ctx) {
  paintCardboard(ctx, BOX.depth, BOX.height, 2);
  paintTape(ctx, (BOX.depth - TAPE_WIDTH) / 2, BOX.height - 0.42, TAPE_WIDTH, 0.42);
  ctx.fillStyle = "rgba(70, 42, 18, 0.8)";
  for (const x of [1.62, 1.92]) {  // this side up
    ctx.beginPath();
    for (const [dx, dy] of [[-0.12, 0.42], [0, 0.6], [0.12, 0.42], [0.045, 0.42], [0.045, 0.22], [-0.045, 0.22], [-0.045, 0.42]]) {
      ctx.lineTo(x + dx, dy);
    }
    ctx.fill();
  }
  ctx.fillRect(1.48, 0.15, 0.58, 0.03);
}

function paintTop(ctx) {
  paintCardboard(ctx, BOX.width, BOX.depth, 3);
  paintTape(ctx, 0, (BOX.depth - TAPE_WIDTH) / 2, BOX.width, TAPE_WIDTH);
  for (let x = 0.27; x < BOX.width; x += 0.53) drawImage(ctx, pieceTextures.N.image, x, BOX.depth / 2, 0.36);
  ctx.fillStyle = "rgba(0, 0, 0, 0.45)";  // the gap between the flaps
  ctx.fillRect(0, BOX.depth / 2 - 0.008, BOX.width, 0.016);
}

/** Runs paint(ctx) with world units and y up on a new canvas. */
function paintTexture(width, height, pixels, paint) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * pixels);
  canvas.height = Math.round(height * pixels);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(pixels, 0, 0, -pixels, 0, canvas.height);
  paint(ctx);
  const texture = canvasTexture(canvas);
  texture.anisotropy = 8;
  return texture;
}

const cardboard = (options) => new THREE.MeshLambertMaterial(options);

/** One face of a BoxGeometry (+x, -x, +y, -y, +z, -z) shows only this part of its texture. */
function mapFace(geometry, face, u0, v0, u1, v1) {
  const uv = geometry.attributes.uv;
  for (let i = face * 4; i < face * 4 + 4; i++) {
    uv.setXY(i, u0 + uv.getX(i) * (u1 - u0), v0 + uv.getY(i) * (v1 - v0));
  }
}

/** A box that stands on the origin. Returns { group, open(tl, at) }; opening takes 1.6 s. */
export function createOpenableBox() {
  const { width, height, depth } = BOX, t = THICKNESS;
  const wall = height - 2 * t;  // two layers of flaps lie on top of the walls
  const front = cardboard({ map: paintTexture(width, height, 320, paintFront) });
  const side = cardboard({ map: paintTexture(depth, height, 320, paintSide) });
  const top = cardboard({ map: paintTexture(width, depth, 320, paintTop) });
  const plain = cardboard({ color: CARDBOARD }), inside = cardboard({ color: INSIDE }), edge = cardboard({ color: EDGE });

  const group = new THREE.Group();
  const panel = (geometry, materials, parent, x, y, z) => {
    const mesh = new THREE.Mesh(geometry, materials);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
  };
  const box = (...size) => new THREE.BoxGeometry(...size);
  panel(box(width - 2 * t, t, depth - 2 * t), inside, group, 0, t / 2, 0);
  panel(box(width, wall + t, t), [plain, plain, edge, plain, front, inside], group, 0, (wall + t) / 2, (depth - t) / 2);
  panel(box(width, wall + t, t), [plain, plain, edge, plain, inside, front], group, 0, (wall + t) / 2, -(depth - t) / 2);
  panel(box(t, wall, depth - 2 * t), [side, inside, edge, plain, edge, edge], group, (width - t) / 2, wall / 2, 0);
  panel(box(t, wall, depth - 2 * t), [inside, side, edge, plain, edge, edge], group, -(width - t) / 2, wall / 2, 0);

  // Each flap turns around the edge where it is folded. The long ones are outside, with the tape.
  const flap = (x, y, z, geometry, materials) => {
    const hinge = new THREE.Group();
    hinge.position.set(x, y, z);
    panel(geometry, materials, hinge, 0, 0, 0);
    group.add(hinge);
    return hinge.rotation;
  };
  const length = depth / 2;
  const longFlap = (sign) => {
    const geometry = box(width, t, length - 0.004).translate(0, 0, -sign * length / 2);
    mapFace(geometry, 2, 0, sign > 0 ? 0 : 0.5, 1, sign > 0 ? 0.5 : 1);
    return flap(0, wall + 1.5 * t, sign * length, geometry, [edge, edge, top, inside, edge, edge]);
  };
  const shortFlap = (sign) => flap(sign * width / 2, wall + t / 2, 0,
    box(length, t, depth - 2 * t).translate(-sign * length / 2, 0, 0), [edge, edge, plain, inside, edge, edge]);
  const long = [longFlap(1), longFlap(-1)], short = [shortFlap(1), shortFlap(-1)];

  const OPEN = THREE.MathUtils.degToRad(205);
  const open = (tl, at) => {
    tl.to(long[1], { x: -OPEN, duration: 1, ease: "back.out(1.1)" }, at);
    tl.to(long[0], { x: OPEN, duration: 1, ease: "back.out(1.1)" }, at + 0.15);
    tl.to(short[0], { z: -OPEN, duration: 0.9, ease: "back.out(1.1)" }, at + 0.6);
    tl.to(short[1], { z: OPEN, duration: 0.9, ease: "back.out(1.1)" }, at + 0.7);
  };
  return { group, open };
}

/**
 * Closed boxes in rows around the origin, which stays free. Returns { mesh, reveal }.
 * reveal: from 0 to 1 the boxes land, those near the origin first.
 */
export function createBoxField(radius, labelImage) {
  const { width, height, depth } = BOX;
  const sheet = { width: width + depth, height: height + depth };
  // The front and the side are at the bottom of the texture, the top is above them
  const map = paintTexture(sheet.width, sheet.height, 200, (ctx) => {
    const place = (x, y, paint) => {
      ctx.save();
      ctx.translate(x, y);
      paint(ctx);
      ctx.restore();
    };
    place(0, 0, paintFront);
    place(width, 0, paintSide);
    place(0, height, paintTop);
    const labelHeight = LABEL.width * labelImage.height / labelImage.width;
    ctx.save();
    ctx.translate(width / 2 + LABEL.x, LABEL.y);
    ctx.scale(1, -1);
    ctx.drawImage(labelImage, -LABEL.width / 2, -labelHeight / 2, LABEL.width, labelHeight);
    ctx.restore();
  });
  const geometry = new THREE.BoxGeometry(width, height, depth).translate(0, height / 2, 0);
  const region = (face, x, y, w, h) =>
    mapFace(geometry, face, x / sheet.width, y / sheet.height, (x + w) / sheet.width, (y + h) / sheet.height);
  for (const face of [0, 1]) region(face, width, 0, depth, height);
  for (const face of [2, 3]) region(face, 0, height, width, depth);
  for (const face of [4, 5]) region(face, 0, 0, width, height);

  const random = createRandom(7);
  const places = [];
  const STEP = { x: width + 0.7, z: depth + 0.7 };
  for (let i = -Math.floor(radius / STEP.x); i * STEP.x <= radius; i++) {
    for (let k = -Math.floor(radius / STEP.z); k * STEP.z <= radius; k++) {
      const x = i * STEP.x, z = k * STEP.z, distance = Math.hypot(x, z);
      if (distance > radius || (Math.abs(i) <= 1 && Math.abs(k) <= 1)) continue;
      const stack = distance < 14 ? 1 : 1 + Math.floor(random() * Math.min(4, distance / 9));
      for (let level = 0; level < stack; level++) {
        places.push({
          x: x + (random() - 0.5) * 0.3, y: level * height, z: z + (random() - 0.5) * 0.3,
          turn: (random() - 0.5) * 0.14, start: distance / radius * 0.8 + level * 0.02, shade: 0.82 + random() * 0.2,
        });
      }
    }
  }

  const mesh = new THREE.InstancedMesh(geometry, cardboard({ map, transparent: true }), places.length);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  places.forEach(({ shade }, i) => mesh.setColorAt(i, new THREE.Color().setScalar(shade)));
  const matrix = new THREE.Matrix4(), position = new THREE.Vector3(), turn = new THREE.Quaternion(), scale = new THREE.Vector3();
  const UP = new THREE.Vector3(0, 1, 0);
  let reveal;
  const field = {
    mesh,
    get reveal() { return reveal; },
    set reveal(value) {
      if (value === reveal) return;
      reveal = value;
      mesh.visible = value > 0;
      places.forEach((place, i) => {
        const t = THREE.MathUtils.clamp((value - place.start) / 0.16, 0, 1);
        position.set(place.x, place.y + (1 - t) ** 2 * 7, place.z);
        scale.setScalar(Math.min(1, t * 3));
        mesh.setMatrixAt(i, matrix.compose(position, turn.setFromAxisAngle(UP, place.turn), scale));
      });
      mesh.instanceMatrix.needsUpdate = true;
    },
  };
  field.reveal = 0;
  return field;
}

/**
 * Green boxes in one tidy stack that stands on the origin. Returns { mesh, size, grid, step, place(i), end, progress }.
 * progress: from 0 to end the boxes land one after another, row by row and then layer by layer.
 * At 1 only the first box is there. It counts boxes because GSAP rounds very small numbers.
 * field: from createBoxField(), its box is used here too. columns, rows, layers: number of boxes.
 */
export function createBoxStack(field, { columns, rows, layers }) {
  const GAP = 0.06, DROP = 3;
  const step = { x: BOX.width + GAP, y: BOX.height, z: BOX.depth + GAP };
  const total = columns * rows * layers;
  /** Where box i stands. The first one is at the back on the left. */
  const place = (i) => {
    const inLayer = i % (columns * rows);
    return {
      x: (inLayer % columns - (columns - 1) / 2) * step.x,
      y: Math.floor(i / (columns * rows)) * step.y,
      z: (Math.floor(inLayer / columns) - (rows - 1) / 2) * step.z,
    };
  };

  const material = field.mesh.material.clone();
  material.color.copy(ENCODED);
  material.transparent = false;
  const mesh = new THREE.InstancedMesh(field.mesh.geometry, material, total);
  mesh.frustumCulled = false;
  const random = createRandom(11), color = new THREE.Color();
  for (let i = 0; i < total; i++) mesh.setColorAt(i, color.setScalar(0.84 + random() * 0.2));

  // The boxes land faster and faster, so more and more of them are in the air at the same time
  const airborne = (i) => 1 + i * 0.05;
  const end = total + airborne(total);
  const matrix = new THREE.Matrix4();
  let progress;
  const stack = {
    mesh, step, place, end,
    grid: { columns, rows, layers },
    size: { x: columns * step.x, y: layers * step.y, z: rows * step.z },
    get progress() { return progress; },
    set progress(value) {
      if (value === progress) return;
      progress = value;
      let landing = 0;  // boxes that are on the stage, the others are not drawn
      for (; landing < total; landing++) {
        const t = Math.min(1, (value - landing) / airborne(landing));
        if (t <= 0) break;
        const { x, y, z } = place(landing);
        const size = Math.min(1, t * 4);
        mesh.setMatrixAt(landing, matrix.makeScale(size, size, size).setPosition(x, y + (1 - t) ** 2 * DROP, z));
      }
      mesh.count = landing;
      mesh.visible = landing > 0;
      mesh.instanceMatrix.needsUpdate = true;
    },
  };
  stack.progress = 0;
  return stack;
}

/**
 * Takes a block of boxes off a full stack, from createBoxStack(): its top corner at the front on the
 * right. They build a stack of the same shape at x. Returns { marked, moved }.
 * marked: from 0 to 1 the boxes change their colour. moved: from 0 to 1 they go there one after another.
 */
export function createSplit(stack, { columns, rows, layers, x }) {
  const FLIGHT = 0.25;  // part of the whole time that one box needs
  const LIFT = 1.5;
  const { mesh, grid, step } = stack;
  // The top layer goes first and becomes the lowest one. In a layer the right side goes first
  const boxes = [];
  for (let layer = grid.layers - 1; layer >= grid.layers - layers; layer--) {
    for (let column = grid.columns - 1; column >= grid.columns - columns; column--) {
      for (let row = grid.rows - 1; row >= grid.rows - rows; row--) {
        const i = (layer * grid.rows + row) * grid.columns + column;
        const shade = new THREE.Color();
        mesh.getColorAt(i, shade);
        boxes.push({ i, from: stack.place(i), toY: (grid.layers - 1 - layer) * step.y, shade });
      }
    }
  }
  const right = x - (grid.columns - columns) / 2 * step.x;

  const { smoothstep } = THREE.MathUtils;
  const valColor = new THREE.Color(VAL.r / ENCODED.r, VAL.g / ENCODED.g, VAL.b / ENCODED.b);  // the material is green
  const color = new THREE.Color(), matrix = new THREE.Matrix4();
  let marked = 0, moved = 0;
  return {
    get marked() { return marked; },
    set marked(value) {
      if (value === marked) return;
      marked = value;
      for (const { i, shade } of boxes) mesh.setColorAt(i, color.copy(shade).lerp(valColor, value));
      mesh.instanceColor.needsUpdate = true;
    },
    get moved() { return moved; },
    set moved(value) {
      if (value === moved) return;
      moved = value;
      boxes.forEach(({ i, from, toY }, k) => {
        const start = k / (boxes.length - 1) * (1 - FLIGHT);
        const t = THREE.MathUtils.clamp((value - start) / FLIGHT, 0, 1);
        // Up a little and to the right, and down only when it is clear of the stack
        const lift = LIFT * Math.sin(Math.PI * Math.min(1, t / 0.65));
        const y = THREE.MathUtils.lerp(from.y, toY, smoothstep(t, 0.4, 1));
        mesh.setMatrixAt(i, matrix.makeTranslation(from.x + right * smoothstep(t, 0, 0.65), y + lift, from.z));
      });
      mesh.instanceMatrix.needsUpdate = true;
    },
  };
}
