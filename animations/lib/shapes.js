// Flat shapes, letters, numbers and text. All of them are invisible until a timeline shows them.
import * as THREE from "three";
import { COLORS, PIECE_LETTERS, pieceCode } from "./config.js";

export const FONT = "Inter, system-ui, sans-serif";

// Canvas text does not wait for web fonts, so load them before drawing anything
await Promise.all([400, 600].map(async (weight) => {
  const url = `https://cdn.jsdelivr.net/fontsource/fonts/inter@5.2.8/latin-${weight}-normal.woff2`;
  try {
    document.fonts.add(await new FontFace("Inter", `url(${url})`, { weight: String(weight) }).load());
  } catch (error) {
    console.warn("Inter did not load, using the system font", error);
  }
}));

export const unitPlane = new THREE.PlaneGeometry(1, 1);

/** A shape in one colour. */
export function createFlat(geometry, color) {
  return new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
    color, transparent: true, opacity: 0, depthWrite: false,
  }));
}

/** Only the border of a rectangle. */
export function outlineGeometry(width, height, border) {
  const rectangle = (Type, w, h) => new Type([[-w, -h], [w, -h], [w, h], [-w, h]].map(([x, y]) => new THREE.Vector2(x / 2, y / 2)));
  const shape = rectangle(THREE.Shape, width, height);
  shape.holes.push(rectangle(THREE.Path, width - 2 * border, height - 2 * border));
  return new THREE.ShapeGeometry(shape);
}

/**
 * A rectangle in the colour of the background, to let things behind it fade out to the right.
 * It is clear at the left end (x = 0) and hides everything from x = fadeWidth to x = width.
 */
export function createFadeOut(fadeWidth, width, height) {
  const steps = 24, points = [], colors = [], faces = [];
  const column = (x, alpha) => {
    for (const y of [height / 2, -height / 2]) {
      points.push(x, y, 0);
      colors.push(1, 1, 1, alpha);
    }
  };
  for (let i = 0; i <= steps; i++) column(i / steps * fadeWidth, THREE.MathUtils.smoothstep(i / steps, 0, 1));
  column(width, 1);
  for (let i = 0; i <= steps; i++) faces.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3);
  const geometry = new THREE.BufferGeometry().setIndex(faces);
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 4));
  const mesh = createFlat(geometry, COLORS.background);
  mesh.material.vertexColors = true;
  return mesh;
}

export function canvasTexture(canvas) {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/** A letter or number, drawn to fill one square. Everything of one size shares one baseline. */
function createGlyphTexture(text, { fill, outline }, fontSize, outlineWidth = 10) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext("2d");
  const baseline = 128 + fontSize * 0.364;  // centres Inter's capitals and digits
  ctx.font = `600 ${fontSize}px ${FONT}`;
  ctx.textAlign = "center";
  ctx.lineJoin = "round";
  ctx.lineWidth = outlineWidth;
  ctx.fillStyle = fill;
  if (outline) {
    ctx.strokeStyle = outline;
    ctx.strokeText(text, 128, baseline);
  }
  ctx.fillText(text, 128, baseline);
  return canvasTexture(canvas);
}

/** Textures for createGlyph(): by piece letter, and by piece code 0-12. */
export const letterTextures = {};
export const codeTextures = [createGlyphTexture("0", COLORS.blackLetter, 150)];
export const slotTextures = [createGlyphTexture("0", COLORS.blackLetter, 165)];  // stronger, for small tiles
for (const ch of PIECE_LETTERS) {
  const colors = ch === ch.toUpperCase() ? COLORS.whiteLetter : COLORS.blackLetter;
  const code = pieceCode(ch);
  letterTextures[ch] = createGlyphTexture(ch, colors, 190);
  codeTextures[code] = createGlyphTexture(String(code), colors, 150);
  slotTextures[code] = createGlyphTexture(String(code), colors, 165, 22);
}

export function createGlyph(map) {
  return new THREE.Mesh(unitPlane, new THREE.MeshBasicMaterial({
    map, transparent: true, opacity: 0, depthWrite: false,
  }));
}

const TEXT_PADDING = 8 / 128;  // empty space at both ends of a text, relative to its size

/** One line of text, centred on its position. size: line height in world units. */
export function createText(text, { size, color, weight = 400 }) {
  const px = 128;
  const font = `${weight} ${px * 0.75}px ${FONT}`;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  ctx.font = font;
  canvas.width = Math.ceil(ctx.measureText(text).width) + 16;
  canvas.height = px;
  ctx.font = font;
  ctx.textAlign = "center";
  ctx.fillStyle = color;
  ctx.fillText(text, canvas.width / 2, px * 0.75);
  const mesh = createGlyph(canvasTexture(canvas));
  mesh.scale.set(size * canvas.width / px, size, 1);
  return mesh;
}

/** Thin lines around the 64 x 64 cells of all from_sq and to_sq, for createGlyph(). */
export function gridTexture() {
  const cell = 24, size = 64 * cell;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = `#${new THREE.Color(COLORS.background).getHexString()}`;
  for (let i = 0; i <= 64; i++) {
    ctx.fillRect(i * cell - 2, 0, 4, size);
    ctx.fillRect(0, i * cell - 2, size, 4);
  }
  return canvasTexture(canvas);
}

/**
 * An arrow. Returns { group, meshes, place(from, to) }, where from and to are { x, y }.
 * gap: free space between `from` and the start of the arrow.
 */
export function createArrow(color, gap = 0) {
  const HEAD = { length: 0.36, width: 0.4 }, SHAFT_WIDTH = 0.12;
  const group = new THREE.Group();
  const shaft = createFlat(new THREE.PlaneGeometry(1, SHAFT_WIDTH).translate(0.5, 0, 0), color);
  const head = createFlat(new THREE.ShapeGeometry(new THREE.Shape([
    new THREE.Vector2(-HEAD.length, HEAD.width / 2), new THREE.Vector2(-HEAD.length, -HEAD.width / 2), new THREE.Vector2(0, 0),
  ])), color);
  group.add(shaft, head);
  const place = (from, to) => {
    const dx = to.x - from.x, dy = to.y - from.y;
    const length = Math.hypot(dx, dy) || 1;
    group.position.set(from.x, from.y, group.position.z);
    group.rotation.z = Math.atan2(dy, dx);
    shaft.position.x = gap;
    shaft.scale.x = length - HEAD.length - gap;
    head.position.x = length;
  };
  return { group, meshes: [shaft, head], place };
}

/** A number that can change every frame, up to `digits` long. Returns { mesh, set(value) }. */
export function createCounter({ size, color, digits, weight = 400 }) {
  const px = 128;
  const canvas = document.createElement("canvas");
  canvas.width = digits * 72 + 16;
  canvas.height = px;
  const ctx = canvas.getContext("2d");
  ctx.font = `${weight} ${px * 0.75}px ${FONT}`;
  ctx.textAlign = "center";
  ctx.fillStyle = color;
  const mesh = createGlyph(canvasTexture(canvas));
  mesh.scale.set(size * canvas.width / px, size, 1);
  let shown = null;
  const set = (value) => {
    if (value === shown) return;
    shown = value;
    ctx.clearRect(0, 0, canvas.width, px);
    ctx.fillText(String(value), canvas.width / 2, px * 0.75);
    mesh.material.map.needsUpdate = true;
  };
  return { mesh, set };
}

/** A text with a number that a timeline can run up: tween its `value`. format: whole number -> text. */
export function createRunningText({ start, format, ...options }) {
  const { mesh, set } = createCounter(options);
  let current;
  const running = {
    mesh,
    get value() { return current; },
    set value(value) {
      current = value;
      set(format(Math.round(value)));
    },
  };
  running.value = start;
  return running;
}

/** Width of a text without the empty space at its ends. */
export const textWidth = (mesh) => mesh.scale.x - 2 * TEXT_PADDING * mesh.scale.y;

/** Put a text so that it starts at x. Returns the x where a following text continues. */
export function placeText(mesh, x, y) {
  const width = textWidth(mesh);
  mesh.position.set(x + width / 2, y, 0);
  return x + width;
}
