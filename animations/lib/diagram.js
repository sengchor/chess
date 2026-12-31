// The parts of a network diagram: arrows that grow and boxes for a name. Used in scenes 26, 34 and 46.
import * as THREE from "three";
import { COLORS } from "./config.js";
import { createFlat, outlineGeometry, unitPlane } from "./shapes.js";
import { popIn } from "./timeline.js";

export const LINE = { width: 0.04, gap: 0.06 };  // gap: free space at both ends
export const HEAD = { length: 0.17, width: 0.2 };  // of an arrow
export const BORDER = 0.018;  // of a box or a frame
export const GROW = 0.3, NEXT = 0.45;  // a line grows, and the time from one step to the next
export const PART = 0.6;  // time to read before the next part

const WHITE = 0xffffff;
export const TINT = 0.2;  // how strong the colour of a box is
const WHITE_PART = 0.12;  // how much white is in it

/** An arrow that grows from one point to another, or only its line (head: null). */
export function growArrow(tl, parent, from, to, start, { color = COLORS.mutedText, width = LINE.width, head = HEAD, duration = GROW } = {}) {
  const length = Math.hypot(to.x - from.x, to.y - from.y), headLength = head?.length ?? 0;
  const arrow = new THREE.Group();
  arrow.position.set(from.x, from.y, 0);
  arrow.rotation.z = Math.atan2(to.y - from.y, to.x - from.x);
  parent.add(arrow);
  const line = createFlat(new THREE.PlaneGeometry(1, 1).translate(0.5, 0, 0), color);
  line.scale.set(0.001, width, 1);
  arrow.add(line);
  tl.set(line.material, { opacity: 1 }, start);
  tl.to(line.scale, { x: length - headLength, duration }, start);
  if (!head) return [line];
  const point = createFlat(new THREE.ShapeGeometry(new THREE.Shape(
    [[-head.length, head.width / 2], [-head.length, -head.width / 2], [0, 0]].map(([x, y]) => new THREE.Vector2(x, y)))), color);
  point.position.x = headLength;  // the point of the arrow
  arrow.add(point);
  tl.set(point.material, { opacity: 1 }, start);
  tl.to(point.position, { x: length, duration }, start);
  return [line, point];
}

/** The colour in a transparent box. It is as large as 1 x 1, behind the name. */
export function createTint(color) {
  const tint = createFlat(unitPlane, new THREE.Color(color).lerp(new THREE.Color(WHITE), WHITE_PART));
  tint.position.z = -0.01;
  return tint;
}

/** A transparent box in a colour with a white border. The name in it is not a part of it. Returns its meshes. */
export function popBox(tl, parent, { x, y, width, height }, color, start) {
  const tint = createTint(color);
  tint.position.set(x, y, tint.position.z);
  tint.scale.set(width, height, 1);
  parent.add(tint);
  popIn(tl, tint, start, TINT);
  const border = createFlat(outlineGeometry(width, height, BORDER), WHITE);
  border.position.set(x, y, 0);
  parent.add(border);
  popIn(tl, border, start);
  return [tint, border];
}
