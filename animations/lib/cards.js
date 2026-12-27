// Flat square cards with a chess position on them, for the 3D stage.
import * as THREE from "three";
import { positionTexture } from "./board.js";
import { COLORS } from "./config.js";
import { fade } from "./timeline.js";

export const CARD = { size: 1.7, thickness: 0.0105 };
const SQUARES = { light: 0.8, dark: 0.48 };  // darker than the edge of the card, which is in the full colour
const PIXELS = 384, PLAIN_PIXELS = 192;  // of the board. The plain one is only shown small

const body = new THREE.BoxGeometry(CARD.size, CARD.size, CARD.thickness);
const face = new THREE.PlaneGeometry(CARD.size, CARD.size).translate(0, 0, CARD.thickness / 2 + 0.002);

/**
 * The board fills the whole card. It has the normal colours until highlightCard(), then two shades of the colour.
 * The card stands upright and shows the board to the front. It is hidden at first.
 * rotation.y turns it. rotation.x = -90° lays it on its back, and rotation.y then tilts it to the side.
 */
export function createCard({ letters }, color) {
  const shade = (brightness) => new THREE.Color(color).multiplyScalar(brightness);
  const mesh = new THREE.Mesh(body, new THREE.MeshLambertMaterial({ color: COLORS.lightSquare, fog: false }));
  const squares = { light: shade(SQUARES.light), dark: shade(SQUARES.dark) };
  // The same colours from every side, as on the flat stage
  mesh.add(new THREE.Mesh(face, new THREE.MeshBasicMaterial({ map: positionTexture(letters, [], PIXELS, squares), fog: false })));
  const plain = new THREE.Mesh(face, new THREE.MeshBasicMaterial({ map: positionTexture(letters, [], PLAIN_PIXELS), transparent: true, fog: false }));
  plain.position.z = 0.003;  // in front of the other board
  plain.renderOrder = -1;  // before the floor, which would hide it on cards that are lower
  mesh.add(plain);
  mesh.userData = { plain, color: new THREE.Color(color) };
  mesh.castShadow = true;
  mesh.visible = false;
  return mesh;
}

/**
 * rotation.y of a card at x that is seen from the side. The camera is in front of x = 0 at this distance.
 * side: the angle away from the front. All cards look the same, also far from the middle.
 */
export const sideTurn = (x, side, distance) => -side - Math.atan(x / distance);

/** The card changes from the normal colours of a board to its own colour. */
export function highlightCard(tl, card, at, duration) {
  const { plain, color: { r, g, b } } = card.userData;
  fade(tl, plain, 0, duration, at);
  tl.set(plain, { visible: false }, at + duration);
  tl.to(card.material.color, { r, g, b, duration, ease: "none" }, at);
}
