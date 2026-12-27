// The meta array [bits, ep, halfmove, repetition] at the top of the panel beside the board.
import * as THREE from "three";
import { COLORS, LAYER } from "./config.js";
import { createFlat, createText, placeText, unitPlane } from "./shapes.js";
import { fade, swap } from "./timeline.js";

export const PANEL = { left: 1.2, width: 6.4 };  // the space beside the board
export const DIMMED = 0.4;  // opacity of the slots that are not in focus
const SLOT_NAMES = ["bits", "ep", "halfmove", "repetition"];

/** Returns { group, title, type, slots }, with slots keyed by name: { label, tile, value }. */
export function createMeta() {
  const group = new THREE.Group();
  const title = createText("meta", { size: 0.6, color: COLORS.text, weight: 600 });
  const type = createText("4 × uint8", { size: 0.4, color: COLORS.mutedText });
  placeText(type, placeText(title, PANEL.left, 3.6) + 0.17, 3.57);
  group.add(title, type);

  const slots = {};
  const step = PANEL.width / SLOT_NAMES.length;
  SLOT_NAMES.forEach((name, i) => {
    const x = PANEL.left + (i + 0.5) * step;
    const label = createText(name, { size: 0.38, color: COLORS.text });
    label.position.set(x, 2.95, 0);
    const tile = createFlat(unitPlane, COLORS.emptySlot);
    tile.position.set(x, 2.3, 0);
    tile.scale.set(step - 0.06, 0.8, 1);
    group.add(label, tile);
    slots[name] = { label, tile, value: null };
  });
  return { group, title, type, slots };
}

/** Dim all slots except one. */
export function focusSlot(tl, meta, name, at) {
  for (const [slotName, { label, tile, value }] of Object.entries(meta.slots)) {
    const isFocus = slotName === name;
    fade(tl, label, isFocus ? 1 : 0.25, 0.4, at);
    fade(tl, tile, isFocus ? 1 : DIMMED, 0.4, at);
    if (value) fade(tl, value, isFocus ? 1 : DIMMED, 0.4, at);
  }
}

function createValue(meta, text, { x, y }) {
  const mesh = createText(text, { size: 0.66, color: COLORS.text, weight: 600 });
  mesh.position.set(x, y, LAYER.flying);
  meta.group.add(mesh);
  return mesh;
}

/** Change the value of a slot in place, or show its first value. opacity: DIMMED while another slot is in focus. */
export function changeSlot(tl, meta, name, text, at, opacity = 1) {
  const slot = meta.slots[name];
  const value = createValue(meta, text, slot.tile.position);
  if (slot.value) swap(tl, slot.value, value, at, opacity);
  else fade(tl, value, opacity, 0.3, at);
  slot.value = value;
}

/** A copy of a number flies from { x, y } into a slot and replaces the value there. */
export function flyToSlot(tl, meta, name, text, from, at) {
  const slot = meta.slots[name];
  const copy = createValue(meta, text, from);
  tl.set(copy.material, { opacity: 1 }, at);
  tl.to(copy.position, { x: slot.tile.position.x, y: slot.tile.position.y, duration: 0.8 }, at);
  if (slot.value) fade(tl, slot.value, 0, 0.25, at + 0.3);
  slot.value = copy;
}
