// Scene 24, in 3D: the shuffled positions are split into batches, always the next ones from left to
// right. The network learns from one batch at a time.
//
// This is batches() of PositionData in ml/dataset.py: order[start:start + batch_size]. The default of
// ml/train.py is 1024 positions in a batch, here it is 18.
//
// Uses:  positionData
// Adds:  batches  { group, batches, places, labels, more, caption }, batches: the cards of each batch,
//                 from left to right, places: the x of its middle
// The 3D stage stays on, with the cards.
import * as THREE from "three";
import { CARD, sideTurn } from "../lib/cards.js";
import { COLORS } from "../lib/config.js";
import { createText } from "../lib/shapes.js";
import { aim, toStage } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const BATCH_SIZE = 18;
const VIEW = { azimuth: 0, elevation: 2, distance: 13.3, x: 0, y: 0.95, z: 0 };
export const SIDE = 1.2;  // as in the line of scene 23
export const STEP = 0.085;  // between two cards
const BATCH_STEP = 2.3;  // between two batches
export const MORE_STEP = 1.5;  // from the last batch to the dots after it
const CAPTION_Y = -4.05;
const SPLIT = 1.2, LABEL_STEP = 0.08;

export function batchesScene(world) {
  const { order, hideNext, group: lastGroup } = world.positionData;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, weight = 600) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };

  const batches = Array.from({ length: Math.floor(order.length / BATCH_SIZE) }, (_, b) => order.slice(b * BATCH_SIZE, (b + 1) * BATCH_SIZE));
  const batchX = (b) => (b - (batches.length - 1) / 2) * BATCH_STEP;
  const caption = text("Split into batches", 0.5, 0, CAPTION_Y, 400);
  const labels = batches.map((_, b) => {
    const { x, y } = toStage(VIEW, { x: batchX(b), y: 0, z: 0 });
    return text(`Batch ${b + 1}`, 0.44, x, y - 0.65);
  });
  // There are many more batches
  const dots = toStage(VIEW, { x: batchX(batches.length - 1) + MORE_STEP, y: CARD.size / 2, z: 0 });
  const more = text("⋯", 0.7, dots.x, dots.y);

  const tl = createTimeline();
  hideNext(tl, 0);  // done at 0.3, when the line starts to split
  lastGroup.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.15, ease: "none" }, 0); });
  fade(tl, caption, 1, 0.2, 0.1);
  aim(tl, VIEW, 0.3, SPLIT);
  batches.forEach((batch, b) => batch.forEach((card, i) => {
    const x = batchX(b) + (i - (BATCH_SIZE - 1) / 2) * STEP;
    tl.to(card.position, { x, duration: SPLIT }, 0.3);
    tl.to(card.rotation, { y: sideTurn(x, SIDE, VIEW.distance), duration: SPLIT }, 0.3);
  }));
  labels.forEach((label, b) => popIn(tl, label, 0.3 + SPLIT + b * LABEL_STEP));
  popIn(tl, more, 0.3 + SPLIT + labels.length * LABEL_STEP);

  world.batches = { group, batches, places: batches.map((_, b) => batchX(b)), labels, more, caption };
  hold(tl, 3);
  return tl;
}
