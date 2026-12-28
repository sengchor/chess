// Scene 25, in 3D and flat: the network is trained. It gets one batch after the other, and it learns
// a little from each one: its weights change. Only the first batches are shown, the others wait.
// Each time a new batch comes at the end of the row, because there are many more.
//
// This is the loop in main() of ml/train.py: `for batch in batches`, with loss.backward() and
// optimizer.step() for each batch. All positions of a batch are really used at the same time; here
// the cards come one after the other. The drawing of the network is much simpler than ChessNet.
//
// Uses:  batches
// Adds:  training  { group, network }
// The 3D stage stays on, with the batches that are not used yet.
import * as THREE from "three";
import { createRandom } from "../lib/boxes.js";
import { CARD, sideTurn } from "../lib/cards.js";
import { COLORS } from "../lib/config.js";
import { createNetwork } from "../lib/network.js";
import { createText } from "../lib/shapes.js";
import { aim, screenPlane, shadows, STAGE_DISTANCE, toStage } from "../lib/space.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { MORE_STEP, SIDE, STEP } from "./24-batches.js";

// The batches are in the upper half of the picture. In this view one unit is one unit of the flat stage
const VIEW = { azimuth: 0, elevation: 0, distance: STAGE_DISTANCE, x: 0, y: -1.75, z: 0 };
const NETWORK = { layers: [4, 5, 5, 3], x: 0, y: -1.95, width: 5.4 };
const HEADING_Y = 0.1, CAPTION_Y = -4.05;
const LABEL_Y = 3.9;  // above the cards, which leave downwards
const TRAINED = 4;  // so many batches are shown
/** Seconds between two cards, for each batch: the first ones slowly, to see how it works. */
const cardStep = (b) => [0.07, 0.04][b] ?? 0.018;
const MOVE_UP = 0.55;
const FLY = 0.75, SMALL = 0.1;  // the size of a card when it is in the network

export function trainingScene(world) {
  const { batches, places, labels, more, caption: lastCaption } = world.batches;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, weight = 600) => {
    const mesh = createText(value, { size, color: COLORS.text, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const network = createNetwork(NETWORK);
  group.add(network.group);
  const heading = text("Neural network", 0.44, NETWORK.x, HEADING_Y);
  const caption = text("Train on one batch at a time", 0.5, 0, CAPTION_Y, 400);

  const tl = createTimeline();

  // 1. The batches make room for the network
  tl.to(shadows, { intensity: 0, duration: 0.3 }, 0);  // the camera goes below the floor
  fade(tl, lastCaption, 0, 0.15, 0);
  fade(tl, caption, 1, 0.2, 0.1);
  aim(tl, VIEW, 0.2, 1.1);
  /** A place in the row. The first one is where the cards leave to the network. */
  const placeX = (k) => toStage(VIEW, { x: places[k], y: 0, z: 0 }).x;
  const tilt = Math.atan((CARD.size / 2 - VIEW.y) / STAGE_DISTANCE);  // they look straight, though they are above the camera
  labels.forEach((label, b) => {
    fade(tl, label, 0, 0.2, 0.1);
    tl.set(label.position, { x: placeX(b), y: LABEL_Y }, 0.4);
    fade(tl, label, 1, 0.3, 1.1);
    for (const card of batches[b]) tl.to(card.rotation, { x: tilt, duration: 1.1 }, 0.2);
  });
  // The dots stay after the last place, and new batches come from there
  const last = places.length - 1, source = places[last] + MORE_STEP;
  tl.to(more.position, { ...toStage(VIEW, { x: source, y: CARD.size / 2, z: 0 }), duration: 1.1 }, 0.2);
  let at = network.show(tl, 1.1);
  fade(tl, heading, 1, 0.3, 1.1);
  at += 0.7;

  // 2. One batch after the other goes into the network, and the next ones move up
  const plane = screenPlane(VIEW, STAGE_DISTANCE);
  const random = createRandom(5);  // the first cards of the new batches have different colours
  const row = batches.map((cards, b) => ({ cards, label: labels[b] }));
  /** Where card i of a batch is: x is the middle of the batch, size is 1 or smaller. */
  const cardAt = (x, i, size = 1) => x + (i - (batches[0].length - 1) / 2) * STEP * size;
  for (let b = 0; b < TRAINED; b++) {
    const { cards, label } = row.shift();
    const step = cardStep(b), fly = b < 2 ? FLY : FLY * 0.75;
    // The card that is closest to the network goes first, so they do not go through each other
    [...cards].reverse().forEach((card, i) => {
      const start = at + i * step, { x, y } = network.inputs[i % network.inputs.length];
      const target = plane.at(x, y);
      tl.to(card.position, { x: target.x, duration: fly, ease: "power2.in" }, start);
      // Down along its own surface, which is tilted. Then it stays beside the next card
      tl.to(card.position, { y: target.y, z: (target.y - CARD.size / 2) * Math.tan(tilt), duration: fly, ease: "power1.out" }, start);
      tl.to(card.scale, { x: SMALL, y: SMALL, z: SMALL, duration: fly, ease: "power1.out" }, start);
      tl.set(card, { visible: false }, start + fly);
    });
    const lastStart = at + (cards.length - 1) * step;
    fade(tl, label, 0, 0.3, lastStart);
    const learning = network.forward(tl, lastStart + fly);
    at = network.learn(tl, learning) + (b < 2 ? 0.3 : 0);

    // A new batch grows out of the dots. To keep it simple, it is made of the cards that were just used,
    // in another order
    const next = { cards: shuffled(cards, random), label: text(`Batch ${batches.length + b + 1}`, 0.44, placeX(last), LABEL_Y) };
    next.cards.forEach((card, i) => {
      const x = cardAt(source, i, SMALL);
      tl.set(card.position, { x, y: CARD.size / 2, z: 0 }, learning);
      tl.set(card.rotation, { y: sideTurn(x, SIDE, VIEW.distance) }, learning);
      tl.set(card, { visible: true }, learning);
      tl.to(card.scale, { x: 1, y: 1, z: 1, duration: MOVE_UP }, learning);
    });
    fade(tl, next.label, 1, 0.3, learning + MOVE_UP * 0.6);
    row.push(next);

    row.forEach((one, k) => {
      if (one !== next) tl.to(one.label.position, { x: placeX(k), duration: MOVE_UP }, learning);
      one.cards.forEach((card, i) => {
        const x = cardAt(places[k], i);
        tl.to(card.position, { x, duration: MOVE_UP }, learning);
        tl.to(card.rotation, { y: sideTurn(x, SIDE, VIEW.distance), duration: MOVE_UP }, learning);
      });
    });
  }

  world.training = { group, network };
  hold(tl, 3);
  return tl;
}

function shuffled(cards, random) {
  return cards.map((card) => ({ card, key: random() })).sort((a, b) => a.key - b.key).map(({ card }) => card);
}
