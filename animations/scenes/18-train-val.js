// Scene 18, in 3D: the encoded games are split. One of every 50 games is used for val, 2%, and the
// others for train, 98%.
//
// This is main() of ml/prepare_data.py with the default --val-every 50: games 0, 50, 100, ... go to
// val. To keep it simple, the boxes for val are one block of the stack here: 72 of 3584, also 2%.
//
// Uses:  dataset
// Adds:  split  { group, val }
// The 3D stage stays on, with the stack for train and the small one for val.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createSplit } from "../lib/boxes.js";
import { createText } from "../lib/shapes.js";
import { aim, toStage } from "../lib/space.js";
import { createTimeline, fade, hold, popIn } from "../lib/timeline.js";

const VAL_EVERY = 50;
const VAL_X = 52;  // the stack for train stands at 0
const VAL_BLOCK = { columns: 4, rows: 3, layers: 6, x: VAL_X };
// A little from the right. With this x both stacks are equally far from the centre of the picture
const VIEW = { azimuth: 14, elevation: 17, distance: 122, x: 23.4, y: 11.5, z: 0 };
const MOVING = 2.8;

export function trainValScene(world) {
  const { stack, group: lastGroup } = world.dataset;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y) => {
    const mesh = createText(value, { size, color: COLORS.text, weight: 600 });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };

  const val = createSplit(stack, VAL_BLOCK);
  const title = text(`1 of every ${VAL_EVERY} games is used for val`, 0.6, 0, 3.85);
  /** A text under a stack. Both are on one line, below the stack that is lower in the picture. */
  const front = (x) => toStage(VIEW, { x, y: 0, z: stack.size.z / 2 });
  const labelY = front(VAL_X).y - 0.75;
  const under = (value, x) => text(value, 0.7, front(x).x, labelY);
  const trainLabel = under("train 98%", 0);
  const valLabel = under("val 2%", VAL_X);

  const tl = createTimeline();

  // 1. The camera turns and makes room on the right, and the block for val changes its colour
  for (const mesh of lastGroup.children) if (mesh.material) fade(tl, mesh, 0, 0.3, 0);
  aim(tl, VIEW, 0, 1.8);
  popIn(tl, title, 1.2);
  tl.to(val, { marked: 1, duration: 0.8 }, 1.8);

  // 2. Its boxes move to the right one after another, and the rest stays for train
  let at = 3.6;
  tl.to(val, { moved: 1, duration: MOVING, ease: "none" }, at);
  at += MOVING + 0.2;
  popIn(tl, valLabel, at);
  popIn(tl, trainLabel, at + 0.8);

  world.split = { group, val };
  hold(tl, 5);
  return tl;
}
