// Scene 49: back to the structure of the network in scene 26. The input, the stem and the tower are explained now, so
// they leave. Only the policy head and the value head stay, and become larger in the middle of the stage. Then each one
// gets the question that it answers.
//
// These are self.policy_head and self.value_head of ChessNet in ml/model.py.
//
// Uses:  networkStructure, tower3d
// Adds:  twoHeads  { questions, places }, questions: { policy, value }, the texts after the titles. They are in the groups of
//        networkStructure.heads. places: { y, titles: { policy, value } }, y of both groups and x of their titles at the end
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createFlat, createText, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";

const SHOW = 0.8, SHOW_TIME = 0.6;  // the whole network, when the 3D stage is gone
const LEAVE = 4, LEAVE_TIME = 0.6;  // everything before the heads
const MOVE = LEAVE + 0.4, MOVE_TIME = 1.3;
export const SCALE = 1.3;  // both heads together fill the height of the stage
/** They follow the title of a head, on the same line. */
const QUESTIONS = { policy: ": which move should I play?", value: ": who is winning?" };
const ASK = MOVE + MOVE_TIME + 0.4, ASK_STEP = 1.6, ASK_TIME = 0.6;  // step: time to read the first one

export function twoHeadsScene(world) {
  const { group: tower, flat } = world.tower3d;
  const { parts, heads } = world.networkStructure, { policy, value } = heads;

  const group = new THREE.Group();
  world.scene.add(group);

  const tl = createTimeline();

  // 1. The tower in 3D leaves
  const curtain = createFlat(unitPlane, COLORS.background);  // over the 3D stage
  curtain.position.z = -1;
  curtain.scale.set(60, 60, 1);
  group.add(curtain);
  flat.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  fade(tl, curtain, 1, 0.5, 0);
  tl.set([space, tower], { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);

  // 2. The whole network, as at the end of scene 26
  for (const { mesh, opacity } of parts) fade(tl, mesh, opacity, SHOW_TIME, SHOW);

  // 3. Only the two heads stay
  const kept = new Set();
  for (const head of [policy, value]) head.group.traverse((mesh) => kept.add(mesh));
  for (const { mesh } of parts) if (!kept.has(mesh)) fade(tl, mesh, 0, LEAVE_TIME, LEAVE);

  // 4. They go to the middle. Their meshes have places on the stage, so the groups grow from its centre (0, 0)
  const middle = { x: (policy.x + value.x) / 2, y: (policy.y + value.y) / 2 };
  for (const { group: head } of [policy, value]) {
    tl.to(head.position, { x: -SCALE * middle.x, y: -SCALE * middle.y, duration: MOVE_TIME }, MOVE);
    tl.to(head.scale, { x: SCALE, y: SCALE, duration: MOVE_TIME }, MOVE);
  }

  // 5. The question of each head. The title makes room, so that the whole line is in the middle
  const questions = {}, places = { y: -SCALE * middle.y, titles: {} };
  Object.entries(QUESTIONS).forEach(([name, question], i) => {
    const { group: head, title, x } = heads[name], at = ASK + i * ASK_STEP;
    const text = createText(question, { size: title.scale.y, color: COLORS.text });
    const left = x - (textWidth(title) + textWidth(text)) / 2;
    placeText(text, left + textWidth(title), title.position.y);
    head.add(text);
    questions[name] = text;
    places.titles[name] = left + textWidth(title) / 2;
    tl.to(title.position, { x: places.titles[name], duration: ASK_TIME }, at);
    fade(tl, text, 1, 0.4, at + ASK_TIME - 0.1);
  });

  world.twoHeads = { questions, places };
  hold(tl, 4);
  return tl;
}
