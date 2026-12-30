// Scene 59: from the policy head to the value head. Both heads come back as at the end of scene 49, with their questions. Then
// the policy head and the question leave, and the value head goes to the middle of the stage, as the policy head in scene 50.
//
// This is self.value_head of ChessNet in ml/model.py. Flatten is in ChessNet.forward().
//
// Uses:  networkStructure, twoHeads, policyHead3d
// Adds:  nothing to world, the head is networkStructure.heads.value
// The 3D stage is off after this scene.
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createFlat, unitPlane } from "../lib/shapes.js";
import { space } from "../lib/space.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { SCALE } from "./49-two-heads.js";

const SHOW = 0.8, SHOW_TIME = 0.6;  // both heads, when the 3D stage is gone
const LEAVE = 4.4, LEAVE_TIME = 0.6;  // the policy head
const MOVE = LEAVE + 0.4, MOVE_TIME = 1.1;

export function valueHeadScene(world) {
  const { group: head3d, flat } = world.policyHead3d;
  const { parts, heads: { policy, value } } = world.networkStructure, { questions, places } = world.twoHeads;

  const group = new THREE.Group();
  world.scene.add(group);

  const tl = createTimeline();

  // 1. The policy head in 3D leaves
  const curtain = createFlat(unitPlane, COLORS.background);  // over the 3D stage
  curtain.position.z = -1;
  curtain.scale.set(60, 60, 1);
  group.add(curtain);
  flat.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  fade(tl, curtain, 1, 0.5, 0);
  tl.set([space, head3d], { visible: false }, 0.55);
  fade(tl, curtain, 0, 0.01, 0.6);

  // 2. Both heads. The policy head goes back to its place from the middle, before it can be seen
  tl.set(policy.group.position, { y: places.y }, 0.6);
  tl.set(policy.title.position, { x: places.titles.policy }, 0.6);
  const inHeads = new Set();
  for (const head of [policy, value]) head.group.traverse((mesh) => inHeads.add(mesh));
  for (const { mesh, opacity } of parts) if (inHeads.has(mesh)) fade(tl, mesh, opacity, SHOW_TIME, SHOW);
  for (const text of Object.values(questions)) fade(tl, text, 1, SHOW_TIME, SHOW);

  // 3. Only the value head stays
  policy.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, LEAVE_TIME, LEAVE); });
  fade(tl, questions.value, 0, LEAVE_TIME, LEAVE);
  tl.to(value.group.position, { y: -SCALE * value.y, duration: MOVE_TIME }, MOVE);
  tl.to(value.title.position, { x: value.x, duration: MOVE_TIME }, MOVE);  // to the middle of its frame again

  hold(tl, 4);
  return tl;
}
