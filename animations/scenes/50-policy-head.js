// Scene 50: only the policy head. The value head and the question leave, and the policy head goes to the
// middle of the stage. Its size stays the same.
//
// This is self.policy_head of ChessNet in ml/model.py. Flatten and Reorder are in ChessNet.forward().
//
// Uses:  networkStructure, twoHeads
// Adds:  nothing to world, the head is networkStructure.heads.policy
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { SCALE } from "./49-two-heads.js";

const LEAVE_TIME = 0.6;
const MOVE = 0.4, MOVE_TIME = 1.1;

export function policyHeadScene(world) {
  const { policy, value } = world.networkStructure.heads, { questions } = world.twoHeads;

  const tl = createTimeline();
  value.group.traverse((mesh) => { if (mesh.material) fade(tl, mesh, 0, LEAVE_TIME, 0); });
  fade(tl, questions.policy, 0, LEAVE_TIME, 0);
  tl.to(policy.group.position, { y: -SCALE * policy.y, duration: MOVE_TIME }, MOVE);
  tl.to(policy.title.position, { x: policy.x, duration: MOVE_TIME }, MOVE);  // to the middle of its frame again

  hold(tl, 4);
  return tl;
}
