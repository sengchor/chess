// Letters and numbers that fly to the place where they are used, for example from an input of a neuron into the formula, or a result back to the neuron.
// They are copies: the letter at the start stays there, and the one at the end comes when the copy arrives.
import * as THREE from "three";
import { createState } from "./numbers3d.js";
import { showAll } from "./training.js";

export const FLY_TIME = 0.8;
const NEXT = 0.22;  // from one start to the next one, when several fly
const ARC = 0.1, FRONT = 0.15;  // how round the way is, compared with its length. FRONT: how far it is in front of the end

/** A place where nothing is written, like a neuron: something can also come out of it. */
export const spot = (parent, { x, y }, size = 0.3) => ({ parent, x, y, size });

/** The middle and the size of the letter in some meshes. All of them have the same parent. */
function boxOf(meshes) {
  const [xs, ys] = ["x", "y"].map((axis) => meshes.flatMap(({ position, scale }) => [position[axis] - scale[axis] / 2, position[axis] + scale[axis] / 2]));
  return { parent: meshes[0].parent, x: (Math.min(...xs) + Math.max(...xs)) / 2, y: (Math.min(...ys) + Math.max(...ys)) / 2, size: meshes[0].scale.y };
}
const listOf = (meshes) => [meshes].flat(Infinity);

/**
 * from: meshes or a spot(), to: meshes. show: the meshes of `to` come when the copy arrives. result: the copy looks like `from`, for a number that takes the
 * place of another one. Returns when it arrives. The ways are found while it flies, so both ends can be in groups that were moved or made smaller.
 */
export function fly(tl, from, to, at, { time = FLY_TIME, show = true, result = false } = {}) {
  const ends = listOf(to), starts = from.size ? null : listOf(from), look = result ? starts : ends, { parent } = ends[0];
  const copy = new THREE.Group(), box = boxOf(look);
  const parts = look.map((mesh) => {
    const part = new THREE.Mesh(mesh.geometry, mesh.material.clone());
    part.material.opacity = 0;
    part.position.set((mesh.position.x - box.x) / box.size, (mesh.position.y - box.y) / box.size, 0);
    part.scale.set(mesh.scale.x / box.size, mesh.scale.y / box.size, 1);
    copy.add(part);
    return part;
  });
  parent.add(copy);

  const start = new THREE.Vector3(), oldScale = new THREE.Vector3(), newScale = new THREE.Vector3(), { lerp } = THREE.MathUtils;
  const state = createState({ way: 0 }, ({ way }) => {
    const first = starts ? boxOf(starts) : from, last = boxOf(ends);
    for (const group of [first.parent, parent]) group.updateWorldMatrix(true, false);
    first.parent.getWorldScale(oldScale);
    parent.getWorldScale(newScale);
    parent.worldToLocal(first.parent.localToWorld(start.set(first.x, first.y, 0)));
    const x = last.x - start.x, y = last.y - start.y, bow = ARC * Math.sin(Math.PI * way) * (x < 0 ? -1 : 1);  // always bent upwards
    copy.position.set(lerp(start.x, last.x, way) - bow * y, lerp(start.y, last.y, way) + bow * x, ends[0].position.z + FRONT);
    copy.scale.setScalar(lerp(first.size * oldScale.y / newScale.y, last.size, way));
  });
  const end = at + time;
  for (const { material } of parts) {
    tl.to(material, { opacity: 1, duration: 0.12, ease: "none" }, at);
    tl.set(material, { opacity: 0 }, end + 0.3);  // the real one is there now
  }
  tl.to(state, { way: 1, duration: time, ease: "power2.inOut" }, at);
  if (show) showAll(tl, ends, end);
  return end;
}

/** Several copies, one shortly after the other. pairs: [from, to]. Returns when the last one arrives. */
export const flyAll = (tl, pairs, at, options) => pairs.reduce((_, [from, to], i) => fly(tl, from, to, at + i * NEXT, options), at);
