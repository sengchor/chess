// Scene 41: the two parts of the sum x + F(x). The result of the last batch norm is F(x), and it goes to the middle.
// Input x comes back on the left: the skip connection has kept it, so it is still the same as in scene 36. The right
// side stays empty, for the sum.
//
// This is x and y in the last line of ResidualBlock.forward() in ml/model.py.
//
// Uses:  stemOutput, blockConvolution2, blockBatchNorm2
// Adds:  blockSumInputs  { group, title, size, dots, outputs, stepNames }, the column of F(x), as blockBatchNorm in
//        scene 37. The column of x is stemOutput
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { createText } from "../lib/shapes.js";
import { createTimeline, fade, hold, swap } from "../lib/timeline.js";
import { INPUT_X, MOVE_TIME, OUTPUT_X, STEP, TITLE } from "./36-block-convolution.js";

/** The column of F(x), in the middle between x and the sum. */
export const CORRECTION_X = (INPUT_X + OUTPUT_X) / 2;

export function blockSumInputsScene(world) {
  const { column, dots: inputDots, title: inputTitle, size: inputSize } = world.stemOutput;
  const { group: lastGroup, outputs, dots, title: lastTitle, size, stepNames } = world.blockBatchNorm2;

  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y) => {
    const mesh = createText(value, { size, color: COLORS.text, weight: 600 });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const title = text("F(x)", TITLE.size, CORRECTION_X, TITLE.y), sumName = text("x + F(x)", STEP.size, 0, STEP.y);

  const tl = createTimeline();

  // 1. Only the result and the title of the scene stay. The result goes to the middle, and gets its name
  const moving = [...dots, lastTitle, size, ...outputs.flatMap(({ tile, result }) => [...tile, result])];
  const kept = new Set([...moving, ...stepNames]);
  for (const root of [lastGroup, world.blockConvolution2.group]) {  // the second one has the left column
    root.traverse((mesh) => { if (mesh.material && !kept.has(mesh)) fade(tl, mesh, 0, 0.4, 0); });
  }
  let at = 0.3;
  for (const { position } of moving) tl.to(position, { x: CORRECTION_X, duration: MOVE_TIME }, at);
  at += MOVE_TIME + 0.1;
  swap(tl, lastTitle, title, at);
  at += 0.9;

  // 2. Input x is still where it was in scene 36. With it, the title of the scene becomes the sum
  const maps = column.flatMap(({ map: { mesh, edge, result }, label }) => [mesh, edge, result, label]);
  for (const mesh of [inputTitle, ...inputDots, ...maps]) fade(tl, mesh, 1, 0.5, at);
  fade(tl, inputSize, 0.5, 0.5, at);
  for (const mesh of stepNames) fade(tl, mesh, 0, 0.2, at);
  fade(tl, sumName, 1, 0.3, at + 0.2);

  world.blockSumInputs = { group, title, size, dots, outputs, stepNames: [sumName] };
  hold(tl, 4);
  return tl;
}
