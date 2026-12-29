// Scene 43: the last step of the residual block, the ReLU after the sum. It is the same calculation as in scene 38. The
// result is the output of the block, and the input x of the next one.
//
// This is F.relu(x + y) in the last line of ResidualBlock.forward() in ml/model.py.
//
// Uses:  stemOutput, blockBatchNorm2, blockSumInputs, blockSum
// Adds:  blockOutput  { group, outputs, dots, title, size, stepNames }, as blockBatchNorm in scene 37
import { createReluStep } from "./38-block-relu.js";

const PASS_TIME = 4;  // faster than in scene 38, because the calculation is known

export function blockOutputScene(world) {
  const { group: stemGroup, column } = world.stemOutput;
  const { timeline, result } = createReluStep(world, {
    last: world.blockSum,
    // The columns of x and F(x)
    leaving: [stemGroup, ...column.map(({ map }) => map.mesh), world.blockBatchNorm2.group, world.blockSumInputs.group],
    passTime: PASS_TIME,
  });
  world.blockOutput = result;
  return timeline;
}
