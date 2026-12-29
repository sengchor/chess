// Scene 40: the batch norm after the second convolution of the residual block, the last step of F(x). It is the same
// calculation as in scene 37, but each channel has a new mean and a new standard deviation.
// The real network also has a learned scale here, which starts at 0 (scene 34). It is not part of the calculation.
//
// This is the batch norm in conv2 of ResidualBlock in ml/model.py, in training, without the learned scale and shift.
//
// Uses:  blockRelu, blockConvolution2
// Adds:  blockBatchNorm2  { group, outputs, dots, title, size, stepNames }, as blockBatchNorm in scene 37
import { createBatchNormStep } from "./37-block-batch-norm.js";

/** Mean and standard deviation of the channels 0, 1 and 63, measured with the filters of scene 39 as in scene 37. */
const STATS = [[3.2, 4.1], [2.7, 4.0], [3.2, 3.9]];
const PASS_TIME = 4;  // faster than in scene 37, because the calculation is known

export function blockBatchNorm2Scene(world) {
  const { timeline, result } = createBatchNormStep(world, {
    last: world.blockConvolution2,
    leaving: [world.blockRelu.group],  // the left column of the last scene
    stats: STATS,
    passTime: PASS_TIME,
    titleEnd: "= F(x)",  // these five steps are the F(x) of scene 34
  });
  world.blockBatchNorm2 = result;
  return timeline;
}
