// Scene 39: the second 3x3 convolution of the residual block, again 64 -> 64 channels. It is the same calculation as in
// scene 36, but its input is the result of the first ReLU, and it has its own filters. After it there is no ReLU
// before the sum x + F(x), so the correction can also be negative.
//
// This is conv2 of ResidualBlock in ml/model.py. The kernels are simple examples, not from the trained network.
//
// Uses:  batchNorm, blockBatchNorm, blockRelu
// Adds:  blockConvolution2  { group, outputs, dots, title, size, stepNames, inputs }, as blockConvolution in scene 36.
//        inputs: the numbers of all 64 channels before it
import { hold } from "../lib/timeline.js";
import { convolve, createConvolution, createKernels, stemChannels } from "./36-block-convolution.js";
import { startNextStep } from "./37-block-batch-norm.js";

/** Kernels for the channels that are shown, and seeds for the others, as in scene 36. One entry for each of the filters 0, 1 and 63. */
const SHOWN_KERNELS = [
  ["010111010", "100010001", "000111000"],
  ["001010100", "010010010", "110000011"],
  ["101000101", "000010000", "010111010"],
];
const SEEDS = [2264, 1697, 3687];

/**
 * The sums need all 64 channels, also those that are not shown. In the first convolution, the filter of a hidden
 * channel has its number as the seed. HIDDEN_STATS: mean and standard deviation of the channels 2 to 62, measured on
 * the batch of scene 31 as STATS in scene 37, so new filters need new numbers.
 */
const HIDDEN_STATS = [
  [1.1, 2.7], [0.3, 4.8], [2.4, 6.2], [2.2, 5.6], [2.4, 3.4], [0.4, 1.8], [1.9, 4.8], [-1.3, 4.0],
  [-3.1, 5.5], [3.9, 6.8], [1.4, 3.2], [-0.7, 3.1], [2.0, 4.1], [-3.9, 6.9], [-1.0, 2.8], [-1.0, 2.8],
  [-2.1, 4.6], [2.6, 4.4], [0.1, 3.6], [-1.3, 4.8], [-0.9, 5.8], [-1.4, 3.9], [5.6, 7.6], [0.5, 3.1],
  [6.2, 9.3], [0.0, 2.8], [-2.9, 6.4], [-1.4, 3.2], [-4.0, 7.1], [2.1, 5.2], [-2.7, 6.8], [3.2, 6.6],
  [1.8, 3.6], [-4.9, 10.1], [-1.8, 4.8], [1.7, 3.4], [-0.3, 4.3], [-2.1, 3.6], [1.3, 4.7], [-0.5, 2.6],
  [-0.3, 2.7], [-1.4, 4.1], [2.2, 3.4], [5.9, 11.0], [0.3, 3.8], [1.7, 6.2], [-2.7, 5.6], [0.5, 3.7],
  [4.3, 8.4], [-1.6, 3.4], [3.5, 7.2], [-0.8, 3.9], [0.3, 3.0], [-1.2, 5.6], [-2.5, 3.3], [3.2, 8.6],
  [2.6, 3.4], [0.6, 2.3], [0.2, 3.3], [-0.4, 2.0], [-1.4, 2.4],
];

const PASS_TIMES = [3, 1.6, 1];  // faster than in scene 36, because the calculation is known

/** All 64 channels after the first convolution, batch norm and ReLU. shown: those on screen { channel, values }. */
function allChannels(world, shown) {
  const inputs = stemChannels(world), channels = [];
  HIDDEN_STATS.forEach(([mean, std], i) => {
    const channel = i + 2;
    channels[channel] = convolve(inputs, createKernels(channel)).map((value) => Math.max((value - mean) / std, 0));
  });
  for (const { channel, values } of shown) channels[channel] = values;
  return channels;
}

export function blockConvolution2Scene(world) {
  const last = world.blockRelu;
  const { tl, at, group, stepNames } = startNextStep(world, {
    last,
    leaving: [world.blockBatchNorm.group],  // the left column of the last scene
    name: "Conv 3×3",
  });
  const inputs = allChannels(world, last.outputs);
  const { play, result } = createConvolution(group, {
    column: last.outputs, inputs, shownKernels: SHOWN_KERNELS, seeds: SEEDS, passTimes: PASS_TIMES,
  });
  play(tl, at);

  world.blockConvolution2 = { group, ...result, stepNames, inputs };
  hold(tl, 4);
  return tl;
}
