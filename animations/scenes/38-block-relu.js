// Scene 38: the ReLU after the first batch norm of the residual block. It is calculated as in scene 32: below 0 a number
// becomes 0, and the others stay. The layout is the one of scene 37.
//
// This is F.relu() after conv1 of ResidualBlock in ml/model.py.
//
// Uses:  blockConvolution, blockBatchNorm
// Adds:  blockRelu  { group, outputs, dots, title, size, stepNames }, as blockBatchNorm in scene 37
import { COLORS } from "../lib/config.js";
import { createText, placeText, textWidth } from "../lib/shapes.js";
import { format } from "./36-block-convolution.js";
import { createChannelStep, createSquareText, FORMULA } from "./37-block-batch-norm.js";

/** A ReLU of the block. The options, and what it returns: see createChannelStep() in scene 37. */
export function createReluStep(world, options) {
  return createChannelStep(world, {
    name: "ReLU",
    title: "After ReLU",
    heading: "max(0, n)",
    results: options.last.outputs.map(({ values, colors }) => ({
      values: values.map((value) => Math.max(value, 0)),
      colors: values.map((value, i) => (value > 0 ? colors[i] : 0)),  // as in scene 32
    })),
    createFormula: (group, { y, values }) => {
      const { size, space } = FORMULA;
      const start = createText("max(0,", { size, color: COLORS.text });
      group.add(start);
      const number = createSquareText(group, values.map((value) => `${format(value)})`), y);
      const half = (textWidth(start) + space + number.widest) / 2, x = placeText(start, FORMULA.x - half, y) + space;
      return { half, show: (square) => number.set(square, x), meshes: [start, number.mesh] };
    },
    ...options,
  });
}

export function blockReluScene(world) {
  const { timeline, result } = createReluStep(world, {
    last: world.blockBatchNorm,
    leaving: [world.blockConvolution.group],  // the left column of the last scene
  });
  world.blockRelu = result;
  return timeline;
}
