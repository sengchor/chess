// Scene 60: the first step of the value head: a 1x1 convolution, batch norm and ReLU. It is shown as in scene 51. A 1x1 filter
// looks at one square on all 64 maps of the tower, as in scene 53, but here there are only 8 filters. So the new maps are
// only 8, and they can be larger.
//
// This is conv_bn(c, config.value_channels, 1) and nn.ReLU() in self.value_head of ChessNet in ml/model.py. The numbers are
// those of the trained network for the position of the last scenes (lib/value.js).
//
// Uses:  networkStructure, tower3d
// Adds:  valueConvolution  { group, values, maps, title }, values: the 8 new maps, 64 numbers each. maps: their meshes
//        [{ picture, edge, result }], title: the two texts above them
import { runValueConvolution } from "../lib/value.js";
import { GRID } from "./31-batch-norm.js";
import { showHeadConvolution } from "./51-policy-convolution.js";

/** The 8 maps are as high as the 64 maps together. Both grids and the arrow are in the middle of the stage. */
const INPUT = { ...GRID, x: -2.68 }, ARROW_X = 1.72;
const OUTPUT = { x: 4.4, y: 2.5, columns: 2, stepX: 1.7, stepY: 1.7, size: 1.55, edge: 1.02 };
export const BRIGHTEST = 2.4;  // the same as on the maps of the tower

export function valueConvolutionScene(world) {
  const { tl, ...result } = showHeadConvolution(world, {
    head: world.networkStructure.heads.value, values: runValueConvolution(world.tower3d.output), kernel: 1,
    input: INPUT, output: OUTPUT, arrowX: ARROW_X, brightest: BRIGHTEST, title: "1×1 conv output", size: "8×8×8",
  });
  world.valueConvolution = result;
  return tl;
}
