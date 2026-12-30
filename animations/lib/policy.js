// The policy head of the trained network, and what it makes of a position. It is policy_head in ml/model.py.
import { loadWeights, rectify, runLayer, unpackLayer, unpackWeights } from "./layers.js";

const { conv, output } = await loadWeights("policy");
const layer = unpackLayer(conv), outputLayer = { ...unpackWeights(output), step: output.step }, { bias } = output;
/** The two convolutions, for createFilters() of lib/tower3d.js. */
export const policyLayers = [layer, outputLayer];

/** The 73 filters of the 1x1 convolution. Each one has a weight for each of the 64 maps. */
export const { weights: policyFilters } = outputLayer;

/** The 3x3 convolution, as { convolution, batchNorm, relu }. maps: as in runPolicyConvolution(). */
export function runPolicySteps(maps) {
  const { convolution, batchNorm } = runLayer(layer, maps);
  return { convolution, batchNorm, relu: rectify(batchNorm) };
}

/** The 3x3 convolution with its batch norm and ReLU. maps: the 64 maps of the tower. Returns 64 new maps, 64 numbers each. */
export const runPolicyConvolution = (maps) => runPolicySteps(maps).relu;

/** The 1x1 convolution. maps: the 64 maps of the 3x3 convolution. Returns the 73 planes, 64 numbers each: the scores of the moves. */
export const runPolicyOutput = (maps) => policyFilters.map((filter, k) => (
  maps[0].map((_, square) => filter.reduce((sum, weight, p) => sum + weight * maps[p][square], bias[k]))));
