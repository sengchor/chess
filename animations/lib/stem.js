// The stem of the trained network: its 64 filters with 19 x 3 x 3 weights, and what it makes of a position.
import { loadWeights, rectify, runLayer, unpackLayer } from "./layers.js";

const layer = unpackLayer(await loadWeights("stem"));
/** For createFilters() of lib/tower3d.js. */
export const stemLayer = layer;
export const stemWeights = layer.weights;

/**
 * inputs: for each plane 64 numbers from the top left. Returns the 64 maps after each part of the stem,
 * as { convolution, batchNorm, relu }, each one 64 numbers per map.
 */
export function runStem(inputs) {
  const { convolution, batchNorm } = runLayer(layer, inputs);
  return { convolution, batchNorm, relu: rectify(batchNorm) };
}
