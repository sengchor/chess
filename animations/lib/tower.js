// The residual tower of the trained network: 6 blocks with 2 convolutions of 64 filters with 64 x 3 x 3 weights,
// and what each block makes of its input. It is ResidualBlock in ml/model.py.
import { loadWeights, rectify, runLayer, unpackLayer } from "./layers.js";

const layers = (await loadWeights("tower")).map(unpackLayer);
/** For each block its two layers, as unpackLayer() returns them. */
export const towerLayers = Array.from({ length: layers.length / 2 }, (_, b) => layers.slice(2 * b, 2 * b + 2));

/**
 * maps: the 64 maps that go into the tower. Returns for each block { x, convolution1, batchNorm1, relu1, convolution2,
 * correction, sum, output }. correction is F(x), sum is x + F(x). Each one has 64 numbers per map.
 */
export function runTower(maps) {
  let x = maps;
  return towerLayers.map(([first, second]) => {
    const one = runLayer(first, x), relu1 = rectify(one.batchNorm);
    const two = runLayer(second, relu1), sum = two.batchNorm.map((map, k) => map.map((value, i) => value + x[k][i]));
    const result = {
      x, convolution1: one.convolution, batchNorm1: one.batchNorm, relu1,
      convolution2: two.convolution, correction: two.batchNorm, sum, output: rectify(sum),
    };
    x = result.output;
    return result;
  });
}
