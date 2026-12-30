// The value head of the trained network, and what it makes of a position. It is value_head in ml/model.py.
import { loadWeights, rectify, runLayer, unpackLayer, unpackWeights } from "./layers.js";

const { conv, hidden, output } = await loadWeights("value");
const layer = unpackLayer(conv);

/** The linear layers 512 -> 128 and 128 -> 1. weights[n] are the weights of neuron n, bias[n] is its bias. */
export const [valueHidden, valueOutput] = [hidden, output].map((file) => ({ weights: unpackWeights(file).weights, bias: file.bias }));

/** The 1x1 convolution, for createFilters() of lib/tower3d.js. */
export const valueLayer = layer;

/** The 1x1 convolution, as { convolution, batchNorm, relu }. maps: the 64 maps of the tower. Each step has 8 maps, 64 numbers each. */
export function runValueSteps(maps) {
  const { convolution, batchNorm } = runLayer(layer, maps);
  return { convolution, batchNorm, relu: rectify(batchNorm) };
}
/** The 1x1 convolution with its batch norm and ReLU. Returns the 8 new maps. */
export const runValueConvolution = (maps) => runValueSteps(maps).relu;

const runLinear = ({ weights, bias }, numbers) => weights.map((row, n) => row.reduce((sum, weight, i) => sum + weight * numbers[i], bias[n]));
/** The first linear layer, before its ReLU. numbers: the 512 numbers after the Flatten. Returns 128 numbers. */
export const runValueHidden = (numbers) => runLinear(valueHidden, numbers);
/** The second linear layer, before the tanh. numbers: the 128 numbers after the ReLU. Returns one number. */
export const runValueOutput = (numbers) => runLinear(valueOutput, numbers)[0];
