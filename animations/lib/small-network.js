// The training of the small deep network with real numbers (scenes 83 to 85): 2 inputs, 2 hidden layers with 3 neurons and ReLU, 1 output with tanh.
// The numbers at the start are chosen so that each calculation on the screen is also right with its rounded numbers.
import { EXAMPLE } from "./neuron.js";

/** The first layer first. w: one row for each neuron, with a weight for each number that comes to it. */
const START = [
  { w: [[0.6, 0.1], [0.7, -0.5], [0.4, 0.5]], b: [0.3, -0.2, -0.2] },
  { w: [[0.2, 0.7, 0.5], [0.3, 0.5, 0.2], [0.5, 0.5, 0.2]], b: [0.1, 0.2, 0.3] },
  { w: [[-0.6, 0.4, -0.4]], b: [0.1] },
];

/** One forward and one backward pass. Returns { layers, y, loss }, a layer is { w, b, inputs, sums, outputs, slopes, errors }. */
function pass(weights) {
  let inputs = EXAMPLE.x;
  const layers = weights.map(({ w, b }, l) => {
    const last = l === weights.length - 1, sums = w.map((row, i) => row.reduce((sum, value, j) => sum + value * inputs[j], b[i]));
    const outputs = sums.map((sum) => (last ? Math.tanh(sum) : Math.max(sum, 0))), slopes = sums.map((sum, i) => (last ? 1 - outputs[i] ** 2 : Number(sum > 0)));
    const layer = { w, b, inputs, sums, outputs, slopes };
    inputs = outputs;
    return layer;
  });
  const [y] = layers.at(-1).outputs, difference = y - EXAMPLE.target;
  for (let l = layers.length - 1; l >= 0; l--) {
    const next = layers[l + 1];
    layers[l].errors = layers[l].slopes.map((slope, i) => slope * (next ? next.errors.reduce((sum, error, k) => sum + error * next.w[k][i], 0) : difference));
  }
  return { layers, y, difference, loss: difference ** 2 / 2 };
}

/** The passes 0, 1, ... `steps`, with an update between them. */
export function trainNetwork(steps) {
  const passes = [pass(START)], { rate } = EXAMPLE;
  while (passes.length <= steps) {
    passes.push(pass(passes.at(-1).layers.map(({ w, b, inputs, errors }) => ({
      w: w.map((row, i) => row.map((value, j) => value - rate * errors[i] * inputs[j])), b: b.map((value, i) => value - rate * errors[i]),
    }))));
  }
  return passes;
}
