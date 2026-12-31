// The training of the single neuron with real numbers (scenes 76 to 78): 2 inputs, y = tanh(x1 w1 + x2 w2 + b) and E = (t - y)^2 / 2.
// The numbers at the start are chosen so that each calculation on the screen is also right with its rounded numbers.

export const EXAMPLE = { x: [1, -2], target: 0.5, rate: 0.1, start: { w: [0.3, 0.5], b: 0.1 } };

/** One forward and one backward pass. error: y - t, slope: that of tanh, delta: error x slope, the part that all gradients have. */
function pass({ w, b }) {
  const { x, target } = EXAMPLE, sum = x[0] * w[0] + x[1] * w[1] + b, y = Math.tanh(sum);
  const error = y - target, slope = 1 - y * y, delta = error * slope;
  return { w, b, sum, y, loss: error * error / 2, error, slope, delta, gradients: { w: x.map((value) => delta * value), b: delta } };
}

/** The passes 0, 1, ... `steps`, with an update between them. */
export function train(steps) {
  const passes = [pass(EXAMPLE.start)];
  while (passes.length <= steps) {
    const { w, b, gradients } = passes.at(-1), { rate } = EXAMPLE;
    passes.push(pass({ w: w.map((value, i) => value - rate * gradients.w[i]), b: b - rate * gradients.b }));
  }
  return passes;
}

/** A number with at most 2 decimals: 0.3, −0.54. */
export const short = (value) => String(Number(value.toFixed(2)) || 0).replace("-", "\u2212");
/** The same for the middle of a formula, where a negative number needs brackets. */
export const inside = (value) => (short(value).startsWith("\u2212") ? `(${short(value)})` : short(value));
