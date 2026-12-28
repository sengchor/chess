// The stem of the trained network: its 64 filters with 19 x 3 x 3 weights, and what it makes of a position.
// weights/stem.json is written by ml/export_stem.py.
const data = await (await fetch(new URL("../weights/stem.json", import.meta.url))).json();
const [FILTERS, PLANES] = data.shape;

/** weights[k][p * 9 + i]: filter k, input plane p, i from the top left of its 3 x 3 weights. */
const numbers = new Int16Array(Uint8Array.from(atob(data.weights), (letter) => letter.charCodeAt(0)).buffer);
export const stemWeights = Array.from({ length: FILTERS },
  (_, k) => Array.from(numbers.subarray(k * PLANES * 9, (k + 1) * PLANES * 9), (value) => value * data.step));

/**
 * inputs: for each plane 64 numbers from the top left. Returns the 64 maps after each part of the stem,
 * as { convolution, batchNorm, relu }, each one 64 numbers per map.
 */
export function runStem(inputs) {
  const convolution = stemWeights.map((weights) => Array.from({ length: 64 }, (_, square) => {
    const row = Math.floor(square / 8), col = square % 8;
    let sum = 0;
    for (let i = 0; i < 9; i++) {
      const r = row + Math.floor(i / 3) - 1, c = col + (i % 3) - 1;
      if (r < 0 || r > 7 || c < 0 || c > 7) continue;  // the padding is 0
      for (let p = 0; p < PLANES; p++) sum += weights[p * 9 + i] * inputs[p][r * 8 + c];
    }
    return sum;
  }));
  const batchNorm = convolution.map((map, k) => map.map((value) => value * data.factor[k] + data.shift[k]));
  return { convolution, batchNorm, relu: batchNorm.map((map) => map.map((value) => Math.max(value, 0))) };
}
