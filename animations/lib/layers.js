// The layers of the trained network, a 3x3 convolution with its batch norm. The files in weights/ are written by
// ml/export_stem.py and ml/export_tower.py.

/**
 * Read a layer from its file. Returns { numbers, step, weights, factor, shift }:
 * weights[k][p * 9 + i] is filter k, input p, i from the top left of its 3 x 3 weights. numbers has the same
 * weights one after the other, as whole numbers: a weight is number * step.
 */
export function unpackLayer({ shape: [filters, inputs], step, weights, factor, shift }) {
  const numbers = new Int16Array(Uint8Array.from(atob(weights), (letter) => letter.charCodeAt(0)).buffer), size = inputs * 9;
  return {
    numbers, step, factor, shift,
    weights: Array.from({ length: filters }, (_, k) => Array.from(numbers.subarray(k * size, (k + 1) * size), (value) => value * step)),
  };
}

export const loadWeights = async (name) => (await fetch(new URL(`../weights/${name}.json`, import.meta.url))).json();

/** maps: for each input 64 numbers from the top left. Returns the maps after the convolution and after the batch norm. */
export function runLayer({ weights, factor, shift }, maps) {
  const convolution = weights.map((filter) => Array.from({ length: 64 }, (_, square) => {
    const row = Math.floor(square / 8), col = square % 8;
    let sum = 0;
    for (let i = 0; i < 9; i++) {
      const r = row + Math.floor(i / 3) - 1, c = col + (i % 3) - 1;
      if (r < 0 || r > 7 || c < 0 || c > 7) continue;  // the padding is 0
      for (let p = 0; p < maps.length; p++) sum += filter[p * 9 + i] * maps[p][r * 8 + c];
    }
    return sum;
  }));
  return { convolution, batchNorm: convolution.map((map, k) => map.map((value) => value * factor[k] + shift[k])) };
}

export const rectify = (maps) => maps.map((map) => map.map((value) => Math.max(value, 0)));
