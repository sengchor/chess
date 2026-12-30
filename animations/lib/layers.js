// The layers of the trained network, a 3x3 or 1x1 convolution with its batch norm. The files in weights/ are written by
// ml/export_stem.py, ml/export_tower.py, ml/export_policy.py and ml/export_value.py.

/**
 * The weights of a convolution from its file. Returns { numbers, weights }: weights[k] is filter k, numbers has the
 * same weights one after the other, as whole numbers: a weight is number * step.
 */
export function unpackWeights({ shape: [filters, ...shape], step, weights }) {
  const numbers = new Int16Array(Uint8Array.from(atob(weights), (letter) => letter.charCodeAt(0)).buffer), size = shape.reduce((a, b) => a * b);
  return {
    numbers,
    weights: Array.from({ length: filters }, (_, k) => Array.from(numbers.subarray(k * size, (k + 1) * size), (value) => value * step)),
  };
}

/**
 * Read a layer from its file. Returns { numbers, step, weights, factor, shift }:
 * weights[k][p * 9 + i] is filter k, input p, i from the top left of its 3 x 3 weights. A 1x1 filter has weights[k][p]. numbers: see unpackWeights().
 */
export function unpackLayer(file) {
  const { step, factor, shift } = file;
  return { ...unpackWeights(file), step, factor, shift };
}

export const loadWeights = async (name) => (await fetch(new URL(`../weights/${name}.json`, import.meta.url))).json();

/** maps: for each input 64 numbers from the top left. Returns the maps after the convolution and after the batch norm. */
export function runLayer({ weights, factor, shift }, maps) {
  const cells = weights[0].length / maps.length, width = Math.sqrt(cells), half = (width - 1) / 2;
  const convolution = weights.map((filter) => Array.from({ length: 64 }, (_, square) => {
    const row = Math.floor(square / 8), col = square % 8;
    let sum = 0;
    for (let i = 0; i < cells; i++) {
      const r = row + Math.floor(i / width) - half, c = col + (i % width) - half;
      if (r < 0 || r > 7 || c < 0 || c > 7) continue;  // the padding is 0
      for (let p = 0; p < maps.length; p++) sum += filter[p * cells + i] * maps[p][r * 8 + c];
    }
    return sum;
  }));
  return { convolution, batchNorm: convolution.map((map, k) => map.map((value) => value * factor[k] + shift[k])) };
}

export const rectify = (maps) => maps.map((map) => map.map((value) => Math.max(value, 0)));
