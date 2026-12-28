// A drawing of a neural network on the flat stage: columns of nodes with a line for each weight.
import * as THREE from "three";
import { createRandom } from "./boxes.js";
import { COLORS } from "./config.js";
import { createFlat, unitPlane } from "./shapes.js";
import { fade } from "./timeline.js";

const NODE = { radius: 0.17, border: 0.035, step: 0.62 };
const LINE = 0.022;  // width
const WEAK = 0.08, STRONG = 0.6;  // how clear a line is, for a small and a large weight
const LAYER_STEP = 0.13;  // seconds from one layer to the next

const disc = new THREE.CircleGeometry(NODE.radius, 32);
const border = new THREE.CircleGeometry(NODE.radius + NODE.border, 32);

/**
 * layers: the number of nodes in each column, from left to right. x and y: the centre.
 * Returns { group, inputs, height, show, hide, forward, learn }. The functions add to a timeline and
 * return the time when they are done. inputs: the places of the first nodes.
 */
export function createNetwork({ layers, x, y, width, seed = 1 }) {
  const random = createRandom(seed);
  const group = new THREE.Group();
  const add = (mesh, place, z) => {
    mesh.position.set(place.x, place.y, z);
    group.add(mesh);
    return mesh;
  };
  const places = layers.map((count, l) => Array.from({ length: count }, (_, n) => ({
    x: x + (l / (layers.length - 1) - 0.5) * width, y: y + ((count - 1) / 2 - n) * NODE.step,
  })));
  /** The lines from each layer to the next one. */
  const lines = places.slice(1).map((to, l) => places[l].flatMap((a) => to.map((b) => {
    const line = add(createFlat(unitPlane, 0xffffff), { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }, 0);
    line.scale.set(Math.hypot(b.x - a.x, b.y - a.y), LINE, 1);
    line.rotation.z = Math.atan2(b.y - a.y, b.x - a.x);
    return line;
  })));
  const nodes = places.map((column) => column.map((place) => ({
    ring: add(createFlat(border, COLORS.mutedText), place, 0.01),
    body: add(createFlat(disc, COLORS.emptySlot), place, 0.02),
    light: add(createFlat(disc, COLORS.highlight), place, 0.03),
  })));
  const newWeight = () => WEAK + (STRONG - WEAK) * random() ** 2;

  return {
    group,
    inputs: places[0],
    height: (Math.max(...layers) - 1) * NODE.step + 2 * NODE.radius,
    show(tl, at) {
      for (const line of lines.flat()) fade(tl, line, newWeight(), 0.4, at);
      for (const { ring, body } of nodes.flat()) for (const mesh of [ring, body]) fade(tl, mesh, 1, 0.4, at);
      return at + 0.4;
    },
    /** The nodes light up, layer after layer. */
    forward(tl, at) {
      nodes.forEach((column, l) => column.forEach(({ light }) => {
        const start = at + l * LAYER_STEP;
        fade(tl, light, 0.35 + 0.65 * random(), 0.1, start);
        fade(tl, light, 0, 0.25, start + 0.2);
      }));
      return at + nodes.length * LAYER_STEP + 0.2;
    },
    /** All weights change a little: from the last layer back to the first one. */
    learn(tl, at) {
      [...lines].reverse().forEach((some, l) => {
        for (const line of some) {
          fade(tl, line, 1, 0.1, at + l * LAYER_STEP);
          fade(tl, line, newWeight(), 0.25, at + l * LAYER_STEP + 0.12);
        }
      });
      return at + lines.length * LAYER_STEP + 0.24;
    },
  };
}
