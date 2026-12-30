// The linear layers of the value head on the 3D stage: the list of 512 numbers stands upright, the 128 neurons lie across, and
// fine threads go between them, one for each weight. As in lib/tower3d.js, the graphics card finds the place of each part, so
// a timeline only moves the few values in `state`.
import * as THREE from "three";
import { createRandom } from "./boxes.js";
import { FULL } from "./linear.js";
import { signColor, strengthOf } from "./numbers3d.js";
import { createBalls, createMaterial, createValues, NOWHERE, VALUE_MAPS } from "./tower3d.js";

const LIST = { count: 512, height: 24, size: 0.75 };  // size: of the balls, compared with those of the maps
const ROW = { count: 128, width: 22, size: 1.8 };
const STEPS = 28;  // parts of a thread
const float = (value) => value.toFixed(5);

/** The place of number i of the list, and of neuron n of the row. */
export const listAt = (i) => ({ y: ((LIST.count - 1) / 2 - i) * LIST.height / LIST.count, z: 0 });
export const rowAt = (n) => ({ y: 0, z: (n - (ROW.count - 1) / 2) * ROW.width / ROW.count });
/** Where the only neuron of the last layer is. */
export const CENTER = { y: 0, z: 0 };

/**
 * The numbers of the 8 maps at `from`, which fly into the list at x, one map after the other. Returns { mesh, state }.
 * state: flatten, from 0 to 1. pulse: the x that lights up.
 */
export function createList(maps, { from, x, full }) {
  return createBalls([{ maps, full }], { startX: x, flatten: 0, pulse: NOWHERE }, `
    uniform float flatten;
    void main() {
      int k = gl_VertexID / 64, i = gl_VertexID % 64, index = k * 64 + (7 - i / 8) * 8 + i % 8;  // the maps start at a8, the list at a1
      float t = part(flatten, 0.6 * float(index) / 511.0, 0.4);
      vec3 place = mix(vec3(${float(from)}, neuronAt(gl_VertexID)), vec3(startX, (255.5 - float(index)) * ${float(LIST.height / LIST.count)}, 0.0), t);
      float glow = pulseAt(place.x, 3.0), size = t > 0.0 ? radius(stages.x) * mix(1.0, ${float(LIST.size)}, t) : 0.0;
      draw(place, size * (1.0 + 0.35 * glow), colorOf(stages.x) * (1.0 + 0.5 * glow));
    }
  `, VALUE_MAPS);
}

const flatLayout = (count) => ({ count, shader: "vec2 tileOf(int k) { return vec2(0.0); }" });

/**
 * The 128 neurons at x. sums: their numbers before ReLU. Returns { mesh, state }. state: appear, from 0 to 1 they come, still without
 * numbers. done: from 0 to 128, how many have their number. relu: from 0 to 1, a wave that makes the numbers below 0 to 0.
 */
export function createRow(sums, { x, full }) {
  const halves = (values) => [values.slice(0, 64), values.slice(64)];
  const stages = [sums, sums.map((value) => Math.max(value, 0))].map((values) => ({ maps: halves(values), full }));
  return createBalls(stages, { startX: x, appear: 0, done: 0, relu: 0, pulse: NOWHERE }, `
    uniform float appear, done, relu;
    void main() {
      float n = float(gl_VertexID), along = n / 127.0, ready = part(done, n, 1.0), after = part(relu, 0.7 * along, 0.3);
      float value = mix(mix(0.0, stages.x, ready), stages.y, after);
      vec3 color = mix(colorOf(0.0), colorOf(value), ready);
      float glow = pulseAt(startX, 3.0), size = radius(value) * ${float(ROW.size)} * part(appear, 0.7 * along, 0.3) * (1.0 + 0.5 * sin(PI * ready) + 0.5 * sin(PI * after));
      draw(vec3(startX, 0.0, (n - 63.5) * ${float(ROW.width / ROW.count)}), size * (1.0 + 0.35 * glow), color * (1.0 + 0.5 * glow));
    }
  `, flatLayout(2));
}

/** The only neuron of the last layer, at x. value: its number, from -1 to 1. Returns { mesh, state }. state: appear, and done, from 0 to 1 it has its number. */
export function createNeuron(value, { x, size }) {
  const numbers = [value, ...new Array(63).fill(0)];
  return createBalls([{ maps: [numbers], full: 1 }], { startX: x, appear: 0, done: 0, pulse: NOWHERE }, `
    uniform float appear, done;
    void main() {
      float glow = pulseAt(startX, 3.0);
      vec3 color = mix(colorOf(0.0), colorOf(stages.x), done);
      draw(vec3(startX, 0.0, 0.0), gl_VertexID == 0 ? ${float(size)} * appear * (1.0 + 0.4 * sin(PI * done) + 0.25 * glow) : 0.0, color * (1.0 + 0.4 * glow));
    }
  `, flatLayout(1));
}

/**
 * Fine threads from x to x + length, each one is a weight. Returns { mesh, set(i, { from, to, weight, power, tint }), update(), state }. from, to: { y, z }. tint: if the sign of the weight does not give the colour.
 * full: the weight with the strongest thread. power: from 0 to 1, the number that goes along it. state: reach, from 0 to 1 how far they are. opacity. flow: how often the lights
 * went along the threads. spread: 0, all lights go together, 1, they go at different times.
 */
export function createThreads(group, { x, length, count, full }) {
  const geometry = new THREE.InstancedBufferGeometry(), random = createRandom(11);
  const steps = Array.from({ length: STEPS }, (_, n) => [n / STEPS, 0, 0, (n + 1) / STEPS, 0, 0]).flat();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(steps, 3));
  const [ends, tints, looks] = [4, 3, 3].map((size) => new THREE.InstancedBufferAttribute(new Float32Array(count * size), size));
  geometry.setAttribute("ends", ends);
  geometry.setAttribute("tint", tints);
  geometry.setAttribute("look", looks);  // strength, power and delay
  geometry.instanceCount = count;

  const names = { reach: 0, opacity: 0, flow: 0, spread: 0 };
  const material = createMaterial({ startX: x, span: length, pulse: NOWHERE, ...names }, `
    attribute vec4 ends;
    attribute vec3 tint, look;
    uniform float span;
    varying float vT;
    varying vec3 vTint, vLook;
    void main() {
      vT = position.x;
      vTint = tint;
      vLook = look;
      // It starts and ends level, like silk
      vec4 mvPosition = modelViewMatrix * vec4(startX + span * vT, mix(ends.xy, ends.zw, smoothstep(0.0, 1.0, vT)), 1.0);
      gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }
  `, `
    uniform float reach, opacity, flow, spread;
    varying float vT;
    varying vec3 vTint, vLook;
    void main() {
      if (vT > reach) discard;
      float place = fract(flow + vLook.z * spread), far = (vT - place) / 0.05;
      float light = exp(-far * far) * vLook.y * min(sin(PI * place) * 4.0, 1.0);
      gl_FragColor = vec4(mix(vTint, vec3(1.0, 0.95, 0.7), 0.6 * light), (0.02 + 0.42 * vLook.x + 0.8 * light) * opacity);
      #include <colorspace_fragment>
      #include <fog_fragment>
    }
  `, { transparent: true, depthWrite: false });
  const mesh = new THREE.LineSegments(geometry, material);
  mesh.frustumCulled = false;
  group.add(mesh);
  for (let i = 0; i < count; i++) looks.setZ(i, random());
  return {
    mesh, state: createValues(material, Object.keys(names)),
    set(i, { from, to, weight, power, tint = signColor(weight) }) {
      const { r, g, b } = tint;
      ends.setXYZW(i, from.y, from.z, to.y, to.z);
      tints.setXYZ(i, r, g, b);
      looks.setX(i, strengthOf(weight, full));
      looks.setY(i, power);
    },
    update() { ends.needsUpdate = tints.needsUpdate = looks.needsUpdate = true; },
  };
}

/** The threads of one neuron after the other, from the list to the row. state has also: neuron, from 0 to 127, with a fraction between two neurons. */
export function createFan3d(group, { x, length, numbers, brightest, weights }) {
  const threads = createThreads(group, { x, length, count: numbers.length, full: FULL.weight }), { lerp } = THREE.MathUtils;
  const power = numbers.map((value) => Math.min(value / brightest, 1));
  let current = 0;
  const draw = () => {
    const first = Math.floor(current), second = Math.min(first + 1, weights.length - 1), way = current - first;
    const to = { y: 0, z: lerp(rowAt(first).z, rowAt(second).z, way) };
    numbers.forEach((_, i) => threads.set(i, { from: listAt(i), to, weight: lerp(weights[first][i], weights[second][i], way), power: power[i] }));
    threads.update();
  };
  draw();
  Object.defineProperty(threads.state, "neuron", { get: () => current, set: (value) => { current = value; draw(); } });
  return threads;
}
