// Draws the layers of the residual tower and of the two heads on the 3D stage: the weights of a convolution as filters
// of cubes, a wall of balls for the neurons, and fine wires for the skip connections. The graphics card finds the place, the size and the colour
// of each part from its number, so a timeline only moves the few values in `state`.
//
// All layers face to the left (-x) and are SIZE wide and high. Their group can be moved and made larger, x and `pulse` are measured in the group.
import * as THREE from "three";
import { createRandom } from "./boxes.js";
import { COLOR, NEURON, strengthOf } from "./numbers3d.js";

export const TILE = 3.1;  // from one map to the next, in 8 rows and 8 columns
export const CELL = 0.34;  // from one neuron to the next
export const SIZE = 8 * TILE;
/** The cubes of a filter. step: from one to the next in the 3 x 3 weights. depth: from one of the 64 inputs to the next. */
const CUBE = { min: 0.03, max: 0.3, full: 0.6, step: 0.34, depth: 0.095 };
export const FILTER_LENGTH = 63 * CUBE.depth;
/** Channel 52 is in the middle and changes its place with channel 28, as in scene 33. */
const MOVED = [28, 52];

export const placeOf = (k) => (k === MOVED[0] ? MOVED[1] : k === MOVED[1] ? MOVED[0] : k);
/** The middle of filter or map k. */
export const tileAt = (k) => ({ y: (3.5 - Math.floor(placeOf(k) / 8)) * TILE, z: (placeOf(k) % 8 - 3.5) * TILE });

const number = (value) => (Number.isInteger(value) ? `${value}.0` : `${value}`);
/**
 * How the maps of a layer are arranged: count, tileAt(k) for the middle of map k, the same for the shader, and span, how
 * far a wave from the left top goes.
 */
export const MAPS = { count: 64, tileAt, span: 10.5, shader: `vec2 tileOf(int k) { return grid(placeOf(k)) * ${number(TILE)}; }` };
/** The 73 planes of the policy head: 64 like a board, a1 at the left bottom, and below them 9 for the underpromotions. */
const UNDER_ROW = -4.75;
export const PLANES = {
  count: 73, span: 11.7,
  tileAt: (k) => (k < 64 ? { y: (Math.floor(k / 8) - 3.5) * TILE, z: (k % 8 - 3.5) * TILE } : { y: UNDER_ROW * TILE, z: (k - 68) * TILE }),
  shader: `vec2 tileOf(int k) {
    return (k < 64 ? vec2(float(k / 8) - 3.5, float(k % 8) - 3.5) : vec2(${number(UNDER_ROW)}, float(k) - 68.0)) * ${number(TILE)};
  }`,
};

/** The 8 maps of the value head, 2 in each of the 4 rows as in scene 60. */
export const VALUE_MAPS = {
  count: 8, span: 7,
  tileAt: (k) => ({ y: (1.5 - Math.floor(k / 2)) * TILE, z: (k % 2 - 0.5) * TILE }),
  shader: `vec2 tileOf(int k) { return vec2(1.5 - float(k / 2), float(k % 2) - 0.5) * ${number(TILE)}; }`,
};

/** The place of a neuron of map k. wide: how much wider than normal the map is. */
export const neuronAt = (k, row, col, wide = 1, layout = MAPS) => {
  const { y, z } = layout.tileAt(k);
  return { y: y + (3.5 - row) * CELL * wide, z: z + (col - 3.5) * CELL * wide };
};
/** The cube of a weight: filter k, input p, and i from the top left of the 3 x 3 weights, 4 for a 1 x 1 filter. x: from the first input. */
export const weightAt = (k, p, i, wide = 1, layout = MAPS) => {
  const { y, z } = layout.tileAt(k);
  return { x: p * CUBE.depth, y: y + (1 - Math.floor(i / 3)) * CUBE.step * wide, z: z + (i % 3 - 1) * CUBE.step * wide };
};

const vector = ({ r, g, b }) => `vec3(${r}, ${g}, ${b})`;

const COMMON = `
  #include <common>
  #include <fog_pars_vertex>
  uniform float startX, pulse;
  float part(float value, float start, float size) { return smoothstep(0.0, 1.0, (value - start) / size); }
  /** The numbers that go through the network light up. */
  float pulseAt(float x, float width) { float d = (x - pulse) / width; return exp(-d * d); }
  int placeOf(int k) { return k == ${MOVED[0]} ? ${MOVED[1]} : k == ${MOVED[1]} ? ${MOVED[0]} : k; }
  /** y and z in a grid of 8 rows and 8 columns. */
  vec2 grid(int n) { return vec2(3.5 - float(n / 8), float(n % 8) - 3.5); }
  /** A number is grey near 0. */
  vec3 colorOf(float value) {
    return mix(${vector(COLOR.zero)}, value < 0.0 ? ${vector(COLOR.negative)} : ${vector(COLOR.positive)}, min(0.15 + abs(value) * 1.3, 1.0));
  }
`;
const FRAGMENT = `
  #include <common>
  #include <fog_pars_fragment>
`;
export const createMaterial = (values, vertexShader, fragmentShader, options) => new THREE.ShaderMaterial({
  uniforms: { ...THREE.UniformsUtils.clone(THREE.UniformsLib.fog), ...Object.fromEntries(Object.entries(values).map(([name, value]) => [name, { value }])) },
  vertexShader: COMMON + vertexShader, fragmentShader: FRAGMENT + fragmentShader, fog: true, ...options,
});
/** The values of a material, as an object that a timeline can move. */
export function createValues({ uniforms }, names) {
  const state = {};
  for (const name of names) Object.defineProperty(state, name, { get: () => uniforms[name].value, set: (value) => { uniforms[name].value = value; } });
  return state;
}
export const NOWHERE = -1000;  // for `pulse`
const signed = (value, full) => Math.sign(value) * strengthOf(value, full);

/** Three sides of a cube are enough: the shader turns them to the camera. */
const cube = { position: [], normal: [] };
for (let axis = 0; axis < 3; axis++) {
  for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) {
    const corner = [a / 2, b / 2];
    corner.splice(axis, 0, 0.5);
    cube.position.push(...corner);
    cube.normal.push(...[0, 1, 2].map((i) => (i === axis ? 1 : 0)));
  }
}

/**
 * The weights of a layer of unpackLayer() as filters of 64 x 3 x 3 cubes, or 64 x 1 x 1 with kernel = 1, each one in front
 * of its map. x: where the weights of the first input are. thick: how much thicker than normal the cubes are. inputs: how many maps go in, depth: from one of them to the next. hero: the filter that works alone at first, heroWidth times wider. Returns
 * { mesh, state }. state: hero and all, from 0 to 1 the cubes appear. wide: from 1 to 0 the hero gets as small as the
 * others. pulse: the x that lights up.
 */
export function createFilters({ numbers, step }, { x, hero = -1, heroWidth = 1, kernel = 3, thick = 1, layout = MAPS, inputs = 64, depth = CUBE.depth }) {
  const cells = kernel * kernel, middle = (kernel - 1) / 2;
  const geometry = new THREE.InstancedBufferGeometry();
  for (const name of ["position", "normal"]) geometry.setAttribute(name, new THREE.Float32BufferAttribute(cube[name], 3));
  geometry.setAttribute("weight", new THREE.InstancedBufferAttribute(numbers, 1, true));  // from -1 to 1
  geometry.instanceCount = numbers.length;

  const names = { hero: 0, all: 0, wide: 1, pulse: NOWHERE };
  const material = createMaterial({ startX: x, scale: step * 32767 / CUBE.full, ...names }, `
    attribute float weight;
    uniform float scale, hero, all, wide;
    varying vec3 vColor, vNormal;
    ${layout.shader}
    float random(float n) { return fract(sin(n * 12.9898) * 43758.5453); }

    void main() {
      int k = gl_InstanceID / ${inputs * cells}, channel = gl_InstanceID % ${inputs * cells} / ${cells}, i = gl_InstanceID % ${cells};
      float value = sign(weight) * pow(min(abs(weight) * scale, 1.0), 0.7), along = float(channel) / ${number(inputs - 1)};
      bool isHero = k == ${hero};
      float width = isHero ? mix(1.0, ${number(heroWidth)}, wide) : 1.0;
      // The hero grows from the first to the last input, the others come at different times
      float shown = part(all, 0.35 * random(float(k)) + 0.35 * along, 0.3);
      if (isHero) shown = max(shown, part(hero, 0.75 * along, 0.25));

      vec2 small = vec2(${number(middle)} - float(i / ${kernel}), float(i % ${kernel}) - ${number(middle)});
      vec3 center = vec3(startX + float(channel) * ${number(depth)}, tileOf(k) + small * ${number(CUBE.step)} * width);

      float glow = pulseAt(center.x, 1.6);
      float size = mix(${number(CUBE.min)}, ${number(CUBE.max)}, abs(value)) * (1.0 + 0.3 * glow) * shown;
      float side = size * ${number(thick)} * mix(1.0, 2.2, (width - 1.0) / 2.2);
      vec3 cubeSize = vec3(min(size, ${number(depth * 0.8)}), side, side);
      vec3 turned = sign(cameraPosition - (modelMatrix * vec4(center, 1.0)).xyz);
      vNormal = normal * turned;
      vColor = colorOf(value) * (1.0 + 0.6 * glow);
      vec4 mvPosition = modelViewMatrix * vec4(center + position * turned * cubeSize, 1.0);
      gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }
  `, `
    varying vec3 vColor, vNormal;
    void main() {
      // The left side and the front are bright, the top is a little darker
      vec3 light = abs(normalize(vNormal));
      gl_FragColor = vec4(vColor * dot(light, vec3(0.75, 0.62, 0.95)), 1.0);
      #include <colorspace_fragment>
      #include <fog_fragment>
    }
  `, { side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return { mesh, state: createValues(material, Object.keys(names)) };
}

// The balls. The light comes from the left top, in front
const BALLS = `
  attribute vec4 stages;
  uniform float viewHeight;
  varying vec3 vColor;
  varying float vAlpha;
  vec2 neuronAt(int n) { return tileOf(n / 64) + grid(n % 64) * ${number(CELL)}; }
  float radius(float value) { return mix(${number(NEURON.min)}, ${number(NEURON.max)}, abs(value)); }
  void draw(vec3 center, float radius, vec3 color) {
    vec4 mvPosition = modelViewMatrix * vec4(center, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    float size = 2.0 * radius * length(modelMatrix[0].xyz) * projectionMatrix[1][1] * viewHeight * 0.5 / -mvPosition.z;
    gl_PointSize = max(size, 1.6);
    vAlpha = min(size / 1.6, 1.0);  // smaller than a pixel
    vColor = color;
    if (radius <= 0.0) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    #include <fog_vertex>
  }
`;
/**
 * Points that are painted like balls, 64 for each map. stages: up to 4 numbers for each one, as in createWall(). values: the
 * uniforms, vertex: the shader that calls draw() for each ball.
 */
export function createBalls(stages, values, vertex, layout = MAPS) {
  const count = layout.count * 64, numbers = new Float32Array(count * 4);
  for (let s = 0; s < 4; s++) {
    const { maps, full } = stages[Math.min(s, stages.length - 1)];
    maps.forEach((map, k) => map.forEach((value, i) => { numbers[(k * 64 + i) * 4 + s] = signed(value, full); }));
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));  // the shader finds the place
  geometry.setAttribute("stages", new THREE.BufferAttribute(numbers, 4));
  const material = createMaterial({ viewHeight: 1, ...values }, layout.shader + BALLS + vertex, `
    varying vec3 vColor;
    varying float vAlpha;
    void main() {
      vec2 place = vec2(2.0, -2.0) * (gl_PointCoord - 0.5);
      float r = length(place), edge = fwidth(r);
      float alpha = vAlpha * (1.0 - smoothstep(1.0 - edge, 1.0, r));
      if (alpha < 0.05) discard;
      vec3 normal = vec3(place, sqrt(max(1.0 - r * r, 0.0)));
      float light = 0.62 + 0.6 * max(dot(normal, normalize(vec3(-0.35, 0.5, 0.8))), 0.0);
      gl_FragColor = vec4(vColor * light, alpha);
      #include <colorspace_fragment>
      #include <fog_fragment>
    }
  `, { alphaToCoverage: true });
  const mesh = new THREE.Points(geometry, material), size = new THREE.Vector2();
  mesh.frustumCulled = false;
  mesh.onBeforeRender = (renderer) => { material.uniforms.viewHeight.value = renderer.getDrawingBufferSize(size).y; };
  return { mesh, state: createValues(material, Object.keys(values).filter((name) => name !== "startX")) };
}

/** The upper rows leave first. A number needs TRAVEL of the time, y is that of its neuron. */
const TRAVEL = 0.6;
const DELAY = `float delayOf(float y) { return ${number(0.95 - TRAVEL)} * (0.5 - y / ${number(SIZE)}); }`;

/**
 * A wall of maps with 64 neurons. stages: up to 4 steps of the same neurons, as [{ maps, full }], full: the number
 * with the largest ball. Returns { mesh, state }. state: appear, from 0 to 1 the wall comes, still without numbers.
 * done: from 0 to 64, the squares that have the number of the first step. step1, step2, step3: from 0 to 1, a wave that
 * changes the numbers to the next step. heroAppear, first: from 0 to 1, map `hero` and its neuron `square` come before
 * the others. wide: from 1 to 0 the map gets as small as the others, at first it is heroWidth times wider.
 * arrive: as `flow` in createFlight(), the numbers of the first step come from there. pulse: the x that lights up.
 */
export function createWall(stages, { x, hero = -1, heroWidth = 1, square = 0, layout = MAPS }) {
  const names = { appear: 0, heroAppear: 0, done: 0, first: 0, wide: 1, step1: 0, step2: 0, step3: 0, arrive: 0, pulse: NOWHERE };
  return createBalls(stages, { startX: x, ...names }, `
    uniform float appear, heroAppear, done, first, wide, step1, step2, step3, arrive;
    ${DELAY}
    void change(inout float size, inout vec3 color, float value, float t) {
      size = mix(size, radius(value), t) * (1.0 + 0.5 * sin(PI * t));
      color = mix(color, colorOf(value), t);
    }
    void main() {
      int k = gl_VertexID / 64, i = gl_VertexID % 64;
      vec2 tile = tileOf(k), place = vec2(3.5, 3.5) + vec2(-tile.x, tile.y) / ${number(TILE)};  // row and column
      float wait = 0.7 * (place.y + place.x / 2.0) / ${number(layout.span)};  // a wave from the left top
      bool isHero = k == ${hero};
      float width = isHero ? mix(1.0, ${number(heroWidth)}, wide) : 1.0, there = part(appear, wait, 0.3);
      if (isHero) there = max(there, heroAppear);
      vec2 yz = tile + grid(i) * ${number(CELL)} * width;
      float filled = max(part(done, float(i), 1.0), part(arrive, delayOf(yz.x) + ${number(TRAVEL)}, 0.05));
      if (isHero && i == ${square}) filled = max(filled, first);

      float size = ${number(NEURON.min)};
      vec3 color = ${vector(COLOR.zero)};
      change(size, color, stages.x, filled);
      change(size, color, stages.y, part(step1, wait, 0.3));
      change(size, color, stages.z, part(step2, wait, 0.3));
      change(size, color, stages.w, part(step3, wait, 0.3));
      float glow = pulseAt(startX, 3.0);
      draw(vec3(startX, yz), size * there * width * (1.0 + 0.35 * glow), color * (1.0 + 0.5 * glow));
    }
  `, layout);
}

/** The way of a skip connection: up, over the block and down again. */
const WAY = `
  vec3 wayOf(float t, vec2 yz) {
    float high = ${number(SIZE * 0.655)} + yz.x * 0.16;
    float up = smoothstep(0.0, 0.25, t) * (1.0 - smoothstep(0.75, 1.0, t));
    return vec3(startX + reach * t, mix(yz.x, high, up), yz.y);
  }
`;

/**
 * The numbers of a wall at x fly to the wall `length` further. over: on the way of the skip connection, or straight ahead.
 * Both arrive at the same time. Returns { mesh, state }. state: flow, from 0 to 1. scale, light: how large and how bright
 * the numbers are, 1 as on the walls.
 */
export function createFlight(stage, { x, length, over, time = 1 }) {
  return createBalls([stage], { startX: x, reach: length, flow: 0, scale: 1, light: 1, pulse: NOWHERE }, `
    uniform float reach, flow, scale, light;
    ${DELAY}
    ${WAY}
    void main() {
      vec2 yz = neuronAt(gl_VertexID);
      float t = 1.0 - (delayOf(yz.x) + ${number(TRAVEL)} - flow) / ${number(TRAVEL * time)};
      // A number that is almost 0 changes nothing, so it does not travel
      float size = t > 0.0 && t < 1.0 && abs(stages.x) > 0.12 ? radius(stages.x) * scale : 0.0;
      draw(${over ? "wayOf(t * t * (3.0 - 2.0 * t), yz)" : "vec3(startX + reach * smoothstep(0.0, 1.0, t), yz)"}, size, colorOf(stages.x) * light);
    }
  `);
}

const WIRES = 1024, STEPS = 48;
/** All blocks have the same wires, each one starts at a neuron. */
const wires = new THREE.InstancedBufferGeometry();
{
  const random = createRandom(5), starts = new Float32Array(WIRES * 2);
  for (let i = 0; i < WIRES; i++) {
    const s = Math.floor(random() * 64), { y, z } = neuronAt(i % 64, Math.floor(s / 8), s % 8);
    starts.set([y, z], i * 2);
  }
  // The place on the way is in x
  const steps = Array.from({ length: STEPS }, (_, n) => [n / STEPS, 0, 0, (n + 1) / STEPS, 0, 0]).flat();
  wires.setAttribute("position", new THREE.Float32BufferAttribute(steps, 3));
  wires.setAttribute("start", new THREE.InstancedBufferAttribute(starts, 2));
  wires.instanceCount = WIRES;
}
/**
 * The skip connection of a block: fine wires that go over it. Returns { mesh, state }. state: grow, from 0 to 1 the wires
 * get longer. opacity. pulse: the x that lights up.
 */
export function createWires(color, { x, length }) {
  const names = { grow: 0, opacity: 1, pulse: NOWHERE };
  const material = createMaterial({ startX: x, reach: length, ...names }, `
    attribute vec2 start;
    uniform float reach;
    varying float vT, vGlow;
    ${WAY}
    void main() {
      vT = position.x;
      vec3 place = wayOf(vT, start);
      vGlow = pulseAt(place.x, 4.0);
      vec4 mvPosition = modelViewMatrix * vec4(place, 1.0);
      gl_Position = projectionMatrix * mvPosition;
      #include <fog_vertex>
    }
  `, `
    uniform float grow, opacity;
    varying float vT, vGlow;
    void main() {
      if (vT > grow) discard;
      float tip = grow < 1.0 ? exp(-pow((grow - vT) / 0.06, 2.0)) : 0.0, light = max(vGlow, tip);
      gl_FragColor = vec4(mix(${vector(new THREE.Color(color))}, vec3(1.0, 0.86, 0.55), light * 0.85), (0.12 + 0.26 * light) * opacity);
      #include <colorspace_fragment>
      #include <fog_fragment>
    }
  `, { transparent: true, depthWrite: false });
  const mesh = new THREE.LineSegments(wires, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = -x - 0.5;  // behind the wires of the block before
  return { mesh, state: createValues(material, Object.keys(names)) };
}
