// The first part of scene 31: where the 1024 positions of a batch come from, and how the mean and the standard
// deviation of the first channel are calculated, as formulas. 31-batch-norm.js goes on with the two numbers.
//
// The batch is batches() of PositionData in ml/dataset.py: the next 1024 of the shuffled positions. 1024 is the
// default of --batch-size in ml/train.py.
import { gsap } from "gsap";
import { MathUtils } from "three";
import { parsePlacement, positionTexture } from "../lib/board.js";
import { COLORS, PIECE_LETTERS } from "../lib/config.js";
import { BEHIND, mapTexture, POSITION } from "../lib/convolution.js";
import { canvasTexture, createArrow, createFlat, createGlyph, createText, outlineGeometry, placeText, textWidth, unitPlane } from "../lib/shapes.js";
import { fade } from "../lib/timeline.js";
import { KERNELS } from "./28-convolution-19-planes.js";

const BATCH_SIZE = 1024;

// The mean and the std come from STATS in 31-batch-norm.js. They are measured with the first example filter on a batch
// of data/2016-02/train: the first 1024 of torch.randperm() with seed 144. The position of the last scenes has the
// first place in it.

/** Some positions of this batch. castling: which of the planes KQkq are full of 1. En passant, clock and repetition are 0. */
const POSITIONS = [
  { number: 1, placement: POSITION, castling: "" },
  { number: 2, placement: "1rb2rk1/p1qn1pbp/1ppp1np1/4p3/1PPP4/2N1P1P1/P3NPBP/1RBQ1RK1", castling: "" },
  { number: 3, placement: "rnbqk2r/pp3ppp/2pb4/3p4/2PPn3/3B1N2/PP3PPP/RNBQK2R", castling: "KQkq" },
  { number: 4, placement: "7k/6b1/1p6/6B1/4B3/6P1/1p1p1PN1/1R4K1", castling: "" },
  { number: BATCH_SIZE, placement: "rn2k2r/2q2ppp/p3pn2/1pp1N3/2pP1P2/P1P1P1b1/2Q3PP/R1B2RK1", castling: "kq" },
];
const COLUMN = { x: [-4.55, -2.2, 0.15, 2.5, 6.6], dots: 4.55, size: 1.9 };
const Y = { title: 2.2, label: 3.5, board: 2.25, map: -0.35, formula: -2.45, legend: -3.75 };
const ROW_LABEL = { x: -8.05, size: 0.36 };
/** x: the left ends of both formulas. line: from the middle to the numbers above and below the line of a fraction. */
const FORMULA = { mean: -4.05, std: -0.25, size: 0.55, space: 0.16, line: 0.36, thickness: 0.035 };
const X_COLOR = "#f5f596";  // as the numbers of the maps
/** z of the other maps: each one is just behind its plane of createStack(), the last ones behind the last plane. */
const OTHERS_Z = [-0.11, -0.16, -0.17, -0.18];
/**
 * How the maps go into a stack, in seconds. They fly one after the other. The next steps start a little before the last
 * map lands, when it is nearly there and slow, so that the motion never stops.
 */
const STACK = { fly: 1.3, step: 0.1, grow: 1.3, growBefore: 0.25, clear: 0.5, clearBefore: 0.2 };
const smooth = gsap.parseEase("power2.inOut");
const LEGEND = { size: 0.42, gap: 1 };

const POSITIONS_AT = 0.5;  // when the last scene is gone
const MOVE_AT = 3.8, MOVE_TIME = 1;  // the boards go from the middle of the stage to their place
const MAPS_AT = MOVE_AT + MOVE_TIME;
/** From the place of the boards, with the texts above them, to the middle of the stage. */
const TO_MIDDLE = { x: -(COLUMN.x[0] + COLUMN.x[4]) / 2, y: -(Y.label + 0.2 + Y.board - COLUMN.size / 2) / 2 };

/** The first filter on a whole position, as in scene 28. The values start at the top left. */
function convolve({ placement, castling }) {
  const letters = parsePlacement(placement), names = [...PIECE_LETTERS];
  const inputAt = (k, row, col) => {
    if (row < 0 || row > 7 || col < 0 || col > 7) return 0;
    return (k < names.length ? letters[(7 - row) * 8 + col] === names[k] : castling.includes("KQkq"[k - names.length] ?? "none")) ? 1 : 0;
  };
  return Array.from({ length: 64 }, (_, i) => {
    let sum = 0;
    KERNELS.forEach((kernel, k) => kernel.forEach((weights, r) => weights.forEach((weight, c) => {
      sum += weight * inputAt(k, Math.floor(i / 8) + r - 1, i % 8 + c - 1);
    })));
    return sum;
  });
}

/** The root sign over something of this width and height. Its lower left end is at 0, 0. */
function createRoot(width, height) {
  const scale = 128, hook = 0.34, margin = 0.05;
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil((hook + width + 2 * margin) * scale);
  canvas.height = Math.ceil((height + 2 * margin) * scale);
  const ctx = canvas.getContext("2d");
  ctx.strokeStyle = COLORS.text;
  ctx.lineWidth = FORMULA.thickness * scale;
  ctx.lineJoin = "round";
  ctx.beginPath();
  for (const [x, y] of [[0, 0.42 * height], [0.09, 0.5 * height], [0.2, 0], [hook, height], [hook + width, height]]) {
    ctx.lineTo((x + margin) * scale, canvas.height - (y + margin) * scale);
  }
  ctx.stroke();
  const mesh = createGlyph(canvasTexture(canvas));
  mesh.scale.set(canvas.width / scale, canvas.height / scale, 1);
  return { mesh, hook };
}

/**
 * map: the first feature map { mesh, edge }, numbers: the picture with its numbers.
 * Returns { end, hide, stackMaps, removeOthers }. end: the time when both formulas were shown.
 * hide(at, duration) removes everything but the feature maps. stackMaps(at, { x, y, size }) moves the other maps behind
 * the first one, where they become simple planes as in createStack(), without the numbers. Then all of them grow and go
 * to this place of the first one. It returns the end. removeOthers(at) hides the maps behind the first one.
 */
export function showMeanAndStd(tl, group, { map, numbers }) {
  const own = [];  // everything that hide() removes
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    own.push(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);
  const rowLabel = (value, y) => {
    const mesh = text(value, ROW_LABEL.size, 0, y);
    placeText(mesh, ROW_LABEL.x, y);
    return mesh;
  };
  /** Texts beside each other from x. Each one is [text, options]. Returns the meshes and the end. */
  const line = (parts, x, y, size = FORMULA.size) => {
    const meshes = parts.map(([value, { color = COLORS.text, weight = 400, space = 0 } = {}]) => {
      const mesh = add(createText(value, { size, color, weight }), 0, y);
      x = placeText(mesh, x + space, y);
      return mesh;
    });
    return { meshes, end: x };
  };
  const moveBy = (meshes, x) => { for (const mesh of meshes) mesh.position.x += x; };
  /** `top` over N, from x. top: as for line(). */
  const fraction = (top, x) => {
    const above = line(top, x, Y.formula + FORMULA.line), width = above.end - x + 0.16;
    moveBy(above.meshes, 0.08);
    const bar = add(createFlat(unitPlane, COLORS.text), x + width / 2, Y.formula);
    bar.scale.set(width, FORMULA.thickness, 1);
    return { top: above.meshes, bar, count: text("N", FORMULA.size, x + width / 2, Y.formula - FORMULA.line), width, end: x + width };
  };

  // One column for each position: the board, and the feature map of the first filter below it
  const border = BEHIND.border / COLUMN.size, frame = outlineGeometry(1 + 2 * border, 1 + 2 * border, border);
  const columns = POSITIONS.map((position, i) => {
    const x = COLUMN.x[i], values = convolve(position);
    const label = text(`Position ${position.number}`, 0.38, x, Y.label);
    const board = add(createGlyph(positionTexture(parsePlacement(position.placement), [], 384)), x, Y.board);
    board.scale.setScalar(COLUMN.size);
    const arrow = createArrow(COLORS.mutedText);
    arrow.group.scale.setScalar(0.6);
    arrow.place({ x, y: Y.board - COLUMN.size / 2 - 0.1 }, { x, y: Y.board - COLUMN.size / 2 - 0.73 });
    group.add(arrow.group);
    own.push(...arrow.meshes);
    const edge = add(createFlat(frame, BEHIND.color), x, Y.map);
    edge.scale.setScalar(COLUMN.size);
    if (i === 0) return { label, board, arrow, edge };  // its map is there already
    const result = add(createGlyph(mapTexture(values, { size: 512, numbers: true })), x, Y.map, OTHERS_Z[i - 1]);
    result.scale.setScalar(COLUMN.size);
    // It takes the place of the frame when the map grows, because the frame would become thicker
    const back = add(createFlat(unitPlane, BEHIND.color), x, Y.map, OTHERS_Z[i - 1] - 0.001);
    back.scale.setScalar(COLUMN.size + 2 * BEHIND.border);
    return { label, board, arrow, edge, result, back };
  });
  const dots = [Y.board, Y.map].map((y) => text("⋯", 0.6, COLUMN.dots, y, 600));
  const rowLabels = [["Position", Y.board], ["Feature map,", Y.map + 0.2], ["channel 1", Y.map - 0.2]].map(([value, y]) => rowLabel(value, y));

  const title = text(`1 batch = ${BATCH_SIZE} positions`, 0.55, 0, Y.title, 600);

  // Mean = Σx / N
  const bold = { weight: 600 }, next = { space: FORMULA.space }, x = { color: X_COLOR, weight: 600 };
  const meanName = line([["Mean", bold], ["=", next]], FORMULA.mean, Y.formula);
  const meanFraction = fraction([["Σ"], ["x", { ...x, space: 0.05 }]], meanName.end + FORMULA.space);

  // Std = √(Σ(x - Mean)² / N)
  const stdName = line([["Std", bold], ["=", next]], FORMULA.std, Y.formula);
  const rootX = stdName.end + FORMULA.space, rootHeight = 4 * FORMULA.line;
  const stdFraction = fraction([["Σ"], ["(", { space: 0.05 }], ["x", x], ["−", { space: 0.1 }], ["Mean", { ...bold, space: 0.1 }], [")²"]], rootX + 0.42);
  const root = createRoot(stdFraction.width + 0.16, rootHeight);
  add(root.mesh, rootX + (root.hook + stdFraction.width + 0.16) / 2, Y.formula + 0.02);

  // What the letters are
  const symbol = line([["x", x], ["each number in the feature maps", next]], 0, Y.legend, LEGEND.size);
  const count = line([["N", bold], ["how many numbers there are, 1024 × 64", next]], symbol.end + LEGEND.gap, Y.legend, LEGEND.size);
  const legend = [...symbol.meshes, ...count.meshes];
  moveBy(legend, -count.end / 2);

  const show = (meshes, start) => { for (const mesh of meshes) fade(tl, mesh, 1, 0.3, start); };

  // 1. The positions of the batch. The first feature map fades out with the last scene
  const edgeSize = 1 + 2 * border;
  for (const mesh of [map.mesh, map.edge]) fade(tl, mesh, 0, 0.4, 0);
  const boards = [dots[0], ...columns.flatMap(({ label, board }) => [label, board])];
  show([title, ...boards], POSITIONS_AT);
  fade(tl, title, 0, 0.3, MOVE_AT - 0.4);  // gone before the boards move
  for (const mesh of boards) {
    const { x, y } = mesh.position;
    mesh.position.x += TO_MIDDLE.x;
    mesh.position.y += TO_MIDDLE.y;
    tl.to(mesh.position, { x, y, duration: MOVE_TIME }, MOVE_AT);
  }

  // 2. The feature maps of all of them. The first one comes back in its column
  tl.set(map.mesh.position, { x: COLUMN.x[0], y: Y.map }, POSITIONS_AT);
  tl.set(map.mesh.scale, { x: COLUMN.size, y: COLUMN.size }, POSITIONS_AT);
  tl.set(map.edge.scale, { x: edgeSize, y: edgeSize }, POSITIONS_AT);
  show([map.mesh, numbers, dots[1]], MAPS_AT);
  for (const { arrow, edge, result } of columns) show([...arrow.meshes, edge, ...(result ? [result] : [])], MAPS_AT);
  // The edge of the first map is a whole square behind it, so it can only come when the map hides its middle.
  // Until then the map has a frame like the others
  tl.set(map.edge.material, { opacity: 1 }, MAPS_AT + 0.3);
  tl.set(columns[0].edge.material, { opacity: 0 }, MAPS_AT + 0.3);
  for (const mesh of rowLabels) fade(tl, mesh, 0.6, 0.3, MAPS_AT);
  let at = MAPS_AT + 2.5;

  // 3. The mean and the standard deviation
  show([
    ...meanName.meshes, ...meanFraction.top, meanFraction.bar, meanFraction.count,
    ...stdName.meshes, root.mesh, ...stdFraction.top, stdFraction.bar, stdFraction.count, ...legend,
  ], at);
  at += 6;

  const others = columns.slice(1), staying = new Set([dots[1], ...others.flatMap(({ edge, result, back }) => [edge, result, back])]);
  const hide = (start, duration) => {
    const materials = own.filter((mesh) => !staying.has(mesh)).map(({ material }) => material);
    tl.to(materials, { opacity: 0, duration, ease: "none" }, start);
  };
  const depths = others.map((_, i) => Math.min(i + 1, BEHIND.count) * BEHIND.step);
  // Dark planes that hide the numbers of the maps, when these are behind the first one
  const covers = others.map((_, i) => {
    const cover = add(createFlat(unitPlane, COLORS.background), COLUMN.x[0] + depths[i], Y.map + depths[i], OTHERS_Z[i] + 0.001);
    cover.scale.setScalar(COLUMN.size);
    staying.add(cover);
    return cover;
  });
  const stackMaps = (start, { x, y, size }) => {
    const landed = (others.length - 1) * STACK.step + STACK.fly, growAt = landed - STACK.growBefore, duration = growAt + STACK.grow;
    // All places follow from the time, because a map can still fly when the stack starts to grow
    const { lerp } = MathUtils, { clamp } = gsap.utils;
    let time = 0;
    const motion = {
      get time() { return time; },
      set time(value) {
        time = value;
        const grown = smooth(clamp(0, 1, (time - growAt) / STACK.grow));
        const stack = { x: lerp(COLUMN.x[0], x, grown), y: lerp(Y.map, y, grown), size: lerp(COLUMN.size, size, grown) };
        const outer = stack.size + 2 * BEHIND.border;
        const place = (mesh, toX, toY, scale) => {
          Object.assign(mesh.position, { x: toX, y: toY });
          Object.assign(mesh.scale, { x: scale, y: scale });
        };
        place(map.mesh, stack.x, stack.y, stack.size);
        Object.assign(map.edge.scale, { x: outer / stack.size, y: outer / stack.size });
        others.forEach(({ result, back }, i) => {
          const flown = smooth(clamp(0, 1, (time - i * STACK.step) / STACK.fly));
          const mapX = lerp(COLUMN.x[i + 1], stack.x + depths[i], flown), mapY = lerp(Y.map, stack.y + depths[i], flown);
          place(result, mapX, mapY, stack.size);
          place(covers[i], mapX, mapY, stack.size);
          place(back, mapX, mapY, outer);
        });
      },
    };
    tl.set(others.map(({ back }) => back.material), { opacity: 1 }, start);
    tl.set(others.map(({ edge }) => edge.material), { opacity: 0 }, start);
    fade(tl, dots[1], 0, 0.3, start);
    tl.to(motion, { time: duration, duration, ease: "none" }, start);
    tl.to(covers.map(({ material }) => material), { opacity: 1, duration: STACK.clear, ease: "sine.inOut" }, start + landed - STACK.clearBefore);
    return start + duration;
  };
  const removeOthers = (start) => tl.set([...covers, ...others.flatMap(({ result, back }) => [result, back])].map(({ material }) => material), { opacity: 0 }, start);
  return { end: at, hide, stackMaps, removeOthers };
}
