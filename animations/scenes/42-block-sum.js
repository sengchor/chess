// Scene 42: the sum x + F(x) of the residual block. Channel 63 becomes large, so that the numbers in its squares can be
// read. In the other two, x is 0 in most squares, so the sum would look like F(x). Each number of x is added to the number of F(x) in the same square. Then the maps are small again, and the
// other channels are added in the same way.
//
// This is x + y in the last line of ResidualBlock.forward() in ml/model.py, before its ReLU.
//
// Uses:  batchNorm, stemOutput, blockSumInputs
// Adds:  blockSum  { group, outputs, dots, title, size, stepNames }, as blockBatchNorm in scene 37
import * as THREE from "three";
import { COLORS } from "../lib/config.js";
import { mapTexture } from "../lib/convolution.js";
import { createCounter, createGlyph, createText } from "../lib/shapes.js";
import { createTimeline, fade, hold } from "../lib/timeline.js";
import { colorValue } from "./31-batch-norm.js";
import { COLUMN, createDots } from "./35-stem-output.js";
import {
  createMark, createOutput, format, INPUT_X, MOVE_TIME, OUTPUT_X, passAt, ROWS, showMark, squareAt, stemChannels, TITLE,
} from "./36-block-convolution.js";
import { CORRECTION_X } from "./41-block-inputs-of-sum.js";

/** The large maps. row: of channel 63 in the columns, x: of x, F(x) and the sum. */
const LARGE = { row: 2, x: [-5.35, 0, 5.35], y: 0.5, size: 4.3 };
const SMALL_X = [INPUT_X, CORRECTION_X, OUTPUT_X];
const SIGN = { large: 0.8, small: 0.55 };
/** The sum of the marked square, below the maps. x: of its five parts. */
const CALCULATION = { y: -2.6, size: 0.6, x: [-1.6, -0.95, 0, 0.95, 1.75] };
const PASS_TIME = 8, OTHERS_TIME = 2.5;

export function blockSumScene(world) {
  const { column, title: inputTitle, size: inputSize, dots: inputDots } = world.stemOutput;
  const { outputs: corrections, title: correctionTitle, size: correctionSize, dots: correctionDots, stepNames } = world.blockSumInputs;

  const group = new THREE.Group();
  world.scene.add(group);
  const add = (mesh, x, y, z = 0) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };
  const text = (value, size, x, y, weight = 400) => add(createText(value, { size, color: COLORS.text, weight }), x, y);

  // The numbers are added as they are on screen, with one digit after the point, so that each sum can be checked
  const round = (value) => Number(value.toFixed(1)), inputs = stemChannels(world);
  const terms = corrections.map(({ channel, values }) => [inputs[channel].map(round), values.map(round)]);
  const sums = terms.map(([x, y]) => x.map((value, i) => round(value + y[i])));
  // The colours are exact as in the other columns, so a square with x = 0 has the same colour as in F(x)
  const sumColors = corrections.map(({ channel, values }) => values.map((value, i) => colorValue(inputs[channel][i] + value)));

  const outputs = corrections.map((entry, i) => createOutput(group, entry, sums[i], sumColors[i], 3));
  const outputTitle = text("After x + F(x)", TITLE.size, LARGE.x[2], TITLE.y, 600);
  const outputSize = text("64×8×8", TITLE.noteSize, OUTPUT_X, TITLE.noteY);
  const outputDots = createDots(group, OUTPUT_X, ROWS.dots);
  const largeSizes = LARGE.x.map((x) => text(`Channel ${corrections[LARGE.row].channel}, 8×8`, TITLE.noteSize, x, TITLE.noteY));

  // The large channel, and the same pictures with numbers in front of the maps
  const { map: inputMap } = column[LARGE.row], correction = corrections[LARGE.row], output = outputs[LARGE.row];
  const [xValues, corrected] = terms[LARGE.row], sum = sums[LARGE.row];
  const colors = [inputs[output.channel].map((value) => (value > 0 ? colorValue(value) : 0)), correction.values.map(colorValue), sumColors[LARGE.row]];
  const numbers = [xValues, corrected, sum].map((values, i) => {
    const mesh = add(createGlyph(mapTexture(colors[i], { size: 1024, texts: values.map(format) })), SMALL_X[i], output.y, COLUMN.z + 0.05);
    mesh.scale.setScalar(COLUMN.size);
    return mesh;
  });
  numbers[2].geometry = output.squares;  // the numbers come with the squares

  // What becomes large, for x, F(x) and the sum: { mesh, extra: its size compared to the map }. The map of x has its border as a child
  const border = 2 * COLUMN.border;
  const parts = [
    [{ mesh: inputMap.mesh, extra: 0 }],
    ...[correction, output].map(({ tile: [edge, picture], result }) => [{ mesh: edge, extra: border }, { mesh: picture, extra: 0 }, { mesh: result, extra: 0 }]),
  ].map((meshes, i) => [...meshes, { mesh: numbers[i], extra: 0 }]);
  for (const { mesh, extra } of parts[2]) {  // the sum starts large
    Object.assign(mesh.position, { x: LARGE.x[2], y: LARGE.y });
    mesh.scale.set(LARGE.size + extra, LARGE.size + extra, 1);
  }

  // "+" and "=" between the maps, for each channel
  const middle = (xs, i) => (xs[i] + xs[i + 1]) / 2;
  const signs = outputs.map(({ y }, row) => ["+", "="].map((sign, i) =>
    text(sign, SIGN.large, middle(row === LARGE.row ? LARGE.x : SMALL_X, i), row === LARGE.row ? LARGE.y : y, 600)));
  const small = SIGN.small / SIGN.large;
  const largeSigns = signs[LARGE.row], otherSigns = signs.filter((row) => row !== largeSigns).flat();
  for (const mesh of otherSigns) mesh.scale.multiplyScalar(small);

  // The calculation, for example 0.4 + (−0.3) = 0.1
  const calculation = CALCULATION.x.map((x, i) => {
    if (i % 2 === 1) return { mesh: text(i === 1 ? "+" : "=", CALCULATION.size, x, CALCULATION.y) };
    const { mesh, set } = createCounter({ size: CALCULATION.size, color: COLORS.text, digits: 5, weight: i === 4 ? 600 : 400 });
    return { mesh: add(mesh, x, CALCULATION.y), set };
  });
  const showSquare = (square) => {
    const y = corrected[square];
    calculation[0].set(format(xValues[square]));
    calculation[2].set(y < 0 ? `(${format(y)})` : format(y));
    calculation[4].set(format(sum[square]));
  };

  /** Everything that moves in a pass follows from one number: how many squares are done, from 0 to 64. */
  const createPass = (marks, results, cell, show = () => {}) => {
    const work = {
      current: 0,
      get value() { return this.current; },
      set value(value) {
        this.current = value;
        const { row, col, count } = passAt(value);
        for (const { x, y, mark } of marks) Object.assign(mark.position, squareAt(x, y, row, col, cell));
        for (const { squares } of results) squares.setDrawRange(0, 6 * count);
        show(row * 8 + Math.round(col));  // the square of the mark
      },
    };
    work.value = 0;
    return work;
  };
  const largeCell = LARGE.size / 8, smallCell = COLUMN.size / 8;
  const largeMarks = LARGE.x.map((x) => ({ x, y: LARGE.y, ...createMark(group, 1, largeCell) }));
  const others = outputs.filter((other) => other !== output), marks = others.flatMap(({ y }) => SMALL_X.map((x) => ({ x, y, ...createMark(group, 1, smallCell) })));
  const largePass = createPass(largeMarks, [output], largeCell, showSquare), othersPass = createPass(marks, others, smallCell);

  const tl = createTimeline();
  const showAll = (meshes, opacity, at) => { for (const mesh of meshes) fade(tl, mesh, opacity, 0.3, at); };
  /** The map i of the large channel becomes large or small. */
  const resize = (i, x, y, size, at) => {
    for (const { mesh, extra } of parts[i]) {
      tl.to(mesh.position, { x, y, duration: MOVE_TIME }, at);
      tl.to(mesh.scale, { x: size + extra, y: size + extra, duration: MOVE_TIME }, at);
    }
    if (i === 0) tl.to(inputMap.edge.scale, { x: 1 + border / size, y: 1 + border / size, duration: MOVE_TIME }, at);
  };

  // 1. Only one channel stays. It becomes large, and gets numbers
  const otherMaps = [
    ...column.filter(({ map }) => map !== inputMap).flatMap(({ map: { mesh, edge, result } }) => [mesh, edge, result]),
    ...corrections.filter((other) => other !== correction).flatMap(({ tile, result }) => [...tile, result]),
    ...inputDots, ...correctionDots, ...column.map(({ label }) => label),
  ];
  showAll([...otherMaps, inputSize, correctionSize], 0, 0);
  let at = 0.3;
  const titles = [inputTitle, correctionTitle, outputTitle];
  [0, 1].forEach((i) => {
    resize(i, LARGE.x[i], LARGE.y, LARGE.size, at);
    tl.to(titles[i].position, { x: LARGE.x[i], duration: MOVE_TIME }, at);
  });
  showAll(numbers.slice(0, 2), 1, at + 0.5 * MOVE_TIME);
  at += MOVE_TIME;
  showAll(largeSizes.slice(0, 2), 0.5, at);
  at += 1;

  // 2. The sum, still empty
  showAll([largeSigns[0]], 1, at);
  showAll([largeSigns[1], outputTitle, ...output.tile], 1, at + 0.4);
  showAll([largeSizes[2]], 0.5, at + 0.4);
  at += 1.2;

  // 3. Square by square
  for (const mark of largeMarks) showMark(tl, mark, true, at);
  showAll(calculation.map(({ mesh }) => mesh), 1, at);
  at += 0.6;
  tl.set([output.result.material, numbers[2].material], { opacity: 1 }, at);
  tl.to(largePass, { value: 64, duration: PASS_TIME, ease: "none" }, at);
  at += PASS_TIME + 0.5;
  for (const mark of largeMarks) showMark(tl, mark, false, at);
  showAll(calculation.map(({ mesh }) => mesh), 0, at);
  at += 1.8;

  // 4. The maps are small again, without numbers, and the other channels come back
  showAll(largeSizes, 0, at);
  at += 0.3;
  showAll(numbers, 0, at + 0.3 * MOVE_TIME);
  SMALL_X.forEach((x, i) => {
    resize(i, x, output.y, COLUMN.size, at);
    tl.to(titles[i].position, { x, duration: MOVE_TIME }, at);
  });
  largeSigns.forEach((mesh, i) => {
    tl.to(mesh.position, { x: middle(SMALL_X, i), y: output.y, duration: MOVE_TIME }, at);
    tl.to(mesh.scale, { x: mesh.scale.x * small, y: mesh.scale.y * small, duration: MOVE_TIME }, at);
  });
  at += MOVE_TIME;
  showAll([...otherMaps, ...otherSigns, ...outputDots, ...outputs.map(({ label }) => label), ...others.flatMap(({ tile }) => tile)], 1, at);
  showAll([inputSize, correctionSize, outputSize], 0.5, at);
  at += 0.6;

  // 5. The same for the other channels
  for (const mark of marks) showMark(tl, mark, true, at);
  at += 0.4;
  tl.set(others.map(({ result }) => result.material), { opacity: 1 }, at);
  tl.to(othersPass, { value: 64, duration: OTHERS_TIME, ease: "none" }, at);
  at += OTHERS_TIME + 0.3;
  for (const mark of marks) showMark(tl, mark, false, at);

  world.blockSum = { group, outputs, dots: outputDots, title: outputTitle, size: outputSize, stepNames };
  hold(tl, 4);
  return tl;
}
