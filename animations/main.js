// Plays the scenes one after another.
//
// To add a scene:
//   1. Create scenes/NN-name.js that exports a function (world) => timeline.
//      Times inside a scene start at 0. End it with hold() to leave the last frame on screen.
//   2. Import it here and add it to SCENES. The name is shown on the bar.
//
// world holds what is on the stage. Each scene lists at the top what it uses and what it adds.
// All scenes are built before anything plays: while building, a mesh is still where it was
// created, not where an earlier scene will have moved it.
//
// The flat stage is in lib/stage.js. Scenes in 3D also use lib/space.js.
//
// The bar below the picture and the keys are in lib/player.js.
import { gsap } from "gsap";
import { scene, startRendering } from "./lib/stage.js";
import { createBoard } from "./lib/board.js";
import { createPlayer } from "./lib/player.js";
import { START_PLACEMENT } from "./lib/config.js";
import { squaresScene } from "./scenes/01-squares.js";
import { lettersScene } from "./scenes/02-letters.js";
import { numbersScene } from "./scenes/03-numbers.js";
import { codesArrayScene } from "./scenes/04-codes-array.js";
import { castlingScene } from "./scenes/05-castling.js";
import { bitsScene } from "./scenes/06-bits.js";
import { enPassantScene } from "./scenes/07-en-passant.js";
import { halfmoveScene } from "./scenes/08-halfmove.js";
import { repetitionScene } from "./scenes/09-repetition.js";
import { moveIndexScene } from "./scenes/10-move-index.js";
import { underpromotionScene } from "./scenes/11-underpromotion.js";
import { promotionIndexScene } from "./scenes/12-promotion-index.js";
import { valuesScene } from "./scenes/13-values.js";
import { scoresScene } from "./scenes/14-scores.js";
import { pgnGamesScene } from "./scenes/15-pgn-games.js";
import { encodePositionScene } from "./scenes/16-encode-position.js";
import { encodeAllScene } from "./scenes/17-encode-all.js";
import { trainValScene } from "./scenes/18-train-val.js";
import { piecePlanesScene } from "./scenes/19-piece-planes.js";
import { castlingPlanesScene } from "./scenes/20-castling-planes.js";
import { lastPlanesScene } from "./scenes/21-last-planes.js";
import { networkInputScene } from "./scenes/22-network-input.js";
import { positionDataScene } from "./scenes/23-position-data.js";
import { batchesScene } from "./scenes/24-batches.js";
import { trainingScene } from "./scenes/25-training.js";

const SCENES = [
  { name: "Squares", build: squaresScene },
  { name: "Letters", build: lettersScene },
  { name: "Numbers", build: numbersScene },
  { name: "Codes array", build: codesArrayScene },
  { name: "Castling", build: castlingScene },
  { name: "Bits", build: bitsScene },
  { name: "En passant", build: enPassantScene },
  { name: "Half-moves", build: halfmoveScene },
  { name: "Repetition", build: repetitionScene },
  { name: "Move index", build: moveIndexScene },
  { name: "Underpromotion", build: underpromotionScene },
  { name: "Promotion index", build: promotionIndexScene },
  { name: "Values", build: valuesScene },
  { name: "Scores", build: scoresScene },
  { name: "PGN games", build: pgnGamesScene },
  { name: "Encode position", build: encodePositionScene },
  { name: "Encode all", build: encodeAllScene },
  { name: "Train and val", build: trainValScene },
  { name: "Piece planes", build: piecePlanesScene },
  { name: "Castling planes", build: castlingPlanesScene },
  { name: "Last planes", build: lastPlanesScene },
  { name: "Network input", build: networkInputScene },
  { name: "Position data", build: positionDataScene },
  { name: "Batches", build: batchesScene },
  { name: "Training", build: trainingScene },
];

const world = { scene, board: createBoard(START_PLACEMENT) };
scene.add(world.board.root);

const movie = gsap.timeline();
const chapters = SCENES.map(({ name, build }) => {
  const start = movie.duration();
  movie.add(build(world), start);
  return { name, start, end: movie.duration() };
});

createPlayer(movie, chapters);
startRendering();
