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
// Building is fast. Only what the current scene shows is drawn (lib/stage.js), and only its pictures and those of
// the next scene are loaded into the graphics card (lib/preload.js).
//
// The flat stage is in lib/stage.js. Scenes in 3D also use lib/space.js.
//
// The bar below the picture and the keys are in lib/player.js.
import { gsap } from "gsap";
import { scene, startRendering } from "./lib/stage.js";
import { createBoard } from "./lib/board.js";
import { createPlayer } from "./lib/player.js";
import { startPreloading, takeNewTextures } from "./lib/preload.js";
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
import { networkStructureScene } from "./scenes/26-network-structure.js";
import { convolutionScene } from "./scenes/27-convolution.js";
import { convolution19Scene } from "./scenes/28-convolution-19-planes.js";
import { convolution3dScene } from "./scenes/29-convolution-3d.js";
import { featureMapsScene } from "./scenes/30-feature-maps.js";
import { batchNormScene } from "./scenes/31-batch-norm.js";
import { reluScene } from "./scenes/32-relu.js";
import { stem3dScene } from "./scenes/33-stem-3d.js";
import { residualBlockScene } from "./scenes/34-residual-block.js";
import { stemOutputScene } from "./scenes/35-stem-output.js";
import { blockConvolutionScene } from "./scenes/36-block-convolution.js";
import { blockBatchNormScene } from "./scenes/37-block-batch-norm.js";
import { blockReluScene } from "./scenes/38-block-relu.js";
import { blockConvolution2Scene } from "./scenes/39-block-convolution-2.js";
import { blockBatchNorm2Scene } from "./scenes/40-block-batch-norm-2.js";
import { blockSumInputsScene } from "./scenes/41-block-inputs-of-sum.js";
import { blockSumScene } from "./scenes/42-block-sum.js";
import { blockOutputScene } from "./scenes/43-block-output.js";
import { blockMapsScene } from "./scenes/44-block-maps.js";
import { blockSizesScene } from "./scenes/45-block-sizes.js";
import { residualTowerScene } from "./scenes/46-residual-tower.js";
import { blockSightScene } from "./scenes/47-block-sight.js";
import { residualTower3dScene } from "./scenes/48-residual-tower-3d.js";
import { twoHeadsScene } from "./scenes/49-two-heads.js";
import { policyHeadScene } from "./scenes/50-policy-head.js";
import { policyConvolutionScene } from "./scenes/51-policy-convolution.js";
import { policyPlanesScene } from "./scenes/52-policy-planes.js";
import { policyFilterScene } from "./scenes/53-policy-filter.js";
import { policyOutputScene } from "./scenes/54-policy-output.js";
import { policyFlattenScene } from "./scenes/55-policy-flatten.js";
import { policyReorderScene } from "./scenes/56-policy-reorder.js";
import { policyLogitsScene } from "./scenes/57-policy-logits.js";
import { policyHead3dScene } from "./scenes/58-policy-head-3d.js";
import { valueHeadScene } from "./scenes/59-value-head.js";
import { valueConvolutionScene } from "./scenes/60-value-convolution.js";
import { valueFlattenScene } from "./scenes/61-value-flatten.js";
import { valueNeuronScene } from "./scenes/62-value-neuron.js";
import { valueLinearScene } from "./scenes/63-value-linear.js";
import { valueOutputScene } from "./scenes/64-value-output.js";
import { valueTanhScene } from "./scenes/65-value-tanh.js";
import { valueResultScene } from "./scenes/66-value-result.js";
import { valueHead3dScene } from "./scenes/67-value-head-3d.js";
import { model3dScene } from "./scenes/68-model-3d.js";
import { singleNeuronScene } from "./scenes/69-single-neuron.js";
import { forwardScene } from "./scenes/70-forward.js";
import { lossScene } from "./scenes/71-loss.js";
import { tanhSlopeScene } from "./scenes/72-tanh-slope.js";
import { chainRuleScene } from "./scenes/73-chain-rule.js";
import { backwardScene } from "./scenes/74-backward.js";
import { updateScene } from "./scenes/75-update.js";
import { numberForwardScene } from "./scenes/76-number-forward.js";
import { numberBackwardScene } from "./scenes/77-number-backward.js";
import { numberTrainingScene } from "./scenes/78-number-training.js";
import { smallNetworkScene } from "./scenes/79-small-network.js";
import { networkForwardScene } from "./scenes/80-network-forward.js";
import { networkBackwardScene } from "./scenes/81-network-backward.js";
import { networkUpdateScene } from "./scenes/82-network-update.js";
import { networkNumberForwardScene } from "./scenes/83-network-number-forward.js";
import { networkNumberBackwardScene } from "./scenes/84-network-number-backward.js";
import { networkTrainingScene } from "./scenes/85-network-training.js";
import { gradientDescentScene } from "./scenes/86-gradient-descent.js";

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
  { name: "Network structure", build: networkStructureScene },
  { name: "Convolution", build: convolutionScene },
  { name: "19 planes", build: convolution19Scene },
  { name: "3D filter", build: convolution3dScene },
  { name: "64 filters", build: featureMapsScene },
  { name: "Batch norm", build: batchNormScene },
  { name: "ReLU", build: reluScene },
  { name: "Stem in 3D", build: stem3dScene },
  { name: "Residual block", build: residualBlockScene },
  { name: "Stem output", build: stemOutputScene },
  { name: "Conv in the block", build: blockConvolutionScene },
  { name: "BatchNorm in the block", build: blockBatchNormScene },
  { name: "ReLU in the block", build: blockReluScene },
  { name: "Second conv in the block", build: blockConvolution2Scene },
  { name: "Second BatchNorm in the block", build: blockBatchNorm2Scene },
  { name: "x and F(x)", build: blockSumInputsScene },
  { name: "x + F(x)", build: blockSumScene },
  { name: "ReLU after the sum", build: blockOutputScene },
  { name: "Block output", build: blockMapsScene },
  { name: "Block input and output", build: blockSizesScene },
  { name: "Residual tower", build: residualTowerScene },
  { name: "What each block sees", build: blockSightScene },
  { name: "Residual tower in 3D", build: residualTower3dScene },
  { name: "Two heads", build: twoHeadsScene },
  { name: "Policy head", build: policyHeadScene },
  { name: "Conv in the policy head", build: policyConvolutionScene },
  { name: "Why 73 planes", build: policyPlanesScene },
  { name: "1×1 filter", build: policyFilterScene },
  { name: "1×1 conv", build: policyOutputScene },
  { name: "Flatten", build: policyFlattenScene },
  { name: "Reorder", build: policyReorderScene },
  { name: "Policy logits", build: policyLogitsScene },
  { name: "Policy head in 3D", build: policyHead3dScene },
  { name: "Value head", build: valueHeadScene },
  { name: "Conv in the value head", build: valueConvolutionScene },
  { name: "Flatten in the value head", build: valueFlattenScene },
  { name: "One neuron", build: valueNeuronScene },
  { name: "Linear and ReLU", build: valueLinearScene },
  { name: "Linear and tanh", build: valueOutputScene },
  { name: "tanh", build: valueTanhScene },
  { name: "Loss, draw, win", build: valueResultScene },
  { name: "Value head in 3D", build: valueHead3dScene },
  { name: "Whole model in 3D", build: model3dScene },
  { name: "Single neuron", build: singleNeuronScene },
  { name: "Forward", build: forwardScene },
  { name: "Loss", build: lossScene },
  { name: "Derivative of tanh", build: tanhSlopeScene },
  { name: "Chain rule", build: chainRuleScene },
  { name: "Backward", build: backwardScene },
  { name: "Update", build: updateScene },
  { name: "Forward with numbers", build: numberForwardScene },
  { name: "Backward with numbers", build: numberBackwardScene },
  { name: "Training the neuron", build: numberTrainingScene },
  { name: "Small deep network", build: smallNetworkScene },
  { name: "Forward in the network", build: networkForwardScene },
  { name: "Backward in the network", build: networkBackwardScene },
  { name: "Update in the network", build: networkUpdateScene },
  { name: "Network forward with numbers", build: networkNumberForwardScene },
  { name: "Network backward with numbers", build: networkNumberBackwardScene },
  { name: "Training the network", build: networkTrainingScene },
  { name: "Gradient descent", build: gradientDescentScene },
];

const world = { scene, board: createBoard(START_PLACEMENT) };
scene.add(world.board.root);

const movie = gsap.timeline();
const chapters = SCENES.map(({ name, build }) => {
  const start = movie.duration();
  movie.add(build(world), start);
  return { name, start, end: movie.duration(), textures: takeNewTextures() };
});

createPlayer(movie, chapters);
startPreloading(movie, chapters);
startRendering();
