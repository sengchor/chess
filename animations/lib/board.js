// The chess board and its pieces.
//
// Squares are numbered as in core/board.py: sq = rank * 8 + file, a1 = 0, h8 = 63.
// One square is one world unit. The board is centred on the origin in the xy plane:
// files run along +x, ranks along +y, and +z points at the viewer (used for layering).
import * as THREE from "three";
import { COLORS, LAYER } from "./config.js";
import { canvasTexture, createFlat, unitPlane } from "./shapes.js";
import { fade } from "./timeline.js";

const PIECE_SIZE = 76 / 80;  // SQUARE_SIZE minus PIECE_PADDING on both sides, see gui/constants.py
const PIECE_FILES = {
  P: "PawnW", N: "KnightW", B: "BishopW", R: "RookW", Q: "QueenW", K: "KingW",
  p: "PawnB", n: "KnightB", b: "BishopB", r: "RookB", q: "QueenB", k: "KingB",
};

const loader = new THREE.TextureLoader();
export const pieceTextures = Object.fromEntries(await Promise.all(
  Object.entries(PIECE_FILES).map(async ([letter, name]) => {
    const texture = await loader.loadAsync(new URL(`../../assets/pieces/${name}.png`, import.meta.url).href);
    texture.colorSpace = THREE.SRGBColorSpace;
    return [letter, texture];
  }),
));

/** Centre of a square, relative to the centre of the board. */
export function squareToWorld(sq, target = new THREE.Vector3()) {
  return target.set((sq % 8) - 3.5, Math.floor(sq / 8) - 3.5, 0);
}

/** letter: FEN piece letter, upper case for White. Each piece can move and fade on its own. */
export function createPiece(letter) {
  const mesh = new THREE.Mesh(unitPlane, new THREE.MeshBasicMaterial({
    map: pieceTextures[letter], transparent: true, depthWrite: false,
  }));
  mesh.scale.setScalar(PIECE_SIZE);
  mesh.userData.letter = letter;
  return mesh;
}

/** FEN piece placement -> 64 piece letters, null for an empty square. */
export function parsePlacement(placement) {
  const letters = new Array(64).fill(null);
  placement.split(" ")[0].split("/").forEach((row, i) => {
    let sq = (7 - i) * 8;
    for (const ch of row) {
      if (ch >= "1" && ch <= "8") sq += Number(ch);
      else letters[sq++] = ch;
    }
  });
  return letters;
}

/**
 * Returns { root, squares, pieces }.
 *   root     group that moves and scales the board with everything on it
 *   squares  64 meshes, each with its own material, so one can be tinted alone
 *   pieces   piece mesh on each of the 64 squares, or null
 */
export function createBoard(placement) {
  const root = new THREE.Group();

  const squares = Array.from({ length: 64 }, (_, sq) => {
    const isLight = (sq % 8 + Math.floor(sq / 8)) % 2 === 1;
    const mesh = new THREE.Mesh(unitPlane, new THREE.MeshBasicMaterial({
      color: isLight ? COLORS.lightSquare : COLORS.darkSquare,
    }));
    squareToWorld(sq, mesh.position).z = LAYER.squares;
    root.add(mesh);
    return mesh;
  });

  const pieces = parsePlacement(placement).map((letter, sq) => {
    if (!letter) return null;
    const piece = createPiece(letter);
    squareToWorld(sq, piece.position).z = LAYER.pieces;
    root.add(piece);
    return piece;
  });

  return { root, squares, pieces };
}

/** Coloured mark on a square, under the pieces. Invisible until a timeline shows it. */
export function createMark(board, sq, color = COLORS.highlight) {
  const mark = createFlat(unitPlane, color);
  squareToWorld(sq, mark.position).z = (LAYER.squares + LAYER.pieces) / 2;
  board.root.add(mark);
  return mark;
}

/** Play a move with yellow marks on both squares. Returns the marks, to fade them out later. */
export function playMove(tl, board, piece, from, to, at) {
  const marks = [from, to].map((sq) => createMark(board, sq));
  for (const mark of marks) fade(tl, mark, 0.6, 0.2, at);
  const { x, y } = squareToWorld(to);
  tl.set(piece.position, { z: LAYER.flying }, at + 0.1);  // knights pass over other pieces
  tl.to(piece.position, { x, y }, at + 0.1);
  tl.set(piece.position, { z: LAYER.pieces }, at + 0.7);
  return marks;
}

/** Every piece goes back to its first square, and hidden pieces return. */
export function resetPieces(tl, board, at) {
  board.pieces.forEach((piece, sq) => {
    if (!piece) return;
    const { x, y } = squareToWorld(sq);
    tl.to(piece.position, { x, y }, at);
    fade(tl, piece, 1, 0.4, at + 0.3);
  });
}

/** All squares that hold this piece, a1 first. */
export function squaresWith(pieces, letter) {
  return pieces.flatMap((piece, sq) => (piece?.userData.letter === letter ? [sq] : []));
}

/**
 * A whole position as one picture. letters: 64 piece letters or null; marks: squares in yellow.
 * squares: the two colours of the squares, or null for only the pieces.
 */
export function positionTexture(letters, marks, size, squares = { light: COLORS.lightSquare, dark: COLORS.darkSquare }) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const cell = size / 8;
  const css = (color) => `#${new THREE.Color(color).getHexString()}`;
  letters.forEach((letter, sq) => {
    const x = (sq % 8) * cell, y = (7 - Math.floor(sq / 8)) * cell;
    if (squares) {
      ctx.fillStyle = css((sq % 8 + Math.floor(sq / 8)) % 2 === 1 ? squares.light : squares.dark);
      ctx.fillRect(x, y, cell, cell);
    }
    if (marks.includes(sq)) {
      ctx.globalAlpha = 0.6;  // as in playMove()
      ctx.fillStyle = css(COLORS.highlight);
      ctx.fillRect(x, y, cell, cell);
      ctx.globalAlpha = 1;
    }
    if (!letter) return;
    const inset = cell * (1 - PIECE_SIZE) / 2;
    ctx.drawImage(pieceTextures[letter].image, x + inset, y + inset, cell * PIECE_SIZE, cell * PIECE_SIZE);
  });
  const texture = canvasTexture(canvas);
  texture.anisotropy = 8;
  return texture;
}
