// The legend beside the board: piece -> letter, then letter -> number, one column per colour.
import * as THREE from "three";
import { COLORS, LAYER, pieceCode } from "./config.js";
import { codeTextures, createFlat, createGlyph, createText, letterTextures, unitPlane } from "./shapes.js";
import { createPiece, squaresWith, squareToWorld } from "./board.js";
import { fade } from "./timeline.js";

export const LEGEND_BOARD_X = -3.6;  // where the board stands while the legend is on screen

const FIRST_ROW = 2.3, ROW_STEP = 1.16;
const TILE_OFFSET = 0.98;  // distance of the left and right tiles from the column centre
const COLUMNS = [
  { letters: "PNBRQK", title: "White", note: "uppercase", codeNote: "side to move", x: 2.65, tile: COLORS.darkSquare },
  { letters: "pnbrqk", title: "Black", note: "lowercase", codeNote: "opponent", x: 6.15, tile: COLORS.lightSquare },
];

const arrowGeometry = new THREE.ShapeGeometry(new THREE.Shape([
  [-0.26, -0.025], [0.1, -0.025], [0.1, -0.11], [0.27, 0], [0.1, 0.11], [0.1, 0.025], [-0.26, 0.025],
].map(([x, y]) => new THREE.Vector2(x, y))));

/** Returns { group, titles, notes, codeNotes, entries }, with entries keyed by piece letter. */
export function createLegend() {
  const group = new THREE.Group();
  const titles = [], notes = [], codeNotes = [];
  const entries = {};

  const add = (mesh, x, y, z) => {
    mesh.position.set(x, y, z);
    group.add(mesh);
    return mesh;
  };

  for (const { letters, title, note, codeNote, x, tile } of COLUMNS) {
    titles.push(add(createText(title, { size: 0.55, color: COLORS.text, weight: 600 }), x, 3.72, 0));
    notes.push(add(createText(note, { size: 0.4, color: COLORS.mutedText }), x, 3.24, 0));
    codeNotes.push(add(createText(codeNote, { size: 0.4, color: COLORS.mutedText }), x, 3.24, 0));
    [...letters].forEach((ch, row) => {
      const y = FIRST_ROW - row * ROW_STEP;
      const left = x - TILE_OFFSET, right = x + TILE_OFFSET;
      const piece = createPiece(ch);
      piece.material.opacity = 0;
      entries[ch] = {
        pieceTile: add(createFlat(unitPlane, tile), left, y, LAYER.squares),
        piece: add(piece, left, y, LAYER.flying),
        arrow: add(createFlat(arrowGeometry, COLORS.mutedText), x, y, LAYER.squares),
        codeTile: add(createFlat(unitPlane, tile), right, y, LAYER.squares),
        code: add(createGlyph(codeTextures[pieceCode(ch)]), right, y, LAYER.letters),
        // Added last, so the letter and its tile slide over the arrow
        letterTile: add(createFlat(unitPlane, tile), right, y, LAYER.squares),
        letter: add(createGlyph(letterTextures[ch]), right, y, LAYER.letters),
      };
    });
  }
  return { group, titles, notes, codeNotes, entries };
}

/**
 * Copies of a legend glyph fly to every square that holds the piece ch.
 * There, newMeshes[sq] takes the place of oldMeshes[sq].
 */
export function flyToBoard(tl, { ch, source, pieces, oldMeshes, newMeshes, at }) {
  tl.to(source.scale, { x: 1.25, y: 1.25, duration: 0.18, ease: "power2.out", yoyo: true, repeat: 1 }, at - 0.36);
  const nearestFirst = squaresWith(pieces, ch).reverse();
  nearestFirst.forEach((sq, n) => {
    const start = at + n * 0.04;
    const oldMesh = oldMeshes[sq], newMesh = newMeshes[sq];
    const to = squareToWorld(sq);
    newMesh.position.set(source.position.x - LEGEND_BOARD_X, source.position.y, LAYER.flying);
    tl.set(newMesh.material, { opacity: 1 }, start);
    tl.to(newMesh.position, { x: to.x, y: to.y, duration: 0.75 }, start);
    tl.set(newMesh.position, { z: LAYER.letters }, start + 0.75);
    fade(tl, oldMesh, 0, 0.2, start + 0.5);
    tl.to(oldMesh.scale, { x: 0.5, y: 0.5, duration: 0.25, ease: "power2.in" }, start + 0.45);
  });
}
