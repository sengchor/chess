// Loads the pictures (textures) of a scene into the graphics card shortly before they are needed, so that the movie
// does not stop for them. Only the scene that plays and the next one are loaded: the next one little by little.
import { gsap } from "gsap";
import { renderer, scene } from "./stage.js";
import { space } from "./space.js";

// How much of the next scene is loaded in each frame, on average: a large picture of 1024 x 1024 takes 10 frames.
// Not a time, because the browser only makes a list here and does the work later
const FRAME_PIXELS = 1024 * 1024 / 10;

const known = new Set();

/** The textures that came to both stages since the last call. */
export function takeNewTextures() {
  const added = [];
  for (const stage of [scene, space]) {
    stage.traverse(({ material }) => {
      for (const { map } of [material ?? []].flat()) {
        if (!map || known.has(map)) continue;
        known.add(map);
        added.push(map);
      }
    });
  }
  return added;
}

/** chapters: [{ end, textures }], one after another. */
export function startPreloading(movie, chapters) {
  let pixels = 0;  // that can be loaded now
  gsap.ticker.add(() => {
    const now = movie.time(), current = chapters.findIndex(({ end }) => now < end);
    if (current < 0) return;  // the end of the movie
    // After a jump the scene is not loaded yet. Better one short stop now than many while it plays
    if (!movie.paused()) for (const texture of chapters[current].textures.splice(0)) renderer.initTexture(texture);

    const waiting = chapters.slice(current, current + 2).find(({ textures }) => textures.length > 0);
    if (!waiting) return;
    pixels += FRAME_PIXELS;
    while (pixels > 0 && waiting.textures.length > 0) {
      const texture = waiting.textures.shift();
      renderer.initTexture(texture);
      pixels -= texture.image.width * texture.image.height;
    }
  });
}
