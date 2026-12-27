// Scene 23, in 3D: the training data. Each position is a card. The cards of many games go into one
// pool, and the whole pool is shuffled like a deck of cards. After that, positions of the same game
// are no longer beside each other.
//
// This is PositionData in ml/dataset.py: the positions are stored game after game, and batches()
// takes them in the order of torch.randperm() over all of them.
//
// The games are real: the first 7 of the Lichess file of 2016-02 that prepare_data.py puts in train.
// It skips the first 8 half-moves of a game, so the first position here is the 9th. Only a few
// positions of each game are shown.
//
// Uses:  networkInput
// Adds:  positionData  { group, cards, order, hideNext(tl, at) }, order: the cards after shuffling, from
//                      left to right, hideNext: a few more after them fade out, before the line moves
// The 3D stage is on after this scene, with the cards.
import { gsap } from "gsap";
import * as THREE from "three";
import { COLORS, GROUP_COLORS } from "../lib/config.js";
import { createRandom } from "../lib/boxes.js";
import { CARD, createCard, highlightCard, sideTurn } from "../lib/cards.js";
import { positionsBeforeMoves } from "../lib/games.js";
import { createFadeOut, createFlat, createText, placeText } from "../lib/shapes.js";
import { aim, screenPlane, shadows, space, STAGE_DISTANCE, toStage } from "../lib/space.js";
import { createTimeline, fade, hold, popIn, swap } from "../lib/timeline.js";

const SKIPPED = 8;  // --skip-plies
/** count: how many positions are shown. */
const GAMES = [
  { count: 15, moves: "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 g8f6 b1c3 b8c6 f2f3 f8b4 d4b5 e8g8 a2a3 b4c5 b2b4 c5b6 b5d6 b6d4 c1b2 a7a6 b4b5 a6b5 f1b5 d8e7 d6c8 f8c8" },
  { count: 17, moves: "e2e4 g8f6 b1c3 e7e5 g1f3 b8c6 f1b5 f8b4 d2d3 d7d6 h2h3 e8g8 e1g1 b4c3 b2c3 c6e7 c3c4 e7g6 b5a4 g6f4 c1f4 e5f4 f1e1 c8e6 a4b3 d8d7 g1h2 h7h6" },
  { count: 13, moves: "e2e4 c7c5 d2d4 c5d4 f1c4 e7e6 f2f4 d7d5 e4d5 e6d5 c4b3 b8c6 g1f3 g8f6 e1g1 f8e7 f3d4 e8g8 g1h1 c8g4 d1d3 e7c5 d4f3 c6b4 d3c3 a8c8 f3e5 g4e2" },
  { count: 16, moves: "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5 d4b5 a7a6 b5a3 b7b5 a3b5 a6b5 f1b5 c8d7 c1g5 f8e7 e1g1 e8g8 a2a4 d7b5 c3b5 b8c6 g5f6 g7f6" },
  { count: 14, moves: "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g7g6 b1c3 f8g7 c1e3 g8f6 f1c4 e8g8 c4b3 c6a5 f2f3 a5b3 a2b3 d7d5 e4e5 f6e8 f3f4 e7e6 h2h4 h7h5 g2g4 h5g4" },
  { count: 17, moves: "e2e4 c7c6 g1f3 d7d5 e4d5 c6d5 f3e5 g8f6 d2d4 b8c6 f1d3 c6e5 d4e5 f6e4 d3e4 d5e4 d1d8 e8d8 b1c3 c8f5 c1e3 e7e6 e1c1 d8e8 c3b5 a8c8 b5a7 c8a8" },
  { count: 16, moves: "e2e4 b8c6 d2d4 e7e5 d4d5 c6e7 f2f4 e7g6 g1e2 e5f4 e2f4 f8c5 d1f3 d7d6 b1c3 g8f6 f4g6 h7g6 c1g5 h8h5 h2h4 d8e7 e1c1 c5b4" },
];
/** The game after these. Its cards are only at the end of the pool, where they fade out: there are many more. */
const NEXT_GAME = { count: 4, moves: "e2e4 d7d6 d2d4 g8f6 b1c3 e7e5 d4e5 d6e5 d1d8 e8d8 c1g5 b8d7 e1c1 c7c6 g1f3 d8c7 a2a3 h7h6 g5f6 g7f6" };
/** The same after shuffling: positions of any game that are not in the line. game: from 0, 7 is the next game. */
const NEXT_SHUFFLED = [{ game: 4, ply: 24 }, { game: 7, ply: 15 }, { game: 1, ply: 26 }, { game: 5, ply: 26 }];
const GAME_COLORS = Object.values(GROUP_COLORS);  // one for each game, and the next one

const TITLE_Y = 4.05, CAPTION_Y = -4.05;

// Camera positions, see lib/space.js
const VIEWS = {
  games: { azimuth: 0, elevation: 15, distance: STAGE_DISTANCE, x: 0, y: 0.95, z: 0 },
  pool: { azimuth: 0, elevation: 2, distance: 11, x: 0, y: 0.95, z: 0 },
  deck: { azimuth: -10, elevation: 27, distance: 7, x: 0, y: 0.5, z: 0 },
};

const SIDE = 1;  // the cards are seen from the side, like a stack: this angle away from the front
/** One row for each game, in units of the flat stage. */
const ROW = { labelX: -4.9, left: -2.75, step: 0.38, top: 3.05, height: 1.01, size: 0.82, tilt: 0.06 };
const POOL_STEP = 0.103, POOL_SIDE = 1.2;  // the cards are seen from the side, with a strip of each board

const DEAL_STEP = 0.015, DEAL = 0.4, DEAL_FROM = 1;  // the cards of all games come together, from the right
const HIGHLIGHT_AT = 2.7, HIGHLIGHT = 0.6;  // before that, the boards have their normal colours
const GAME_STEP = 0.08, COMBINE = 1;
const ZOOM_AT = 1.1, ZOOM = 1.6;  // the camera goes to the pool, after the rows start to move
const NEXT_FADE = 0.4, NEXT_OUT = 0.3;  // the next cards fade in when the line is nearly in its place:
const NEXT_AT = 2.25, NEXT_SHUFFLED_AT = 1.3;  // after the rows start to move, and after the deck starts to stand up
/** Seconds of the riffle, for each time the deck is shuffled: slowly first, to see how it works. */
const RIFFLES = [1.8, 1, 0.75, 0.75, 0.75];
const GATHER = 1.5, STAND_UP = 1.6, CUT = 0.7, DROP = 0.2, PUSH = 0.4;
const LOOSE = 1.5;  // space for each card while the deck stands, in thicknesses
/** x: the middle of a half, from the middle of the deck. The two halves never touch while the cards fall. */
const HALF = { x: CARD.size / 2 + 0.05, tilt: 0.3 };

/** One riffle shuffle. Returns the two halves and the cards in the order in which they fall, the lowest first. */
function riffle(deck, random) {
  const cut = deck.reduce((sum) => sum + (random() < 0.5 ? 1 : 0), 0);  // about the middle
  const halves = [deck.slice(0, cut), deck.slice(cut)];
  const left = halves.map((half) => half.length);
  const falling = [];
  while (falling.length < deck.length) {
    const side = random() * (left[0] + left[1]) < left[0] ? 0 : 1;  // the larger half loses a card more often
    falling.push({ card: halves[side][--left[side]], side });
  }
  return { halves, falling };
}

const even = gsap.parseEase("power2.inOut");
/** The part of p between from and to, as a smooth 0 to 1. */
const during = (p, from, to) => even(gsap.utils.clamp(0, 1, (p - from) / (to - from)));

/**
 * Move a card along a path: pose(p) = { x, y, z, turnX, turnY } for p = 0 to 1. The card has to be at pose(0).
 * With simple tweens the cards of a deck that turns would go through each other.
 * A value that comes back to where it started does not move, so cut such a path in two.
 */
function follow(tl, card, pose, at, duration, ease = (p) => p) {
  const first = pose(0), last = pose(1);
  const tween = (target, key, name) => {
    const from = first[name], way = last[name] - from;
    if (Math.abs(way) < 1e-6) return;
    tl.to(target, { [key]: last[name], duration, ease: (p) => (pose(ease(p))[name] - from) / way }, at);
  };
  for (const key of ["x", "y", "z"]) tween(card.position, key, key);
  tween(card.rotation, "x", "turnX");
  tween(card.rotation, "y", "turnY");
}

export function positionDataScene(world) {
  const { networkInput } = world;

  // Titles, on the flat stage
  const group = new THREE.Group();
  world.scene.add(group);
  const text = (value, size, x, y, { color = COLORS.text, weight = 600 } = {}) => {
    const mesh = createText(value, { size, color, weight });
    mesh.position.set(x, y, 0);
    group.add(mesh);
    return mesh;
  };
  const title = text("Position data", 0.6, 0, TITLE_Y);
  const captions = ["One pool with all positions", "Shuffle the whole pool"].map((line) => text(line, 0.5, 0, CAPTION_Y, { weight: 400 }));

  const earlier = space.children.filter((one) => one.isMesh && !one.material.isShadowMaterial || one.isGroup);
  const standing = CARD.size / 2;
  const shelf = screenPlane(VIEWS.games, STAGE_DISTANCE);
  const poolYaw = (x) => sideTurn(x, POOL_SIDE, VIEWS.pool.distance);
  const games = GAMES.map(({ count, moves }, g) => {
    const color = GAME_COLORS[g];
    const y = ROW.top - g * ROW.height;
    const cards = positionsBeforeMoves(moves).slice(SKIPPED, SKIPPED + count).map((position, i) => {
      const card = createCard(position, color);
      const x = ROW.left + i * ROW.step;
      card.position.copy(shelf.at(x + DEAL_FROM, y));
      card.scale.setScalar(ROW.size / CARD.size);
      card.rotation.set(ROW.tilt + Math.atan(y / STAGE_DISTANCE), sideTurn(x, SIDE, STAGE_DISTANCE), 0);  // every row is seen from the same angle
      space.add(card);
      return { card, place: shelf.at(x, y) };
    });
    const [plainLabel, label] = [COLORS.text, `#${new THREE.Color(color).getHexString()}`].map((color) => {
      const mesh = text(`Game ${g + 1}`, 0.44, 0, 0, { color });
      placeText(mesh, ROW.labelX, y);
      return mesh;
    });
    return { cards, plainLabel, label };
  });
  // The file has many more games
  const more = text("⋮", 0.7, games.at(-1).label.position.x, ROW.top - (games.length - 0.35) * ROW.height);
  const cards = games.flatMap((game) => game.cards.map(({ card }) => card));
  const poolX = (i) => (i - (cards.length - 1) / 2) * POOL_STEP;
  // The pool has many more positions: the next game follows, and fades out to the right
  const nextCards = positionsBeforeMoves(NEXT_GAME.moves).slice(SKIPPED, SKIPPED + NEXT_GAME.count).map((position, i) => {
    const card = createCard(position, GAME_COLORS[games.length]);
    const x = poolX(cards.length + i);
    // It rises together with the last row, so nothing of it shows above that row
    card.position.set(x, games.at(-1).cards[0].card.position.y, 0);
    card.scale.setScalar(ROW.size / CARD.size);
    card.rotation.y = poolYaw(x);
    space.add(card);
    return card;
  });
  /** The camera between two views, as aim() moves it: p = 0 to 1. */
  const between = (from, to, p) => ({
    ...gsap.utils.interpolate(from, to, p), distance: from.distance * (to.distance / from.distance) ** p,
  });
  /** Where the right edge of a standing card is on the flat stage. */
  const rightEdge = ({ x, z, turnY }, view) =>
    toStage(view, { x: x + CARD.size / 2 * Math.cos(turnY), y: standing, z: z - CARD.size / 2 * Math.sin(turnY) }).x;
  const inPool = (i) => ({ x: poolX(i), z: 0, turnY: poolYaw(poolX(i)) });
  const lastCard = cards.length - 1;
  const nextWidth = rightEdge(inPool(lastCard + nextCards.length), VIEWS.pool) - rightEdge(inPool(lastCard), VIEWS.pool);
  // Both start at the right edge of the last card. The cover hides the next cards until they fade in
  const poolEnd = new THREE.Group();
  const fadeOut = createFadeOut(nextWidth, nextWidth + 10, 4);
  const cover = createFlat(new THREE.PlaneGeometry(nextWidth + 10, 4).translate((nextWidth + 10) / 2, 0, 0), COLORS.background);
  poolEnd.add(fadeOut, cover);
  world.scene.add(poolEnd);
  const level = (k) => (k + 0.5) * CARD.thickness;  // the height of a card that lies in a deck

  const tl = createTimeline();
  /** The cards after the end of the line fade in. endX(p): the right edge of the line, from this time on. */
  const showNext = (next, at, delay, endX, duration) => {
    tl.set(poolEnd.position, { x: endX(0) }, at);
    follow(tl, poolEnd, (p) => ({ x: endX(p), y: 0, z: 0, turnX: 0, turnY: 0 }), at + 0.01, duration - 0.01);
    for (const card of next) tl.set(card, { visible: true }, at + delay);
    tl.set([fadeOut.material, cover.material], { opacity: 1 }, at + delay);
    fade(tl, cover, 0, NEXT_FADE, at + delay + 0.01);
  };
  /** They fade out again, in NEXT_OUT seconds. The line should not move before that. */
  const hideNext = (tl, next, at) => {
    fade(tl, cover, 1, NEXT_OUT, at);
    for (const card of next) tl.set(card, { visible: false }, at + NEXT_OUT);
    for (const mesh of [cover, fadeOut]) fade(tl, mesh, 0, 0.2, at + NEXT_OUT + 0.01);  // shows the shadow of the line
  };

  // 1. Many games, all at the same time
  networkInput.group.traverse(({ material }) => { if (material) tl.to(material, { opacity: 0, duration: 0.4, ease: "none" }, 0); });
  for (const one of earlier) tl.set(one, { visible: false }, 0.45);
  aim(tl, VIEWS.games, 0.45, 0.01);
  tl.set(shadows, { intensity: 0 }, 0.45);
  tl.set(space, { visible: true }, 0.5);
  popIn(tl, title, 0.5);
  for (const { cards: row, plainLabel } of games) {
    fade(tl, plainLabel, 1, 0.2, 0.7);
    row.forEach(({ card, place: { x } }, i) => {
      const start = 0.7 + i * DEAL_STEP;
      tl.set(card, { visible: true }, start);
      tl.to(card.position, { x, duration: DEAL, ease: "power2.out" }, start);
    });
  }
  fade(tl, more, 1, 0.2, 0.7);

  // Each game gets its own colour, to see later where its positions are
  for (const { cards: row, plainLabel, label } of games) {
    fade(tl, plainLabel, 0, HIGHLIGHT, HIGHLIGHT_AT);
    fade(tl, label, 1, HIGHLIGHT, HIGHLIGHT_AT);
    for (const { card } of row) highlightCard(tl, card, HIGHLIGHT_AT, HIGHLIGHT);
  }
  let at = HIGHLIGHT_AT + HIGHLIGHT + 1.6;

  // 2. Their positions go into one pool: each row moves to its part of the line, then the rows come
  // together. Each card is then already in its own place from left to right, so no card goes through another
  fade(tl, title, 0, 0.3, at);
  fade(tl, captions[0], 1, 0.3, at);
  for (const { label } of games) fade(tl, label, 0, 0.2, at);
  fade(tl, more, 0, 0.2, at);
  aim(tl, VIEWS.pool, at + ZOOM_AT, ZOOM);
  tl.to(shadows, { intensity: 1, duration: 0.4 }, at + 2.1);  // the lower rows were under the floor
  let place = 0;
  const rise = (card, start) => {
    tl.to(card.position, { y: standing, duration: COMBINE }, start + COMBINE * 0.8);
    tl.to(card.scale, { x: 1, y: 1, z: 1, duration: COMBINE }, start + COMBINE * 0.8);
  };
  const rowStart = (g) => at + 0.2 + g * GAME_STEP;
  games.forEach(({ cards: row }, g) => {
    const start = rowStart(g);
    for (const { card } of row) {
      const x = poolX(place++);
      tl.to(card.position, { x, z: 0, duration: COMBINE }, start);
      tl.to(card.rotation, { x: 0, y: poolYaw(x), duration: COMBINE }, start);
      rise(card, start);
    }
  });
  for (const card of nextCards) {
    highlightCard(tl, card, HIGHLIGHT_AT, HIGHLIGHT);
    rise(card, rowStart(games.length - 1));
  }
  showNext(nextCards, at + ZOOM_AT, NEXT_AT - ZOOM_AT, (p) => rightEdge(inPool(lastCard), between(VIEWS.games, VIEWS.pool, even(p))), ZOOM);
  at += 4.4;

  // Nothing goes through each other from here on: the cards that are close together are always parallel,
  // or one of them is lower everywhere.
  /** From the line (p = 0) to the deck (p = 1), for card i: they come together, then the deck lies down. */
  const gather = (i) => (p) => {
    const together = during(p, 0, 0.65), down = during(p, 0.5, 1) * Math.PI / 2;
    return {
      x: poolX(i) * (1 - together),
      y: standing * Math.cos(down) + level(cards.length - 1 - i) * Math.sin(down),  // it stands on its lower edge
      z: ((cards.length - 1) / 2 - i) * CARD.thickness * LOOSE * together * Math.cos(down),
      turnX: -down,
      turnY: poolYaw(poolX(i)) * (1 - together),
    };
  };

  /** The first half of the path is until the cards start to lie down. */
  const inHalves = (card, pose, start) => {
    follow(tl, card, (p) => pose(p / 2), start, GATHER / 2);
    follow(tl, card, (p) => pose(0.5 + p / 2), start + GATHER / 2, GATHER / 2);
  };

  // 3. The pool becomes a deck, the first card on top
  swap(tl, captions[0], captions[1], at);
  hideNext(tl, nextCards, at - NEXT_OUT);
  aim(tl, VIEWS.deck, at, 1.3);
  cards.forEach((card, i) => inHalves(card, gather(i), at));
  at += GATHER + 0.2;

  // 4. It is shuffled a few times: cut in two halves, which then fall into each other
  const random = createRandom(789);  // mixed well: each batch of the next scene has positions from all 7 games
  let order = cards;
  for (const time of RIFFLES) {
    const { halves, falling } = riffle(order, random);
    const step = (time - DROP) / (falling.length - 1);
    halves.forEach((half, h) => {
      const side = h ? 1 : -1;  // the upper half goes to the left
      const under = h ? 0 : halves[1].length;  // the cards below this half in the deck
      const turnX = -Math.PI / 2;
      const mine = half.map((card, i) => ({ card, up: level(half.length - 1 - i), k: falling.findIndex((one) => one.card === card) }));

      // The pile grows faster than the half gets thinner. So the half rises, always just above the pile:
      // by one card for each card of the other half that falls
      const rise = halves[1 - h].length / falling.length * CARD.thickness * 1.1;
      const lift = Math.max(...mine.map(({ up, k }) => level(k) + CARD.thickness - up * Math.cos(HALF.tilt) - rise * k));

      /** The half is tilted around its outer edge, which is at this height, so its inner edge is up. */
      const tilted = (up, edge, tilt) => ({
        x: side * (HALF.x + CARD.size / 2 * (1 - Math.cos(tilt)) + up * Math.sin(tilt)),
        y: edge + CARD.size / 2 * Math.sin(tilt),
        z: 0, turnX, turnY: side * tilt,
      });
      for (const { card, up, k } of mine) {
        const edge = lift + up * Math.cos(HALF.tilt);
        follow(tl, card, (p) => {  // to the side, then down
          const down = during(p, 0.5, 1), tilt = HALF.tilt * down;
          const pose = tilted(up, up * Math.cos(tilt) + under * CARD.thickness * (1 - down) + lift * down, tilt);
          return { ...pose, x: pose.x - side * HALF.x * (1 - during(p, 0, 0.6)) };
        }, at, CUT);
        const start = at + CUT, wait = k * step, top = edge + rise * k;
        if (k) tl.to(card.position, { y: tilted(up, top, HALF.tilt).y, duration: wait, ease: "none" }, start);
        follow(tl, card, (p) => tilted(up, top + (level(k) - top) * p, HALF.tilt * (1 - p)), start + wait, DROP, (p) => p * p);
      }
    });
    at += CUT + time + 0.05;
    for (const { card } of falling) tl.to(card.position, { x: 0, duration: PUSH }, at);
    at += PUSH + 0.05;
    order = falling.map(({ card }) => card).reverse();  // from the top
  }
  at += 0.2;

  // 5. The shuffled cards stand from left to right again, and more of them follow
  const standUp = (i) => (p) => gather(i)(1 - p);
  aim(tl, VIEWS.pool, at, STAND_UP);
  order.forEach((card, i) => inHalves(card, standUp(i), at));
  const nextShuffled = NEXT_SHUFFLED.map(({ game, ply }, n) => {
    const card = createCard(positionsBeforeMoves([...GAMES, NEXT_GAME][game].moves)[ply], GAME_COLORS[game]);
    const pose = (p) => standUp(cards.length + n)(0.5 + p / 2);  // it is only shown at the end of the way
    const { x, y, z, turnY } = pose(0);
    card.position.set(x, y, z);
    card.rotation.y = turnY;
    space.add(card);
    highlightCard(tl, card, HIGHLIGHT_AT, HIGHLIGHT);
    follow(tl, card, pose, at + GATHER / 2, GATHER / 2);
    return card;
  });
  showNext(nextShuffled, at, NEXT_SHUFFLED_AT, (p) =>
    rightEdge(standUp(lastCard)(Math.min(1, p * STAND_UP / GATHER)), between(VIEWS.deck, VIEWS.pool, even(p))), STAND_UP);

  world.positionData = { group, cards, order, hideNext: (tl, at) => hideNext(tl, nextShuffled, at) };
  hold(tl, 3);
  return tl;
}
