// Values shared by the whole animation.

export const START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
export const PIECE_LETTERS = "PNBRQKpnbrqk";
export const PIECE_TYPES = [..."PNBRQK"];

/** Piece code as in ml/encoding.py with White to move: own pieces 1-6, opponent 7-12, empty 0. */
export const pieceCode = (letter) => PIECE_LETTERS.indexOf(letter) + 1;

// Background and squares use the values of gui/constants.py
export const COLORS = {
  background: 0x1e1e1e,
  lightSquare: 0xebecd0,
  darkSquare: 0x779556,
  text: "#dcdcdc",
  mutedText: "#8c8c8c",
  emptySlot: 0x2d2d30,
  highlight: 0xf5f596,  // squares of a move, HIGHLIGHT_LIGHT in gui/constants.py
  capture: 0xdc2828,    // square of a captured piece, CHECK_FLASH_COLOR
  pickerColumn: 0xf5f5f5,  // promotion picker, PROMO_BG
  pickerHover: 0xf0aa3c,   // the choice under the mouse, PROMO_HOVER_BG
  added: 0x4a90e2,      // the 72 underpromotions, next to the 4096 other moves
  hint: 0x141414,       // dot on a square that a piece can move to, HINT_COLOR
  // White letters need a thin outline to stand out on the light squares
  whiteLetter: { fill: "#ffffff", outline: "#454545" },
  blackLetter: { fill: "#262626", outline: null },
};
/** To highlight groups that belong together: the planes of the network input, the positions of a game. */
export const GROUP_COLORS = {
  blue: 0x5aa2f0, green: 0x7ccf6a, red: 0xf2785c, yellow: 0xf2d04e, purple: 0xa97cf0, teal: 0x45cdc6, pink: 0xf075b6,
  orange: 0xf2a044,
};
export const ZERO_OPACITY = 0.4;  // the 0 of an empty square

export const STAGE = { width: 16.4, height: 9.2 };  // world units that always fit in the window
export const LAYER = { squares: 0, pieces: 0.1, letters: 0.2, flying: 0.3 };  // z, higher is in front
