"""Position and move encoding shared by data prep, training, and play.

Everything is in the side-to-move frame: when Black is to move, the board is
mirrored vertically (sq ^ 56) and the colors are swapped, so the network
always sees itself as White moving up the board.

Compact storage per position (what data prep writes to disk):
  codes: uint8[64]  0 = empty, 1-6 = own P N B R Q K, 7-12 = opponent P N B R Q K
  meta:  uint8[4]   [castling bits, ep square (64 = none), halfmove clock (max 255), repetition flag]
                    castling bits: 1 own O-O, 2 own O-O-O, 4 opp O-O, 8 opp O-O-O

to_planes() expands these into the float input tensor at training time.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from core.movegen import Move, Piece

if TYPE_CHECKING:
  from core.board import Board

_PIECES = "PNBRQK"
_CODES_WHITE = {p: i + 1 for i, p in enumerate(_PIECES)} | {p.lower(): i + 7 for i, p in enumerate(_PIECES)}
_CODES_BLACK = {p.lower(): i + 1 for i, p in enumerate(_PIECES)} | {p: i + 7 for i, p in enumerate(_PIECES)}

OWN_PAWN = 1
NO_EP = 64
META_SIZE = 4

# Input planes: 12 piece planes, 4 castling, en passant, halfmove clock, repetition
NUM_PLANES = 19

# Policy classes: from*64 + to for every move (queen promotion included),
# plus 8 files x 3 directions x 3 pieces for underpromotions.
UNDERPROMOTIONS = "nbr"
NUM_MOVES = 64 * 64 + 8 * 3 * len(UNDERPROMOTIONS)  # 4168


def encode_state(
  squares: list[Piece],
  white_to_move: bool,
  castling: str,
  ep_square: int | None,
  halfmove: int,
  repetition: bool,
) -> tuple[np.ndarray, np.ndarray]:
  """Encode raw position fields into (codes[64], meta[4]) in the side-to-move frame."""
  table = _CODES_WHITE if white_to_move else _CODES_BLACK
  flip = 0 if white_to_move else 56

  codes = np.zeros(64, np.uint8)
  for sq, piece in enumerate(squares):
    if piece is not None:
      codes[sq ^ flip] = table[piece]

  own_k, own_q, opp_k, opp_q = ("K", "Q", "k", "q") if white_to_move else ("k", "q", "K", "Q")
  bits = (
    int(own_k in castling)
    | int(own_q in castling) << 1
    | int(opp_k in castling) << 2
    | int(opp_q in castling) << 3
  )

  # Only mark en passant when an own pawn could actually capture there, so
  # sources that set ep after every double push (your Board, python-chess)
  # and sources that set it only when capturable all encode the same way.
  ep = NO_EP
  if ep_square is not None:
    e = ep_square ^ flip
    file = e % 8
    if any(0 <= file + df < 8 and codes[e - 8 + df] == OWN_PAWN for df in (-1, 1)):
      ep = e

  meta = np.array([bits, ep, min(halfmove, 255), int(repetition)], np.uint8)
  return codes, meta


def encode_board(board: Board) -> tuple[np.ndarray, np.ndarray]:
  """Encode the GUI/engine Board (used at play time)."""
  repetition = board.position_keys.count(board.position_keys[-1]) >= 2
  return encode_state(
    board.squares, board.turn == "w", board.castling, board.ep_square, board.halfmove, repetition
  )


def move_to_index(move: Move, white_to_move: bool) -> int:
  """Policy class of a move, in the side-to-move frame."""
  flip = 0 if white_to_move else 56
  f, t = move.from_sq ^ flip, move.to_sq ^ flip
  if move.promotion is None or move.promotion == "q":
    return f * 64 + t
  df = t % 8 - f % 8  # -1, 0, +1
  return 4096 + ((f % 8) * 3 + df + 1) * 3 + UNDERPROMOTIONS.index(move.promotion)


def to_planes(codes: np.ndarray, meta: np.ndarray) -> np.ndarray:
  """Batch expand: codes[N,64] uint8, meta[N,4] uint8 -> float32[N,19,8,8].

  Plane layout: 0-5 own P N B R Q K, 6-11 opponent, 12-15 castling bits,
  16 en passant square, 17 halfmove clock / 100, 18 repetition.
  Within a plane, row = rank (row 0 = own back rank), column = file.
  """
  codes = np.asarray(codes)
  meta = np.asarray(meta)
  n = codes.shape[0]
  planes = np.zeros((n, NUM_PLANES, 64), np.float32)

  rows, sqs = np.nonzero(codes)
  planes[rows, codes[rows, sqs].astype(np.int64) - 1, sqs] = 1.0

  for bit in range(4):
    planes[:, 12 + bit, :] = ((meta[:, 0] >> bit) & 1)[:, None]

  has_ep = meta[:, 1] < NO_EP
  planes[np.nonzero(has_ep)[0], 16, meta[has_ep, 1]] = 1.0

  planes[:, 17, :] = (np.minimum(meta[:, 2], 100) / 100.0)[:, None]
  planes[:, 18, :] = meta[:, 3][:, None]

  return planes.reshape(n, NUM_PLANES, 8, 8)