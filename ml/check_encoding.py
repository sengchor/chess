"""Cross-check your engine against python-chess on random games.

For every position it checks that:
  - core.movegen.legal_moves matches python-chess's legal moves (a perft-style test of your movegen)
  - encoding your Board and encoding the python-chess board give identical arrays
  - move_to_index never maps two legal moves to the same class

  python -m ml.check_encoding --games 300
"""
import argparse
import random

import chess
import numpy as np

from core import movegen
from core.board import Board
from ml.encoding import NUM_MOVES, encode_board, encode_state, move_to_index
from ml.prepare_data import board_state, to_engine_move


def check_game(rng: random.Random, max_plies: int) -> int:
  ref = chess.Board()
  mine = Board()
  for ply in range(max_plies):
    ref_moves = {to_engine_move(m) for m in ref.legal_moves}
    my_moves = set(movegen.legal_moves(mine))
    assert ref_moves == my_moves, (
      f"movegen mismatch at {ref.fen()}\n"
      f"  missing: {ref_moves - my_moves}\n  extra:   {my_moves - ref_moves}"
    )

    c1, m1 = encode_board(mine)
    c2, m2 = encode_state(*board_state(ref))
    assert np.array_equal(c1, c2) and np.array_equal(m1, m2), (
      f"encoding mismatch at {ref.fen()}\n  mine: {m1}\n  ref:  {m2}"
    )

    white = mine.turn == "w"
    indices = [move_to_index(m, white) for m in my_moves]
    assert len(set(indices)) == len(indices), f"index collision at {ref.fen()}"
    assert all(0 <= i < NUM_MOVES for i in indices)

    if not ref_moves or ref.is_game_over(claim_draw=True):
      break
    move = rng.choice(sorted(ref.legal_moves, key=lambda m: m.uci()))
    ref.push(move)
    m = to_engine_move(move)
    assert mine.apply_move(m.from_sq, m.to_sq, m.promotion)
  return ply + 1


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--games", type=int, default=200)
  p.add_argument("--max-plies", type=int, default=300)
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()

  rng = random.Random(args.seed)
  positions = sum(check_game(rng, args.max_plies) for _ in range(args.games))
  print(f"OK: {args.games} games, {positions:,} positions, movegen and encoding agree with python-chess")


if __name__ == "__main__":
  main()