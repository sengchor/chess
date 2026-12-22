"""Turn Lichess PGN dumps into training arrays.

Download a monthly file from https://database.lichess.org (standard, rated),
put it in data/raw/, then from the project root:

  python -m ml.prepare_data data/raw/lichess_db_standard_rated_2024-01.pgn.zst data/2024-01 \
    --min-elo 2000 --max-positions 5000000

Writes data/2024-01/train and data/2024-01/val (every 50th accepted game goes
to val, so the split is by game). Both .pgn and .pgn.zst inputs work.
"""
import argparse
import io
import os
import sys
import time
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from core.movegen import Move
from ml.encoding import encode_state, move_to_index
from ml.storage import ARRAYS, NO_SCORE, SplitWriter

RESULT_VALUE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
SKIP_TERMINATIONS = {"Abandoned", "Rules infraction", "Unterminated"}
MATE_SCORE = 10000

# Raw PGN reading (main process)


def open_pgn(path: Path) -> io.TextIOBase:
  if path.suffix == ".zst":
    import zstandard
    stream = zstandard.ZstdDecompressor().stream_reader(path.open("rb"))
    return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
  return path.open(encoding="utf-8", errors="replace")


def iter_raw_games(lines: Iterator[str]) -> Iterator[str]:
  """Split a PGN stream into one text block per game without parsing moves."""
  buf: list[str] = []
  in_moves = False
  for line in lines:
    if line.startswith("["):
      if in_moves:
        yield "".join(buf)
        buf, in_moves = [], False
    elif line.strip():
      in_moves = True
    buf.append(line)
  if in_moves:
    yield "".join(buf)


def parse_headers(text: str) -> dict[str, str]:
  headers = {}
  for line in text.splitlines():
    if not line.startswith("["):
      break
    key, _, rest = line[1:].partition(" ")
    headers[key] = rest.strip().removesuffix("]").strip().strip('"')
  return headers


def estimated_seconds(time_control: str) -> float:
  """Lichess's game-length estimate: base + 40 * increment. '-' is correspondence."""
  if time_control == "-":
    return float("inf")
  base, _, inc = time_control.partition("+")
  try:
    return int(base) + 40 * int(inc or 0)
  except ValueError:
    return 0


def accept(h: dict[str, str], args: argparse.Namespace) -> bool:
  if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
    return False
  if h.get("Result") not in RESULT_VALUE:
    return False
  if h.get("Termination") in SKIP_TERMINATIONS:
    return False
  try:
    if min(int(h["WhiteElo"]), int(h["BlackElo"])) < args.min_elo:
      return False
  except (KeyError, ValueError):
    return False
  return estimated_seconds(h.get("TimeControl", "-")) >= args.min_seconds


# Game encoding (worker processes)

_skip_plies = 0


def _init_worker(skip_plies: int) -> None:
  global _skip_plies
  _skip_plies = skip_plies


def board_state(board: chess.Board) -> tuple:
  """python-chess board -> the same raw fields your core.board.Board holds."""
  squares: list[str | None] = [None] * 64
  for sq, piece in board.piece_map().items():
    squares[sq] = piece.symbol()
  castling = "".join(
    letter
    for letter, ok in (
      ("K", board.has_kingside_castling_rights(chess.WHITE)),
      ("Q", board.has_queenside_castling_rights(chess.WHITE)),
      ("k", board.has_kingside_castling_rights(chess.BLACK)),
      ("q", board.has_queenside_castling_rights(chess.BLACK)),
    )
    if ok
  )
  return (
    squares,
    board.turn == chess.WHITE,
    castling,
    board.ep_square,
    board.halfmove_clock,
    board.is_repetition(2),
  )


def to_engine_move(move: chess.Move) -> Move:
  promo = chess.piece_symbol(move.promotion) if move.promotion else None
  return Move(move.from_square, move.to_square, promo)


def encode_games(batch: list[tuple[str, bool]]) -> tuple[dict[str, np.ndarray], np.ndarray]:
  cols: dict[str, list] = {name: [] for name in ARRAYS}
  is_val: list[bool] = []

  for text, val in batch:
    game = chess.pgn.read_game(io.StringIO(text))
    if game is None or game.errors:
      continue
    result = RESULT_VALUE[game.headers["Result"]]
    board = game.board()
    prev_eval = None  # eval comments describe the position *after* their move

    for ply, node in enumerate(game.mainline()):
      if ply >= _skip_plies:
        state = board_state(board)
        white = state[1]
        codes, meta = encode_state(*state)
        if prev_eval is None:
          score = NO_SCORE
        else:
          score = prev_eval.pov(board.turn).score(mate_score=MATE_SCORE)
          score = max(-MATE_SCORE, min(MATE_SCORE, score))
        cols["codes"].append(codes)
        cols["meta"].append(meta)
        cols["moves"].append(move_to_index(to_engine_move(node.move), white))
        cols["values"].append(result if white else -result)
        cols["scores"].append(score)
        is_val.append(val)
      board.push(node.move)
      prev_eval = node.eval()

  arrays = {
    name: np.array(cols[name], dtype=dtype).reshape(-1, *shape)
    for name, (dtype, shape) in ARRAYS.items()
  }
  return arrays, np.array(is_val, dtype=bool)


# Driver


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("pgn", type=Path, help=".pgn or .pgn.zst file")
  p.add_argument("out", type=Path, help="output directory (gets train/ and val/)")
  p.add_argument("--min-elo", type=int, default=2000, help="both players at least this rating")
  p.add_argument("--min-seconds", type=float, default=180, help="estimated game length; 180 drops bullet")
  p.add_argument("--skip-plies", type=int, default=8, help="skip the opening plies of every game")
  p.add_argument("--val-every", type=int, default=50, help="every Nth accepted game goes to val (0 = no val)")
  p.add_argument("--max-games", type=int, default=0, help="stop after this many accepted games (0 = no limit)")
  p.add_argument("--max-positions", type=int, default=0, help="stop after this many positions (0 = no limit)")
  p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
  p.add_argument("--batch-games", type=int, default=200, help="games per worker task")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  writers = {False: SplitWriter(args.out / "train"), True: SplitWriter(args.out / "val")}
  stats = {"seen": 0, "accepted": 0}

  def batches() -> Iterator[list[tuple[str, bool]]]:
    batch: list[tuple[str, bool]] = []
    with open_pgn(args.pgn) as f:
      for text in iter_raw_games(f):
        stats["seen"] += 1
        if not accept(parse_headers(text), args):
          continue
        val = args.val_every > 0 and stats["accepted"] % args.val_every == 0
        stats["accepted"] += 1
        batch.append((text, val))
        if len(batch) == args.batch_games:
          yield batch
          batch = []
        if args.max_games and stats["accepted"] >= args.max_games:
          break
    if batch:
      yield batch

  start = last_report = time.time()

  def report(end: str = "") -> None:
    total = writers[False].count + writers[True].count
    elapsed = time.time() - start
    print(
      f"\rgames seen {stats['seen']:,}  accepted {stats['accepted']:,}  "
      f"positions {total:,} (val {writers[True].count:,})  {total / max(elapsed, 1e-9):,.0f} pos/s",
      end=end, file=sys.stderr, flush=True,
    )

  try:
    with Pool(args.workers, initializer=_init_worker, initargs=(args.skip_plies,)) as pool:
      for arrays, val_mask in pool.imap(encode_games, batches()):
        if args.max_positions:
          room = args.max_positions - writers[False].count - writers[True].count
          arrays = {name: arr[:room] for name, arr in arrays.items()}
          val_mask = val_mask[:room]
        for val, writer in writers.items():
          sel = val_mask == val
          writer.write({name: arr[sel] for name, arr in arrays.items()})
        if time.time() - last_report > 2:
          report()
          last_report = time.time()
        if args.max_positions and writers[False].count + writers[True].count >= args.max_positions:
          break
  except KeyboardInterrupt:
    print("\ninterrupted, keeping what was written", file=sys.stderr)
  finally:
    for writer in writers.values():
      writer.close()
    report(end="\n")


if __name__ == "__main__":
  main()