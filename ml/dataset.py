"""Training data for the policy/value network.

Loads one or more prepared splits (output of ml/prepare_data.py), keeps the
compact uint8 arrays on the GPU when they fit, and yields shuffled batches
whose input planes are expanded on the device. No DataLoader or workers:
shuffling, gathering and plane expansion are a few GPU kernels per batch.

  train = PositionData("data/2016-02/train", device="cuda")
  for batch in train.batches(1024):
    policy_logits, value = model(batch.planes)

Inspect a split (counts, label balance, sample positions, throughput):

  python -m ml.dataset data/2016-02/train
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from ml.encoding import NO_EP, NUM_MOVES, NUM_PLANES, to_planes
from ml.storage import NO_SCORE, load_split

# Compact data up to this size is kept on the GPU (5M positions is about 0.4 GB).
ON_DEVICE_BUDGET = 3 * 1024**3

# Lichess's centipawn -> win-probability curve, rescaled from [0, 1] to [-1, 1].
EVAL_SLOPE = 0.00368208

VALUE_TARGETS = ("result", "eval", "mix")


class Batch(NamedTuple):
  planes: torch.Tensor  # float32 [B, 19, 8, 8]
  moves: torch.Tensor   # int64 [B], policy class
  values: torch.Tensor  # float32 [B], value target in [-1, 1] for the side to move


def to_planes_torch(codes: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
  """Torch twin of ml.encoding.to_planes, runs on whatever device the inputs are on.

  codes uint8 [B, 64], meta uint8 [B, 4] -> float32 [B, 19, 8, 8].
  Use this at play time too, so training and play share one input path.
  """
  b = codes.shape[0]
  m = meta.long()
  pieces = F.one_hot(codes.long(), 13)[..., 1:].permute(0, 2, 1)           # [B, 12, 64]
  shifts = torch.arange(4, device=meta.device)
  castling = ((m[:, :1] >> shifts) & 1)[:, :, None].expand(b, 4, 64)      # [B, 4, 64]
  ep = F.one_hot(m[:, 1], NO_EP + 1)[:, None, :NO_EP]                       # [B, 1, 64]; "none" drops out
  halfmove = (m[:, 2].clamp(max=100).double() / 100)[:, None, None].expand(b, 1, 64)
  repetition = m[:, 3][:, None, None].expand(b, 1, 64)
  planes = torch.cat(
    [pieces.float(), castling.float(), ep.float(), halfmove.float(), repetition.float()], dim=1
  )
  return planes.view(b, NUM_PLANES, 8, 8)


def value_targets(values: np.ndarray, scores: np.ndarray, mode: str) -> np.ndarray:
  """Build the value target in [-1, 1].

  result: final game result (always available)
  eval:   Stockfish eval as a win expectation, falling back to the result when a position has no eval
  mix:    average of the two where an eval exists, result elsewhere
  """
  result = values.astype(np.float32)
  if mode == "result":
    return result
  has_eval = scores != NO_SCORE
  expectation = (2 / (1 + np.exp(-EVAL_SLOPE * scores.astype(np.float64))) - 1).astype(np.float32)
  if mode == "eval":
    return np.where(has_eval, expectation, result)
  if mode == "mix":
    return np.where(has_eval, 0.5 * (expectation + result), result)
  raise ValueError(f"value_target must be one of {VALUE_TARGETS}, got {mode!r}")


class PositionData:
  def __init__(
    self,
    splits: str | Path | list[str | Path],
    device: str | torch.device = "cuda",
    value_target: str = "result",
    on_device: bool | None = None,
  ) -> None:
    """splits: one split directory or a list of them (e.g. several months' train/)."""
    if isinstance(splits, (str, Path)):
      splits = [splits]
    parts = [load_split(Path(s)) for s in splits]

    def cat(name: str) -> np.ndarray:
      return np.concatenate([np.asarray(p[name]) for p in parts])

    codes, meta, moves, scores = cat("codes"), cat("meta"), cat("moves"), cat("scores")
    values = value_targets(cat("values"), scores, value_target)
    if len(moves) and (moves.min() < 0 or moves.max() >= NUM_MOVES):
      raise ValueError("move classes out of range; was the data prepared with a different encoding?")

    self.device = torch.device(device)
    self.value_target = value_target
    self.eval_fraction = float((scores != NO_SCORE).mean()) if len(moves) else 0.0
    self.result_counts = {r: int((cat("values") == r).sum()) for r in (1, 0, -1)}

    nbytes = codes.nbytes + meta.nbytes + moves.size * 8 + values.nbytes
    if on_device is None:
      on_device = self.device.type == "cuda" and nbytes <= ON_DEVICE_BUDGET
    self.on_device = on_device
    store = self.device if on_device else torch.device("cpu")

    self.codes = torch.from_numpy(codes).to(store)
    self.meta = torch.from_numpy(meta).to(store)
    self.moves = torch.from_numpy(moves.astype(np.int64)).to(store)
    self.values = torch.from_numpy(values).to(store)
    self.nbytes = nbytes

  def __len__(self) -> int:
    return self.moves.shape[0]

  def num_batches(self, batch_size: int, drop_last: bool = True) -> int:
    n = len(self)
    return n // batch_size if drop_last else -(-n // batch_size)

  def batches(
    self,
    batch_size: int,
    shuffle: bool = True,
    drop_last: bool | None = None,
    seed: int | None = None,
  ) -> Iterator[Batch]:
    """One pass over the data. Defaults: training (shuffle, drop the ragged last batch).
    For validation use shuffle=False, which also keeps the last partial batch."""
    if drop_last is None:
      drop_last = shuffle
    n = len(self)
    store = self.codes.device
    if shuffle:
      gen = None
      if seed is not None:
        gen = torch.Generator(device=store)
        gen.manual_seed(seed)
      order = torch.randperm(n, device=store, generator=gen)
    else:
      order = torch.arange(n, device=store)

    stop = n - n % batch_size if drop_last else n
    for start in range(0, stop, batch_size):
      idx = order[start:start + batch_size]
      codes, meta = self.codes[idx], self.meta[idx]
      moves, values = self.moves[idx], self.values[idx]
      if store != self.device:
        codes, meta, moves, values = (t.to(self.device, non_blocking=True) for t in (codes, meta, moves, values))
      yield Batch(to_planes_torch(codes, meta), moves, values)


# Command-line inspection

_LETTERS = ".PNBRQKpnbrqk"
_FILES = "abcdefgh"


def _square(sq: int) -> str:
  return f"{_FILES[sq % 8]}{sq // 8 + 1}"


def move_text(index: int) -> str:
  """Policy class -> move in the side-to-move frame (as if White).
  Queen promotions share the plain from-to class, so they print without a 'q'."""
  if index < 4096:
    f, t = divmod(index, 64)
    return _square(f) + _square(t)
  k = index - 4096
  file_dir, piece = divmod(k, 3)
  file, d = divmod(file_dir, 3)
  return _square(48 + file) + _square(56 + file + d - 1) + "nbr"[piece]


def board_text(codes: np.ndarray) -> str:
  rows = [f"{r + 1} " + " ".join(_LETTERS[c] for c in codes[r * 8:r * 8 + 8]) for r in range(7, -1, -1)]
  return "\n".join(rows + ["  a b c d e f g h"])


def main() -> None:
  p = argparse.ArgumentParser(description="Inspect prepared chess data.")
  p.add_argument("splits", nargs="+", help="split directories, e.g. data/2016-02/train")
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  p.add_argument("--value-target", default="result", choices=VALUE_TARGETS)
  p.add_argument("--batch-size", type=int, default=1024)
  p.add_argument("--samples", type=int, default=2)
  args = p.parse_args()

  t0 = time.time()
  data = PositionData(args.splits, args.device, args.value_target)
  n = len(data)
  print(f"{n:,} positions ({data.nbytes / 1e6:.0f} MB compact), loaded in {time.time() - t0:.1f}s, "
        f"stored on {'device ' + str(data.device) if data.on_device else 'CPU'}")
  if n == 0:
    return

  w, d, l = (data.result_counts[r] / n for r in (1, 0, -1))
  print(f"side to move: won {w:.1%}  drew {d:.1%}  lost {l:.1%}")
  print(f"positions with an engine eval: {data.eval_fraction:.1%}")
  moves = data.moves.cpu().numpy()
  print(f"distinct move classes used: {len(np.unique(moves)):,} of {NUM_MOVES:,}; "
        f"underpromotions {np.mean(moves >= 4096):.3%}")
  print(f"value target ({args.value_target}): mean {data.values.mean().item():+.3f}")

  # The GPU expansion must match the numpy reference exactly.
  idx = torch.arange(min(n, 4096), device=data.codes.device)
  ref = to_planes(data.codes[idx].cpu().numpy(), data.meta[idx].cpu().numpy())
  got = to_planes_torch(data.codes[idx], data.meta[idx]).cpu().numpy()
  assert np.array_equal(ref, got), "to_planes_torch disagrees with ml.encoding.to_planes"
  print("plane expansion: torch matches numpy reference")

  rng = np.random.default_rng(0)
  print("\nsamples (side to move is uppercase, moving up the board):")
  for i in rng.choice(n, size=min(args.samples, n), replace=False):
    meta = data.meta[i].cpu().numpy()
    castling = "".join(c for bit, c in enumerate("KQkq") if meta[0] >> bit & 1) or "-"
    print(f"\n#{i}  played {move_text(int(moves[i]))}  value {data.values[i].item():+.2f}  "
          f"castling {castling}  halfmove {meta[2]}  repetition {meta[3]}")
    print(board_text(data.codes[i].cpu().numpy()))

  steps = min(200, data.num_batches(args.batch_size))
  if steps:
    if data.device.type == "cuda":
      torch.cuda.synchronize()
    t0 = time.time()
    for k, batch in enumerate(data.batches(args.batch_size)):
      if k + 1 == steps:
        break
    if data.device.type == "cuda":
      torch.cuda.synchronize()
    rate = steps * args.batch_size / (time.time() - t0)
    print(f"\nbatching throughput: {rate:,.0f} positions/s (batch {args.batch_size}, "
          f"planes {tuple(batch.planes.shape)})")


if __name__ == "__main__":
  main()