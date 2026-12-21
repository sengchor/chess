"""Append-only on-disk arrays, loaded back as numpy memmaps.

A split directory (e.g. data/2024-01/train) holds one raw .bin file per array
plus info.json with the position count, so training can memory-map datasets
far larger than RAM.
"""
import json
from pathlib import Path

import numpy as np

# name: (dtype, per-position shape)
ARRAYS: dict[str, tuple[type, tuple[int, ...]]] = {
  "codes": (np.uint8, (64,)),   # board, see ml/encoding.py
  "meta": (np.uint8, (4,)),     # castling / ep / halfmove / repetition
  "moves": (np.int16, ()),      # policy target (move class)
  "values": (np.int8, ()),      # game result for the side to move: 1, 0, -1
  "scores": (np.int16, ()),     # engine eval in centipawns for the side to move, NO_SCORE if absent
}
NO_SCORE = -32768


class SplitWriter:
  def __init__(self, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    self.dir = directory
    self.files = {name: (directory / f"{name}.bin").open("wb") for name in ARRAYS}
    self.count = 0

  def write(self, arrays: dict[str, np.ndarray]) -> None:
    n = len(arrays["moves"])
    if n == 0:
      return
    for name, (dtype, shape) in ARRAYS.items():
      arr = np.ascontiguousarray(arrays[name], dtype=dtype)
      assert arr.shape == (n, *shape), (name, arr.shape)
      self.files[name].write(arr.tobytes())
    self.count += n

  def close(self) -> None:
    for f in self.files.values():
      f.close()
    info = {
      "count": self.count,
      "arrays": {name: {"dtype": np.dtype(dtype).name, "shape": list(shape)} for name, (dtype, shape) in ARRAYS.items()},
    }
    (self.dir / "info.json").write_text(json.dumps(info, indent=2))


def load_split(directory: Path) -> dict[str, np.ndarray]:
  """Memory-map every array in a split directory."""
  directory = Path(directory)
  info = json.loads((directory / "info.json").read_text())
  n = info["count"]
  out = {}
  for name, spec in info["arrays"].items():
    shape = (n, *spec["shape"])
    if n == 0:
      out[name] = np.zeros(shape, spec["dtype"])
    else:
      out[name] = np.memmap(directory / f"{name}.bin", dtype=spec["dtype"], mode="r", shape=shape)
  return out