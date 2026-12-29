"""Write the residual tower of a trained network to a file for the animation (animations/lib/tower.js reads it).

  python -m ml.export_tower runs/sl-6x64/best.pt

A list with one item per convolution, two for each block. Each item is like the file of ml/export_stem.py.
"""
import argparse
from pathlib import Path

import torch

from ml.export_stem import OUTPUT as STEM_OUTPUT, pack_layer, write

OUTPUT = STEM_OUTPUT.with_name("tower.json")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, default=OUTPUT)
  args = parser.parse_args()

  checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  blocks = checkpoint["config"]["blocks"]
  write(args.output, [pack_layer(checkpoint["state_dict"], f"tower.{i}.conv{n}") for i in range(blocks) for n in (1, 2)])


if __name__ == "__main__":
  main()
