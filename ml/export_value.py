"""Write the convolution and the two linear layers of the value head of a trained network to a file for the animation (animations/lib/value.js reads it).

  python -m ml.export_value runs/sl-6x64/best.pt

conv: the 1x1 convolution with its batch norm, like the file of ml/export_stem.py. hidden, output: the linear
layers 512 -> 128 and 128 -> 1 with their bias.
"""
import argparse
from pathlib import Path

import torch

from ml.export_stem import OUTPUT as STEM_OUTPUT, pack_layer, pack_weights, write

OUTPUT = STEM_OUTPUT.with_name("value.json")


def pack_linear(state: dict, name: str) -> dict:
  bias = [round(value, 6) for value in state[f"{name}.bias"].tolist()]
  return {**pack_weights(state[f"{name}.weight"].float()), "bias": bias}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, default=OUTPUT)
  args = parser.parse_args()

  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
  write(args.output, {
    "conv": pack_layer(state, "value_head.0"),
    "hidden": pack_linear(state, "value_head.3"),
    "output": pack_linear(state, "value_head.5"),
  })


if __name__ == "__main__":
  main()
