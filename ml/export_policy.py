"""Write the two convolutions of the policy head of a trained network to a file for the animation (animations/lib/policy.js reads it).

  python -m ml.export_policy runs/sl-6x64/best.pt

conv: the 3x3 convolution with its batch norm, like the file of ml/export_stem.py. output: the 1x1 convolution, which has
a bias and no batch norm.
"""
import argparse
from pathlib import Path

import torch

from ml.export_stem import OUTPUT as STEM_OUTPUT, pack_layer, pack_weights, write

OUTPUT = STEM_OUTPUT.with_name("policy.json")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, default=OUTPUT)
  args = parser.parse_args()

  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
  bias = [round(value, 6) for value in state["policy_head.2.bias"].tolist()]
  write(args.output, {
    "conv": pack_layer(state, "policy_head.0"),
    "output": {**pack_weights(state["policy_head.2.weight"].float()), "bias": bias},
  })


if __name__ == "__main__":
  main()
