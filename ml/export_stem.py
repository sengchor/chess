"""Write the stem of a trained network to a small file for the animation (animations/lib/stem.js reads it).

  python -m ml.export_stem runs/sl-6x64/best.pt

The weights are 64 x 19 x 3 x 3 numbers of two bytes. The batch norm is one factor and one shift per channel,
as it is used in play, where the mean and the deviation are fixed.
"""
import argparse
import base64
import json
from pathlib import Path

import torch

OUTPUT = Path(__file__).resolve().parent.parent / "animations" / "weights" / "stem.json"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, default=OUTPUT)
  args = parser.parse_args()

  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
  # On the screen the 8th rank is at the top, in the network it is the last row
  weights = state["stem.0.0.weight"].float().flip(2)
  norm = {name: state[f"stem.0.1.{name}"].float() for name in ("weight", "bias", "running_mean", "running_var")}
  factor = norm["weight"] / (norm["running_var"] + 1e-5).sqrt()
  shift = norm["bias"] - norm["running_mean"] * factor

  step = weights.abs().max().item() / 32767
  small = (weights / step).round().to(torch.int16)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps({
    "shape": list(weights.shape),
    "step": step,
    "weights": base64.b64encode(small.numpy().tobytes()).decode("ascii"),
    "factor": [round(value, 6) for value in factor.tolist()],
    "shift": [round(value, 6) for value in shift.tolist()],
  }), encoding="utf-8")
  print(f"{args.output}: {args.output.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
  main()
