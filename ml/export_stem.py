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


def pack_weights(weights: torch.Tensor) -> dict:
  """The weights of a convolution as numbers of two bytes. A weight is number * step."""
  step = weights.abs().max().item() / 32767
  small = (weights / step).round().to(torch.int16)
  return {"shape": list(weights.shape), "step": step, "weights": base64.b64encode(small.numpy().tobytes()).decode("ascii")}


def pack_layer(state: dict, name: str) -> dict:
  """A 3x3 convolution and the batch norm after it, as numbers for a JSON file. name: of the two in the network."""
  # On the screen the 8th rank is at the top, in the network it is the last row
  weights = state[f"{name}.0.weight"].float().flip(2)
  norm = {part: state[f"{name}.1.{part}"].float() for part in ("weight", "bias", "running_mean", "running_var")}
  factor = norm["weight"] / (norm["running_var"] + 1e-5).sqrt()
  shift = norm["bias"] - norm["running_mean"] * factor

  return {
    **pack_weights(weights),
    "factor": [round(value, 6) for value in factor.tolist()],
    "shift": [round(value, 6) for value in shift.tolist()],
  }


def write(output: Path, data: dict | list) -> None:
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(data), encoding="utf-8")
  print(f"{output}: {output.stat().st_size / 1024:.0f} KB")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--output", type=Path, default=OUTPUT)
  args = parser.parse_args()

  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["state_dict"]
  write(args.output, pack_layer(state, "stem.0"))


if __name__ == "__main__":
  main()
