"""Policy/value network.

  stem:        3x3 conv 19 -> C, BN, ReLU
  tower:       N residual blocks (3x3 conv, BN, ReLU, 3x3 conv, BN, + skip, ReLU)
  policy head: 3x3 conv C -> C, BN, ReLU, then 1x1 conv C -> 73 planes.
               Plane t (0-63) read at square f is the logit for class f*64 + t (move f -> t).
               Planes 64-72 read at the 7th-rank squares are the 72 underpromotion classes.
               So the head is fully convolutional and maps 1:1 onto ml/encoding's move classes.
  value head:  1x1 conv C -> 8, BN, ReLU, linear 512 -> 128, ReLU, linear 128 -> 1, tanh

  model = ChessNet(ModelConfig(blocks=6, channels=64))
  logits, value = model(batch.planes)   # [B, 4168], [B] in [-1, 1]

Print sizes and benchmark:  python -m ml.model --blocks 6 --channels 64
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.encoding import NUM_MOVES, NUM_PLANES

UNDERPROMO_PLANES = 9                  # 3 directions x 3 pieces
POLICY_PLANES = 64 + UNDERPROMO_PLANES  # 73


@dataclass
class ModelConfig:
  blocks: int = 6
  channels: int = 64
  value_channels: int = 8
  value_hidden: int = 128


def policy_gather_index() -> torch.Tensor:
  """For each move class, its position in the flattened [73 * 64] policy planes."""
  idx = torch.empty(NUM_MOVES, dtype=torch.long)
  for f in range(64):
    for t in range(64):
      idx[f * 64 + t] = t * 64 + f
  # Underpromotions: class 4096 + (file*3 + dir)*3 + piece, from square 48 + file (7th rank)
  for file in range(8):
    for d in range(3):
      for piece in range(3):
        idx[4096 + (file * 3 + d) * 3 + piece] = (64 + d * 3 + piece) * 64 + 48 + file
  return idx


def conv_bn(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
  return nn.Sequential(
    nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
    nn.BatchNorm2d(c_out),
  )


class ResidualBlock(nn.Module):
  def __init__(self, channels: int) -> None:
    super().__init__()
    self.conv1 = conv_bn(channels, channels, 3)
    self.conv2 = conv_bn(channels, channels, 3)
    # Zero-init the last BN so every block starts as the identity: trains faster and more stably.
    nn.init.zeros_(self.conv2[1].weight)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = F.relu(self.conv1(x))
    y = self.conv2(y)
    return F.relu(x + y)


class ChessNet(nn.Module):
  def __init__(self, config: ModelConfig | None = None) -> None:
    super().__init__()
    self.config = config = config or ModelConfig()
    c = config.channels

    self.stem = nn.Sequential(conv_bn(NUM_PLANES, c, 3), nn.ReLU(inplace=True))
    self.tower = nn.Sequential(*(ResidualBlock(c) for _ in range(config.blocks)))

    self.policy_head = nn.Sequential(
      conv_bn(c, c, 3),
      nn.ReLU(inplace=True),
      nn.Conv2d(c, POLICY_PLANES, 1),
    )
    self.register_buffer("policy_index", policy_gather_index(), persistent=False)

    self.value_head = nn.Sequential(
      conv_bn(c, config.value_channels, 1),
      nn.ReLU(inplace=True),
      nn.Flatten(),
      nn.Linear(config.value_channels * 64, config.value_hidden),
      nn.ReLU(inplace=True),
      nn.Linear(config.value_hidden, 1),
    )

  def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """planes [B, 19, 8, 8] -> (policy logits [B, 4168], value [B] in [-1, 1])."""
    x = self.tower(self.stem(planes))
    policy = self.policy_head(x).flatten(1)          # [B, 73 * 64]
    logits = policy.index_select(1, self.policy_index)
    value = torch.tanh(self.value_head(x).squeeze(1))
    return logits, value


def count_parameters(module: nn.Module) -> int:
  return sum(p.numel() for p in module.parameters())


# Checkpoints


def save_checkpoint(path: str | Path, model: nn.Module, **extra) -> None:
  """Save weights plus the config needed to rebuild the model. extra: step, metrics, optimizer state..."""
  model = getattr(model, "_orig_mod", model)  # unwrap torch.compile
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "config": asdict(model.config),
      "state_dict": model.state_dict(),
      "encoding": {"planes": NUM_PLANES, "moves": NUM_MOVES},
      **extra,
    },
    path,
  )


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[ChessNet, dict]:
  """Rebuild the model from a checkpoint. Returns (model in eval mode, full checkpoint dict)."""
  ckpt = torch.load(path, map_location=device, weights_only=True)
  enc = ckpt.get("encoding", {})
  if enc and (enc["planes"], enc["moves"]) != (NUM_PLANES, NUM_MOVES):
    raise ValueError(f"checkpoint was trained with encoding {enc}, current is {NUM_PLANES} planes / {NUM_MOVES} moves")
  model = ChessNet(ModelConfig(**ckpt["config"])).to(device)
  model.load_state_dict(ckpt["state_dict"])
  model.eval()
  return model, ckpt


def main() -> None:
  p = argparse.ArgumentParser(description="Print model size and benchmark a training step.")
  p.add_argument("--blocks", type=int, default=6)
  p.add_argument("--channels", type=int, default=64)
  p.add_argument("--batch-size", type=int, default=1024)
  p.add_argument("--steps", type=int, default=30)
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  args = p.parse_args()

  device = torch.device(args.device)
  model = ChessNet(ModelConfig(args.blocks, args.channels)).to(device)
  print(f"ChessNet {args.blocks} blocks x {args.channels} channels")
  for name in ("stem", "tower", "policy_head", "value_head"):
    print(f"  {name:12s} {count_parameters(getattr(model, name)):>10,}")
  print(f"  {'total':12s} {count_parameters(model):>10,}")

  planes = torch.randn(args.batch_size, NUM_PLANES, 8, 8, device=device)
  moves = torch.randint(0, NUM_MOVES, (args.batch_size,), device=device)
  values = torch.rand(args.batch_size, device=device) * 2 - 1
  opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
  amp = device.type == "cuda"
  if amp:
    model = model.to(memory_format=torch.channels_last)
    planes = planes.contiguous(memory_format=torch.channels_last)

  def step() -> None:
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
      logits, value = model(planes)
      loss = F.cross_entropy(logits.float(), moves) + 0.5 * F.mse_loss(value.float(), values)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()

  for _ in range(3):  # warm-up (cuDNN autotuning, allocator)
    step()
  if device.type == "cuda":
    torch.cuda.synchronize()
  t0 = time.time()
  for _ in range(args.steps):
    step()
  if device.type == "cuda":
    torch.cuda.synchronize()
  rate = args.steps * args.batch_size / (time.time() - t0)
  print(f"training step on {device}{' (bf16 autocast)' if amp else ''}: {rate:,.0f} positions/s")


if __name__ == "__main__":
  main()