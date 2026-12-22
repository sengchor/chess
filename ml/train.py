"""Supervised training of the policy/value network.

  python -m ml.train --train data/2016-02/train --val data/2016-02/val --name sl-6x64

Writes runs/<name>/:
  best.pt      lowest validation policy loss so far (use this one to play)
  last.pt      latest state, including optimizer, for --resume
  metrics.csv  one row per evaluation
  args.json    the command-line settings

Resume an interrupted run (Ctrl+C saves last.pt first):
  python -m ml.train --resume runs/sl-6x64/last.pt
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ml.dataset import VALUE_TARGETS, PositionData
from ml.model import ChessNet, ModelConfig, count_parameters, save_checkpoint

METRIC_FIELDS = [
  "step", "epoch", "lr", "train_policy_loss", "train_value_mse",
  "val_policy_loss", "val_top1", "val_top5", "val_value_mse", "positions_per_s", "elapsed_min",
]


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--train", nargs="+", help="training split directories")
  p.add_argument("--val", nargs="+", help="validation split directories")
  p.add_argument("--name", default="sl", help="run name, output goes to runs/<name>")
  p.add_argument("--runs-dir", type=Path, default=Path("runs"))
  p.add_argument("--resume", type=Path, help="continue from a last.pt (other settings come from that run)")

  p.add_argument("--blocks", type=int, default=6)
  p.add_argument("--channels", type=int, default=64)

  p.add_argument("--epochs", type=float, help="default 4; fractional epochs are fine, e.g. 0.5")
  p.add_argument("--max-steps", type=int, help="stop at this step without changing the LR schedule (default 0 = off)")
  p.add_argument("--batch-size", type=int, default=1024)
  p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
  p.add_argument("--min-lr-frac", type=float, default=0.02, help="cosine decays to lr * this")
  p.add_argument("--warmup-steps", type=int, default=500)
  p.add_argument("--weight-decay", type=float, default=1e-4)
  p.add_argument("--grad-clip", type=float, default=1.0, help="max gradient norm (0 = off)")
  p.add_argument("--value-weight", type=float, default=0.5, help="loss = policy CE + this * value MSE")
  p.add_argument("--value-target", default="result", choices=VALUE_TARGETS)

  p.add_argument("--eval-every", type=int, default=1000, help="steps between validation passes")
  p.add_argument("--log-every", type=int, default=100, help="steps between console progress lines")
  p.add_argument("--patience", type=int, help="stop after this many evals without improvement (default 0 = off)")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  p.add_argument("--compile", action="store_true", help="torch.compile the model (Linux; needs Triton)")
  args = p.parse_args()

  if args.resume is None and not (args.train and args.val):
    p.error("--train and --val are required unless --resume is given")
  return args


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
  """AdamW with no weight decay on biases and batch-norm parameters."""
  decay = [p for p in model.parameters() if p.ndim > 1]
  no_decay = [p for p in model.parameters() if p.ndim <= 1]
  groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
  return torch.optim.AdamW(groups, lr=lr, fused=device.type == "cuda")


def lr_at(step: int, args: argparse.Namespace, total_steps: int) -> float:
  """Linear warm-up, then cosine decay from lr to lr * min_lr_frac."""
  if step < args.warmup_steps:
    return args.lr * (step + 1) / args.warmup_steps
  progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
  return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))


def compute_loss(model, batch, value_weight: float, amp: bool, device: torch.device):
  planes = batch.planes.contiguous(memory_format=torch.channels_last) if amp else batch.planes
  with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
    logits, value = model(planes)
  logits, value = logits.float(), value.float()
  policy_loss = F.cross_entropy(logits, batch.moves)
  value_mse = F.mse_loss(value, batch.values)
  return policy_loss + value_weight * value_mse, policy_loss, value_mse, logits, value


@torch.no_grad()
def evaluate(model, data: PositionData, args: argparse.Namespace, amp: bool, device: torch.device) -> dict[str, float]:
  model.eval()
  sums = torch.zeros(4, device=device)  # policy loss, top1, top5, value squared error
  for batch in data.batches(args.batch_size, shuffle=False):
    planes = batch.planes.contiguous(memory_format=torch.channels_last) if amp else batch.planes
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
      logits, value = model(planes)
    logits, value = logits.float(), value.float()
    top5 = logits.topk(5, dim=1).indices
    sums += torch.stack([
      F.cross_entropy(logits, batch.moves, reduction="sum"),
      (top5[:, 0] == batch.moves).sum(),
      (top5 == batch.moves[:, None]).any(dim=1).sum(),
      F.mse_loss(value, batch.values, reduction="sum"),
    ])
  model.train()
  pl, top1, top5, vse = (sums / max(1, len(data))).tolist()
  return {"val_policy_loss": pl, "val_top1": top1, "val_top5": top5, "val_value_mse": vse}


def main() -> None:
  args = parse_args()

  # Resuming: take every setting from the original run. --epochs, --max-steps and
  # --patience may be given again to change how long it trains; device and compile are per session.
  ckpt = None
  if args.resume:
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
    for key, value in ckpt["args"].items():
      if key in ("resume", "device", "compile"):
        continue
      if key in ("epochs", "max_steps", "patience") and getattr(args, key) is not None:
        continue
      setattr(args, key, Path(value) if key == "runs_dir" else value)
  for key, default in (("epochs", 4.0), ("max_steps", 0), ("patience", 0)):
    if getattr(args, key) is None:
      setattr(args, key, default)

  device = torch.device(args.device)
  amp = device.type == "cuda"
  torch.manual_seed(args.seed)
  if amp:
    torch.backends.cudnn.benchmark = True

  run_dir = args.runs_dir / args.name
  run_dir.mkdir(parents=True, exist_ok=True)
  (run_dir / "args.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))

  train = PositionData(args.train, device, args.value_target)
  val = PositionData(args.val, device, args.value_target)
  steps_per_epoch = train.num_batches(args.batch_size)
  if steps_per_epoch == 0:
    raise SystemExit(f"only {len(train)} training positions, fewer than one batch of {args.batch_size}")
  total_steps = int(args.epochs * steps_per_epoch)  # length of the LR schedule
  stop_step = min(total_steps, args.max_steps) if args.max_steps else total_steps

  config = ModelConfig(**ckpt["config"]) if ckpt else ModelConfig(blocks=args.blocks, channels=args.channels)
  model = ChessNet(config).to(device)
  if amp:
    model = model.to(memory_format=torch.channels_last)
  optimizer = make_optimizer(model, args.lr, args.weight_decay, device)

  step, best, stale = 0, float("inf"), 0
  if ckpt:
    model.load_state_dict(ckpt["state_dict"])
    optimizer.load_state_dict(ckpt["optimizer"])
    step, best, stale = ckpt["step"], ckpt["best_val_policy_loss"], ckpt["stale_evals"]
    print(f"resumed {args.resume} at step {step:,}")

  train_model = torch.compile(model) if args.compile else model

  print(f"model {config.blocks}x{config.channels}, {count_parameters(model):,} parameters on {device}"
        f"{' (bf16 autocast)' if amp else ''}")
  print(f"train {len(train):,} positions, val {len(val):,}; {steps_per_epoch:,} steps/epoch, "
        f"schedule {total_steps:,} steps ({total_steps / steps_per_epoch:.2f} epochs)"
        f"{f', stopping at step {stop_step:,}' if stop_step < total_steps else ''}")

  metrics_path = run_dir / "metrics.csv"
  new_metrics = not metrics_path.exists() or ckpt is None
  metrics_file = metrics_path.open("w" if new_metrics else "a", newline="")
  writer = csv.DictWriter(metrics_file, fieldnames=METRIC_FIELDS)
  if new_metrics:
    writer.writeheader()

  def checkpoint(path: Path) -> None:
    save_checkpoint(
      path, model,
      optimizer=optimizer.state_dict(),
      step=step, epoch=step / steps_per_epoch,
      best_val_policy_loss=best, stale_evals=stale,
      args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )

  running = torch.zeros(2, device=device)  # policy loss, value mse since the last eval
  running_steps = 0
  start_time = window_time = time.time()
  window_step = step
  stop_reason = "finished"

  try:
    while step < stop_step:
      epoch = step // steps_per_epoch
      skip = step - epoch * steps_per_epoch  # resume mid-epoch with the same shuffle order
      batches = train.batches(args.batch_size, seed=args.seed * 100_003 + epoch)
      for batch in itertools.islice(batches, skip, None):
        lr = lr_at(step, args, total_steps)
        for group in optimizer.param_groups:
          group["lr"] = lr

        loss, policy_loss, value_mse, _, _ = compute_loss(train_model, batch, args.value_weight, amp, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
          torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running += torch.stack([policy_loss.detach(), value_mse.detach()])
        running_steps += 1
        step += 1

        if step % args.log_every == 0:
          pl, vm = (running / running_steps).tolist()  # syncs with the GPU only here
          now = time.time()
          rate = (step - window_step) * args.batch_size / (now - window_time)
          eta = (stop_step - step) * args.batch_size / max(rate, 1e-9) / 60
          print(f"step {step:>7,}/{stop_step:,}  ep {step / steps_per_epoch:5.2f}  lr {lr:.2e}  "
                f"policy {pl:.3f}  value {vm:.3f}  {rate:,.0f} pos/s  eta {eta:.0f} min", flush=True)

        if step % args.eval_every == 0 or step == stop_step:
          now = time.time()
          rate = (step - window_step) * args.batch_size / (now - window_time)
          pl, vm = (running / max(1, running_steps)).tolist()
          metrics = evaluate(model, val, args, amp, device)
          improved = metrics["val_policy_loss"] < best
          if improved:
            best, stale = metrics["val_policy_loss"], 0
          else:
            stale += 1
          row = {
            "step": step, "epoch": round(step / steps_per_epoch, 3), "lr": lr,
            "train_policy_loss": pl, "train_value_mse": vm, **metrics,
            "positions_per_s": round(rate), "elapsed_min": round((now - start_time) / 60, 2),
          }
          writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})
          metrics_file.flush()
          print(f"  eval: val policy {metrics['val_policy_loss']:.4f}  top-1 {metrics['val_top1']:.1%}  "
                f"top-5 {metrics['val_top5']:.1%}  value mse {metrics['val_value_mse']:.4f}"
                f"{'  * best' if improved else ''}", flush=True)
          if improved:
            checkpoint(run_dir / "best.pt")
          checkpoint(run_dir / "last.pt")
          running.zero_()
          running_steps = 0
          window_step, window_time = step, time.time()  # don't count eval time in throughput
          if args.patience and stale >= args.patience:
            stop_reason = f"no improvement in {stale} evals"
            break

        if step >= stop_step:
          break
      if stop_reason != "finished":
        break
  except KeyboardInterrupt:
    stop_reason = "interrupted"
    checkpoint(run_dir / "last.pt")
  finally:
    metrics_file.close()

  print(f"{stop_reason} at step {step:,}; best val policy loss {best:.4f}; checkpoints in {run_dir}")


if __name__ == "__main__":
  main()