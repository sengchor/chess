"""Neural-network player for core.board.Board.

  agent = Agent("runs/sl-6x64/best.pt")
  decision = agent.decide(board)
  board.apply_move(decision.move.from_sq, decision.move.to_sq, decision.move.promotion)

The model scores all 4168 move classes; the agent keeps only the classes of the
current legal moves and picks the best (or samples, with temperature > 0).
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch

from core import movegen
from core.board import Board
from core.movegen import Move
from ml.dataset import to_planes_torch
from ml.encoding import encode_board, move_to_index
from ml.model import load_checkpoint


class Decision(NamedTuple):
  move: Move
  probability: float  # policy probability of the chosen move among the legal moves
  value: float        # model's evaluation for the side that moved, in [-1, 1]


class Agent:
  def __init__(self, checkpoint: str | Path, device: str | None = None, temperature: float = 0.0) -> None:
    """temperature 0 always plays the model's top move; around 0.3-1.0 adds variety."""
    self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    self.model, ckpt = load_checkpoint(checkpoint, self.device)
    self.temperature = temperature
    self.checkpoint = Path(checkpoint)
    self.trained_steps = ckpt.get("step")
    self.decide(Board())  # warm-up: CUDA context and cuDNN init happen here, not on the first real move

  @torch.no_grad()
  def decide(self, board: Board) -> Decision:
    moves = movegen.legal_moves(board)
    if not moves:
      raise ValueError("no legal moves: the game is over")

    white = board.turn == "w"
    codes, meta = encode_board(board)
    planes = to_planes_torch(
      torch.from_numpy(codes)[None].to(self.device),
      torch.from_numpy(meta)[None].to(self.device),
    )
    logits, value = self.model(planes)

    # Each legal move has its own class (a queen promotion shares the plain from-to class,
    # underpromotions have their own), so gathering by class keeps exactly the legal moves.
    classes = torch.tensor([move_to_index(m, white) for m in moves], device=self.device)
    legal_logits = logits[0, classes].float()
    probs = torch.softmax(legal_logits, dim=0)

    if self.temperature > 0:
      choice = int(torch.multinomial(torch.softmax(legal_logits / self.temperature, dim=0), 1))
    else:
      choice = int(legal_logits.argmax())
    return Decision(moves[choice], float(probs[choice]), float(value))