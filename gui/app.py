from __future__ import annotations

import copy
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING

import pygame

from core.board import Board
from gui import constants as C
from gui.coords import square_name
from gui.input_handler import InputHandler
from gui.renderer import Renderer

if TYPE_CHECKING:
  from ml.agent import Agent, Decision

COLOR_NAMES = {"w": "White", "b": "Black"}

class App:
  def __init__(self, agent: Agent | None = None, human: str = "w") -> None:
    """agent=None: two people share the board. Otherwise you play `human` ("w" or "b")."""
    pygame.init()
    pygame.display.set_caption(C.WINDOW_TITLE)
    self.screen = pygame.display.set_mode((C.WINDOW_WIDTH, C.WINDOW_HEIGHT))
    self.clock = pygame.time.Clock()
    self.running = False

    self.agent = agent
    self.human = human if agent else "wb"  # colors the person moves

    self.board = Board()
    self.input = InputHandler(self.board, self.human)
    self.input.flipped = self.human == "b"
    self.renderer = Renderer(self.screen)

    # The model runs on a worker thread so the window keeps drawing while it thinks.
    self.executor = ThreadPoolExecutor(max_workers=1) if agent else None
    self.pending: tuple[int, Future] | None = None
    self.pending_since = 0
    self.generation = 0  # bumped by new game / undo / switch sides, so a stale reply is dropped
    self.last_decision: Decision | None = None
    self.last_decision_color = "w"

  def run(self) -> None:
    self.running = True
    try:
      while self.running:
        self._handle_events()
        self._update()
        self.renderer.draw(self.board, self.input, self.clock.get_fps(), self._info_lines(), self._help_lines())
        pygame.display.flip()
        self.clock.tick(C.FPS)
    finally:
      if self.executor is not None:
        self.executor.shutdown(wait=False, cancel_futures=True)
      pygame.quit()

  def _handle_events(self) -> None:
    for event in pygame.event.get():
      if event.type == pygame.QUIT:
        self.running = False
      elif event.type == pygame.KEYDOWN and self.input.promotion is None and self._handle_key(event.key):
        continue
      else:
        self.input.handle(event)

  def _handle_key(self, key: int) -> bool:
    """App-level shortcuts. Returns True if the key was used."""
    if key == pygame.K_n:
      self._new_game()
    elif key in (pygame.K_u, pygame.K_BACKSPACE):
      self._undo()
    elif key == pygame.K_f:
      self.input.flipped = not self.input.flipped
    elif key == pygame.K_s and self.agent is not None:
      self._switch_sides()
    else:
      return False
    return True

  # Model turns

  def _engine_to_move(self) -> bool:
    return (
      self.agent is not None
      and self.board.turn not in self.human
      and self.input.promotion is None
      and not self.board.is_game_over()
    )

  def _update(self) -> None:
    if self.agent is None:
      return

    if self.pending is not None:
      generation, future = self.pending
      if generation != self.generation:
        self.pending = None  # the position changed while the model was thinking
      elif future.done() and pygame.time.get_ticks() - self.pending_since >= C.ENGINE_MIN_THINK_MS:
        self.pending = None
        decision = future.result()  # re-raises any error from the model thread
        move = decision.move
        self.last_decision_color = self.board.turn
        if not self.board.apply_move(move.from_sq, move.to_sq, move.promotion):
          raise RuntimeError(f"model chose an illegal move: {move}")
        self.last_decision = decision
      return

    if self._engine_to_move():
      # Hand the model its own copy so nothing it reads can change under it.
      snapshot = copy.deepcopy(self.board)
      self.pending = (self.generation, self.executor.submit(self.agent.decide, snapshot))
      self.pending_since = pygame.time.get_ticks()

  # Game controls

  def _reset_position_state(self) -> None:
    self.generation += 1
    self.pending = None
    self.last_decision = None
    self.input.reset(self.board)

  def _new_game(self) -> None:
    self.board = Board()
    self._reset_position_state()

  def _undo(self) -> None:
    if not self.board.undo():
      return
    # Against the model, keep undoing until it's your move again (your move + its reply).
    while self.agent is not None and self.board.turn not in self.human and self.board.undo():
      pass
    self._reset_position_state()

  def _switch_sides(self) -> None:
    self.human = "b" if self.human == "w" else "w"
    self.input.human_colors = self.human
    self.input.flipped = self.human == "b"
    self._reset_position_state()

  # Panel text

  def _info_lines(self) -> list[str]:
    if self.agent is None:
      return ["", "Two players"]
    lines = ["", f"You: {COLOR_NAMES[self.human]}"]
    if self.pending is not None:
      lines.append("Model is thinking...")
    elif self.last_decision is not None:
      d = self.last_decision
      move = square_name(d.move.from_sq) + square_name(d.move.to_sq) + (d.move.promotion or "")
      white_value = d.value if self.last_decision_color == "w" else -d.value
      lines += [f"Model: {move} ({d.probability:.0%})", f"Eval (White): {white_value:+.2f}"]
    return lines

  def _help_lines(self) -> list[str]:
    lines = ["N  new game", "U  undo", "F  flip board"]
    if self.agent is not None:
      lines.append("S  switch sides")
    return lines