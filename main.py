import argparse
import random

from gui.app import App

def main() -> None:
  p = argparse.ArgumentParser(description="Chess. Without --model, two people play on one board.")
  p.add_argument("--model", help="checkpoint to play against, e.g. runs/sl-6x64/best.pt")
  p.add_argument("--play", choices=("white", "black", "random"), default="white", help="your color")
  p.add_argument("--temperature", type=float, default=0.0,
                 help="0 = model always plays its top move; 0.3-1.0 adds variety")
  p.add_argument("--device", help="cuda or cpu (default: cuda if available)")
  args = p.parse_args()

  agent = None
  if args.model:
    from ml.agent import Agent  # torch is only needed when playing the model
    agent = Agent(args.model, args.device, args.temperature)
    steps = f", trained {agent.trained_steps:,} steps" if agent.trained_steps is not None else ""
    print(f"loaded {args.model} on {agent.device}{steps}")

  human = {"white": "w", "black": "b"}.get(args.play) or random.choice("wb")
  App(agent, human).run()

if __name__ == "__main__":
  main()