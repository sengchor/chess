"""Serve the animation on this computer and open it in the browser.

  python animations/serve.py
"""
import argparse
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # the page also needs assets/pieces


class Handler(SimpleHTTPRequestHandler):
  # Windows can map .js to text/plain, which browsers refuse for modules
  extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

  def end_headers(self) -> None:
    self.send_header("Cache-Control", "no-store")  # a reload always shows the latest edit
    super().end_headers()

  def log_request(self, code="-", size="-") -> None:
    pass  # errors are still printed


class Server(ThreadingHTTPServer):
  allow_reuse_address = False  # on Windows, reuse would let two servers share one port
  request_queue_size = 128  # the page asks for many files at once, the default queue of 5 drops some


def main() -> None:
  p = argparse.ArgumentParser(description="Serve the animation and open it in the browser.")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--no-browser", action="store_true")
  args = p.parse_args()

  handler = partial(Handler, directory=str(PROJECT_ROOT))
  for port in range(args.port, args.port + 10):  # take the next port when one is in use
    try:
      server = Server(("127.0.0.1", port), handler)
      break
    except OSError:
      continue
  else:
    raise SystemExit(f"Ports {args.port}-{args.port + 9} are all in use. Choose another with --port.")

  url = f"http://127.0.0.1:{port}/animations/anim.html"
  print(f"{url}\nPress Ctrl+C to stop.", flush=True)
  if not args.no_browser:
    webbrowser.open(url)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
