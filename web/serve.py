"""Local preview of the web pages: python3 web/serve.py, then open http://localhost:8800

  /           sign-in, with today's top papers alongside
  /home       researcher home: today's research feed, projects, start an experiment
  /app        project workspace
  /about      public product page
  /api/feed   today's feed as JSON (web/feed.py, cached 30 min)
  /pages      list of every page

The pages are written for claude.ai artifacts, which add the document skeleton (doctype, charset, viewport, a small
reset) at publish time. This server adds the same skeleton so the pages render the same way locally. Features that
need claude.ai (the agent's free-form answers, saving quote requests) fall back to their offline behavior.
"""

from __future__ import annotations

import html
import json
import http.server
import pathlib
import sys

WEB = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(WEB))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8800
ROUTES = {"": "login.html", "login": "login.html", "home": "home.html", "app": "workspace.html", "about": "landing.html"}
PAGES = [
  ("workspace.html", "Workspace", "Daily project screen: experiment lineage, the approval board, the agent and a terminal.",
   "https://claude.ai/artifact/ChByxyYo4R8HCXDB9fYPuq"),
  ("landing.html", "Landing page", "Public page: what the platform does, receipts from real runs, the cost estimator and quote requests.",
   "https://claude.ai/artifact/ALGeTP82SjddtvvWkjPB4M"),
  ("home.html", "Home", "After sign-in: today's papers, models, Spaces, datasets and repos, your projects, and a box to start an experiment.", "local only"),
  ("login.html", "Sign in", "Email-link sign-in that leads into the workspace. Prototype: sends no email.", "local only"),
  ("workbench.html", "Workbench (earlier)", "First prototype of lineage, proposals, run detail and budget. Replaced by the workspace.",
   "https://claude.ai/artifact/NrKuGsnbgxwy5Sh4Qpsh1b"),
]
HEAD = ('<!doctype html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
        '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}'
        'body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>'
        '</head><body>')


def index() -> str:
  rows = "".join(
    f'<li><a href="/{f}">{html.escape(t)}</a><p>{html.escape(d)}</p><p class="pub">Published: <span>{u}</span></p></li>'
    for f, t, d, u in PAGES)
  return f"""<title>ARP Local Pages</title>
<style>
:root {{ --paper: #eef1f4; --panel: #fff; --ink: #121a24; --muted: #566273; --rule: #d5dbe2; --accent: #2447c9; }}
@media (prefers-color-scheme: dark) {{ :root {{ --paper: #0e131b; --panel: #161e29; --ink: #e6ebf1; --muted: #9aa6b5; --rule: #2a3442; --accent: #8ba4ff; color-scheme: dark }} }}
body {{ background: var(--paper); color: var(--ink); font-family: system-ui, sans-serif; }}
main {{ max-width: 720px; margin: 0 auto; padding: 40px max(16px, env(safe-area-inset-left, 0px)); }}
h1 {{ font-size: 28px; margin: 0 0 6px; letter-spacing: -0.02em; }}
ul {{ list-style: none; padding: 0; margin: 24px 0 0; display: flex; flex-direction: column; gap: 12px; }}
li {{ background: var(--panel); border: 1px solid var(--rule); border-radius: 10px; padding: 16px 18px; }}
a {{ color: var(--accent); font-size: 18px; font-weight: 700; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
p {{ margin: 6px 0 0; color: var(--muted); }}
.pub span {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px; user-select: all; }}
</style>
<main><h1>ARP pages</h1><p>Local copies of the prototypes in web/. Edit a file and reload.</p><ul>{rows}</ul></main>"""


class Handler(http.server.BaseHTTPRequestHandler):
  def do_GET(self):
    name = self.path.split("?")[0].lstrip("/") or ""
    if name in ("api/feed", "feed_snapshot.json"):
      import feed
      data = json.dumps(feed.feed(force="force=1" in self.path) if name == "api/feed" else json.loads((WEB / name).read_text())).encode()
      self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
      self.end_headers(); self.wfile.write(data); return
    if name == "pages":
      body = index()
    elif name in ROUTES:
      body = (WEB / ROUTES[name]).read_text()
    elif name in {p[0] for p in PAGES}:
      body = (WEB / name).read_text()
    else:
      self.send_error(404); return
    data = (HEAD + body + "</body></html>").encode()
    self.send_response(200)
    self.send_header("Content-Type", "text/html; charset=utf-8")
    self.send_header("Cache-Control", "no-store")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def log_message(self, *a):
    pass


if __name__ == "__main__":
  print(f"ARP at http://localhost:{PORT}: sign in, then /home, /app; /about, /pages")
  http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
