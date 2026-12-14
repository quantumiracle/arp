"""Local preview of the web pages: python3 web/serve.py, then open http://localhost:8800

  /           sign-in, with today's top papers alongside
  /home       researcher home: today's research feed, projects, start an experiment
  /app        project workspace
  /about      public product page
  /whitepaper what ARP is and how a project runs, with what it has actually run
  /tracker    the humanoid motion tracker's experiment history, rebuilt with `python -m arp.plat.history`
  /tracker-zh the same history in Chinese, with the results chained up and why each change was made
              Both read from local/, which git ignores: the reconstruction describes one project's own runs and
              its benchmark scores, so it stays on the machine it was built on. Without that directory the two
              routes answer with what to run to rebuild it, and /pages leaves them out.
  /api/feed   today's feed as JSON (web/feed.py, cached 30 min)
  /p          live project page (real runs, approvals, agent workspace); data from /api/* in web/api.py
              Live data needs modal: run this server with the ARP virtualenv, `.venv/bin/python web/serve.py`.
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
LOCAL = WEB.parent / "local"  # pages whose content is a project's own data, kept out of git (see .gitignore)
sys.path.insert(0, str(WEB))
sys.path.insert(0, str(WEB.parent))  # the arp package, for live data
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8800
ROUTES = {"": "login.html", "login": "login.html", "home": "home.html", "app": "app.html", "demo": "workspace.html",
          "about": "landing.html", "whitepaper": "whitepaper.html", "tracker": "tracker.html", "tracker-zh": "tracker_zh.html"}
REDIRECTS = {"p": "/app", "flow": "/whitepaper"}  # the old live project page and the first name of the whitepaper
PAGES = [
  ("app.html", "Workspace (live)", "Daily project screen on live platform data: lineage, approvals, results by eval, run metrics, the real agent.", "local only"),
  ("workspace.html", "Workspace (example)", "The same screen with figures from the PinTracker runs, shown when no live project exists.",
   "https://claude.ai/artifact/ChByxyYo4R8HCXDB9fYPuq"),
  ("tracker.html", "Tracker experiment history", "Every pre-platform run of the humanoid motion tracker, recovered from the volume and drawn as a tree.", "local only"),
  ("tracker_zh.html", "跟踪器实验史 (中文)", "同一份历史的中文版，加上串起来的中间结果和每次改动的理由。", "local only"),
  ("whitepaper.html", "Whitepaper", "What ARP is, the loop end to end, the design decisions and what they cost, what has actually run, and what is missing.",
   "https://claude.ai/artifact/DWWnDkN5GhJz9xYyjJKa8i"),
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


def _find(name: str) -> pathlib.Path | None:
  """A page file, from web/ or from the gitignored local/ beside it."""
  return next((d / name for d in (WEB, LOCAL) if (d / name).is_file()), None)


def index() -> str:
  rows = "".join(
    f'<li><a href="/{f}">{html.escape(t)}</a><p>{html.escape(d)}</p><p class="pub">Published: <span>{u}</span></p></li>'
    for f, t, d, u in PAGES if _find(f))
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


def _json(h, code: int, obj):
  data = json.dumps(obj, default=str).encode()
  h.send_response(code); h.send_header("Content-Type", "application/json"); h.send_header("Cache-Control", "no-store")
  h.send_header("Content-Length", str(len(data))); h.end_headers(); h.wfile.write(data)


def _api(h, name: str, body: dict | None):
  """Live platform calls; errors come back as JSON with a message the page can show."""
  from urllib.parse import parse_qs, urlparse
  q = {k: v[0] for k, v in parse_qs(urlparse(h.path).query).items()}
  try:
    import api
  except Exception as e:
    return _json(h, 503, {"error": f"live data needs the ARP virtualenv (.venv/bin/python web/serve.py): {e}"})
  try:
    if name == "api/projects": return _json(h, 200, api.projects())
    if name == "api/project": return _json(h, 200, api.project(q["name"]))
    if name == "api/logs": return _json(h, 200, api.logs(q["run"]))
    if name == "api/metrics": return _json(h, 200, api.metrics(q["run"]))
    if body is not None and name == "api/stop": return _json(h, 200, api.stop(body["run"]))
    if body is not None and name == "api/approve": return _json(h, 200, api.approve(body["id"], bool(body["approve"])))
    if body is not None and name == "api/ask": return _json(h, 200, api.ask(body["project"], body["message"]))
    if body is not None and name == "api/turn-stop": return _json(h, 200, api.turn_stop(body["project"]))
    if body is not None and name == "api/exec": return _json(h, 200, api.execute(body["project"], body["command"], body.get("cwd", "")))
    if body is not None and name == "api/new-run":
      return _json(h, 200, api.new_run(body["project"], body["command"], body["cap_usd"], body.get("reason", ""),
                                       body.get("keep_if", ""), body.get("image", "base"), body.get("gpu", ""),
                                       body.get("gpus", 1), body.get("rules") or [], body.get("derives_from", "")))
    if body is not None and name == "api/new-project":
      return _json(h, 200, api.new_project(body["name"], body["repo_url"], body.get("ref", ""),
                                           body.get("auto_usd", 0.0), body.get("daily_usd", 20.0)))
    if body is not None and name == "api/eval-decide": return _json(h, 200, api.eval_decide(body["id"], bool(body["approve"])))
    if body is not None and name == "api/eval-run": return _json(h, 200, api.eval_run(body["project"], body["name"], body["target"]))
  except Exception as e:
    return _json(h, 400, {"error": str(e)[:300]})
  return _json(h, 404, {"error": "unknown endpoint"})


class Handler(http.server.BaseHTTPRequestHandler):
  def do_POST(self):
    name = self.path.split("?")[0].lstrip("/")
    if self.headers.get("Origin", "").split("//")[-1] not in ("", self.headers.get("Host", "")):
      return _json(self, 403, {"error": "cross-site request refused"})
    n = int(self.headers.get("Content-Length") or 0)
    try:
      body = json.loads(self.rfile.read(n) or b"{}")
    except ValueError:
      return _json(self, 400, {"error": "body must be JSON"})
    return _api(self, name, body)

  def do_GET(self):
    name = self.path.split("?")[0].lstrip("/") or ""
    if name in ("api/projects", "api/project", "api/logs", "api/metrics"):
      return _api(self, name, None)
    if name in ("api/feed", "feed_snapshot.json", "tracker_history.json"):
      import feed
      src = _find(name)
      if name != "api/feed" and src is None:
        return _json(self, 404, {"error": f"{name} is not here; rebuild it with "
                                          f"python -m arp.plat.history --project humanoid-motion-tracker --out local/{name}"})
      data = json.dumps(feed.feed(force="force=1" in self.path) if name == "api/feed" else json.loads(src.read_text())).encode()
      self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
      self.end_headers(); self.wfile.write(data); return
    if name in REDIRECTS:
      q = self.path.split("?", 1)[1] if "?" in self.path else ""
      self.send_response(302); self.send_header("Location", REDIRECTS[name] + ("?" + q if q else "")); self.end_headers(); return
    if name == "pages":
      body = index()
    elif (src := _find(ROUTES.get(name) or (name if name in {p[0] for p in PAGES} else ""))) is not None:
      body = src.read_text()
    elif name in ROUTES or name in {p[0] for p in PAGES}:
      body = (f"<title>Not here</title><main style='font:15px/1.6 system-ui;max-width:40em;margin:3em auto;padding:0 1em'>"
              f"<h1>{html.escape(name)} is not in this checkout</h1><p>This page is built from one project's own runs, so "
              f"its content stays on the machine that built it, in a <code>local/</code> directory git ignores. Rebuild it "
              f"with:</p><pre>python -m arp.plat.history --project humanoid-motion-tracker --out local/tracker_history.json"
              f"</pre></main>")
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
