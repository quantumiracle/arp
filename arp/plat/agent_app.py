"""The project agent: Claude (via the Claude Agent SDK) working in the project's workspace on Modal.

  modal secret create arp-anthropic ANTHROPIC_API_KEY=...   # once, by the account owner, or for personal use with a
                                                             # Claude subscription: CLAUDE_CODE_OAUTH_TOKEN=... (claude setup-token)
  ARP_WITH_KEY=1 modal deploy arp/plat/agent_app.py
  python -m arp.plat.cli workspace init --project P --repo .   # copy the repository into the workspace
  python -m arp.plat.cli ask --project P "find out why the last run diverged"

Each call of agent_turn is one turn: the agent reads the message, works in /ws/<project>/repo with the usual coding
tools and the platform tools (run_command, status, logs, ...), and stops. The conversation resumes across turns
(session state lives on the workspace volume). When a command run the agent started ends, the supervisor calls
agent_turn with what happened, so the agent picks up the result without anyone polling.

One turn at a time per project (arp/plat/turns.py): a turn edits the workspace checkout and spends money, so a
second one would work from a half-finished tree. Messages that arrive while a turn runs are queued and the turn
drains them when it ends. The person can stop a running turn from the page; it stops between steps, and stopping
drops whatever was queued behind it.

Workspace volume "arp-workspaces": /ws/<project>/repo (git checkout), /ws/<project>/agent/ (session id, transcript),
/ws/<project>/claude/ (Agent SDK state). Kept apart from the training volume, which is near its file-count limit.

Guardrails: spending goes through run_command and the project's approval policy; the agent has no approve tool and
shell commands that reach for the approval or policy CLI, or the Modal CLI, are denied. Known gap: the container
holds Modal credentials, so code the agent writes could still call the approval store directly. A production
version runs the agent without workspace credentials and reaches the platform through an authenticated API.
"""

from __future__ import annotations

import os

import modal

from arp.plat import turns

WS = "/ws"
ws_vol = modal.Volume.from_name("arp-workspaces", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git")
         .pip_install("claude-agent-sdk", "mcp>=1.2,<2", "modal==1.2.6", "numpy")
         .env({"ARP_ROLE": "agent", "ARP_WITH_KEY": os.environ.get("ARP_WITH_KEY", "0")})  # baked in, so the container
         # sees the same value at import and declares the same secrets as the deploy did
         .add_local_python_source("arp"))
app = modal.App("mimicplat-agent", image=image)  # the Modal app keeps its old name: renaming it would orphan the deployment


def _secrets():
  """The Anthropic credential secret (an API key, or a subscription token for personal use). Deploy with ARP_WITH_KEY=1 once the owner has created it; without it the app still
  deploys, so the workspace tools work and agent_turn explains what is missing."""
  return [modal.Secret.from_name("arp-anthropic")] if os.environ.get("ARP_WITH_KEY") == "1" else []

RULES = """You are the research agent for the project "{project}" on the ARP experiment platform.
The repository is your working directory. Work like a careful researcher: read the code and the notes in NOTES.md,
change code, write small scripts, check them quickly on CPU, then run experiments with the run_command tool.
- Every run needs a hard dollar cap and a keep rule: the eval result that would make it worth keeping.
- Propose a run by calling run_command, never by asking in words. Runs under the project's auto-approve limit start
  at once; above it the call puts the request on the user's board, with its command, cap and keep rule, and there
  they approve or reject it in one click. So do not end a turn with "want me to run it?" or wait for a reply before
  proposing: make the call, then say in one line what is on the board. Never try to approve spending yourself.
- The same holds for evaluations: propose one with propose_eval and let the user decide on the board.
- Every run after the first builds on one: pass its run_id as derives_from, and let the reason say what its result
  made you try. That pair is the project's experiment tree; a run proposed without it looks like it came from nowhere.
- Have scripts report metrics with `import arp; arp.log(step, name=value)` and write kept files to `arp.out_dir()`.
  Add stop rules for failure signs you can predict (for example a loss above a bound).
- Judge results with the project's fixed evaluation, not the training curve.
- Commit code changes with clear messages before running them, so each run points at a commit.
- Keep NOTES.md current: what you tried, what happened, what you would do next.
End each turn with a short plain summary for the user: what you did, what is running, what you need from them."""


def _log(project: str, row: dict):
  import json
  import os
  import time
  p = f"{WS}/{project}/agent/transcript.jsonl"
  os.makedirs(os.path.dirname(p), exist_ok=True)
  with open(p, "a") as f:
    f.write(json.dumps({"t": time.time(), **row}) + "\n")
  try:
    ws_vol.commit()  # so the page shows the turn as it happens, not only when it ends
  except Exception:
    pass


@app.function(volumes={WS: ws_vol}, secrets=_secrets(), timeout=3600, cpu=2.0, memory=8192)
async def agent_turn(project: str, message: str, source: str = "user", max_budget_usd: float = 2.0, max_turns: int = 40,
                     model: str = "claude-opus-5-5") -> dict:
  import os

  from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, TextBlock, ToolUseBlock, query

  if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")):
    msg = ("no Anthropic credential: the account owner runs `modal secret create arp-anthropic ANTHROPIC_API_KEY=...` "
           "(or CLAUDE_CODE_OAUTH_TOKEN=... from `claude setup-token`) "
           "and redeploys with `ARP_WITH_KEY=1 modal deploy arp/plat/agent_app.py`")
    if os.path.isdir(f"{WS}/{project}"):
      _log(project, {"role": source, "text": message})
      _log(project, {"role": "error", "text": msg})
      ws_vol.commit()
    return {"error": msg}
  ws_vol.reload()
  root = f"{WS}/{project}"
  repo, sid_file = f"{root}/repo", f"{root}/agent/session.txt"
  if not os.path.isdir(repo):
    return {"error": f"no workspace for {project}; run `arp.plat.cli workspace init` first"}
  if turns.claim(project, source, message, max_budget_usd) is None:  # another turn holds the project
    n = turns.enqueue(project, source, message)
    _log(project, {"role": "event", "text": f"queued behind the running turn ({n} waiting)"})
    return {"project": project, "queued": n}
  resume = open(sid_file).read().strip() if os.path.exists(sid_file) else None
  _log(project, {"role": source, "text": message})
  options = ClaudeAgentOptions(
    cwd=repo,
    system_prompt={"type": "preset", "preset": "claude_code", "append": RULES.format(project=project)},
    mcp_servers={"arp": {"command": "python", "args": ["-m", "arp.plat.mcp_server"], "env": {"ARP_ROLE": "agent", "ARP_PROJECT": project, "ARP_REPO": repo}}},
    allowed_tools=["Read", "Glob", "Grep", "Edit", "Write", "Bash", "WebSearch", "WebFetch", "mcp__arp__*"],
    disallowed_tools=["Bash(*arp.plat.cli approve*)", "Bash(*arp.plat.cli policy*)", "Bash(modal *)", "Bash(*/modal *)",
                      "mcp__arp__request_approval"],
    permission_mode="dontAsk",
    setting_sources=[],
    resume=resume,
    max_turns=max_turns,
    max_budget_usd=max_budget_usd,
    model=model,
    env={"CLAUDE_CONFIG_DIR": f"{root}/claude", "ARP_PROJECT": project, "ARP_ROLE": "agent"},
  )
  import asyncio
  final, cost, sid, subtype = "", None, resume, ""
  prog = {"tools": 0, "note": "thinking"}
  agen = query(prompt=message, options=options)

  async def consume():
    nonlocal final, cost, sid, subtype
    async for m in agen:
      if isinstance(m, AssistantMessage):
        for b in m.content:
          if isinstance(b, TextBlock) and b.text.strip():
            _log(project, {"role": "agent", "text": b.text})
            final, prog["note"] = b.text, "writing"
          elif isinstance(b, ToolUseBlock):
            _log(project, {"role": "tool", "name": b.name, "input": {k: str(v)[:300] for k, v in (b.input or {}).items()}})
            prog.update(tools=prog["tools"] + 1, note=b.name.replace("mcp__arp__", ""))
      elif isinstance(m, ResultMessage):
        sid, cost, subtype = m.session_id, m.total_cost_usd, m.subtype

  # The claim is kept fresh and the stop request read on their own clock, not when the next message happens to
  # arrive: a single model reply or tool call can take minutes, and a Stop the person clicked has to land in seconds.
  task, stopped = asyncio.create_task(consume()), False
  try:
    while True:
      done, _ = await asyncio.wait({task}, timeout=3)
      if done:
        await task  # re-raises whatever the turn failed with
        break
      turns.touch(project, **prog)
      if turns.stop_requested(project):
        stopped, subtype = True, "stopped_by_user"
        task.cancel()
        break
  except asyncio.CancelledError:
    stopped, subtype = True, "stopped_by_user"
  except Exception as e:  # a failed turn is reported, never swallowed
    _log(project, {"role": "error", "text": repr(e)[:500]})
    subtype = subtype or "error"
  finally:
    task.cancel()
    for shut in (task, agen.aclose()):
      try:
        await shut
      except (asyncio.CancelledError, Exception):
        pass
    turns.release(project)
  if stopped:
    dropped = [turns.dequeue(project) for _ in range(turns.queued(project))]
    _log(project, {"role": "event", "text": "Stopped by you." + (f" {len(dropped)} queued message(s) dropped." if dropped else "")})
  else:
    nxt = turns.dequeue(project)  # the messages that arrived while this turn ran
    if nxt:
      modal.Function.from_name("mimicplat-agent", "agent_turn").spawn(project, nxt["message"], nxt["source"])
  if sid:
    os.makedirs(os.path.dirname(sid_file), exist_ok=True)
    open(sid_file, "w").write(sid)
  _log(project, {"role": "result", "subtype": subtype, "cost_usd": cost})
  ws_vol.commit()
  return {"project": project, "reply": final, "subtype": subtype, "agent_cost_usd": cost, "session_id": sid}


@app.function(volumes={WS: ws_vol}, timeout=900)
def init_workspace(project: str, bundle: bytes, diff: str = "") -> dict:
  """Clone the uploaded git bundle into /ws/<project>/repo (once) and apply uncommitted changes."""
  import os
  import subprocess
  root = f"{WS}/{project}"
  repo = f"{root}/repo"
  if os.path.isdir(repo):
    return {"project": project, "created": False, "note": "workspace already exists; the agent keeps working in it"}
  os.makedirs(root, exist_ok=True)
  open(f"{root}/init.bundle", "wb").write(bundle)
  subprocess.run(["git", "clone", "-q", f"{root}/init.bundle", repo], check=True)
  if diff:
    p = subprocess.run(["git", "-C", repo, "apply", "-"], input=diff.encode(), capture_output=True)
    if p.returncode:
      return {"project": project, "created": True, "note": "cloned; uncommitted changes did not apply: " + p.stderr.decode()[:300]}
  subprocess.run(["git", "-C", repo, "config", "user.name", "ARP agent"], check=True)
  subprocess.run(["git", "-C", repo, "config", "user.email", "agent@arp.local"], check=True)
  if not os.path.exists(f"{repo}/NOTES.md"):
    open(f"{repo}/NOTES.md", "w").write(f"# {project}\n\nResearch notes kept by the agent.\n")
  ws_vol.commit()
  head = subprocess.run(["git", "-C", repo, "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip()
  return {"project": project, "created": True, "head": head}


plat_vol = modal.Volume.from_name("supermimic-vol", create_if_missing=True)  # where frozen snapshots live


@app.function(volumes={WS: ws_vol, "/vol": plat_vol}, timeout=600)
def snapshot_workspace(project: str, run_id: str) -> dict:
  """Freeze the workspace checkout onto the platform volume, so a run can be proposed against code that only
  exists here. The CLI and the web server freeze a directory on the person's own machine; a project cloned from a
  git URL has no such directory, which left those projects unable to run anything except through the agent."""
  import os
  from arp.plat import snapshot
  ws_vol.reload()
  repo = f"{WS}/{project}/repo"
  if not os.path.isdir(repo):
    return {"error": f"no workspace for {project}"}
  data, info = snapshot.take(repo)
  diff = info.pop("diff", "")
  path = f"projects/{project}/snapshots/{run_id}.tar.gz"
  os.makedirs(f"/vol/projects/{project}/snapshots", exist_ok=True)
  open(f"/vol/{path}", "wb").write(data)
  if diff:
    open(f"/vol/projects/{project}/snapshots/{run_id}.diff", "w").write(diff)
  plat_vol.commit()
  return {"snapshot_path": path, "snapshot": info}


@app.function(volumes={WS: ws_vol}, timeout=1800)
def init_workspace_url(project: str, url: str, ref: str = "") -> dict:
  """Clone a public git URL into /ws/<project>/repo, for starting a project from someone else's repository.

  init_workspace uploads a bundle of a checkout on the person's machine; this one needs no local copy, which is
  what reproducing a paper wants. Public HTTPS only: the container has no credentials of the person's to lend.
  """
  import os
  import subprocess
  if not url.startswith("https://") or " " in url:
    return {"error": "the repository must be a public https:// git URL"}
  root, repo = f"{WS}/{project}", f"{WS}/{project}/repo"
  ws_vol.reload()
  if os.path.isdir(repo):
    return {"project": project, "created": False, "note": "workspace already exists; the agent keeps working in it"}
  os.makedirs(root, exist_ok=True)
  cmd = ["git", "clone", "--depth", "50", *(["--branch", ref] if ref else []), url, repo]
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
  if p.returncode:
    return {"error": f"git clone failed: {(p.stderr or p.stdout)[-400:]}"}
  subprocess.run(["git", "-C", repo, "config", "user.name", "ARP agent"], check=True)
  subprocess.run(["git", "-C", repo, "config", "user.email", "agent@arp.local"], check=True)
  if not os.path.exists(f"{repo}/NOTES.md"):
    open(f"{repo}/NOTES.md", "w").write(
      f"# {project}\n\nResearch notes kept by the agent.\n\nCloned from {url}{' at ' + ref if ref else ''}.\n")
  ws_vol.commit()
  head = subprocess.run(["git", "-C", repo, "log", "-1", "--oneline"], capture_output=True, text=True).stdout.strip()
  files = sorted(os.listdir(repo))[:40]
  return {"project": project, "created": True, "head": head, "url": url, "files": files}


@app.function(volumes={WS: ws_vol}, timeout=180)
def ws_exec(project: str, command: str, cwd: str = "", seconds: int = 120) -> dict:
  """Run one shell command in the workspace, for the person's terminal on the project page.

  One container per command, not a session: there is no shell holding state between commands, so `export` and
  background jobs do not survive. The working directory does, because the page sends it back with the next
  command. The person owns this workspace and may break it as they like; the platform's own guardrail is that
  spending still goes through the approval store, which refuses the agent and nobody else.
  """
  import os
  import subprocess
  ws_vol.reload()
  if not os.path.isdir(f"{WS}/{project}/repo"):
    return {"error": f"no workspace for {project}"}
  repo = os.path.realpath(f"{WS}/{project}/repo")  # /ws is a symlink into /__modal/volumes, and $PWD reports that
  here = os.path.realpath(os.path.join(repo, cwd or "."))
  if not (here == repo or here.startswith(repo + "/")) or not os.path.isdir(here):
    here = repo
  mark = "__ARP_CWD__"  # the shell reports where it ended up, so `cd` carries to the next command
  env = {**os.environ, "ARP_PROJECT": project, "TERM": "dumb", "GIT_PAGER": "cat", "PAGER": "cat"}
  script = f"{command}\nrc=$?\nprintf '\\n{mark}%s %s' \"$PWD\" \"$rc\"\n"
  try:
    p = subprocess.run(["bash", "-lc", script], cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=seconds, env=env)
    out, code = p.stdout, p.returncode
  except subprocess.TimeoutExpired as e:
    out, code = (e.output or "") + f"\n[stopped after {seconds}s]", 124
  ws_vol.commit()
  body, found, tail = out.rpartition(mark)
  ended, _, rc = tail.partition(" ")
  inside = found and os.path.isdir(ended) and (ended == repo or ended.startswith(repo + "/"))
  rel = os.path.relpath(ended if inside else here, repo)
  return {"project": project, "out": (body if found else out)[-20000:], "cwd": "" if rel == "." else rel,
          "exit": int(rc) if rc.strip().isdigit() else code}


@app.function(volumes={WS: ws_vol}, secrets=_secrets(), timeout=120)
def workspace_info(project: str, transcript_lines: int = 200) -> dict:
  """Recent transcript, git log and uncommitted diff of a workspace, for the UI.

  It also says whether this deployment has an Anthropic credential at all. The page asks for this every poll, so
  answering here costs nothing extra, and without it a project that can never start a turn just looks quiet.
  """
  import json
  import os
  import subprocess
  cred = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
  ws_vol.reload()
  root, repo = f"{WS}/{project}", f"{WS}/{project}/repo"
  if not os.path.isdir(repo):
    return {"exists": False, "credential": cred}
  g = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout
  rows = []
  p = f"{root}/agent/transcript.jsonl"
  if os.path.exists(p):
    rows = [json.loads(line) for line in open(p).read().splitlines()[-transcript_lines:] if line.strip()]
  notes = open(f"{repo}/NOTES.md").read()[:20000] if os.path.exists(f"{repo}/NOTES.md") else ""
  return {"exists": True, "credential": cred, "transcript": rows, "log": g("log", "-20", "--pretty=%h\t%an\t%ar\t%s"),
          "diff": g("diff", "HEAD")[:100000], "status": g("status", "--short"), "notes": notes}
