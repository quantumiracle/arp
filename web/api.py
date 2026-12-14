"""Live platform data for the local web server (needs the ARP virtualenv with modal installed).

GET  /api/projects                 projects with command runs, newest activity first
GET  /api/project?name=P           runs, pending approvals, budget and the agent workspace of one project
GET  /api/logs?run=ID              last lines of a run's output
GET  /api/metrics?run=ID           metrics the run reported with arp.log, per metric
POST /api/stop      {"run": ID}
POST /api/approve   {"id": ID, "approve": true|false}    the person's decision; approved command runs launch at once
POST /api/ask       {"project": P, "message": text}      starts one agent turn, or queues it behind the running one
POST /api/turn-stop {"project": P}                       asks the running agent turn to stop
POST /api/new-project {"name": P, "repo_url": U, "ref": R, "auto_usd": A, "daily_usd": D}   budget + cloned workspace
POST /api/new-run   {"project": P, "command": C, "cap_usd": N, "reason": R, "keep_if": K, "image": I,
                     "gpu": G, "rules": [...], "derives_from": RUN}
POST /api/exec      {"project": P, "command": C, "cwd": D}  one shell command in the agent's workspace
POST /api/eval-decide {"id": ID, "approve": true|false}  the person's decision on a proposed eval change
POST /api/eval-run  {"project": P, "name": N, "target": RUN}
"""

from __future__ import annotations

import time

import modal

from arp.plat import approvals, commands, evals, prices, turns
from arp.plat.cli import P, _list, _read_many

_cache: dict = {}


def _registry() -> list[dict]:
  if _cache.get("reg_at", 0) > time.time() - 20:
    return _cache["reg"]
  ids = sorted(p.split("/")[-1][:-5] for p in _list(f"{P}/registry"))
  regs = [r for r in _read_many([f"{P}/registry/{i}.json" for i in ids]) if r and r.get("kind") == "command"]
  _cache.update(reg=regs, reg_at=time.time())
  return regs


def projects() -> list[dict]:
  out: dict = {}
  for r in _registry():
    p = out.setdefault(r["project"], {"name": r["project"], "runs": 0, "last": 0})
    p["runs"] += 1
    p["last"] = max(p["last"], r.get("created", 0))
  for name in approvals.known_projects():  # a project with a budget but no runs yet is still a project
    out.setdefault(name, {"name": name, "runs": 0, "last": 0})
  return sorted(out.values(), key=lambda p: -p["last"])


CLI = "python -m arp.plat.cli"


def _setup(name: str, runs: list, ws: dict, pol: dict, spent: dict, evs: dict) -> list[dict]:
  """Why this project can or cannot do anything, as checks the page shows.

  A project that is missing a piece used to look the same as an idle one: an empty board and a quiet agent. Each
  check says what is wrong in one line and the exact command that fixes it, so the page answers the question
  rather than leaving it to be guessed at.
  """
  gone = ws.get("error")
  left_today = round(pol["daily_usd"] - spent["today"], 2)
  checks = [
    dict(key="platform", state="todo" if gone else "ok", title="Platform reachable",
         says=f"The agent app did not answer: {gone}" if gone else "The Modal apps answer.",
         fix="modal deploy arp/plat/modal_plat.py && ARP_WITH_KEY=1 modal deploy arp/plat/agent_app.py" if gone else ""),
    dict(key="workspace", state="ok" if ws.get("exists") else "todo", title="Agent workspace",
         says="The agent has a checkout of the repository to work in."
              if ws.get("exists") else "There is no workspace, so the agent has nowhere to work and no turn can start.",
         fix="" if ws.get("exists") else f"{CLI} workspace init --project {name} --repo ."),
    dict(key="credential", state="ok" if ws.get("credential") else "todo", title="Anthropic credential",
         says="The agent deployment has a credential." if ws.get("credential") else
              "The agent deployment has no Anthropic credential, so every turn fails before it starts.",
         fix="" if ws.get("credential") else
             "modal secret create arp-anthropic ANTHROPIC_API_KEY=...   # or CLAUDE_CODE_OAUTH_TOKEN=...\n"
             "ARP_WITH_KEY=1 modal deploy arp/plat/agent_app.py"),
    dict(key="budget", state="ok" if left_today > 0 and pol["auto_usd"] > 0 else "todo" if left_today <= 0 else "warn",
         title="Budget", says=f"Runs up to ${pol['auto_usd']:.2f} start by themselves; ${left_today:.2f} of today's "
         f"${pol['daily_usd']:.2f} is left." if pol["auto_usd"] > 0 and left_today > 0 else
         f"Today's budget is used up (${spent['today']:.2f} of ${pol['daily_usd']:.2f} committed); nothing can be approved."
         if left_today <= 0 else
         "Auto-approve is $0.00, so every run — including the agent's own smoke tests — waits for your click.",
         fix="" if left_today > 0 and pol["auto_usd"] > 0 else f"{CLI} policy {name} --auto 0.50 --daily 20"),
    dict(key="evals", state="ok" if evs else "warn", title="Eval",
         says=f"{len(evs)} registered: {', '.join(sorted(evs))}." if evs else
              "No eval is registered, so a result has nothing to be judged by except its own training curve.",
         fix="" if evs else f'{CLI} evals add --project {name} --name NAME --metric METRIC --cmd "python eval.py" --cap 0.1'),
    dict(key="runs", state="ok" if runs else "todo", title="Runs",
         says=f"{len(runs)} in the registry." if runs else "Nothing has ever run in this project.",
         fix="" if runs else f'{CLI} run --project {name} --repo . --cap 0.05 -- python your_script.py'),
  ]
  return checks


def project(name: str) -> dict:
  regs = sorted((r for r in _registry() if r["project"] == name), key=lambda r: -r.get("created", 0))[:40]
  sts = _read_many([f"{P}/status/{r['run_id']}.json" for r in regs])
  runs = []
  for r, s in zip(regs, sts):
    s = s or ({"state": "unknown", "reason": "no status 15 minutes after launch"} if time.time() - r.get("created", 0) > 900 else {})
    runs.append(dict(run_id=r["run_id"], command=r["command"], gpu=r.get("gpu") or "CPU", gpus=r.get("gpus", 1), image=r.get("image"),
                     cap_usd=r["quote"]["budget_usd"], reason=r.get("reason"), keep_if=r.get("keep_if"), rules=r.get("rules"),
                     commit=(r.get("snapshot") or {}).get("commit", "")[:10], dirty=(r.get("snapshot") or {}).get("dirty"),
                     approved_by=r.get("approved_by"), created=r.get("created"), state=s.get("state", "queued"),
                     reason_end=s.get("reason", ""), cost_usd=s.get("cost_usd", 0), step=s.get("step", 0), metrics=s.get("metrics") or {},
                     outputs=s.get("outputs") or [], updated=s.get("updated"), eval=r.get("eval"),
                     derives_from=r.get("derives_from", ""), imported=r.get("imported", False), data=r.get("data", "")))
  pend = [dict(id=a["id"], kind=a.get("kind"), cap_usd=a["cap_usd"], reason=a["reason"], keep_if=a["keep_if"],
               command=a["payload"].get("command") if a.get("kind") == "command" else a["payload"].get("name"),
               gpu=a["payload"].get("gpu") or "CPU", policy=a.get("policy_note"), created=a["created"])
          for a in approvals.pending() if a.get("project", "default") == name]
  try:
    ws = modal.Function.from_name("mimicplat-agent", "workspace_info").remote(name)
  except Exception as e:
    ws = {"exists": False, "error": str(e)[:200]}
  ev_pend = [dict(id=c["id"], name=c["name"], by=c["by"], reason=c["reason"], replaces=c.get("replaces"), created=c["created"],
                 command=c["definition"]["command"], metric=c["definition"]["metric"], higher_is_better=c["definition"]["higher_is_better"])
             for c in evals.pending(name)]
  pol, spent, reg = approvals.policy(name), approvals.committed(name), evals.registry(name)
  return dict(name=name, runs=runs, pending=pend, policy=pol, committed=spent,
              workspace=ws, evals=reg, eval_pending=ev_pend, eval_results=evals.results(name),
              setup=_setup(name, runs, ws, pol, spent, reg),
              options=dict(images=list(commands.IMAGES), gpus=sorted(prices.GPUS)),
              turn=turns.live(name), turn_queued=turns.queued(name), fetched_at=time.time())


def logs(run: str) -> dict:
  return {"run": run, "text": commands.logs(run, 120)}


def metrics(run: str) -> dict:
  return {"run": run, "series": commands.metrics(run)}


def stop(run: str) -> dict:
  modal.Dict.from_name("mimicplat-control", create_if_missing=True)[run] = "stop"
  _cache.clear()
  return {"run": run, "stop": "requested"}


def approve(aid: str, ok: bool) -> dict:
  rec = approvals.decide(aid, ok, by="web")
  out = {"id": aid, "state": rec["state"]}
  if ok and rec.get("kind") == "command":
    out.update(commands.launch(aid))
  _cache.clear()
  return out


def eval_decide(cid: str, ok: bool) -> dict:
  return {"id": cid, "state": evals.decide(cid, ok, by="web")["state"]}


def eval_run(name: str, ev: str, target: str) -> dict:
  _cache.clear()
  return evals.run(name, ev, target)


def ask(name: str, message: str) -> dict:
  if turns.live(name):  # one turn at a time; the running turn picks this up when it ends
    return {"project": name, "queued": turns.enqueue(name, "user", message)}
  call = modal.Function.from_name("mimicplat-agent", "agent_turn").spawn(name, message, "user")
  return {"project": name, "call_id": call.object_id}


def new_project(name: str, repo_url: str, ref: str = "", auto_usd: float = 0.0, daily_usd: float = 20.0) -> dict:
  """Create a project from a git URL: a budget it cannot exceed, and a workspace cloned on the platform.

  Everything else a project needs — an image that can run that code, secrets, data, an eval — is reported by the
  readiness checks rather than guessed at here.
  """
  name = (name or "").strip().lower()
  if not name or not all(c.isalnum() or c in "-_" for c in name):
    raise ValueError("a project name uses letters, digits, - and _")
  if any(p["name"] == name for p in projects()):
    raise ValueError(f"project {name} already exists")
  approvals.set_policy(name, auto_usd=float(auto_usd), daily_usd=float(daily_usd))
  out = modal.Function.from_name("mimicplat-agent", "init_workspace_url").remote(name, repo_url.strip(), ref.strip())
  if out.get("error"):
    raise ValueError(out["error"])
  _cache.clear()
  return dict(out, project=name, policy=approvals.policy(name))


def new_run(name: str, command: str, cap_usd: float, reason: str, keep_if: str, image: str = "base", gpu: str = "",
            gpus: int = 1, rules: list | None = None, derives_from: str = "") -> dict:
  """Propose a run from the page, against the project's workspace on the platform.

  The code is frozen first, in the agent container where the checkout lives, and the request then carries that
  frozen path — the same route an eval takes. So a project cloned from a git URL can be run without a copy on
  the person's machine and without paying for an agent turn to ask on their behalf. The policy still decides
  whether it starts now or waits on the board; nothing here approves anything.
  """
  command = (command or "").strip()
  if not command:
    raise ValueError("a run needs a command")
  if not (reason or "").strip() or not (keep_if or "").strip():
    raise ValueError("a run needs a reason and a keep rule: what result would make it worth keeping")
  run_id = f"{name}-{time.strftime('%m%d-%H%M%S')}"
  frozen = modal.Function.from_name("mimicplat-agent", "snapshot_workspace").remote(name, run_id)
  if frozen.get("error"):
    raise ValueError(frozen["error"])
  _cache.clear()
  return commands.request(name, None, command, float(cap_usd), reason.strip(), keep_if.strip(), image=image,
                          gpu=gpu, gpus=int(gpus), rules=rules or [], snapshot_path=frozen["snapshot_path"],
                          snapshot_info=frozen["snapshot"], derives_from=derives_from)


def turn_stop(name: str) -> dict:
  return turns.request_stop(name)


def execute(name: str, command: str, cwd: str = "") -> dict:
  """The person's terminal in the workspace. Each command is its own container, so the shell keeps no state."""
  if not command.strip():
    return {"out": "", "cwd": cwd, "exit": 0}
  return modal.Function.from_name("mimicplat-agent", "ws_exec").remote(name, command, cwd)
