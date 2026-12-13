"""Live platform data for the local web server (needs the ARP virtualenv with modal installed).

GET  /api/projects                 projects with command runs, newest activity first
GET  /api/project?name=P           runs, pending approvals, budget and the agent workspace of one project
GET  /api/logs?run=ID              last lines of a run's output
GET  /api/metrics?run=ID           metrics the run reported with arp.log, per metric
POST /api/stop      {"run": ID}
POST /api/approve   {"id": ID, "approve": true|false}    the person's decision; approved command runs launch at once
POST /api/ask       {"project": P, "message": text}      starts one agent turn, or queues it behind the running one
POST /api/turn-stop {"project": P}                       asks the running agent turn to stop
POST /api/exec      {"project": P, "command": C, "cwd": D}  one shell command in the agent's workspace
POST /api/eval-decide {"id": ID, "approve": true|false}  the person's decision on a proposed eval change
POST /api/eval-run  {"project": P, "name": N, "target": RUN}
"""

from __future__ import annotations

import time

import modal

from mimicplat import approvals, commands, evals, turns
from mimicplat.cli import P, _list, _read_many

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
  return sorted(out.values(), key=lambda p: -p["last"])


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
                     outputs=s.get("outputs") or [], updated=s.get("updated"), eval=r.get("eval")))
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
  return dict(name=name, runs=runs, pending=pend, policy=approvals.policy(name), committed=approvals.committed(name),
              workspace=ws, evals=evals.registry(name), eval_pending=ev_pend, eval_results=evals.results(name),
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


def turn_stop(name: str) -> dict:
  return turns.request_stop(name)


def execute(name: str, command: str, cwd: str = "") -> dict:
  """The person's terminal in the workspace. Each command is its own container, so the shell keeps no state."""
  if not command.strip():
    return {"out": "", "cwd": cwd, "exit": 0}
  return modal.Function.from_name("mimicplat-agent", "ws_exec").remote(name, command, cwd)
