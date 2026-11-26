"""Eval registry: the fixed tests that decide which results are kept.

Each project registers named evals: a command, the metric it reports with `arp.log`, and which direction is better.
The eval's code is frozen when the change is proposed (projects/<p>/evals/<name>-<change id>.tar.gz), and every
eval run executes that frozen code against a target run's outputs, so later edits to the repository, the agent's
included, cannot change how results are judged. The target run's output folder is in ARP_TARGET_OUT.

A person (CLI or web) registers or changes an eval directly. The agent can only propose: proposals wait in
"mimicplat-eval-changes" until a person approves them, and every version stays in the definition's history.
Stores: Modal Dicts "mimicplat-evals" (project -> {name: definition}) and "mimicplat-eval-changes" (id -> change).
"""

from __future__ import annotations

import io
import os
import secrets
import time

import modal

from mimicplat import snapshot
from mimicplat.cli import _vol

EVALS, CHANGES = "mimicplat-evals", "mimicplat-eval-changes"


def _d(name):
  return modal.Dict.from_name(name, create_if_missing=True)


def _is_agent() -> bool:
  return os.environ.get("ARP_ROLE") == "agent"


def registry(project: str) -> dict:
  return _d(EVALS).get(project) or {}


def pending(project: str | None = None) -> list[dict]:
  rows = [v for _, v in _d(CHANGES).items() if v.get("state") == "pending" and (project is None or v["project"] == project)]
  return sorted(rows, key=lambda r: r["created"])


def propose(project: str, name: str, command: str, metric: str, higher_is_better: bool, repo: str, cap_usd: float = 0.05,
            image: str = "base", gpu: str = "", reason: str = "") -> dict:
  """Freeze the eval code and record the change. A person's change applies at once; the agent's waits for approval."""
  if not name.replace("-", "").replace("_", "").isalnum():
    raise ValueError("eval names use letters, digits, - and _")
  if not cap_usd or cap_usd < 0.001:
    raise ValueError("an eval needs a positive cap")
  old = registry(project).get(name)
  version = (old["version"] + 1) if old else 1  # provisional; fixed when approved, in case another change lands first
  data, info = snapshot.take(repo)
  info.pop("diff", None)
  cid = f"ev-{time.strftime('%m%d')}-{secrets.token_hex(3)}"
  path = f"projects/{project}/evals/{name}-{cid}.tar.gz"  # one frozen copy per proposal, never overwritten
  with _vol().batch_upload(force=True) as b:
    b.put_file(io.BytesIO(data), path)
  change = dict(id=cid, project=project, name=name, state="pending", created=time.time(), by="agent" if _is_agent() else "person",
                reason=reason, replaces=old["version"] if old else None,
                definition=dict(name=name, version=version, command=command, metric=metric, higher_is_better=bool(higher_is_better),
                                cap_usd=round(float(cap_usd), 3), image=image, gpu=gpu, snapshot_path=path, snapshot=info))
  _d(CHANGES)[cid] = change
  if not _is_agent():
    return decide(cid, True, by="owner (direct)")
  return change


def decide(change_id: str, approve: bool, by: str = "cli") -> dict:
  if _is_agent():
    raise PermissionError("the agent cannot approve eval changes")
  ch = _d(CHANGES).get(change_id)
  if ch is None:
    raise KeyError(f"no eval change {change_id}")
  if ch["state"] != "pending":
    raise ValueError(f"{change_id} is already {ch['state']}")
  ch.update(state="approved" if approve else "rejected", decided=time.time(), decided_by=by)
  _d(CHANGES)[change_id] = ch
  if approve:
    reg = registry(ch["project"])
    old = reg.get(ch["name"])
    ch["definition"]["version"] = (old["version"] + 1) if old else 1
    _d(CHANGES)[change_id] = ch
    new = dict(ch["definition"], approved_by=by, approved=time.time(), history=(old.get("history", []) + [{k: v for k, v in old.items() if k != "history"}]) if old else [])
    reg[ch["name"]] = new
    _d(EVALS)[ch["project"]] = reg
  return ch


def run(project: str, name: str, target_run: str, reason: str = "") -> dict:
  """Score target_run with the registered eval: a command run on the eval's frozen code, under the approval policy."""
  from mimicplat import commands
  ev = registry(project).get(name)
  if not ev:
    raise KeyError(f"no eval {name} in {project}; registered: {sorted(registry(project))}")
  return commands.request(project, None, ev["command"], ev["cap_usd"], reason or f"eval {name} v{ev['version']} on {target_run}",
                          f"reports {ev['metric']}", image=ev["image"], gpu=ev["gpu"], snapshot_path=ev["snapshot_path"],
                          snapshot_info=ev["snapshot"], extra_env={"ARP_TARGET_RUN": target_run, "ARP_TARGET_OUT": f"/vol/runs/{target_run}/out"},
                          eval_meta=dict(name=name, version=ev["version"], metric=ev["metric"], higher_is_better=ev["higher_is_better"],
                                         target_run=target_run), wake_agent=_is_agent())


def results(project: str) -> dict:
  """Scores of every eval run in the project: {target_run: {eval_name: {score, version, run_id, state}}}, plus the best
  target per eval (by the eval's direction, among finished runs that reported the metric)."""
  from mimicplat.cli import P, _list, _read_many
  ids = sorted(p.split("/")[-1][:-5] for p in _list(f"{P}/registry") if p.split("/")[-1].startswith(project + "-"))
  regs = [r for r in _read_many([f"{P}/registry/{i}.json" for i in ids]) if r and r.get("eval") and r.get("project") == project]
  sts = _read_many([f"{P}/status/{r['run_id']}.json" for r in regs])
  table: dict = {}
  for r, s in sorted(zip(regs, sts), key=lambda x: x[0].get("created", 0)):  # the latest eval run of a target wins
    e, s = r["eval"], s or {}
    score = (s.get("metrics") or {}).get(e["metric"])
    table.setdefault(e["target_run"], {})[e["name"]] = dict(score=score if isinstance(score, (int, float)) else None, version=e["version"],
                                                            run_id=r["run_id"], state=s.get("state", "queued"), metric=e["metric"])
  best = {}
  for name, ev in registry(project).items():
    scored = [(t, c[name]["score"]) for t, c in table.items() if name in c and c[name]["score"] is not None and c[name]["state"] == "done"
              and c[name]["version"] == ev["version"]]
    if scored:
      best[name] = (max if ev["higher_is_better"] else min)(scored, key=lambda x: x[1])[0]
  return dict(table=table, best=best)
