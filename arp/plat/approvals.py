"""Spend approvals: the agent can request one, only a person or the project's policy can grant it, and a launch must
present a granted one.

An approval pins exactly what will run (a training spec, or a command on a code snapshot) and a dollar cap. Records
live in the Modal Dict "mimicplat-approvals" so a hosted agent and the local CLI see the same state:
id -> {kind, state: pending | approved | rejected | used, payload, quote, cap_usd, project, ...}.

Policy (Dict "mimicplat-policy", per project): runs capped at or below auto_usd are approved automatically while the
caps approved today stay within daily_usd and this month's within month_usd. Approved caps are charged to the ledger
(Dict "mimicplat-ledger") when granted, so the budget is enforced on what could be spent, not on what was spent.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time

import modal

DICT, POLICY, LEDGER = "mimicplat-approvals", "mimicplat-policy", "mimicplat-ledger"
DEFAULT_POLICY = dict(auto_usd=0.0, daily_usd=50.0, month_usd=600.0)  # nothing is auto-approved until the owner opts in


def _d(name):
  return modal.Dict.from_name(name, create_if_missing=True)


def spec_hash(spec_json: str) -> str:
  return hashlib.sha256(json.dumps(json.loads(spec_json), sort_keys=True).encode()).hexdigest()[:16]


def policy(project: str) -> dict:
  return {**DEFAULT_POLICY, **(_d(POLICY).get(project) or {})}


def set_policy(project: str, **kw) -> dict:
  import os
  if os.environ.get("ARP_ROLE") == "agent":
    raise PermissionError("the agent cannot change the budget policy")
  p = {**policy(project), **{k: float(v) for k, v in kw.items() if v is not None}}
  _d(POLICY)[project] = p
  return p


def known_projects() -> list[str]:
  """Every project that has a budget, including one that has not run anything yet: going by the run registry
  alone would leave a project created a minute ago invisible to the page that just created it."""
  return sorted(k for k, _ in _d(POLICY).items())


def committed(project: str) -> dict:
  """Caps approved today and this month (UTC)."""
  led = _d(LEDGER).get(project) or {}
  day, month = time.strftime("%Y-%m-%d", time.gmtime()), time.strftime("%Y-%m", time.gmtime())
  return dict(today=round(sum(v for k, v in led.items() if k == day), 2),
              month=round(sum(v for k, v in led.items() if k.startswith(month)), 2))


def _charge(project: str, usd: float):
  led = _d(LEDGER).get(project) or {}
  day = time.strftime("%Y-%m-%d", time.gmtime())
  led[day] = round(led.get(day, 0.0) + usd, 3)
  _d(LEDGER)[project] = led


def _fits_budget(project: str, cap: float) -> tuple[bool, str]:
  p, c = policy(project), committed(project)
  if c["today"] + cap > p["daily_usd"]:
    return False, f"today's approved caps would reach ${c['today'] + cap:.2f} of ${p['daily_usd']:.2f}"
  if c["month"] + cap > p["month_usd"]:
    return False, f"this month's approved caps would reach ${c['month'] + cap:.2f} of ${p['month_usd']:.2f}"
  return True, ""


def request(payload_json: str, quote: dict, reason: str, keep_if: str, kind: str = "train", project: str = "default",
            cap_usd: float | None = None) -> dict:
  cap = round(float(cap_usd if cap_usd is not None else quote["budget_usd"]), 3)
  if cap <= 0:
    raise ValueError("the cap must be positive")
  aid = f"ap-{time.strftime('%m%d')}-{secrets.token_hex(3)}"
  rec = dict(id=aid, kind=kind, project=project, state="pending", payload=json.loads(payload_json), spec=json.loads(payload_json),
             spec_hash=spec_hash(payload_json), quote=quote, cap_usd=cap, reason=reason, keep_if=keep_if, created=time.time())
  p = policy(project)
  ok, why = _fits_budget(project, cap)
  if cap <= p["auto_usd"] and ok:
    rec.update(state="approved", decided=time.time(), decided_by="policy", policy_note=f"cap ${cap:.2f} within auto-approve ${p['auto_usd']:.2f}")
    _charge(project, cap)
  else:
    rec["policy_note"] = why or f"cap ${cap:.2f} is above auto-approve ${p['auto_usd']:.2f}; needs a person"
  _d(DICT)[aid] = rec
  return rec


def get(aid: str) -> dict | None:
  return _d(DICT).get(aid)


def pending() -> list[dict]:
  return sorted((v for _, v in _d(DICT).items() if v.get("state") == "pending"), key=lambda r: r["created"])


def decide(aid: str, approve: bool, by: str = "cli") -> dict:
  import os
  if os.environ.get("ARP_ROLE") == "agent":  # a speed bump, not a security boundary (see agent_app.py)
    raise PermissionError("the agent cannot decide approvals")
  rec = get(aid)
  if rec is None:
    raise KeyError(f"no approval {aid}")
  if rec["state"] != "pending":
    raise ValueError(f"{aid} is already {rec['state']}")
  if approve:
    ok, why = _fits_budget(rec.get("project", "default"), rec["cap_usd"])
    if not ok:
      raise ValueError(f"over budget: {why}; raise the budget with `arp.plat.cli policy` first")
    _charge(rec.get("project", "default"), rec["cap_usd"])
  rec.update(state="approved" if approve else "rejected", decided=time.time(), decided_by=by)
  _d(DICT)[aid] = rec
  return rec


def consume(aid: str, run_id: str) -> dict:
  """Mark a granted approval used; raises unless it is approved and unused."""
  rec = get(aid)
  if rec is None:
    raise KeyError(f"no approval {aid}")
  if rec["state"] != "approved":
    raise PermissionError(f"{aid} is {rec['state']}, not approved")
  rec.update(state="used", run_id=run_id, used=time.time())
  _d(DICT)[aid] = rec
  return rec
