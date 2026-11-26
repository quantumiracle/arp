"""Spend approvals: the agent can request one, only a person can grant it, and a launch must present a granted one.

An approval pins the exact spec and a dollar cap. It lives in the Modal Dict "mimicplat-approvals" so a hosted agent
and the local CLI see the same state: id -> {state: pending | approved | rejected | used, spec, quote, cap_usd, ...}.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import time

import modal

DICT = "mimicplat-approvals"


def _store():
  return modal.Dict.from_name(DICT, create_if_missing=True)


def spec_hash(spec_json: str) -> str:
  return hashlib.sha256(json.dumps(json.loads(spec_json), sort_keys=True).encode()).hexdigest()[:16]


def request(spec_json: str, quote: dict, reason: str, keep_if: str) -> dict:
  aid = f"ap-{time.strftime('%m%d')}-{secrets.token_hex(3)}"
  rec = dict(id=aid, state="pending", spec=json.loads(spec_json), spec_hash=spec_hash(spec_json), quote=quote,
             cap_usd=quote["budget_usd"], reason=reason, keep_if=keep_if, created=time.time())
  _store()[aid] = rec
  return rec


def get(aid: str) -> dict | None:
  return _store().get(aid)


def pending() -> list[dict]:
  return sorted((v for _, v in _store().items() if v.get("state") == "pending"), key=lambda r: r["created"])


def decide(aid: str, approve: bool, by: str = "cli") -> dict:
  rec = get(aid)
  if rec is None:
    raise KeyError(f"no approval {aid}")
  if rec["state"] != "pending":
    raise ValueError(f"{aid} is already {rec['state']}")
  rec.update(state="approved" if approve else "rejected", decided=time.time(), decided_by=by)
  _store()[aid] = rec
  return rec


def consume(aid: str, run_id: str) -> dict:
  """Mark a granted approval used; raises unless it is approved and unused."""
  rec = get(aid)
  if rec is None:
    raise KeyError(f"no approval {aid}")
  if rec["state"] != "approved":
    raise PermissionError(f"{aid} is {rec['state']}, not approved")
  rec.update(state="used", run_id=run_id, used=time.time())
  _store()[aid] = rec
  return rec
