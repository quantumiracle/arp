"""MCP server that lets a Claude agent run the research loop on the platform: propose, quote, approve, run, judge.

  .venv/bin/python -m mimicplat.mcp_server        # stdio; registered for Claude Code in .mcp.json

The agent can quote and request spend, but it cannot grant it: a person approves with
`python -m mimicplat.cli approve <id>`, and `submit` launches only the exact spec that was approved, under the
approved cap. The supervisor in the Modal job enforces the cap, stalls and NaN stops whatever the agent does.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

from mcp.server.fastmcp import FastMCP

from mimicplat import approvals
from mimicplat.cli import P, _history, _list, _read_json, _read_many, _spawn_train, _write_json
from mimicplat.estimate import quote as make_quote
from mimicplat.spec import Spec

mcp = FastMCP("mimicplat", instructions=(
  "Experiment platform for robot policy training on cloud GPUs. Loop: read history and results, propose one run "
  "with a reason and a keep rule, quote it, request approval, wait until a person approves, submit, watch status, "
  "evaluate the final checkpoint, and decide from the eval score, not the training curve. Never ask the user to "
  "approve on your behalf through other tools; tell them the approve command and wait."))


def _spec(spec: dict) -> Spec:
  return Spec(**spec)


@mcp.tool()
def spec_fields() -> dict:
  """The fields a run spec takes, with defaults, and the example specs shipped with the platform."""
  import pathlib
  ex = {p.stem: json.loads(p.read_text()) for p in sorted((pathlib.Path(__file__).parent / "examples").glob("*.json"))}
  return dict(fields=asdict(Spec(name="example")), examples=ex,
              notes="data is a clip folder on the volume (lafan1, twist/amass9h, movens_full/packs); model small or big; "
                    "gpu H100, H200, A100-80GB, L40S, L4; budget_usd 0 means 1.25 x the P90 quote.")


@mcp.tool()
def quote(spec: dict) -> dict:
  """Price, time and GPU-memory check for a spec, from measured runs. Costs nothing."""
  s = _spec(spec)
  return asdict(make_quote(s, _history()))


@mcp.tool()
def request_approval(spec: dict, reason: str, keep_if: str) -> dict:
  """Ask a person to approve spending on one run. Returns an approval id and the command they run to approve it.

  reason: why this run, in one or two sentences. keep_if: the eval result that would make it worth keeping."""
  s = _spec(spec)
  q = make_quote(s, _history())
  if not q.fits:
    return dict(error="the quote says this will not fit in GPU memory; change the GPU, GPU count or model", quote=asdict(q))
  rec = approvals.request(s.to_json(), asdict(q), reason, keep_if)
  return dict(approval_id=rec["id"], state=rec["state"], cap_usd=rec["cap_usd"], quote=rec["quote"],
              ask_the_user=f"Approve up to ${rec['cap_usd']} with: python -m mimicplat.cli approve {rec['id']}")


@mcp.tool()
def approval_state(approval_id: str) -> dict:
  """Current state of an approval: pending, approved, rejected or used."""
  rec = approvals.get(approval_id)
  return {"error": f"no approval {approval_id}"} if rec is None else \
    {k: rec[k] for k in ("id", "state", "cap_usd", "reason", "keep_if") if k in rec} | {"run_id": rec.get("run_id")}


@mcp.tool()
def submit(approval_id: str) -> dict:
  """Launch the run a person approved. Fails unless the approval is granted and unused."""
  rec = approvals.get(approval_id)
  if rec is None:
    return dict(error=f"no approval {approval_id}")
  if rec["state"] != "approved":
    return dict(error=f"approval {approval_id} is {rec['state']}; ask the user to approve it first")
  s = Spec(**rec["spec"])
  run_id = f"{s.name}-{time.strftime('%m%d-%H%M%S')}"
  approvals.consume(approval_id, run_id)
  call = _spawn_train(s, run_id, "train", rec["cap_usd"])
  _write_json(f"{P}/registry/{run_id}.json", dict(run_id=run_id, mode="train", spec=rec["spec"], quote=rec["quote"],
                                                  call_id=call.object_id, approval_id=approval_id, created=time.time()))
  return dict(run_id=run_id, cap_usd=rec["cap_usd"], note="the supervisor stops the run at the cap")


@mcp.tool()
def status(run_id: str = "") -> dict | list:
  """Live state of one run (state, iteration, cost, projection, checkpoints), or a summary of all runs."""
  if run_id:
    return _read_json(f"{P}/status/{run_id}.json") or {"run_id": run_id, "state": "queued"}
  ids = sorted(p.split("/")[-1][:-5] for p in _list(f"{P}/status"))
  return [{k: s.get(k) for k in ("run_id", "state", "it", "cost_usd", "reason")} for s in _read_many([f"{P}/status/{r}.json" for r in ids]) if s]


@mcp.tool()
def stop(run_id: str) -> dict:
  """Ask the supervisor to stop a run; it stops within about 30 seconds and keeps the checkpoints written so far."""
  import modal
  modal.Dict.from_name("mimicplat-control", create_if_missing=True)[run_id] = "stop"
  return dict(run_id=run_id, stop="requested")


@mcp.tool()
def evaluate(run_id: str, checkpoint: str, data: str = "lafan1") -> dict:
  """Score a checkpoint on a fixed clip set (lafan1: 40 clips, about $0.50 on one L40S). Read the score with results()."""
  import modal
  call = modal.Function.from_name("mimicplat", "eval_job").spawn(run_id, checkpoint, data)
  return dict(run_id=run_id, checkpoint=checkpoint, data=data, call_id=call.object_id, note="takes a few minutes")


@mcp.tool()
def results(run_id: str) -> dict:
  """Final state and every evaluation filed for a run."""
  evals = [e for e in _read_many([p for p in _list(f"{P}/evals") if p.split("/")[-1].startswith(run_id + "__")]) if e]
  return dict(status=_read_json(f"{P}/status/{run_id}.json"), evals=evals)


@mcp.tool()
def history() -> list:
  """Measured runs behind the quotes: hardware, speed, memory and cost."""
  return _history()


if __name__ == "__main__":
  mcp.run()
