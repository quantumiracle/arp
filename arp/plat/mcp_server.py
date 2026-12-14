"""MCP server that lets a Claude agent run the research loop on the platform: propose, quote, approve, run, judge.

  .venv/bin/python -m arp.plat.mcp_server        # stdio; registered for Claude Code in .mcp.json

The agent can quote and request spend, but it cannot grant it: a person approves with
`python -m arp.plat.cli approve <id>`, and `submit` launches only the exact spec that was approved, under the
approved cap. The supervisor in the Modal job enforces the cap, stalls and NaN stops whatever the agent does.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict

from mcp.server.fastmcp import FastMCP

from arp.plat import approvals
from arp.plat.cli import P, _history, _list, _read_json, _read_many, _spawn_train, _write_json
from arp.plat.estimate import quote as make_quote
from arp.plat.spec import Spec

mcp = FastMCP("arp", instructions=(
  "Experiment platform on cloud GPUs. You work in the project's repository: change code, write scripts, check them on "
  "CPU, then run anything with run_command (a frozen snapshot of the repo, a hard dollar cap, optional stop rules on "
  "metrics the script reports with arp.log). Runs under the project's auto-approve limit start at once; others wait "
  "for a person. Watch status and logs, diagnose failures from the log tail, and decide from the fixed eval, not the "
  "training curve. Never approve on the user's behalf through other tools; tell them the approve command and wait."))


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
              ask_the_user=f"Approve up to ${rec['cap_usd']} with: python -m arp.plat.cli approve {rec['id']}")


@mcp.tool()
def run_command(command: str, cap_usd: float, reason: str, keep_if: str, project: str = "", repo: str = "", gpu: str = "",
                gpus: int = 1, image: str = "base", rules: list[dict] | None = None, stall_min: float = 15.0,
                derives_from: str = "") -> dict:
  """Run any command on a snapshot of the repository (tracked and untracked files, uncommitted changes included).

  gpu: "" for CPU only, or H100, H200, A100-80GB, L40S, L4. image: "base" (Python 3.12 + numpy; pip install in the
  command if needed) or "supermimic". rules: stop the run when the latest arp.log row breaks one, e.g.
  [{"metric": "critic_loss", "op": ">", "value": 1000}]. Non-finite metrics, a stall of stall_min minutes and the
  cap always stop it. Starts at once when the project's policy auto-approves the cap; otherwise it puts the request
  on the user's board to approve or reject, and returns the approval id. This call IS how you propose a run: make it
  rather than describing the run and asking for permission.

  derives_from: the run_id this run builds on — the one whose result made you propose this. Set it whenever there
  is one (a continuation, a variant, a fix), and leave it empty only for a genuinely new line of work. It is what
  makes the project's experiment tree a record: the tree draws this edge, and `reason` becomes the why on it."""
  import os
  from arp.plat import commands
  project = project or os.environ.get("ARP_PROJECT", "")
  if not project:
    return dict(error="give the project name")
  try:
    return commands.request(project, repo or os.environ.get("ARP_REPO", "."), command, cap_usd, reason, keep_if, image=image,
                            gpu=gpu, gpus=gpus, rules=rules, stall_min=stall_min, derives_from=derives_from,
                            wake_agent=os.environ.get("ARP_ROLE") == "agent")
  except ValueError as e:
    return dict(error=str(e))


@mcp.tool()
def list_evals(project: str = "") -> dict:
  """The project's registered evals (the fixed tests that decide what is kept), pending changes, and all scores so far."""
  import os
  from arp.plat import evals
  project = project or os.environ.get("ARP_PROJECT", "")
  return dict(evals=evals.registry(project), pending=evals.pending(project), results=evals.results(project))


@mcp.tool()
def run_eval(name: str, target_run: str, project: str = "") -> dict:
  """Score a finished run with a registered eval. The eval runs its own frozen code against the run's outputs."""
  import os
  from arp.plat import evals
  try:
    return evals.run(project or os.environ.get("ARP_PROJECT", ""), name, target_run)
  except (KeyError, ValueError) as e:
    return dict(error=str(e))


@mcp.tool()
def propose_eval(name: str, command: str, metric: str, higher_is_better: bool, reason: str, cap_usd: float = 0.05,
                 project: str = "", repo: str = "", image: str = "base", gpu: str = "") -> dict:
  """Propose a new eval or a new version of one. The code in the repository is frozen now; a person must approve the
  change before it counts. The eval reads the target run's outputs from ARP_TARGET_OUT and reports `metric` with arp.log."""
  import os
  from arp.plat import evals
  try:
    ch = evals.propose(project or os.environ.get("ARP_PROJECT", ""), name, command, metric, higher_is_better,
                       repo or os.environ.get("ARP_REPO", "."), cap_usd=cap_usd, image=image, gpu=gpu, reason=reason)
    return dict(change_id=ch["id"], state=ch["state"], version=ch["definition"]["version"])
  except ValueError as e:
    return dict(error=str(e))


@mcp.tool()
def logs(run_id: str, lines: int = 80) -> str:
  """Last lines of a command run's output (stdout and stderr)."""
  from arp.plat import commands
  return commands.logs(run_id, lines) or "no output yet"


@mcp.tool()
def budget(project: str) -> dict:
  """The project's approval policy and the caps already approved today and this month."""
  return dict(policy=approvals.policy(project), committed=approvals.committed(project))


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
  if rec.get("kind") == "command":
    from arp.plat import commands
    return commands.launch(approval_id)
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
