"""Command runs from the client side (CLI and MCP server): freeze the code, ask for approval, launch an approved run.

A command run is anything the project can execute (`python train.py --lr 3e-4`, a sweep script, an eval), on a
snapshot of the repository taken when approval is requested. The approval therefore covers exactly that code.
"""

from __future__ import annotations

import io
import json
import time

import modal

from arp.plat import approvals, snapshot
from arp.plat.cli import APP, P, _vol, _write_json
from arp.plat.prices import GPUS, run_rate

IMAGES = ("base", "torch", "supermimic")  # one run_cmd_<image> function each, in modal_plat.py


def request(project: str, repo: str, command: str, cap_usd: float, reason: str, keep_if: str, image: str = "base",
            gpu: str = "", gpus: int = 1, rules: list | None = None, stall_min: float = 15.0, launch_if_approved: bool = True, wake_agent: bool = False,
            snapshot_path: str | None = None, snapshot_info: dict | None = None, extra_env: dict | None = None,
            eval_meta: dict | None = None, derives_from: str = "") -> dict:
  """repo: the code to freeze; or pass snapshot_path (an already frozen tarball on the volume, as evals do).

  derives_from: the run this one builds on. Recording it at proposal time, next to the reason, is what makes a
  project's experiment tree a record rather than archaeology (arp/plat/history.py reconstructs it for projects
  that predate the platform, and loses exactly this edge and this reason).
  """
  if image not in IMAGES:
    raise ValueError(f"image must be one of {IMAGES}")
  if gpu and gpu not in GPUS:
    raise ValueError(f"gpu must be empty (CPU) or one of {sorted(GPUS)}")
  if not cap_usd or cap_usd < 0.001:
    raise ValueError("cap_usd must be at least $0.001: every run needs a hard cap")
  for r in rules or []:
    if set(r) != {"metric", "op", "value"} or r["op"] not in (">", "<", ">=", "<="):
      raise ValueError(f"bad rule {r}: use {{'metric': name, 'op': '>'|'<'|'>='|'<=', 'value': number}}")
  run_id = f"{project}-{time.strftime('%m%d-%H%M%S')}"
  if snapshot_path:
    info = dict(snapshot_info or {}, frozen=snapshot_path)
  else:
    data, info = snapshot.take(repo)
    diff = info.pop("diff")
    snapshot_path = f"projects/{project}/snapshots/{run_id}.tar.gz"
    with _vol().batch_upload(force=True) as b:
      b.put_file(io.BytesIO(data), snapshot_path)
      if diff:
        b.put_file(io.BytesIO(diff.encode()), f"projects/{project}/snapshots/{run_id}.diff")
  rate = run_rate(gpu, gpus)
  payload = dict(kind="command", run_id=run_id, project=project, command=command, image=image, gpu=gpu, gpus=gpus,
                 rules=rules or [], stall_min=stall_min, snapshot=info, wake_agent=wake_agent, snapshot_path=snapshot_path,
                 extra_env=extra_env or {}, eval=eval_meta, derives_from=derives_from)
  quote = dict(budget_usd=cap_usd, rate_usd_h=rate, max_hours=round(cap_usd / rate, 2),
               basis="hard cap; speed not quoted for free-form commands", confidence="cap only")
  rec = approvals.request(json.dumps(payload), quote, reason, keep_if, kind="command", project=project, cap_usd=cap_usd)
  out = dict(approval_id=rec["id"], state=rec["state"], run_id=run_id, cap_usd=rec["cap_usd"], rate_usd_h=rate,
             max_hours=quote["max_hours"], policy=rec.get("policy_note"), snapshot=info)
  if rec["state"] == "approved" and launch_if_approved:
    out.update(launch(rec["id"]))
  return out


def launch(approval_id: str) -> dict:
  rec = approvals.get(approval_id)
  if rec is None or rec.get("kind") != "command":
    raise KeyError(f"no command approval {approval_id}")
  pl = rec["payload"]
  approvals.consume(approval_id, pl["run_id"])
  fn = modal.Function.from_name(APP, f"run_cmd_{pl['image']}")
  if pl["gpu"]:
    fn = fn.with_options(gpu=pl["gpu"] if pl["gpus"] == 1 else f"{pl['gpu']}:{pl['gpus']}")
  call = fn.spawn(pl["run_id"], pl["project"], pl["command"], rec["cap_usd"], rec["quote"]["rate_usd_h"], pl["stall_min"], pl["rules"],
                  wake_agent=pl.get("wake_agent", False), snapshot_path=pl.get("snapshot_path"), extra_env=pl.get("extra_env") or {})
  _write_json(f"{P}/registry/{pl['run_id']}.json", dict(run_id=pl["run_id"], mode="command", kind="command", project=pl["project"],
              command=pl["command"], image=pl["image"], gpu=pl["gpu"], gpus=pl["gpus"], rules=pl["rules"], snapshot=pl["snapshot"],
              quote=rec["quote"], approval_id=approval_id, approved_by=rec.get("decided_by"), reason=rec["reason"],
              keep_if=rec["keep_if"], call_id=call.object_id, created=time.time(), eval=pl.get("eval"),
              derives_from=pl.get("derives_from", "")))
  return dict(launched=True, run_id=pl["run_id"], call_id=call.object_id)


def metrics(run_id: str, max_points: int = 400) -> dict:
  """The rows a run reported with arp.log, as {metric: [[step, value], ...]}, thinned evenly to max_points per metric."""
  import json
  try:
    raw = b"".join(_vol().read_file(f"runs/{run_id}/metrics.jsonl"))
  except Exception:
    return {}
  series: dict = {}
  for line in raw.decode(errors="replace").splitlines():
    try:
      row = json.loads(line)
    except ValueError:
      continue
    for k, v in row.items():
      if k not in ("step", "t") and isinstance(v, (int, float)) and not isinstance(v, bool):  # "t" is arp.log's timestamp
        series.setdefault(k, []).append([row.get("step"), v])
  for k, pts in series.items():
    if len(pts) > max_points:
      series[k] = [pts[round(i * (len(pts) - 1) / (max_points - 1))] for i in range(max_points)]
  return series


def logs(run_id: str, lines: int = 80) -> str:
  try:
    raw = b"".join(_vol().read_file(f"runs/{run_id}/stdout.log"))
  except Exception:
    return ""
  return "\n".join(raw.decode(errors="replace").splitlines()[-lines:])
