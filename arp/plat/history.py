"""Reconstruct a project's experiment history from what its runs left on the volume.

  python -m arp.plat.history --project humanoid-motion-tracker --out local/tracker_history.json

The humanoid motion tracker was trained before this platform existed: every run was launched by hand with
`modal run modal_app.py::train …`, so there is no registry, no approval and no recorded cost. What survives is
what the trainer wrote into `runs/<name>/` on the volume:

  config.json   the trainer's full configuration — every hyperparameter, complete and machine-read
  log.jsonl     one row per logged iteration: returns, losses, timings, hours, sim steps
  eval.jsonl    the benchmark, per checkpoint: normalized return and failed clips

Two things are missing from all of that, because they were command-line arguments and the trainer never saw
them: the dataset a run trained on, and which GPU it ran on. Those are in CONTEXT below, one line per run, taken
from the reports written at the time; each carries the source it came from, and the page shows that, so a
recovered fact is never displayed as if the run had recorded it.

Lineage comes in two strengths. A run that set `init_from` or `init_policy` continued from another run's
checkpoint: that is an exact edge, the file name included. Everything else is attached to the earlier run whose
configuration it is closest to, which is a reading of the history, not a record of it — the page draws those
edges dashed and lists the differences that make up the claim.
"""

from __future__ import annotations

import argparse
import json
import time

import modal

VOL = "supermimic-vol"
PLATFORM_PREFIXES = ("arp-", "budget-test-", "cal-")  # runs this platform launched; they have a registry already
IGNORE = {"run_dir", "log_every", "ckpt_every", "init_from", "init_policy"}  # not settings, or edges in their own right
MAX_DIFF = 10  # beyond this many differing fields a run is a new line of work, not a variant of an earlier one

# Dataset and hardware per run: command-line arguments the trainer never recorded. Source is where each line
# comes from, and is shown on the page.
R_MOVENS, R_INDEX = "report/movens.html", "report/index.html"
CONTEXT = {
  "smoke":               ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "First run on the platform image.", R_INDEX),
  "prof1":               ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Profiling the iteration loop.", R_INDEX),
  "prof2":               ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Profiling.", R_INDEX),
  "prof3":               ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Profiling with imagination chunking.", R_INDEX),
  "profile":             ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Torch profiler trace.", R_INDEX),
  "lafan1":              ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "The paper's controlled experiment, reproduced: 0.909 normalized return at 3.7 h, 1 of 40 clips failing.", R_INDEX),
  "abl_critic_h8":       ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Ablation: imagination horizon 8.", R_INDEX),
  "abl_critic_h16":      ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Ablation: imagination horizon 16.", R_INDEX),
  "abl_nocritic_h32":    ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "Ablation: no critic, horizon 32.", R_INDEX),
  "blink_s0":            ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "BlinkMimic's recipe ported to this trainer: 3,500 iterations instead of 32,000.", R_INDEX),
  "blink_fp32":          ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "The same recipe in fp32 instead of bf16.", R_INDEX),
  "blink_bigwm":         ("LAFAN1 · 40 clips, 2.45 h", "1x H100", "The same recipe with a 2048-wide world model: 0.907 in 0.45 h.", R_INDEX),
  "commons1k":           ("commons1k · 51 web videos", "1x H100", "Trained on motion retargeted from our own Commons video pipeline.", R_MOVENS),
  "movens40":            ("Movens-5M · 40 clips, ~7 min", "1x H100", "How little data still works.", R_MOVENS),
  "movens100":           ("Movens-5M · 100 h", "1x H100", "The 100-hour reference run, ~$12. Beats LAFAN1 and matches SONIC on held-out motion.", R_MOVENS),
  "movens100_big_smoke": ("Movens-5M · 100 h", "8x H100", "Smoke test for the wide model.", R_MOVENS),
  "movens100_big":       ("Movens-5M · 100 h", "8x H100", "Policy 10x wider (90M), world model 3x (26.5M), same data and iterations: better on hand-picked clips, degrades after ~12k. ~$133.", R_MOVENS),
  "mem_test_full":       ("Movens-5M · full, 1,592 h", "8x H200", "Memory test for the full library; the first full-data attempt ran out of memory, ~$50.", R_MOVENS),
  "movens_full_smoke":   ("Movens-5M · full, 1,592 h", "8x H200", "Smoke test of the full-data pipeline.", R_MOVENS),
  "movens_full":         ("Movens-5M · full, 1,592 h", "8x H200", "Small model continued on the full library, before the sharding fix, ~$30.", R_MOVENS),
  "movens_full_r2":      ("Movens-5M · full, 1,592 h", "8x H200", "Restart from an earlier checkpoint.", R_MOVENS),
  "movens_full_small2":  ("Movens-5M · full, 1,592 h", "8x H200", "Small model, after the fix: 96.2% tracked on AMASS against SONIC's 92.2%, ~$40.", R_MOVENS),
  "movens_full_big":     ("Movens-5M · full, 1,592 h", "8x H200", "Wide model on the full library; the two wide runs cost ~$70 together.", R_MOVENS),
  "movens_full_big2":    ("Movens-5M · full, 1,592 h", "8x H200", "Wide model continued from its own iteration 2,000, with the policy frozen at the start.", R_MOVENS),
}


def _vol():
  return modal.Volume.from_name(VOL)


def _read_json(vol, path):
  try:
    return json.loads(b"".join(vol.read_file(path)).decode())
  except Exception:
    return None


def _read_rows(vol, path):
  try:
    raw = b"".join(vol.read_file(path)).decode(errors="replace")
  except Exception:
    return []
  rows = []
  for line in raw.splitlines():
    try:
      rows.append(json.loads(line))
    except ValueError:
      pass
  return rows


def collect(prefix: str = "runs") -> dict:
  """Every pre-platform run folder, with its configuration, how far it got and how it scored."""
  vol = _vol()
  started = {e.path.split("/")[-1]: e.mtime for e in vol.listdir(prefix)}
  out = {}
  for name in started:
    if name.startswith(PLATFORM_PREFIXES):
      continue
    cfg = _read_json(vol, f"{prefix}/{name}/config.json")
    if cfg is None:
      continue  # not a training run (rendered videos, external baselines)
    files = {e.path.split("/")[-1]: e for e in vol.listdir(f"{prefix}/{name}")}
    log, ev = _read_rows(vol, f"{prefix}/{name}/log.jsonl"), _read_rows(vol, f"{prefix}/{name}/eval.jsonl")
    best = max(ev, key=lambda r: r.get("norm_return", -9)) if ev else None
    # Furthest, not last: a run that was restarted writes rows for the restart after the ones it already had.
    far = lambda k: max((r[k] for r in log if isinstance(r.get(k), (int, float))), default=None)
    last = dict(it=far("it"), hours=far("hours"), sim_steps=far("sim_steps"),
                train_return=(log[-1] if log else {}).get("train_return"))
    data, gpu, note, source = CONTEXT.get(name, ("", "", "", ""))
    out[name] = dict(
      run=name, started=files.get("config.json", files.get(name)).mtime if files.get("config.json") else started[name],
      data=data, gpu=gpu or (f"{cfg['gpus']}x GPU" if cfg.get("gpus") else ""), note=note, source=source,
      config=cfg, checkpoints=sum(1 for f in files if f.startswith("ckpt_")),
      outcome=dict(iterations=last.get("it"), hours=last.get("hours"), sim_steps=last.get("sim_steps"),
                   train_return=last.get("train_return"), rows=len(log),
                   eval=dict(norm_return=best.get("norm_return"), failed=best.get("failed"), ckpt=best.get("ckpt"),
                             at_iteration=best.get("it"), evaluated=len(ev)) if best else None))
  return out


def lineage(runs: dict) -> dict:
  """Attach each run to its parent: an exact checkpoint edge where the config records one, else the nearest
  earlier configuration, with the differences that justify it."""
  def settings(r):
    return {k: v for k, v in runs[r]["config"].items() if k not in IGNORE} | {"data": runs[r]["data"], "gpu": runs[r]["gpu"]}

  def difference(a, b):
    sa, sb = settings(a), settings(b)
    return {k: [sa.get(k), sb.get(k)] for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)}

  order = sorted(runs, key=lambda r: runs[r]["started"])
  for i, r in enumerate(order):
    cfg = runs[r]["config"]
    src = cfg.get("init_from") or cfg.get("init_policy") or ""
    parent = src.split("/")[3] if src.startswith("/vol/runs/") else None
    if parent and parent in runs:
      runs[r]["parent"] = dict(run=parent, kind="checkpoint", via=src.split("/")[-1], diff=difference(parent, r))
      continue
    earlier = order[:i]
    if earlier:
      near = min(len(difference(q, r)) for q in earlier)
      # Among the candidates that are equally close (within one setting), take the earliest: an ablation belongs
      # under the baseline it varies, not under the ablation that happened to run just before it.
      best = next(q for q in earlier if len(difference(q, r)) <= near + 1)
      d = difference(best, r)
      if len(d) <= MAX_DIFF:
        runs[r]["parent"] = dict(run=best, kind="config", via=f"{len(d)} settings changed", diff=d)
  return runs


def launch_line(r: dict) -> str:
  """What the run was most likely started with. The launch command itself was never recorded, so this is read
  back from the configuration and the reports: it is shown as what it is, a reconstruction."""
  c = r["config"]
  fn = "train_multi_h200" if "H200" in r["gpu"] else ("train_multi" if c.get("gpus", 1) > 1 else "train")
  args = f"--run-name {r['run']} --hours {c.get('max_hours')} --iterations {c.get('iterations')}"
  return f"modal run --detach modal_app.py::{fn} {args}"


def to_registry(project: str, r: dict) -> tuple[dict, dict]:
  """One recovered run as the two files the platform keeps for its own runs: the registry record of what was
  asked for, and the status of how it ended. Marked imported, because none of it went through an approval —
  there was no cap, no approver and no bill, and the page says so rather than showing zeros."""
  o, c = r["outcome"], r["config"]
  ev = o.get("eval") or {}
  state = "done" if o.get("iterations") else "unknown"
  reg = dict(run_id=r["run"], mode="command", kind="command", project=project, imported=True,
             command=launch_line(r), image="supermimic", gpu=r["gpu"], gpus=c.get("gpus", 1), rules=[],
             snapshot={"commit": "", "dirty": False, "note": "no snapshot: the code was not frozen per run"},
             quote={"budget_usd": 0, "basis": "not recorded: this run predates the platform"},
             approval_id="", approved_by="", reason=r.get("note", ""), keep_if="", created=r["started"],
             derives_from=(r.get("parent") or {}).get("run", ""),
             parent_kind=(r.get("parent") or {}).get("kind", ""), data=r.get("data", ""), source=r.get("source", ""))
  st = dict(run_id=r["run"], state=state, reason="imported from the volume; how it ended was not recorded",
            cost_usd=None, step=o.get("iterations") or 0, elapsed_h=o.get("hours"),
            metrics={k: v for k, v in (("eval_norm_return", ev.get("norm_return")), ("eval_failed_clips", ev.get("failed")),
                                       ("train_return", o.get("train_return"))) if v is not None},
            outputs=[], updated=r["started"] + (o.get("hours") or 0) * 3600)
  return reg, st


def write(project: str, doc: dict) -> int:
  """Put the recovered runs where the platform keeps its own, so the project page manages them like any other."""
  from arp.plat.cli import P, _write_json
  n = 0
  for r in doc["runs"]:
    reg, st = to_registry(project, r)
    _write_json(f"{P}/registry/{r['run']}.json", reg)
    _write_json(f"{P}/status/{r['run']}.json", st)
    n += 1
  return n


def build(project: str) -> dict:
  runs = lineage(collect())
  return dict(project=project, built=time.time(), volume=VOL,
              source="runs/<name>/{config.json,log.jsonl,eval.jsonl} on the volume; dataset and GPU from the reports",
              runs=[runs[r] for r in sorted(runs, key=lambda r: runs[r]["started"])])


if __name__ == "__main__":
  ap = argparse.ArgumentParser(prog="arp.plat.history", description=__doc__)
  ap.add_argument("--project", default="humanoid-motion-tracker")
  ap.add_argument("--out", default="local/tracker_history.json")  # local/ is gitignored: see web/serve.py
  ap.add_argument("--register", action="store_true", help="also write the runs into the platform registry, so the "
                  "project page shows them like any other project's")
  a = ap.parse_args()
  doc = build(a.project)
  with open(a.out, "w") as f:
    json.dump(doc, f, indent=1)
  roots = [r["run"] for r in doc["runs"] if not r.get("parent")]
  print(f"{len(doc['runs'])} runs -> {a.out} (roots: {', '.join(roots)})")
  if a.register:
    print(f"registered {write(a.project, doc)} runs under project {a.project}")
