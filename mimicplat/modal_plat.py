"""The platform's Modal app (deploy once: `modal deploy mimicplat/modal_plat.py`; idle costs nothing).

run_job trains one experiment under a supervisor that runs in the same cloud container as the training processes:
every 30 s it bills the elapsed GPU time, reads the training log, writes status to the volume, and stops the run on a
budget cap, a stop request, a stall, or non-finite losses. Calibration is the same job with few iterations; its
measured speed and memory go into the shared history used for quotes. eval_job evaluates a checkpoint on a clip folder.

Volume layout: platform/registry/<id>.json (spec, quote, call id), platform/status/<id>.json (live state),
platform/history.json (measurements), runs/<id>/ (training output). Stop requests go through the Modal Dict
"mimicplat-control"."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

# The robot workload (trainer, tracker eval, container image) lives in the supermimic-repro checkout next to this repo.
WORKLOAD_REPO = os.environ.get("SUPERMIMIC_REPO", str(Path(__file__).resolve().parents[2] / "supermimic-repro"))
sys.path.insert(0, WORKLOAD_REPO)

from video2g1.modal_video import image as base_image  # noqa: E402

ROOT = "/vol"
P = f"{ROOT}/platform"
image = base_image.add_local_python_source("mimicplat")
vol = modal.Volume.from_name("supermimic-vol", create_if_missing=True)
control = modal.Dict.from_name("mimicplat-control", create_if_missing=True)  # run id -> "stop" (the volume cannot reload
app = modal.App("mimicplat", image=image)                                    # while training holds files open)


def _write(path: str, obj):
  import json
  import os
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path + ".tmp", "w") as f:
    json.dump(obj, f, indent=1)
  os.replace(path + ".tmp", path)


def _rows(path: str) -> list[dict]:
  import json
  import os
  if not os.path.exists(path):
    return []
  out = []
  for line in open(path):
    try:
      out.append(json.loads(line))
    except ValueError:
      pass
  return out


@app.function(volumes={ROOT: vol}, gpu="H100", timeout=24 * 3600, memory=65536)
def run_job(spec_json: str, run_id: str, mode: str = "train", budget_usd: float = 0.0, stall_min: float = 15.0,
            compile_timeout_min: float = 45.0):
  """mode "train" or "calibrate". The GPU type and count come from with_options at spawn time; the spec must match."""
  import glob
  import json
  import math
  import os
  import time

  import torch.multiprocessing as mp

  from mimicplat.estimate import from_calibration
  from mimicplat.prices import gpu_rate
  from mimicplat.spec import Spec
  from supermimic.train import PRESETS, TrainCfg, train_ddp

  t0 = time.time()
  spec = Spec(**json.loads(spec_json))
  vol.reload()
  cfg = TrainCfg(run_dir=f"{ROOT}/runs/{run_id}", **PRESETS.get(spec.preset, {}))
  for k, v in spec.train_overrides().items():
    setattr(cfg, k, v)
  if mode == "calibrate":
    cfg.log_every, cfg.ckpt_every, cfg.ckpt_light = 25, 10**9, True
  from pathlib import Path
  files = sorted(Path(ROOT, "data", spec.data).glob("*.npz"))
  if spec.frac < 1:
    import random
    files = sorted(random.Random(0).sample(files, round(len(files) * spec.frac)))
  rate = gpu_rate(spec.gpu) * spec.gpus
  status = dict(run_id=run_id, mode=mode, state="starting", started=t0, gpu=spec.gpu, gpus=spec.gpus, rate_usd_h=rate,
                budget_usd=budget_usd, iterations=spec.iterations)
  status_file = f"{P}/status/{run_id}.json"
  log = f"{cfg.run_dir}/log.jsonl"
  ctx = mp.spawn(train_ddp, args=(spec.gpus, cfg, files), nprocs=spec.gpus, join=False)
  last_rows, last_change, first_row_at, reason = 0, time.time(), None, None
  try:
    while True:
      try:
        done = ctx.join(timeout=30)
      except Exception as e:  # a training process raised
        reason = ("failed", repr(e)[:500])
        break
      now = time.time()
      rows = _rows(log)
      if len(rows) > last_rows:
        if first_row_at is None:
          first_row_at = now
        last_rows, last_change = len(rows), now
      cost = (now - t0) / 3600 * rate
      last = rows[-1] if rows else {}
      status.update(state="running" if rows else "compiling", elapsed_h=(now - t0) / 3600, cost_usd=round(cost, 2),
                    it=last.get("it", 0), s_per_it=last.get("s_per_it"), mem_gb=last.get("mem_gb"),
                    train_return=last.get("train_return"), updated=now)
      if rows and last.get("s_per_it"):
        left = max(0, spec.iterations - last["it"]) * last["s_per_it"]
        status["eta_h"], status["projected_usd"] = left / 3600, round(cost + left / 3600 * rate, 2)
      if done:
        break
      if control.get(run_id) == "stop":
        reason = ("stopped", "stop requested")
      elif budget_usd and cost > budget_usd:
        reason = ("budget_exceeded", f"${cost:.2f} > budget ${budget_usd:.2f}")
      elif not rows and now - t0 > compile_timeout_min * 60:
        reason = ("stalled", f"no training row {compile_timeout_min:.0f} min after start")
      elif rows and now - last_change > stall_min * 60:
        reason = ("stalled", f"no new row for {stall_min:.0f} min")
      elif len(rows) >= 3 and all(not all(math.isfinite(r.get(k, 0.0)) for k in ("train_return", "critic_loss", "wm_loss"))
                                  for r in rows[-3:]):
        reason = ("diverged", "non-finite losses in the last 3 rows")
      if reason:
        break
      _write(status_file, status)
      vol.commit()
  except Exception as e:  # the supervisor itself failed: record it, never report "done"
    reason = ("failed", f"supervisor: {e!r}"[:500])
  finally:
    for p in ctx.processes:
      if p.is_alive():
        p.terminate()
    now = time.time()
    rows = _rows(log)
    status.update(updated=now, elapsed_h=(now - t0) / 3600, cost_usd=round((now - t0) / 3600 * rate, 2),
                  it=rows[-1]["it"] if rows else 0)
    status["state"], status["reason"] = reason if reason else ("done", "")
    if rows and first_row_at and (mode == "calibrate" or status["state"] == "done"):
      entry = from_calibration(spec, rows, first_row_at - t0)
      entry["source"] = f"{mode} {run_id}"
      hist = json.load(open(f"{P}/history.json")) if os.path.exists(f"{P}/history.json") else []
      _write(f"{P}/history.json", hist + [entry])
      status["measured"] = entry
    status["checkpoints"] = sorted(os.path.basename(p) for p in glob.glob(f"{cfg.run_dir}/ckpt_*.pt"))[-3:]
    _write(status_file, status)
    vol.commit()
  return status


@app.function(volumes={ROOT: vol}, gpu="L4", timeout=3 * 3600, memory=32768)
def eval_job(run_id: str, ckpt: str, data: str):
  """Evaluate runs/<run_id>/<ckpt> on every clip of data/<data> (protocol of video2g1.track) and file the summary."""
  import json
  import time
  from pathlib import Path

  from video2g1.track import track
  vol.reload()
  t0 = time.time()
  files = sorted(Path(ROOT, "data", data).glob("*.npz"))
  _, rows, _ = track(f"{ROOT}/runs/{run_id}/{ckpt}", files)
  n, T = len(rows), sum(r["seconds"] for r in rows)
  summary = dict(run_id=run_id, ckpt=ckpt, data=data, clips=n, tracked=sum(not r["fell"] for r in rows),
                 norm_return=round(sum(r["norm_return"] for r in rows) / n, 4),
                 kept_up=round(sum(r["survived_s"] for r in rows) / T, 4),
                 mpjpe_mm=round(sum(r["mpjpe_mm"] for r in rows) / n, 1),
                 sonic_paper_success=round(sum(not r["sonic_fail"] for r in rows) / n, 4),
                 minutes=round((time.time() - t0) / 60, 1))
  _write(f"{P}/evals/{run_id}__{ckpt[:-3]}__{data.replace('/', '_')}.json", summary)
  vol.commit()
  return summary
