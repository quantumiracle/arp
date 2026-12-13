"""The platform's Modal app (deploy once: `modal deploy arp/plat/modal_plat.py`; idle costs nothing).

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
# Inside the container these packages are already mounted next to this file, so the path is only needed locally.
_here = Path(__file__).resolve()
WORKLOAD_REPO = os.environ.get("SUPERMIMIC_REPO", "") or next(  # found by searching upwards, so moving this file is safe
  (str(p / "supermimic-repro") for p in _here.parents if (p / "supermimic-repro").is_dir()), "")
if WORKLOAD_REPO and os.path.isdir(WORKLOAD_REPO):
  sys.path.insert(0, WORKLOAD_REPO)

from video2g1.modal_video import image as base_image  # noqa: E402

ROOT = "/vol"
P = f"{ROOT}/platform"
image = base_image.add_local_python_source("arp")
# Images a command run can use. "supermimic" is the robot workload's image; "base" is plain Python for anything
# else; "torch" is the starting point for someone else's repository — CUDA and torch are the slow part of an
# install, so the image carries them and the run's own command installs that repository's requirements on top.
IMAGES = {
  "supermimic": image,
  "base": modal.Image.debian_slim(python_version="3.12").apt_install("git").pip_install("numpy")
          .add_local_python_source("arp", "video2g1"),  # video2g1 only because this module imports it
  "torch": modal.Image.debian_slim(python_version="3.11")
           .apt_install("git", "git-lfs", "wget", "curl", "build-essential", "ffmpeg", "libgl1", "libglib2.0-0")
           .pip_install("torch", "torchvision", "numpy", "scipy", "pillow", "tqdm", "einops", "huggingface_hub",
                        "transformers", "accelerate", "safetensors")
           .add_local_python_source("arp", "video2g1"),
}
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

  from arp.plat.estimate import from_calibration
  from arp.plat.prices import gpu_rate
  from arp.plat.spec import Spec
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


# ---------------------------------------------------------------------------------------------------------------
# Command runs: any command on a frozen code snapshot, under the same supervisor rules as training jobs.
#
# Code: projects/<project>/snapshots/<run_id>.tar.gz (made by arp.plat.snapshot). Output: runs/<run_id>/ with
# stdout.log, metrics.jsonl (rows from arp.log) and out/ (ARP_OUT). Status: platform/status/<run_id>.json.

def _finite(v) -> bool:
  import math
  return isinstance(v, (int, float)) and math.isfinite(v)


def _rule_hit(rule: dict, row: dict) -> str:
  """rule: {"metric": "critic_loss", "op": ">", "value": 1000}; returns a reason when the latest row breaks it."""
  import operator
  ops = {">": operator.gt, "<": operator.lt, ">=": operator.ge, "<=": operator.le}
  v = row.get(rule.get("metric"))
  if _finite(v) and rule.get("op") in ops and ops[rule["op"]](v, float(rule["value"])):
    return f"rule {rule['metric']} {rule['op']} {rule['value']} broken at step {row.get('step')}: {v:.4g}"
  return ""


def _supervise_cmd(run_id: str, project: str, command: str, cap_usd: float, rate: float, stall_min: float, rules: list,
                   tick: float, wake_agent: bool = False, snapshot_path: str | None = None, extra_env: dict | None = None) -> dict:
  import json
  import os
  import signal
  import subprocess
  import tarfile
  import time

  if not cap_usd or cap_usd <= 0:
    raise ValueError("command runs need a positive cap")
  t0 = time.time()
  vol.reload()
  run_dir = f"{ROOT}/runs/{run_id}"
  code = f"/tmp/code/{run_id}"
  os.makedirs(f"{run_dir}/out", exist_ok=True)
  os.makedirs(code, exist_ok=True)
  with tarfile.open(f"{ROOT}/{snapshot_path or f'projects/{project}/snapshots/{run_id}.tar.gz'}") as tar:
    tar.extractall(code, filter="data")
  stdout_path, metrics_path = f"{run_dir}/stdout.log", f"{run_dir}/metrics.jsonl"
  env = dict(os.environ, ARP_RUN_ID=run_id, ARP_PROJECT=project, ARP_METRICS=metrics_path, ARP_OUT=f"{run_dir}/out",
             ARP_DATA=f"{ROOT}/data", PYTHONUNBUFFERED="1",
             PYTHONPATH=":".join(p for p in (code, "/root", os.environ.get("PYTHONPATH", "")) if p),  # /root holds arp
             **{k: str(v) for k, v in (extra_env or {}).items() if k.startswith("ARP_")})
  status = dict(run_id=run_id, kind="command", project=project, command=command, state="running", started=t0,
                rate_usd_h=rate, budget_usd=cap_usd)
  status_file = f"{P}/status/{run_id}.json"
  out = open(stdout_path, "ab")
  proc = subprocess.Popen(["bash", "-lc", command], cwd=code, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
  last_size, last_change, reason = -1, time.time(), None

  def tail(n=30):
    try:
      with open(stdout_path, "rb") as f:
        f.seek(max(0, os.path.getsize(stdout_path) - 8000))
        return f.read().decode(errors="replace").splitlines()[-n:]
    except OSError:
      return []

  try:
    while True:
      try:
        proc.wait(timeout=tick)
      except subprocess.TimeoutExpired:
        pass
      now = time.time()
      size = os.path.getsize(stdout_path) + (os.path.getsize(metrics_path) if os.path.exists(metrics_path) else 0)
      if size != last_size:
        last_size, last_change = size, now
      rows = _rows(metrics_path)
      last = rows[-1] if rows else {}
      cost = (now - t0) / 3600 * rate
      status.update(elapsed_h=(now - t0) / 3600, cost_usd=round(cost, 3), step=last.get("step", 0), it=last.get("step", 0),
                    metrics={k: v for k, v in last.items() if k not in ("step", "t")}, tail=tail(), updated=now)
      if proc.poll() is not None:
        break
      bad = [k for k, v in last.items() if k not in ("step", "t") and not _finite(v)]
      if control.get(run_id) == "stop":
        reason = ("stopped", "stop requested")
      elif cost > cap_usd:
        reason = ("budget_exceeded", f"${cost:.3f} > cap ${cap_usd:.3f}")
      elif now - last_change > stall_min * 60:
        reason = ("stalled", f"no output or metrics for {stall_min:g} min")
      elif bad:
        reason = ("diverged", f"non-finite {', '.join(bad)} at step {last.get('step')}")
      else:
        hits = [h for h in (_rule_hit(r, last) for r in rules or []) if h]
        if hits:
          reason = ("rule", hits[0])
      if reason:
        break
      _write(status_file, status)
      vol.commit()
  except Exception as e:  # never report a supervisor failure as "done"
    reason = ("failed", f"supervisor: {e!r}"[:500])
  finally:
    if proc.poll() is None:
      try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
      except Exception:
        os.killpg(proc.pid, signal.SIGKILL)
    out.close()
    now = time.time()
    if reason is None:
      reason = ("done", "") if proc.returncode == 0 else ("failed", f"exit code {proc.returncode}")
    status.update(state=reason[0], reason=reason[1], exit_code=proc.returncode, updated=now, ended=now,
                  elapsed_h=(now - t0) / 3600, cost_usd=round((now - t0) / 3600 * rate, 3), tail=tail(),
                  outputs=sorted(os.listdir(f"{run_dir}/out"))[:200])
    _write(status_file, status)
    vol.commit()
    if wake_agent:  # the agent that started this run hears how it ended
      try:
        tail_txt = "\n".join(status["tail"][-15:])
        modal.Function.from_name("mimicplat-agent", "agent_turn").spawn(
          project, f"Run {run_id} ended: {status['state']}{' (' + status['reason'] + ')' if status['reason'] else ''}. "
                   f"Cost ${status['cost_usd']}. Last metrics: {status.get('metrics')}. Last output:\n{tail_txt}", "event")
      except Exception as e:
        status["wake_error"] = repr(e)[:200]
        _write(status_file, status)
        vol.commit()
  return status


CMD_KW = dict(volumes={ROOT: vol}, timeout=24 * 3600, cpu=2.0, memory=8192)


@app.function(image=IMAGES["base"], **CMD_KW)
def run_cmd_base(run_id: str, project: str, command: str, cap_usd: float, rate: float, stall_min: float = 15.0,
                 rules: list | None = None, tick: float = 15.0, wake_agent: bool = False, snapshot_path: str | None = None,
                 extra_env: dict | None = None):
  return _supervise_cmd(run_id, project, command, cap_usd, rate, stall_min, rules or [], tick, wake_agent, snapshot_path, extra_env)


@app.function(image=IMAGES["torch"], **CMD_KW)
def run_cmd_torch(run_id: str, project: str, command: str, cap_usd: float, rate: float, stall_min: float = 15.0,
                  rules: list | None = None, tick: float = 15.0, wake_agent: bool = False, snapshot_path: str | None = None,
                  extra_env: dict | None = None):
  return _supervise_cmd(run_id, project, command, cap_usd, rate, stall_min, rules or [], tick, wake_agent, snapshot_path, extra_env)


@app.function(image=IMAGES["supermimic"], **CMD_KW)
def run_cmd_supermimic(run_id: str, project: str, command: str, cap_usd: float, rate: float, stall_min: float = 15.0,
                       rules: list | None = None, tick: float = 15.0, wake_agent: bool = False, snapshot_path: str | None = None,
                       extra_env: dict | None = None):
  return _supervise_cmd(run_id, project, command, cap_usd, rate, stall_min, rules or [], tick, wake_agent, snapshot_path, extra_env)
