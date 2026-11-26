"""Quote an experiment before it runs.

Speed comes from measured history: an exact match (same model, GPU type, GPU count and environments per GPU) gives a
tight range; otherwise the nearest measurement is scaled by environments and GPU speed and the range is wide, with a
recommendation to calibrate (a ~100-iteration run on the target hardware that records its own measurement).
GPU memory is checked against a per-model base plus the motion library each GPU holds (about 0.18 GB per hour)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mimicplat.prices import DATA_HOURS, EVAL_GPU, EVAL_MINUTES, GPUS, gpu_rate
from mimicplat.spec import Spec

# Measured on our runs (Nov 2026): seconds per iteration without probes, compile + warm-up seconds, peak GB at the
# given motion hours per GPU. Calibrations append to the registry's history and take precedence.
SEED_HISTORY = [
  dict(model="small", gpu="H100", gpus=1, envs_per_gpu=4096, s_per_it=0.50, compile_s=660, mem_gb=65, hours_per_gpu=100,
       source="movens100 (18,896 it)"),
  dict(model="small", gpu="H200", gpus=8, envs_per_gpu=4096, s_per_it=0.56, compile_s=760, mem_gb=88, hours_per_gpu=199,
       source="movens_full_small2 (8,000 it)"),
  dict(model="big", gpu="H200", gpus=8, envs_per_gpu=4096, s_per_it=0.84, compile_s=900, mem_gb=103, hours_per_gpu=199,
       source="movens_full_big (3,950 it)"),
  dict(model="big", gpu="H100", gpus=8, envs_per_gpu=512, s_per_it=0.50, compile_s=720, mem_gb=40, hours_per_gpu=100,
       source="movens100_big (18,850 it)"),
]
LIB_GB_PER_HOUR = 0.18   # motion library on the GPU: ~1 KB per 50 Hz frame
PROBE_OVERHEAD = 0.10    # probe sweeps from iteration 1,000 on
FAILURE_MARGIN = 0.15    # P90 allowance for restarts, preemption and stragglers


@dataclass
class Quote:
  basis: str
  confidence: str
  s_per_it: float
  compile_min: float
  train_hours_p50: float
  train_hours_p90: float
  gpu_hours_p50: float
  train_usd_p50: float
  train_usd_p90: float
  eval_usd: float
  total_usd_p50: float
  total_usd_p90: float
  budget_usd: float
  mem_gb: float
  gpu_mem_gb: float
  fits: bool
  advice: list


def data_hours(spec: Spec) -> float:
  if spec.data_hours:
    return spec.data_hours
  if spec.data not in DATA_HOURS:
    raise ValueError(f"unknown motion hours for data/{spec.data}: set data_hours in the spec")
  return DATA_HOURS[spec.data] * spec.frac


def _match(spec: Spec, history: list[dict]):
  keys = ("model", "gpu", "gpus", "envs_per_gpu")
  exact = [h for h in history if all(h[k] == getattr(spec, k) for k in keys)]
  if exact:
    return exact[-1], True
  same_model = [h for h in history if h["model"] == spec.model] or history
  # nearest: closest environments per GPU, then same GPU count, then same GPU type (per-GPU load matters most)
  near = min(same_model, key=lambda h: (abs(math.log(h["envs_per_gpu"] / spec.envs_per_gpu)), h["gpus"] != spec.gpus,
                                        h["gpu"] != spec.gpu))
  return near, False


def _mem_ref(spec: Spec, history: list[dict]):
  """Memory depends on model, environments per GPU and motion hours per GPU, not on the GPU type. Among equally close
  measurements take the largest base: a calibration stops before the probe sweeps (iteration 1,000) add their worlds."""
  same = [h for h in history if h["model"] == spec.model] or history
  d = lambda h: abs(math.log(h["envs_per_gpu"] / spec.envs_per_gpu))  # noqa: E731
  best = min(d(h) for h in same)
  return max((h for h in same if d(h) == best), key=lambda h: h["mem_gb"] - LIB_GB_PER_HOUR * h["hours_per_gpu"])


def quote(spec: Spec, history: list[dict] | None = None) -> Quote:
  history = SEED_HISTORY + list(history or [])
  ref, exact = _match(spec, history)
  advice = []
  if exact:
    s_it, spread, conf = ref["s_per_it"], 1.10, "high"
    basis = f"measured: {ref['source']}"
  else:
    speed = GPUS[ref["gpu"]][2] / GPUS[spec.gpu][2]
    s_it = ref["s_per_it"] * (spec.envs_per_gpu / ref["envs_per_gpu"]) ** 0.7 * speed
    spread, conf = 2.0, "low"
    basis = f"scaled from {ref['source']} ({ref['gpu']}x{ref['gpus']}, {ref['envs_per_gpu']} envs/GPU)"
    advice.append("no measurement for this configuration: run `calibrate` (~100 iterations) for a tight quote")
  compile_s = ref["compile_s"]
  probe_its = max(0, spec.iterations - 1000)
  train_s = spec.iterations * s_it + probe_its * s_it * PROBE_OVERHEAD
  h50 = (compile_s + train_s) / 3600
  h90 = (compile_s + train_s * spread) / 3600 * (1 + FAILURE_MARGIN)
  rate = gpu_rate(spec.gpu) * spec.gpus
  eval_usd = sum(EVAL_MINUTES.get(e, 15) / 60 * gpu_rate(EVAL_GPU) for e in spec.evals)
  hrs = data_hours(spec) / (spec.gpus if spec.gpus > 1 else 1)
  mref = _mem_ref(spec, history)
  mem = (mref["mem_gb"] - LIB_GB_PER_HOUR * mref["hours_per_gpu"]) * (spec.envs_per_gpu / mref["envs_per_gpu"]) ** 0.5 \
    + LIB_GB_PER_HOUR * hrs
  if spec.model != mref["model"]:
    mem *= 1.2
  cap = GPUS[spec.gpu][1]
  fits = mem < 0.92 * cap
  if not fits:
    bigger = [g for g, (_, m, _) in GPUS.items() if m > mem / 0.92]
    advice.append(f"estimated {mem:.0f} GB per GPU exceeds {spec.gpu}'s {cap} GB"
                  + (f": use {min(bigger, key=lambda g: GPUS[g][0])}" if bigger else ": shard the data over more GPUs"))
  if h50 > spec.max_hours:
    advice.append(f"P50 time {h50:.1f} h exceeds max_hours {spec.max_hours}: the run will stop early")
  t50, t90 = h50 * rate, h90 * rate
  budget = spec.budget_usd or round(1.25 * (t90 + eval_usd), 2)
  return Quote(basis=basis, confidence=conf, s_per_it=round(s_it, 3), compile_min=round(compile_s / 60, 1),
               train_hours_p50=round(h50, 2), train_hours_p90=round(h90, 2), gpu_hours_p50=round(h50 * spec.gpus, 1),
               train_usd_p50=round(t50, 2), train_usd_p90=round(t90, 2), eval_usd=round(eval_usd, 2),
               total_usd_p50=round(t50 + eval_usd, 2), total_usd_p90=round(t90 + eval_usd, 2), budget_usd=budget,
               mem_gb=round(mem, 1), gpu_mem_gb=cap, fits=fits, advice=advice)


def from_calibration(spec: Spec, rows: list[dict], first_row_s: float) -> dict:
  """A history entry from a calibration run's log rows (first row includes compile and is skipped for speed)."""
  steady = sorted(r["s_per_it"] for r in rows[1:]) or [rows[0]["s_per_it"]]
  s_it = steady[len(steady) // 2]
  compile_s = max(0.0, first_row_s - rows[0]["it"] * s_it)
  return dict(model=spec.model, gpu=spec.gpu, gpus=spec.gpus, envs_per_gpu=spec.envs_per_gpu, s_per_it=round(s_it, 3),
              compile_s=round(compile_s), mem_gb=round(max(r.get("mem_gb", 0) for r in rows), 1),
              hours_per_gpu=round(data_hours(spec) / (spec.gpus if spec.gpus > 1 else 1), 1),
              source=f"calibration of {spec.name}")
