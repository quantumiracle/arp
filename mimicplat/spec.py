"""Experiment spec: what to train, on what, for how long and for how much."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

MODELS = {  # policy and world-model hidden widths
  "small": ("2048,1024,512,256", "2048,2048,2048"),  # 8.9M policy
  "big": ("7680,3840,1920,960", "3584,3584,3584"),   # 90M policy
}


@dataclass
class Spec:
  name: str
  data: str = "lafan1"            # clip folder under the volume's data/
  frac: float = 1.0               # share of that folder's files, drawn with a fixed seed
  data_hours: float = 0.0         # motion hours (0: look up mimicplat.prices.DATA_HOURS)
  preset: str = "blink_bigwm"     # supermimic.train.PRESETS
  model: str = "small"            # key of MODELS
  gpu: str = "H100"               # key of mimicplat.prices.GPUS
  gpus: int = 1
  envs_per_gpu: int = 4096
  iterations: int = 1000
  init_from: str = ""             # full_* checkpoint (path on the volume) to start from
  init_policy: str = ""
  extra: dict = field(default_factory=dict)  # further TrainCfg overrides
  budget_usd: float = 0.0         # hard cap; 0 = 1.25 x the quote's P90
  max_hours: float = 6.0
  evals: list = field(default_factory=list)  # clip folders evaluated on the final checkpoint, e.g. ["lafan1"]

  @classmethod
  def load(cls, path: str) -> "Spec":
    return cls(**json.load(open(path)))

  def to_json(self) -> str:
    return json.dumps(asdict(self))

  def train_overrides(self) -> dict:
    """TrainCfg fields; batch sizes scale with the GPU count (each GPU keeps the single-GPU per-rank load)."""
    pi, wm = MODELS[self.model]
    g = self.gpus
    o = dict(pi_hidden=pi, wm_hidden=wm, num_envs=self.envs_per_gpu * g, wm_batch=2048 * g, imag_batch=2048 * g,
             eprobe_worlds=4096 * g, shard_data=g > 1, iterations=self.iterations, max_hours=self.max_hours)
    if self.init_from:
      o["init_from"] = self.init_from
    if self.init_policy:
      o["init_policy"] = self.init_policy
    o.update(self.extra)
    return o
