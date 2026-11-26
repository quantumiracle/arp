"""What a training script needs to report to the platform. Works unchanged outside the platform (it then does nothing).

  import arp
  arp.log(step, loss=..., eval_score=...)   # one row per call; the supervisor reads them for status, NaN and rules
  arp.out_dir()                             # where to write checkpoints and artifacts that should be kept
"""

from __future__ import annotations

import json
import math
import os
import time


def log(step: int, **metrics) -> None:
  path = os.environ.get("ARP_METRICS")
  if not path:
    return
  row = {"step": int(step), "t": round(time.time(), 3)}
  for k, v in metrics.items():
    try:
      v = float(v)
    except (TypeError, ValueError):
      continue
    row[k] = v if math.isfinite(v) else str(v)  # JSON has no NaN; the supervisor treats "nan"/"inf" strings as non-finite
  with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")


def out_dir() -> str:
  d = os.environ.get("ARP_OUT", "out")
  os.makedirs(d, exist_ok=True)
  return d
