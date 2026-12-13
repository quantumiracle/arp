"""Hardware prices and sizes. Prices are per GPU-hour on Modal as used in our runs; check modal.com/pricing before
quoting customers (CPU and RAM charges are left out; they are a few percent of a GPU job)."""

GPUS = {  # name: (usd per GPU-hour, memory GB, relative speed vs H100 for these workloads)
  "H100": (3.95, 80, 1.0),
  "H200": (4.54, 141, 1.0),
  "A100-80GB": (2.50, 80, 0.6),
  "L40S": (1.95, 48, 0.45),
  "L4": (0.80, 24, 0.2),
}
CPU_RATE = 0.10  # usd per hour for a CPU-only run (2 cores, 8 GB) on Modal, rounded up


def run_rate(gpu: str, gpus: int = 1) -> float:
  """Hourly price of a command run: CPU only when gpu is empty."""
  return CPU_RATE if not gpu else GPUS[gpu][0] * gpus

DATA_HOURS = {  # motion hours per clip folder (frac 1.0)
  "lafan1": 2.45,
  "commons1k/train": 0.30,
  "movens100/train": 213.8,
  "movens_full/packs": 1592.0,
  "twist/amass9h": 5.69,
}

EVAL_MINUTES = {"lafan1": 10, "twist/amass9h": 25, "movens100/test10": 6, "commons1k/test": 6}  # one L4 eval
EVAL_GPU = "L4"


def gpu_rate(gpu: str) -> float:
  return GPUS[gpu][0]
