# ARP platform (package `mimicplat`)

An experiment platform prototype for motion-tracking training on Modal: every experiment is quoted before it runs,
supervised and billed live while it runs, and stopped at its budget.

```
spec.json ──► estimate ──► (calibrate) ──► launch ──► run_job on Modal ──► status / eval / dashboard
                 ▲                │                     │ supervisor in the same container:
                 └── history ◄────┘◄────────────────────┘ bills GPU time every 30 s, stops on budget / stall / NaN
```

## Use

```bash
modal deploy mimicplat/modal_plat.py                                   # once; idle costs nothing
python -m mimicplat.cli estimate  mimicplat/examples/small_full_8xh200.json
python -m mimicplat.cli calibrate mimicplat/examples/lafan1_small_a100.json --wait   # new hardware: measure first
python -m mimicplat.cli launch    mimicplat/examples/small_full_8xh200.json --wait   # asks to confirm the quote
python -m mimicplat.cli status
python -m mimicplat.cli stop      small-full-1125-101500
python -m mimicplat.cli eval      small-full-1125-101500 --ckpt ckpt_0005000.pt --data twist/amass9h
python -m mimicplat.cli dashboard --out docs/dashboard_snapshot.html
```

Jobs are spawned on the deployed app, so they keep running when the laptop sleeps or the terminal closes.

## Spec

A JSON file with the fields of `mimicplat.spec.Spec`: `name`, `data` (clip folder on the volume), `model`
(`small` 8.9M policy or `big` 90M), `gpu` (`H100`, `H200`, `A100-80GB`, `L40S`, `L4`), `gpus`, `envs_per_gpu`,
`iterations`, optional `init_from` / `init_policy` checkpoints, `extra` (any `supermimic.train.TrainCfg` override),
`budget_usd` (0: 1.25 × the quote's P90), `max_hours`, and `evals` (clip folders to evaluate the result on).
Batch sizes scale with the GPU count so each GPU keeps the single-GPU load; data is sharded over GPUs.

## Quotes

`mimicplat.estimate.quote` builds the price from measured speed:

- **Exact match** (same model, GPU type, GPU count, environments per GPU) in the history: P50 from the measured
  seconds per iteration, P90 = 1.1 × training time + 15% failure margin; confidence high.
- **No exact match**: the nearest measurement (environments per GPU first, then GPU count, then GPU type) scaled by
  environments^0.7 and relative GPU speed; P90 = 2 × training time + 15%; confidence low, with advice to calibrate.
- **Calibration**: the same job for ~150 iterations on the target hardware (~$1 on one H100); its speed, compile time
  and peak memory join the history, so the next quote for that configuration is an exact match. Its memory is a lower
  bound (probe sweeps start at iteration 1,000), so the memory check keeps the larger of equally close measurements.
- Compile time, probe overhead (+10% after iteration 1,000) and evaluations (L4 minutes per clip folder) are included.
- **Memory check**: per-model base memory (scaled by environments) plus the motion library each GPU holds
  (~0.18 GB per hour of motion); a quote that does not fit says which GPU would.

Prices are in `mimicplat/prices.py` (per GPU-hour; verify against current Modal pricing).

## Supervisor

`run_job` starts the training processes (`supermimic.train.train_ddp`) and, every 30 s in the same container:
writes `platform/status/<run>.json` (state, iteration, cost so far, speed, memory, ETA, projected cost), and stops
the run on: cost above the budget, a stop request (Modal Dict `mimicplat-control`), no training row within 45 min of
start or no new row for 15 min, three log rows of non-finite losses, or a failed training process. Billing is
container wall time × GPU count × price, which is how Modal bills GPU functions.

## Not in the prototype

Accounts and isolation between customers, payment, a web front end (the dashboard is a static page), queue-time
reporting, preemption-aware resumes for platform runs, and checking customer data and licenses.
