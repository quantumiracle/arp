"""ARP command line (needs the deployed app: `modal deploy arp/plat/modal_plat.py`).

  python -m arp.plat.cli estimate  spec.json            # quote from measured history
  python -m arp.plat.cli calibrate spec.json --wait     # ~100 iterations on the target hardware, then a tight quote
  python -m arp.plat.cli launch    spec.json            # quote, confirm, run under the budget cap
  python -m arp.plat.cli status    [RUN]                # live state of one run, or all
  python -m arp.plat.cli stop      RUN
  python -m arp.plat.cli eval      RUN --ckpt ckpt_0001000.pt --data lafan1
  python -m arp.plat.cli approvals                      # spend the agent has asked for (arp.plat.mcp_server)
  python -m arp.plat.cli approve   ID [--reject]
  python -m arp.plat.cli run --project P --repo . --cap 2 [--gpu L4] [--rule "loss>1e3"] -- python train.py
  python -m arp.plat.cli policy    P [--auto 5 --daily 50 --month 600]
  python -m arp.plat.cli logs      RUN
  python -m arp.plat.cli workspace init|show --project P [--repo .]   # the agent's copy of the repository
  python -m arp.plat.cli ask       --project P "message"               # one agent turn (arp/plat/agent_app.py)
  python -m arp.plat.cli evals list|add|approve|reject|run --project P ... # fixed tests (arp/plat/evals.py)
  python -m arp.plat.cli dashboard --out docs/dashboard_snapshot.html
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import io
import json
import sys
import time
from dataclasses import asdict, replace

import modal

from arp.plat.estimate import quote
from arp.plat.prices import EVAL_GPU
from arp.plat.spec import Spec

VOL = "supermimic-vol"
APP = "mimicplat"  # the Modal app and the Dicts below keep their old names: renaming them would
                   # abandon the deployment and the stores holding approvals, policy, the ledger and evals
P = "platform"


@functools.cache
def _vol():
  return modal.Volume.from_name(VOL)


def _read_many(paths: list[str]) -> list:
  """Volume reads are network round trips (~2 s each); do them concurrently."""
  with concurrent.futures.ThreadPoolExecutor(16) as ex:
    return list(ex.map(_read_json, paths))


def _read_json(path: str, default=None):
  try:
    return json.loads(b"".join(_vol().read_file(path)))
  except Exception:
    return default


def _write_json(path: str, obj):
  with _vol().batch_upload(force=True) as b:
    b.put_file(io.BytesIO(json.dumps(obj, indent=1).encode()), path)


def _list(path: str) -> list[str]:
  try:
    return [e.path for e in _vol().listdir(path)]
  except Exception:
    return []


def _history():
  return _read_json(f"{P}/history.json", [])


def _print_quote(spec: Spec, q):
  print(f"\n{spec.name}: {spec.model} model on {spec.gpus}x{spec.gpu}, {spec.envs_per_gpu} envs/GPU, "
        f"{spec.iterations:,} iterations, data/{spec.data}")
  print(f"  basis       {q.basis} (confidence {q.confidence})")
  print(f"  speed       {q.s_per_it} s/it, compile ~{q.compile_min} min")
  print(f"  time        {q.train_hours_p50} h (P50) .. {q.train_hours_p90} h (P90), {q.gpu_hours_p50} GPU-h")
  print(f"  cost        ${q.total_usd_p50} (P50) .. ${q.total_usd_p90} (P90)  [training ${q.train_usd_p50}-{q.train_usd_p90}"
        f" + evals ${q.eval_usd}]")
  print(f"  budget cap  ${q.budget_usd} (the run stops there)")
  print(f"  memory      ~{q.mem_gb} GB per GPU of {q.gpu_mem_gb} GB: {'fits' if q.fits else 'DOES NOT FIT'}")
  for a in q.advice:
    print(f"  ! {a}")


def _spawn_train(spec: Spec, run_id: str, mode: str, budget: float):
  gpu = spec.gpu if spec.gpus == 1 else f"{spec.gpu}:{spec.gpus}"
  fn = modal.Function.from_name(APP, "run_job").with_options(gpu=gpu, memory=min(262144, 65536 * spec.gpus))
  return fn.spawn(spec.to_json(), run_id, mode=mode, budget_usd=budget)


def cmd_estimate(a):
  spec = Spec.load(a.spec)
  _print_quote(spec, quote(spec, _history()))


def cmd_calibrate(a):
  spec = Spec.load(a.spec)
  cal = replace(spec, iterations=a.iterations, evals=[], init_from="", init_policy="")
  q = quote(cal, _history())
  run_id = f"cal-{spec.name}-{time.strftime('%m%d-%H%M%S')}"
  budget = round(max(5.0, q.train_usd_p90 * 1.5), 2)
  call = _spawn_train(cal, run_id, "calibrate", budget)
  _write_json(f"{P}/registry/{run_id}.json", dict(run_id=run_id, mode="calibrate", spec=asdict(cal), quote=asdict(q),
                                                  call_id=call.object_id, created=time.time()))
  print(f"calibration {run_id} started ({a.iterations} iterations, cap ${budget})")
  if a.wait:
    st = _wait(run_id)
    if st and st.get("measured"):
      print(f"measured: {st['measured']['s_per_it']} s/it, compile {st['measured']['compile_s']} s, "
            f"{st['measured']['mem_gb']} GB; calibration cost ${st['cost_usd']}")
      _print_quote(spec, quote(spec, _history()))


def cmd_launch(a):
  spec = Spec.load(a.spec)
  q = quote(spec, _history())
  _print_quote(spec, q)
  if not q.fits and not a.force:
    sys.exit("\nnot launched: the quote says it will not fit in GPU memory (use --force to try anyway)")
  if not a.yes and input(f"\nlaunch for up to ${q.budget_usd}? [y/N] ").strip().lower() != "y":
    sys.exit("not launched")
  run_id = f"{spec.name}-{time.strftime('%m%d-%H%M%S')}"
  call = _spawn_train(spec, run_id, "train", q.budget_usd)
  _write_json(f"{P}/registry/{run_id}.json", dict(run_id=run_id, mode="train", spec=asdict(spec), quote=asdict(q),
                                                  call_id=call.object_id, created=time.time()))
  print(f"launched {run_id} (call {call.object_id})")
  if a.wait:
    st = _wait(run_id)
    if st and st.get("state") == "done":
      for e in spec.evals:
        _spawn_eval(run_id, st["checkpoints"][-1], e)


def _spawn_eval(run_id, ckpt, data):
  call = modal.Function.from_name(APP, "eval_job").spawn(run_id, ckpt, data)
  print(f"eval of {run_id}/{ckpt} on {data} started on {EVAL_GPU} (call {call.object_id})")
  return call


def _wait(run_id, every=60):
  while True:
    st = _read_json(f"{P}/status/{run_id}.json")
    if st:
      print(f"  {time.strftime('%H:%M')} {st['state']:<15} it {st.get('it', 0):>6,}  ${st.get('cost_usd', 0):.2f}"
            + (f"  projected ${st['projected_usd']}" if st.get("projected_usd") else ""), flush=True)
      if st["state"] not in ("starting", "compiling", "running"):
        return st
    time.sleep(every)


def cmd_status(a):
  ids = [a.run] if a.run else sorted(p.split("/")[-1][:-5] for p in _list(f"{P}/registry"))
  got = _read_many([f"{P}/registry/{r}.json" for r in ids] + [f"{P}/status/{r}.json" for r in ids])
  print(f"{'run':<38} {'state':<15} {'it':>7} {'cost':>8} {'quote P50':>10} {'budget':>8}  note")
  for i, rid in enumerate(ids):
    reg, st = got[i] or {}, got[len(ids) + i] or {}
    q = reg.get("quote", {})
    note = st.get("reason") or (f"ETA {st['eta_h']:.2f} h, projected ${st['projected_usd']}" if st.get("eta_h") else "")
    print(f"{rid:<38} {st.get('state', 'queued'):<15} {st.get('it', 0):>7,} {st.get('cost_usd', 0):>8.2f} "
          f"{q.get('total_usd_p50', 0):>10.2f} {q.get('budget_usd', 0):>8.2f}  {note}")


def cmd_stop(a):
  modal.Dict.from_name("mimicplat-control", create_if_missing=True)[a.run] = "stop"
  print(f"stop requested for {a.run}; the supervisor stops it within ~30 s")


def cmd_eval(a):
  _spawn_eval(a.run, a.ckpt, a.data)


def _describe(r: dict) -> str:
  s = r["spec"]
  if r.get("kind") == "command":
    hw = f"{s['gpus']}x{s['gpu']}" if s.get("gpu") else "CPU"
    return f"{s['run_id']}: `{s['command']}` on {hw}, code {(s['snapshot'].get('commit') or 'no commit')[:10]}"
  return f"{s['name']}: {s['model']} on {s['gpus']}x{s['gpu']}, {s['iterations']:,} it, data/{s['data']}"


def cmd_approvals(a):
  from arp.plat import approvals
  for r in approvals.pending():
    q = r["quote"]
    cost = f"cost ${q['total_usd_p50']}..{q['total_usd_p90']}, " if "total_usd_p50" in q else ""
    print(f"{r['id']}  {_describe(r)}")
    print(f"  {cost}cap ${r['cap_usd']}\n  why: {r['reason']}\n  keep if: {r['keep_if']}")


def cmd_approve(a):
  from arp.plat import approvals
  r = approvals.get(a.id)
  if r is None:
    sys.exit(f"no approval {a.id}")
  print(f"{a.id}  {_describe(r)}, cap ${r['cap_usd']}\n  why: {r['reason']}")
  if not a.reject and not a.yes and input(f"approve spending up to ${r['cap_usd']}? [y/N] ").strip().lower() != "y":
    sys.exit("not approved")
  r = approvals.decide(a.id, approve=not a.reject)
  print(f"{a.id} {r['state']}")
  if r["state"] == "approved" and r.get("kind") == "command":
    from arp.plat import commands
    print(f"launched {commands.launch(a.id)['run_id']}")


def _parse_rule(text: str) -> dict:
  import re
  m = re.fullmatch(r"\s*([\w.]+)\s*(>=|<=|>|<)\s*([-+0-9.eE]+)\s*", text)
  if not m:
    sys.exit(f"bad --rule {text!r}: write it like 'critic_loss>1000'")
  return dict(metric=m[1], op=m[2], value=float(m[3]))


def cmd_run(a):
  from arp.plat import commands
  if a.command and a.command[0] == "--":
    a.command = a.command[1:]
  if not a.command:
    sys.exit("give the command after --, e.g. -- python train.py")
  out = commands.request(a.project, a.repo, " ".join(a.command), a.cap, a.reason, a.keep_if, image=a.image, gpu=a.gpu or "",
                         gpus=a.gpus, rules=[_parse_rule(r) for r in a.rule], stall_min=a.stall_min)
  snap = out["snapshot"]
  print(f"{out['run_id']}: {'CPU' if not a.gpu else f'{a.gpus}x{a.gpu}'} at ${out['rate_usd_h']}/h, cap ${out['cap_usd']} "
        f"(at most {out['max_hours']} h); code {snap.get('commit', '')[:10] or 'no commit'}{' + uncommitted changes' if snap.get('dirty') else ''}, "
        f"{snap['files']} files")
  if out.get("launched"):
    print(f"approved by policy and launched ({out['policy']})")
  else:
    print(f"waiting for approval: {out['policy']}\n  approve with: python -m arp.plat.cli approve {out['approval_id']}")


def cmd_policy(a):
  from arp.plat import approvals
  p = approvals.set_policy(a.project, auto_usd=a.auto, daily_usd=a.daily, month_usd=a.month) if any(
    v is not None for v in (a.auto, a.daily, a.month)) else approvals.policy(a.project)
  c = approvals.committed(a.project)
  print(f"{a.project}: auto-approve runs capped at or below ${p['auto_usd']:.2f}; approved caps today ${c['today']:.2f} of "
        f"${p['daily_usd']:.2f}, this month ${c['month']:.2f} of ${p['month_usd']:.2f}")


def cmd_logs(a):
  from arp.plat import commands
  print(commands.logs(a.run, a.lines) or f"no output yet for {a.run}")


def cmd_workspace(a):
  import subprocess
  import tempfile
  from pathlib import Path
  fn = modal.Function.from_name("mimicplat-agent", "workspace_info" if a.action == "show" else "init_workspace")
  if a.action == "show":
    info = fn.remote(a.project)
    if not info.get("exists"):
      sys.exit(f"no workspace for {a.project}")
    print(info["log"] or "(no commits)", "\n", info["status"] or "(clean)", sep="")
    for r in info["transcript"][-20:]:
      print(f"[{r['role']}] {r.get('text') or r.get('name') or r.get('subtype')}"[:300])
    return
  repo = Path(a.repo).resolve()
  with tempfile.TemporaryDirectory() as d:
    b = Path(d, "repo.bundle")
    subprocess.run(["git", "-C", str(repo), "bundle", "create", str(b), "--all"], check=True, capture_output=True)
    diff = subprocess.run(["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, text=True).stdout
    print(fn.remote(a.project, b.read_bytes(), diff))


def cmd_ask(a):
  fn = modal.Function.from_name("mimicplat-agent", "agent_turn")
  if a.background:
    print(f"agent turn started (call {fn.spawn(a.project, ' '.join(a.message)).object_id}); read it with: workspace show {a.project}")
    return
  out = fn.remote(a.project, " ".join(a.message), max_budget_usd=a.budget)
  print(out.get("error") or out.get("reply"), f"\n(agent cost ${out.get('agent_cost_usd')})" if out.get("agent_cost_usd") is not None else "")


def cmd_evals(a):
  from arp.plat import evals
  if a.action == "list":
    for name, ev in sorted(evals.registry(a.project).items()):
      print(f"{name} v{ev['version']}: `{ev['command']}` reports {ev['metric']} ({'higher' if ev['higher_is_better'] else 'lower'} is better), "
            f"cap ${ev['cap_usd']}, approved by {ev['approved_by']}")
    for ch in evals.pending(a.project):
      d = ch["definition"]
      print(f"pending {ch['id']}: {d['name']} v{d['version']} `{d['command']}` reports {d['metric']}, proposed by {ch['by']}: {ch['reason']}")
    res = evals.results(a.project)
    for t, cells in res["table"].items():
      print(f"  {t}: " + ", ".join(f"{n} {c['score'] if c['score'] is not None else c['state']}" + (" (best)" if res["best"].get(n) == t else "")
                                    for n, c in cells.items()))
  elif a.action == "add":
    if not a.cmd:
      sys.exit("give the eval command with --cmd")
    ch = evals.propose(a.project, a.name, a.cmd,
                       a.metric, not a.lower_is_better, a.repo, cap_usd=a.cap, image=a.image, gpu=a.gpu, reason=a.reason)
    print(f"{ch['name']} v{ch['definition']['version']} {ch['state']}")
  elif a.action in ("approve", "reject"):
    print(evals.decide(a.name, a.action == "approve")["state"])
  elif a.action == "run":
    out = evals.run(a.project, a.name, a.target)
    print(f"{out['run_id']}: {'launched' if out.get('launched') else 'waiting for approval ' + out['approval_id']}")


def cmd_dashboard(a):
  from arp.plat.dashboard import build
  with concurrent.futures.ThreadPoolExecutor(3) as ex:
    reg_p, st_p, ev_p = ex.map(_list, [f"{P}/registry", f"{P}/status", f"{P}/evals"])
  regs, sts, evals = _read_many(reg_p), _read_many(st_p), _read_many(ev_p)
  sts = {s["run_id"]: s for s in sts if s}
  evals = [e for e in evals if e]
  open(a.out, "w").write(build([r for r in regs if r], sts, evals, _history()))
  print("wrote", a.out)


def main():
  ap = argparse.ArgumentParser(prog="arp")
  sub = ap.add_subparsers(required=True)
  s = sub.add_parser("estimate"); s.add_argument("spec"); s.set_defaults(f=cmd_estimate)
  s = sub.add_parser("calibrate"); s.add_argument("spec"); s.add_argument("--iterations", type=int, default=150)
  s.add_argument("--wait", action="store_true"); s.set_defaults(f=cmd_calibrate)
  s = sub.add_parser("launch"); s.add_argument("spec"); s.add_argument("--yes", action="store_true")
  s.add_argument("--force", action="store_true"); s.add_argument("--wait", action="store_true"); s.set_defaults(f=cmd_launch)
  s = sub.add_parser("status"); s.add_argument("run", nargs="?"); s.set_defaults(f=cmd_status)
  s = sub.add_parser("stop"); s.add_argument("run"); s.set_defaults(f=cmd_stop)
  s = sub.add_parser("eval"); s.add_argument("run"); s.add_argument("--ckpt", required=True); s.add_argument("--data", required=True)
  s.set_defaults(f=cmd_eval)
  s = sub.add_parser("approvals"); s.set_defaults(f=cmd_approvals)
  s = sub.add_parser("approve"); s.add_argument("id"); s.add_argument("--reject", action="store_true")
  s.add_argument("--yes", action="store_true"); s.set_defaults(f=cmd_approve)
  s = sub.add_parser("run"); s.add_argument("--project", required=True); s.add_argument("--repo", default=".")
  s.add_argument("--cap", type=float, required=True); s.add_argument("--gpu", default=""); s.add_argument("--gpus", type=int, default=1)
  s.add_argument("--image", default="base"); s.add_argument("--rule", action="append", default=[]); s.add_argument("--stall-min", type=float, default=15.0)
  s.add_argument("--reason", default="manual run"); s.add_argument("--keep-if", default=""); s.add_argument("command", nargs=argparse.REMAINDER)
  s.set_defaults(f=cmd_run)
  s = sub.add_parser("policy"); s.add_argument("project"); s.add_argument("--auto", type=float); s.add_argument("--daily", type=float)
  s.add_argument("--month", type=float); s.set_defaults(f=cmd_policy)
  s = sub.add_parser("logs"); s.add_argument("run"); s.add_argument("--lines", type=int, default=80); s.set_defaults(f=cmd_logs)
  s = sub.add_parser("workspace"); s.add_argument("action", choices=["init", "show"]); s.add_argument("--project", required=True)
  s.add_argument("--repo", default="."); s.set_defaults(f=cmd_workspace)
  s = sub.add_parser("ask"); s.add_argument("--project", required=True); s.add_argument("--budget", type=float, default=2.0)
  s.add_argument("--background", action="store_true"); s.add_argument("message", nargs="+"); s.set_defaults(f=cmd_ask)
  s = sub.add_parser("evals"); s.add_argument("action", choices=["list", "add", "approve", "reject", "run"])
  s.add_argument("--project", required=True); s.add_argument("--name", default=""); s.add_argument("--metric", default="score")
  s.add_argument("--lower-is-better", action="store_true"); s.add_argument("--repo", default="."); s.add_argument("--cap", type=float, default=0.05)
  s.add_argument("--image", default="base"); s.add_argument("--gpu", default=""); s.add_argument("--target", default="")
  s.add_argument("--reason", default=""); s.add_argument("--cmd", default="", help="the eval command, for add"); s.set_defaults(f=cmd_evals)
  s = sub.add_parser("dashboard"); s.add_argument("--out", default="docs/dashboard_snapshot.html"); s.set_defaults(f=cmd_dashboard)
  a = ap.parse_args()
  a.f(a)


if __name__ == "__main__":
  main()
