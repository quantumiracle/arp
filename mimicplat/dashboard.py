"""Static HTML dashboard: every run's quote next to what it actually cost, live state, evaluations, and the measured
speed history the quotes are built from."""

from __future__ import annotations

import html
import time

# Experiments run by hand before the platform existed (Nov 2026): our quote, then the actual spend.
PAST = [
  ("movens100 · small · 1×H100 · 3 h", 12, 12, "measured config"),
  ("movens100_big · big · 8×H100 · 18,850 it", 75, 133, "new config; one restart and a smoke test"),
  ("full-data smoke · small · 8×H100", 10, 50, "out of GPU memory, ranks hung for 80 min"),
  ("movens_full_big · big · 8×H200 · 10,000 it", 350, 95, "new config: speed guessed 4x too slow"),
  ("movens_full_small2 · small · 8×H200 · 5,000 it", 40, 40, "measured config"),
  ("small model 5,000 → 8,000 it", 28, 41, "measured config; $10 lost to a watchdog bug"),
]

CSS = """
:root{--bg:#f4f6f7;--surface:#fff;--ink:#15202a;--muted:#586874;--line:#d7dfe4;--accent:#0f6f78;--good:#1b7a4a;--bad:#bf3a2b;
--sans:"IBM Plex Sans",system-ui,sans-serif;--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f151a;--surface:#172028;--ink:#e5ecf1;--muted:#93a2ae;
--line:#2a3742;--accent:#4fc2c9;--good:#52c48d;--bad:#f07b6c;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f151a;--surface:#172028;--ink:#e5ecf1;--muted:#93a2ae;--line:#2a3742;--accent:#4fc2c9;--good:#52c48d;
--bad:#f07b6c;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:15px;line-height:1.55}
.wrap{max-width:1100px;margin:0 auto;padding:32px 16px 56px;display:flex;flex-direction:column;gap:32px}
h1{font-size:26px;margin:0}h2{font-size:18px;margin:0 0 6px}.sub{color:var(--muted);margin:0;max-width:70ch}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:12px 14px}
.kpi .v{font-family:var(--mono);font-size:24px}.kpi .l{font-size:13px;color:var(--muted)}
.tablebox{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left}th{font-weight:500;color:var(--muted);font-size:13px}
.num{font-family:var(--mono);font-variant-numeric:tabular-nums}.good{color:var(--good)}.bad{color:var(--bad)}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line)}
.pill.running,.pill.compiling{border-color:var(--accent);color:var(--accent)}.pill.done{border-color:var(--good);color:var(--good)}
.pill.failed,.pill.stalled,.pill.diverged,.pill.budget_exceeded{border-color:var(--bad);color:var(--bad)}
"""


def _err(quoted, actual):
  if not quoted or actual is None:
    return ""
  e = (actual - quoted) / quoted
  return f'<span class="{"good" if abs(e) <= 0.2 else "bad"}">{e:+.0%}</span>'


def build(registry: list[dict], status: dict, evals: list[dict], history: list[dict]) -> str:
  rows, spent, errs = [], 0.0, []
  for r in sorted(registry, key=lambda r: -r.get("created", 0)):
    st, q, sp = status.get(r["run_id"], {}), r.get("quote", {}), r.get("spec", {})
    cost = st.get("cost_usd")
    spent += cost or 0
    completed = st.get("state") == "done"  # only a run that ran to the end can be compared with its quote
    if completed and q.get("train_usd_p50"):
      errs.append(abs(cost - q["train_usd_p50"]) / q["train_usd_p50"])
    ev = [e for e in evals if e["run_id"] == r["run_id"]]
    evs = "; ".join(f"eval {e['data']} ({e['ckpt'][:-3]}): {e['tracked']}/{e['clips']}, MPJPE {e['mpjpe_mm']} mm" for e in ev)
    note = " · ".join(x for x in (st.get("reason", ""), evs) if x)
    state = st.get("state", "queued")
    rows.append(
      f"<tr><td class='num'>{html.escape(r['run_id'])}</td><td>{r.get('mode', '')}</td>"
      f"<td class='l'>{sp.get('model')} · {sp.get('gpus')}×{sp.get('gpu')} · {sp.get('envs_per_gpu')} envs · {sp.get('iterations', 0):,} it · {html.escape(sp.get('data', ''))}</td>"
      f"<td><span class='pill {state}'>{state}</span></td><td class='num'>{st.get('it', 0):,}</td>"
      f"<td class='num'>${q.get('train_usd_p50', 0):.2f}–{q.get('train_usd_p90', 0):.2f}</td><td class='num'>${q.get('budget_usd', 0):.2f}</td>"
      f"<td class='num'>{'' if cost is None else f'${cost:.2f}'}</td><td class='num'>{_err(q.get('train_usd_p50'), cost) if completed else ''}</td>"
      f"<td class='l'>{html.escape(note)}</td></tr>")
  past = "".join(f"<tr><td class='l'>{html.escape(n)}</td><td class='num'>${q}</td><td class='num'>${a}</td>"
                 f"<td class='num'>{_err(q, a)}</td><td class='l'>{html.escape(note)}</td></tr>" for n, q, a, note in PAST)
  hist = "".join(f"<tr><td class='l'>{h['model']} · {h['gpus']}×{h['gpu']} · {h['envs_per_gpu']} envs</td>"
                 f"<td class='num'>{h['s_per_it']}</td><td class='num'>{h['compile_s']}</td><td class='num'>{h['mem_gb']}</td>"
                 f"<td class='num'>{h['hours_per_gpu']}</td><td class='l'>{html.escape(h['source'])}</td></tr>" for h in history)
  med = f"{sorted(errs)[len(errs) // 2]:.0%}" if errs else "—"
  live = sum(1 for s in status.values() if s.get("state") in ("starting", "compiling", "running"))
  return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>mimicplat runs</title><style>{CSS}</style></head><body><div class="wrap">
<header><h1>mimicplat · experiments</h1><p class="sub">Every run is quoted before launch and billed live by a supervisor in its cloud job, which stops it at the budget cap. Generated {time.strftime('%Y-%m-%d %H:%M')}.</p></header>
<div class="kpis"><div class="kpi"><div class="v">{len(registry)}</div><div class="l">runs on the platform</div></div>
<div class="kpi"><div class="v">{live}</div><div class="l">running now</div></div>
<div class="kpi"><div class="v">${spent:.2f}</div><div class="l">spent on the platform</div></div>
<div class="kpi"><div class="v">{med}</div><div class="l">median quote error, runs that ran to the end</div></div></div>
<section><h2>Runs</h2><div class="tablebox"><table><thead><tr><th>run</th><th>mode</th><th class="l">configuration</th><th>state</th><th>it</th>
<th>quote P50–P90</th><th>budget</th><th>actual</th><th>error</th><th class="l">note / evals</th></tr></thead><tbody>{''.join(rows) or '<tr><td colspan=10>no runs yet</td></tr>'}</tbody></table></div></section>
<section><h2>Track record before the platform</h2><p class="sub">Quotes made by hand this week against what the runs cost. Quotes from a measured configuration were within 10%; quotes for new configurations or with failures were off by up to 5×, which is what calibration and the supervisor address.</p>
<div class="tablebox"><table><thead><tr><th class="l">experiment</th><th>quote</th><th>actual</th><th>error</th><th class="l">why</th></tr></thead><tbody>{past}</tbody></table></div></section>
<section><h2>Measured speed history</h2><p class="sub">Calibrations and finished runs append here; quotes use the latest exact match, or scale the nearest one with a wide range.</p>
<div class="tablebox"><table><thead><tr><th class="l">configuration</th><th>s / it</th><th>compile s</th><th>peak GB</th><th>motion h / GPU</th><th class="l">source</th></tr></thead><tbody>{hist or '<tr><td colspan=6>only the built-in measurements so far</td></tr>'}</tbody></table></div></section>
</div></body></html>"""
