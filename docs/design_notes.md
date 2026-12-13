# Design notes

## Landing page

Positioning: a general auto-research platform. Robot policy post-training is the first available workload and
appears as one use case, not the headline.

Section order follows a landing-page copy framework: hero, early proof, problem, mechanism, receipts, use cases,
estimate, objections, final call. Rules applied:

- The hero is a working example run (approve, watch spend climb under the cap, verdict), labeled as an
  illustration. No invented customers, logos or testimonials; figures elsewhere come from our own runs.
- One accent color, one type family with weight contrast, tabular figures only on numbers. No eyebrow labels,
  no middle-dot meta strings, no grid of identical cards; each layout family appears once.
- Hero subtext under 20 words; the primary call to action has one label everywhere ("Get my estimate").
- Quote form: email required, team and notes optional; inline email check on blur.

Open points: the FAQ answers on data storage ("a volume used only by your project") and pricing ("early access
pays compute at list price") describe intended behavior, not the current prototype.

Skills read for this (third-party, on GitHub):

- anthropics/skills: frontend-design
- ConardLi/garden-skills: web-design-engineer
- cloudflare/vibesdk: frontend-design-landing-page, frontend-design-saas
- vudovn/ag-kit: frontend-design
- xiaopu-ai/web-design
- rampstackco/claude-skills: landing-page-copy, content-and-copy, brand-voice
- alirezarezvani/claude-skills: page-cro, form-cro, copywriting, landing-page-generator

## Claude as the agent layer

Wrap the platform as tools, keep money controls in the platform:

| Tool | Backed by | Notes |
|---|---|---|
| `quote(spec)` | `arp.plat.estimate.quote` | price, time, memory check |
| `submit(spec, approval_token)` | `run_job` | needs a one-time token from the user's approval, bound to a dollar cap |
| `status(run_id)`, `stop(run_id)` | status files, `mimicplat-control` Dict | live spend, manual stop |
| `evaluate(run_id, ckpt)` | `eval_job` | fixed test |
| `history()` | `platform/history.json` | past runs for planning |

The supervisor in the Modal job enforces the cap, stalls and NaN stops whatever the agent does.

Status (2026-11-26): option 1 is built as a local stdio server (`arp/plat/mcp_server.py`, `.mcp.json`) with
approvals in `arp/plat/approvals.py`. Tested over MCP without spending: tool listing, quote, approval request,
and `submit` refusing a pending approval. Not yet run end to end on a real job; the smoke spec `arp/plat/examples/mcp_smoke.json` (300 iterations on
1×H100, cap $1.50) is ready for that.

Delivery options, in order:

1. Remote MCP server plus a skill with the research-loop rules: works in Claude Code, Claude Desktop and claude.ai
   connectors; users bring their own Claude plan, we bill GPU time.
2. Hosted agent on Claude Managed Agents (beta): same tools over MCP, `always_ask` permission on `submit`,
   a session budget for model spend, scheduled deployments for overnight loops, outcomes for "iterate until the
   eval passes", Modal credentials in a vault.
3. Own loop with the Claude API tool runner (approval hooks per turn), or the Claude Agent SDK when the agent must
   edit the user's training code.

## Flexible experiments (2026-11-26)

Goal: every experiment gets the flexibility of the SuperMimic work (edit code, write tools, check on CPU, run,
diagnose, report), with guardrails only where money is spent and results are judged.

1. Done: command runs. `run_cmd_base` / `run_cmd_supermimic` run any command on a frozen repo snapshot
   (`arp/plat/snapshot.py`) with a generic supervisor: hard cap, stall, non-finite metrics, metric rules
   (`arp.log`). Lineage per run in `platform/registry/<id>.json` (commit, dirty flag, diff in
   `projects/<p>/snapshots/<id>.diff`, command, image, hardware, rules, approval).
2. Done: approval policy per project (auto-approve limit, daily and monthly budgets on approved caps).
   CPU tests passed: normal finish, NaN stop, rule stop, cap stop, MCP run_command, refusal of a zero cap.
3. Done, except the Claude call itself (needs the owner's key): the project agent (`arp/plat/agent_app.py`), one
   Modal function per turn on a git workspace in the volume `arp-workspaces`, Claude Agent SDK with the platform MCP
   tools, session resume across turns, and run-end events that start a turn. Tested: workspace init and refusal of
   a second init, workspace info, the missing-key path, agent approvals refused. Chosen over a Modal Sandbox because
   function containers already have Modal credentials for the platform tools.
4. Done: the live project page (first `web/project.html`, now merged into the workspace `web/app.html`, `/app?name=`) over `web/api.py`: approvals with approve and
   reject, running runs with spend and stop, all runs with lineage and logs, workspace diff and commits, notes, and
   the agent transcript with a message box.
5. Done: the eval registry (`arp/plat/evals.py`). Named evals per project with a metric and direction; code frozen
   per proposal; eval runs execute the frozen copy against a target run's outputs; agent proposals wait for a
   person; versions kept with history; scores and the best result per eval on the project page (Evals tab) and in
   `evals list`. Tested on CPU: registration, scoring a finished run (1.0, best) and a diverged run (0.0), agent
   proposal pending and its self-approval refused, rejection from the web page, scoring from the web page.

6. Done: turn control (`arp/plat/turns.py`). One turn at a time per project, claimed atomically, because a second
   turn would work from the same half-finished checkout; messages that arrive during a turn are queued and the
   running turn drains them when it ends; the person can stop a turn from the page, which also drops the queue.
   A heartbeat task keeps the claim fresh and reads the stop request every three seconds, independent of the SDK's
   message stream, so a stop lands while the agent is mid-step instead of whenever the next message happens to
   arrive, and a container that dies leaves a claim that goes stale rather than blocking the project forever.
   Tested against the live agent: a second message queued, a stop honoured six seconds later, the claim cleared.
   Found while testing: deleting a key from the Modal Dict inside the agent container did not take effect (a
   finished turn kept looking live), so turns.py clears keys by writing an empty value, which always worked.

7. Done: the workspace terminal (`ws_exec` in `arp/plat/agent_app.py`, the Workspace tab of the agent panel). The
   person types a shell command and it runs in the project's checkout on the volume. One container per command,
   not a session: the working directory carries over because the page sends back the one the shell ended in, but
   exported variables and background jobs do not. Output is combined stdout and stderr, capped at 20k characters,
   with the exit code when it is not zero; the terminal keeps command history and a `clear`. Chosen over a Modal
   Sandbox holding a live shell: a request per command needs no session to keep alive, and the volume is the state.
   Tested through the page: `cd` into a subdirectory and back, a failing command's code, history, clear.
   Found while testing: `/ws` is a symlink into `/__modal/volumes/...`, so the path the shell reports has to be
   compared against the resolved repository path, not the mount path, or every `cd` looks like an escape attempt.

8. Done: the whitepaper (`web/whitepaper.html`, served at `/whitepaper`, published as a claude.ai artifact).
   What ARP is and the problem it is for, the loop with one diagram, the six design decisions with what each one
   costs, what has actually run (with the billed numbers from the registry), and what is missing. Written to be
   read by someone who has not seen the code.

Open: an authenticated platform API so the agent container needs no Modal credentials;
pruning `supermimic-vol`; the agent's cost while a turn is in flight — the Agent SDK reports cost
only in the turn's result, so the page shows elapsed time, tool calls and the cap, and the cost when the turn ends.

Found while testing: the volume `supermimic-vol` is at 90% of its inode limit (450k of 500k files); new files
will fail at the limit. Platform runs should write few, larger files, and old run folders need pruning or a new
volume for platform projects.
