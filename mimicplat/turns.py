"""One agent turn at a time per project: the running turn, a stop the person asked for, and the waiting messages.

A turn costs money and writes to the workspace checkout, so two of them must never run at once: the second would
work from a half-finished tree and both would commit over each other. The claim is atomic (Modal's
`Dict.put(skip_if_exists=True)`), so a user message and a run-end event arriving together cannot both start one.
Messages that lose the race are queued instead of dropped — a run-end event is the agent's only notice that its
experiment finished — and the turn that holds the claim drains the queue when it ends.

Keys in the Modal Dict "mimicplat-control" (which also carries run stop requests): "turn:<project>" the running
turn, "turnstop:<project>" a stop request, "queue:<project>" the messages waiting behind it.
"""

from __future__ import annotations

import time

import modal

STALE = 900  # a claim untouched this long belongs to a container that died; the next caller takes it over

# Keys are cleared by writing an empty value, never by deleting: a delete from the agent container was observed to
# leave the key in place, which left a finished turn looking like a running one. A write always took effect.


def _d():
  return modal.Dict.from_name("mimicplat-control", create_if_missing=True)


def live(project: str) -> dict | None:
  """The turn running now, or None. A stale claim reads as None so a dead container cannot block the project."""
  rec = _d().get(f"turn:{project}")
  if not rec or time.time() - rec.get("updated", rec.get("started", 0)) > STALE:
    return None
  return rec


def claim(project: str, source: str, message: str, cap_usd: float) -> dict | None:
  """Take the project's single turn slot, or None if another turn holds it."""
  rec = dict(project=project, source=source, message=message[:200], cap_usd=cap_usd,
             started=time.time(), updated=time.time(), tools=0, note="starting")
  d = _d()
  if d.put(f"turn:{project}", rec, skip_if_exists=True):
    return rec
  if live(project) is None:  # the slot is cleared or its holder is stale: take it over
    d[f"turn:{project}"] = rec
    return rec
  return None


def touch(project: str, **fields) -> dict | None:
  """Keep the claim fresh and record what the turn is doing, for the page."""
  d = _d()
  rec = d.get(f"turn:{project}")
  if not rec:
    return None
  rec.update(updated=time.time(), **fields)
  d[f"turn:{project}"] = rec
  return rec


def release(project: str) -> None:
  _d()[f"turn:{project}"] = None


def request_stop(project: str) -> dict:
  """Ask the running turn to stop. It stops between steps, so a tool call already under way finishes first."""
  if live(project) is None:
    raise ValueError(f"no agent turn is running in {project}")
  _d()[f"turnstop:{project}"] = time.time()
  touch(project, stop_asked=time.time())  # the page shows the turn as stopping while it finishes its step
  return {"project": project, "stop": "requested"}


def stop_requested(project: str) -> bool:
  """True once, for the turn that reads it: the request is cleared so it cannot stop the next turn too."""
  d = _d()
  if not d.get(f"turnstop:{project}"):
    return False
  d[f"turnstop:{project}"] = 0
  return True


def enqueue(project: str, source: str, message: str) -> int:
  d = _d()
  q = list(d.get(f"queue:{project}") or [])
  q.append({"source": source, "message": message, "at": time.time()})
  d[f"queue:{project}"] = q[-20:]
  return len(q)


def dequeue(project: str) -> dict | None:
  d = _d()
  q = list(d.get(f"queue:{project}") or [])
  if not q:
    return None
  first, rest = q[0], q[1:]
  d[f"queue:{project}"] = rest
  return first


def queued(project: str) -> int:
  return len(_d().get(f"queue:{project}") or [])
