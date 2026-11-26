"""Today's research feed for the home page: Hugging Face daily papers and trending models, Spaces and datasets,
new GitHub repositories gaining stars, and (with an X API key) research posts on X.

  python3 web/feed.py            # print the feed as JSON
  python3 web/feed.py --snapshot # write web/feed_snapshot.json (shipped with the published page, which cannot fetch)

web/serve.py serves it live at /api/feed, cached for 30 minutes. X needs X_BEARER_TOKEN in the environment.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import pathlib
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "arp-feed/0.1"}
TTL = 30 * 60
_cache: dict = {}


def _get(url: str, headers: dict | None = None):
  req = urllib.request.Request(url, headers={**UA, **(headers or {})})
  with urllib.request.urlopen(req, timeout=20) as r:
    return json.load(r)


def papers(n=12):
  rows = _get("https://huggingface.co/api/daily_papers?limit=60")
  out = []
  for r in rows:
    p = r.get("paper", {})
    out.append(dict(title=p.get("title", "").strip(), url=f"https://huggingface.co/papers/{p.get('id')}", id=p.get("id"),
                    upvotes=p.get("upvotes", 0), org=(p.get("organization") or {}).get("fullname") or "",
                    summary=(p.get("ai_summary") or p.get("summary") or "").strip()[:240],
                    github=p.get("githubRepo") or "", date=(r.get("publishedAt") or "")[:10]))
  return sorted(out, key=lambda x: -x["upvotes"])[:n]


def hub(kind: str, n=8):
  rows = _get(f"https://huggingface.co/api/{kind}?sort=trendingScore&limit={n}")
  base = {"models": "", "spaces": "spaces/", "datasets": "datasets/"}[kind]
  return [dict(id=r["id"], url=f"https://huggingface.co/{base}{r['id']}", likes=r.get("likes", 0), score=r.get("trendingScore", 0),
               task=r.get("pipeline_tag") or r.get("sdk") or "", downloads=r.get("downloads")) for r in rows]


def repos(n=8):
  since = (dt.date.today() - dt.timedelta(days=7)).isoformat()
  q = urllib.parse.quote(f"created:>{since} topic:machine-learning")
  rows = _get(f"https://api.github.com/search/repositories?q={q}&sort=stars&order=desc&per_page={n}",
              {"Accept": "application/vnd.github+json"}).get("items", [])
  return [dict(id=r["full_name"], url=r["html_url"], stars=r["stargazers_count"], about=(r.get("description") or "")[:160],
               lang=r.get("language") or "") for r in rows]


def x_posts(n=8):
  token = os.environ.get("X_BEARER_TOKEN")
  if not token:
    return dict(connected=False, items=[])
  q = urllib.parse.quote("(arxiv.org OR huggingface.co/papers) lang:en -is:retweet")
  d = _get(f"https://api.x.com/2/tweets/search/recent?query={q}&max_results=25&sort_order=relevancy"
           "&tweet.fields=public_metrics,created_at&expansions=author_id&user.fields=username,name",
           {"Authorization": f"Bearer {token}"})
  users = {u["id"]: u for u in d.get("includes", {}).get("users", [])}
  items = [dict(text=t["text"][:280], url=f"https://x.com/i/web/status/{t['id']}", likes=t.get("public_metrics", {}).get("like_count", 0),
                author=users.get(t.get("author_id"), {}).get("username", "")) for t in d.get("data", [])]
  return dict(connected=True, items=sorted(items, key=lambda x: -x["likes"])[:n])


SOURCES = {"papers": papers, "models": lambda: hub("models"), "spaces": lambda: hub("spaces"),
           "datasets": lambda: hub("datasets"), "repos": repos, "x": x_posts}


def feed(force=False) -> dict:
  if not force and _cache.get("at", 0) > time.time() - TTL:
    return _cache["data"]
  out, errors = {}, {}
  with concurrent.futures.ThreadPoolExecutor(len(SOURCES)) as ex:
    futs = {k: ex.submit(f) for k, f in SOURCES.items()}
    for k, f in futs.items():
      try:
        out[k] = f.result()
      except Exception as e:  # one source down should not empty the page
        out[k] = _cache.get("data", {}).get(k, {"connected": False, "items": []} if k == "x" else [])
        errors[k] = str(e)[:200]
  data = dict(fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), errors=errors, **out)
  _cache.update(at=time.time(), data=data)
  return data


if __name__ == "__main__":
  d = feed(force=True)
  if "--snapshot" in sys.argv:
    p = pathlib.Path(__file__).with_name("feed_snapshot.json")
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print("wrote", p, {k: len(v) if isinstance(v, list) else v.get("connected") for k, v in d.items() if k not in ("fetched_at", "errors")}, d["errors"])
  else:
    print(json.dumps(d, ensure_ascii=False, indent=1))
