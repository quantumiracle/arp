"""Freeze the code a run will execute: the commit, any uncommitted changes, and a tarball of the working tree.

The tarball holds tracked and untracked-but-not-ignored files, so the run sees exactly what the agent or the person
had on disk. Large files are left out (data belongs on the volume, not in a code snapshot).
"""

from __future__ import annotations

import hashlib
import io
import subprocess
import tarfile
from pathlib import Path

MAX_FILE = 20 * 2**20
MAX_TOTAL = 200 * 2**20


def _git(repo: Path, *args: str) -> str:
  return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout


def take(repo: str) -> tuple[bytes, dict]:
  root = Path(repo).resolve()
  info: dict = {"repo": str(root)}
  try:
    info["commit"] = _git(root, "rev-parse", "HEAD").strip()
    info["branch"] = _git(root, "rev-parse", "--abbrev-ref", "HEAD").strip()
    diff = _git(root, "diff", "HEAD")
    files = [f for f in _git(root, "ls-files", "-co", "--exclude-standard", "-z").split("\0") if f]
  except (subprocess.CalledProcessError, FileNotFoundError):  # not a git repository: snapshot the folder as is
    info.update(commit="", branch="", note="not a git repository")
    diff = ""
    files = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]
  info["dirty"] = bool(diff)
  info["diff"] = diff[:200_000]
  skipped, total = [], 0
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted(files):
      p = root / f
      if not p.is_file():
        continue
      size = p.stat().st_size
      if size > MAX_FILE or total + size > MAX_TOTAL:
        skipped.append(f)
        continue
      total += size
      tar.add(p, arcname=f)
  data = buf.getvalue()
  info.update(files=len(files) - len(skipped), skipped=skipped[:50], bytes=total, sha256=hashlib.sha256(data).hexdigest()[:16])
  return data, info
