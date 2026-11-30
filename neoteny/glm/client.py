"""Client for GLM 5.3 flash through the `ccs` command line.

Every call is `ccs with zai/glm-5.3-flash -p "<prompt>" < /dev/null`, run from an empty
temporary directory so that no project file can leak into the model's context.

The cache is an append-only JSONL file. Each line records one attempt:

    {"sha256": ..., "attempt": n, "ok": bool, "raw": ..., "parsed": ..., "errors": [...],
     "seconds": ..., "ts": ...}

A prompt whose sha256 already has an accepted attempt is never sent again, and a prompt that
already used up its attempts (1 + max_retries) is not retried either, so a batch can be killed
and restarted at any point.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

DEFAULT_MODEL = "zai/glm-5.3-flash"

# A validator receives the parsed JSON and returns (cleaned_value, errors).
# An empty error list means the reply is accepted.
Validator = Callable[[Any], tuple[Any, list[str]]]


def prompt_sha(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_json(text: str) -> Any:
    """Return the first complete JSON object or array found in `text`.

    Code fences and any prose around the JSON are ignored. Raises ValueError if none parses.
    """
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found in reply")


@dataclass
class CallResult:
    key: str
    prompt: str
    ok: bool
    value: Any = None
    errors: list[str] = field(default_factory=list)
    attempts: int = 0
    cached: bool = False


class GLMClient:
    def __init__(
        self,
        cache_path: str | os.PathLike,
        model: str = DEFAULT_MODEL,
        concurrency: int = 4,
        max_retries: int = 2,
        timeout_s: float = 300.0,
        command: list[str] | None = None,
    ) -> None:
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.command = command  # test hook: replaces the ccs invocation
        self._lock = threading.Lock()
        self._entries: dict[str, list[dict]] = {}
        self._load()

    # ------------------------------------------------------------------ cache
    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a torn last line after a kill
                self._entries.setdefault(rec["sha256"], []).append(rec)

    def _append(self, rec: dict) -> None:
        with self._lock:
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._entries.setdefault(rec["sha256"], []).append(rec)

    def attempts_for(self, prompt: str) -> list[dict]:
        return list(self._entries.get(prompt_sha(prompt), []))

    def stats(self) -> dict:
        n_att = sum(len(v) for v in self._entries.values())
        n_ok = sum(1 for v in self._entries.values() if any(r["ok"] for r in v))
        n_rej = sum(1 for v in self._entries.values() for r in v if not r["ok"])
        secs = [r.get("seconds", 0.0) for v in self._entries.values() for r in v]
        return {
            "prompts": len(self._entries),
            "attempts": n_att,
            "accepted_prompts": n_ok,
            "rejected_attempts": n_rej,
            "reject_rate": (n_rej / n_att) if n_att else 0.0,
            "mean_seconds": (sum(secs) / len(secs)) if secs else 0.0,
        }

    # ------------------------------------------------------------------ calls
    def call_raw(self, prompt: str) -> tuple[str, float]:
        """Send one prompt; return (stdout, seconds). No cache, no validation."""
        cmd = self.command or ["ccs", "with", self.model, "-p"]
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="glm-") as cwd:
            proc = subprocess.run(
                cmd + [prompt],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=cwd,
                timeout=self.timeout_s,
                text=True,
            )
        dt = time.monotonic() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"exit {proc.returncode}: {proc.stderr.strip()[-500:]}")
        return proc.stdout, dt

    def _attempt(self, prompt: str, validator: Validator | None, attempt: int) -> dict:
        rec: dict[str, Any] = {
            "sha256": prompt_sha(prompt),
            "attempt": attempt,
            "model": self.model,
            "ts": time.time(),
            "prompt": prompt,
        }
        try:
            raw, dt = self.call_raw(prompt)
            rec["raw"] = raw
            rec["seconds"] = dt
            parsed = extract_json(raw)
            rec["parsed"] = parsed
            if validator is None:
                rec["value"], errors = parsed, []
            else:
                rec["value"], errors = validator(parsed)
            rec["errors"] = errors
            rec["ok"] = not errors
        except Exception as e:  # noqa: BLE001 - every failure is a logged reject
            rec.setdefault("raw", None)
            rec.setdefault("seconds", time.time() - rec["ts"])
            rec["errors"] = [f"{type(e).__name__}: {e}"]
            rec["ok"] = False
            rec["value"] = None
        self._append(rec)
        return rec

    def get(self, prompt: str, validator: Validator | None = None, key: str = "") -> CallResult:
        """Return the accepted reply for `prompt`, calling GLM if needed (up to 1 + max_retries)."""
        prev = self.attempts_for(prompt)
        for r in prev:
            if r["ok"]:
                value = r.get("value")
                if validator is not None and r.get("parsed") is not None:
                    # Re-validate so that a refined validator applies to cached replies too.
                    value, errors = validator(r["parsed"])
                    if errors:
                        continue
                return CallResult(key, prompt, True, value, [], len(prev), cached=True)
        attempts = len(prev)
        last_errors = prev[-1]["errors"] if prev else []
        while attempts < 1 + self.max_retries:
            rec = self._attempt(prompt, validator, attempts)
            attempts += 1
            if rec["ok"]:
                return CallResult(key, prompt, True, rec["value"], [], attempts)
            last_errors = rec["errors"]
        return CallResult(key, prompt, False, None, last_errors, attempts, cached=bool(prev))

    def run_many(
        self,
        jobs: Iterable[tuple[str, str, Validator | None]],
        progress: bool = True,
    ) -> dict[str, CallResult]:
        """Run (key, prompt, validator) jobs on a thread pool; return results by key."""
        jobs = list(jobs)
        results: dict[str, CallResult] = {}
        t0 = time.monotonic()
        done = 0
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futs = {pool.submit(self.get, p, v, k): k for k, p, v in jobs}
            for fut in as_completed(futs):
                res = fut.result()
                results[res.key] = res
                done += 1
                if progress:
                    status = "ok" if res.ok else "FAIL " + "; ".join(res.errors)[:200]
                    tag = "cache" if res.cached and res.ok else f"{res.attempts} att"
                    print(
                        f"[{done}/{len(jobs)} {time.monotonic() - t0:6.0f}s] {res.key} ({tag}) {status}",
                        flush=True,
                    )
        return results
