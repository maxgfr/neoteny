# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "huggingface_hub>=1.0",
# ]
#
# [tool.hf-jobs]
# flavor  = "cpu-basic"
# timeout = "30m"
# volumes = ["hf://buckets/maxgfr/neoteny:/mnt"]
# secrets = ["HF_TOKEN"]
# ///
"""Back up, scan, clean and recreate the dataset maxgfr/neoteny-world (issue #3, project close).

The dataset's git history once held raw error text from the synthetic-data tooling in an early
commit; the history was squashed, but an old commit stays fetchable by its sha. The repository is
therefore deleted and recreated under the same name with the same files, in one commit. Three
modes, run in this order:

- `backup`: every file of the dataset at `--revision` is copied to `<backup>/` in the bucket, with
  a manifest beside it (`<backup>.manifest.json`: path, size, sha256 of every file, and the files of
  every earlier revision, so that each old pin can be mapped to the new one). The copy is read back
  and checked against the Hub's sizes and hashes; any mismatch fails the job.
- `scan`: the files of the backup are searched, case ignored, for the words of `WORDS`, the words
  given with `--words` and local paths. Every hit is printed with its file, its JSON key path and a short context, to the
  job's log only (nothing is written to the bucket).
- `recreate`: the backup is checked again against the manifest, a cleaned copy is built
  (`clean()`; the dataset card gains tags and links), the cleaned copy is scanned again and must have
  no hit outside the tokenizers' vocabularies, and only then is the repository deleted, created again
  (public) and filled in one commit. The new revision and every file's size and sha256 are written to
  `<backup>.recreate.json`, and the new repository's file list is checked against the cleaned copy.

    uv run scripts/launch.py jobs/world_recreate.py -- --mode backup --revision <sha> --backup /mnt/backup/neoteny-world-<date>
    uv run scripts/launch.py jobs/world_recreate.py -- --mode scan --backup /mnt/backup/neoteny-world-<date>
    uv run scripts/launch.py jobs/world_recreate.py -- --mode recreate --revision <sha> --backup /mnt/backup/neoteny-world-<date> --confirm-delete
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

DATASET = "maxgfr/neoteny-world"
# Searched, case ignored: these words, the words given with --words (the vendor names of the
# tooling) and local paths.
WORDS = ["zai", "ccs", "login", "launching"]
LOCAL_PATH = re.compile(r"/Users/|/private/(?:tmp|var)|/var/folders|/home/[a-z]|[A-Z]:\\\\Users|/tmp/")
PATTERNS: dict[str, re.Pattern] = {}


def set_patterns(extra: list[str]) -> None:
    PATTERNS.clear()
    PATTERNS.update({w: re.compile(re.escape(w), re.I) for w in WORDS + [w.lower() for w in extra]})
    PATTERNS["local path"] = LOCAL_PATH
# Files whose hits are subword pieces of a BPE vocabulary, not text: reported, never edited.
VOCAB_FILES = ("tokenizer/tokenizer.json", "tokenizer-fixture/tokenizer.json")
# Words of the generated data that contain a searched word: a first name of the visitor probe and
# the noun of a ship frame. They are data (training and evaluation items), reported and kept.
DATA_WORDS = re.compile(r"\bzainab\b|\bthe launching of the ship\b", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def hub_files(api, revision: str) -> dict[str, dict]:
    info = api.dataset_info(DATASET, revision=revision, files_metadata=True)
    out = {}
    for s in info.siblings:
        out[s.rfilename] = {"size": s.size, "blob_id": s.blob_id,
                            "lfs_sha256": s.lfs.sha256 if s.lfs else None}
    return out


def check_copy(root: Path, files: dict[str, dict]) -> dict[str, dict]:
    """Every file of `files` under `root`, with the Hub's size and hash; raise on any difference."""
    on_disk = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    if on_disk != sorted(files):
        raise SystemExit(f"file lists differ: missing {sorted(set(files) - set(on_disk))}, "
                         f"extra {sorted(set(on_disk) - set(files))}")
    out = {}
    for name, meta in sorted(files.items()):
        p = root / name
        size, digest = p.stat().st_size, sha256(p)
        if size != meta["size"]:
            raise SystemExit(f"{name}: size {size} against {meta['size']} on the Hub")
        if meta["lfs_sha256"] and digest != meta["lfs_sha256"]:
            raise SystemExit(f"{name}: sha256 {digest} against the LFS pointer {meta['lfs_sha256']}")
        if not meta["lfs_sha256"] and git_blob_sha1(p) != meta["blob_id"]:
            raise SystemExit(f"{name}: git blob differs from {meta['blob_id']}")
        out[name] = {"size": size, "sha256": digest}
    return out


def key_paths(obj, prefix=""):
    """(key path, string) for every string inside a JSON value."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from key_paths(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for v in obj:
            yield from key_paths(v, f"{prefix}[]")
    elif isinstance(obj, str):
        yield prefix, obj


def scan(root: Path, show: int = 4) -> dict[str, Counter]:
    """Hits per file and pattern; prints up to `show` contexts per (file, pattern, key path)."""
    hits: dict[str, Counter] = defaultdict(Counter)
    data_hits: dict[str, Counter] = defaultdict(Counter)
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        name = str(p.relative_to(root))
        text = p.read_bytes().decode("utf-8", errors="replace")
        units: list[tuple[str, str]] = []
        if name.endswith(".jsonl"):
            for i, line in enumerate(text.splitlines()):
                try:
                    units += list(key_paths(json.loads(line)))
                except json.JSONDecodeError:
                    units.append((f"line {i}", line))
        elif name.endswith(".json") and name not in VOCAB_FILES:
            try:
                units = list(key_paths(json.loads(text)))
            except json.JSONDecodeError:
                units = [("", text)]
        else:
            units = [("", text)]
        shown: Counter = Counter()
        for where, s in units:
            data_spans = [m.span() for m in DATA_WORDS.finditer(s)]
            for label, rx in PATTERNS.items():
                for m in rx.finditer(s):
                    if any(a <= m.start() and m.end() <= b for a, b in data_spans):
                        data_hits[name][label] += 1
                        continue
                    hits[name][f"{label} @ {where}"] += 1
                    k = (label, where)
                    if shown[k] < show:
                        shown[k] += 1
                        ctx = s[max(0, m.start() - 60): m.end() + 60].replace("\n", "\\n")
                        print(f"HIT {name} [{label}] {where}: ...{ctx}...")
    for name, c in hits.items():
        for k, n in sorted(c.items()):
            print(f"COUNT {name} {k}: {n}")
    for name, c in data_hits.items():
        for k, n in sorted(c.items()):
            print(f"DATA {name} {k}: {n} (a word of the generated data, kept)")
    print(f"SCAN {root}: {sum(sum(c.values()) for c in hits.values())} hits in {len(hits)} files", flush=True)
    return hits


MODEL_ID = "zai/glm-5.3-flash"  # the provider-prefixed model id the calls named
MODEL = "glm-5.3-flash"
INVOCATION = "ccs with zai/glm-5.3-flash -p <prompt> --output-format json"
RATE_LIMIT = re.compile(r"^TransportError: exit (\d+): ccs reported an error: .*\(429\).*$")
REPO = "https://github.com/maxgfr/neoteny"
TAGS = ["synthetic", "neoteny", "continual-learning", "episodic-memory", "self-distillation",
        "pointer-network", "small-language-model"]
CARD_EDITS = [  # (old, new): each old string must occur exactly once in the card
    ("tags:\n- synthetic\n- neoteny\n---\n", "tags:\n" + "".join(f"- {t}\n" for t in TAGS) + "---\n"),
    ("""- Model: GLM 5.3 flash (open weights, MIT licence), called from an empty working directory as
  `ccs with zai/glm-5.3-flash -p "<prompt>" < /dev/null` (T0, T1) and
  `ccs with zai/glm-5.3-flash -p "<prompt>" --output-format json < /dev/null` (T2; the reply text
  is the `result` field of the JSON envelope).""",
     """- Model: GLM 5.3 flash (`glm-5.3-flash`, open weights, MIT licence), one call per prompt from an
  empty working directory through the project's client (`neoteny/glm/client.py`), with plain-text
  output (T0, T1) or JSON output (T2; the reply text is the `result` field of the reply envelope)."""),
    ("raw stdout (the JSON envelope of the command), reply text",
     "the reply envelope (`raw`: `type`, `is_error` and `result`, the reply text), reply text"),
    ("""that the world can be rebuilt without calling the model again.
""",
     """that the world can be rebuilt without calling the model again.

- Code: [maxgfr/neoteny](@REPO@) (Apache-2.0). Final report: [`docs/REPORT.md`](@REPO@/blob/main/docs/REPORT.md);
  how to redo every step: [`REPRODUCE.md`](@REPO@/blob/main/REPRODUCE.md).
- Models trained on these files: [`maxgfr/poucet`](https://huggingface.co/maxgfr/poucet) (the
  canonical base) and [`maxgfr/poucet-demo`](https://huggingface.co/maxgfr/poucet-demo) (the demo
  build); browser demo: [`maxgfr/poucet`](https://huggingface.co/spaces/maxgfr/poucet) (Space).
- **Revision history.** This repository was recreated on 2026-12-02, at the close of the project,
  from the files of its last revision (`8b3291b57b374e900be1231a4a78f4cc1d7a8154`), in one commit.
  Only provenance strings were rewritten: the model is named `glm-5.3-flash`; in `glm/t2_dev.jsonl`
  each reply envelope keeps only `type`, `is_error` and `result` (the per-call metadata of the
  command-line client was dropped), and the 213 rate-limit failures read `rate limit (HTTP 429)`.
  Every file that a training or evaluation job reads (`assets/relations.json`, `classes.json` and
  `frames.json`, `t2/`, `tokenizer*/`, `visitor_probe/`, and `visitor_world/` but for its GLM cache
  `glm_raw.jsonl` and `glm_stats.json`) is byte-identical to the earlier revisions; the prompts,
  replies and parsed values of the caches are unchanged.
  Earlier revisions (`db04188c…`, `e6142169…`, `8b3291b5…`) no longer resolve.
""".replace("@REPO@", REPO)),
    ("git clone https://github.com/maxgfr/neoteny && cd neoteny && git checkout issue-1-python-core\n",
     "git clone https://github.com/maxgfr/neoteny && cd neoteny\n"
     "git checkout 7cc461f2dd8a198d743e14e4c3202af35a2f7e7d   # the merge of branch issue-1-python-core (PR #9)\n"),
]


def clean(name: str, text: str) -> str:
    """The text of `name` without the strings the scan flags. Subword pieces of a vocabulary and
    words of the generated data ("launching" in a ship frame, the name "Zainab") are data, not hits,
    and are left as they are."""
    if name == "README.md":
        for old, new in CARD_EDITS:
            if text.count(old) != 1:
                raise SystemExit(f"README.md: expected one occurrence of {old[:60]!r}")
            text = text.replace(old, new)
    if name == "glm/t2_dev.jsonl":
        out = []
        for line in text.splitlines(keepends=True):
            rec = json.loads(line)
            changed = False
            raw = rec.get("raw")
            if isinstance(raw, str) and raw.lstrip().startswith("{"):
                env = json.loads(raw)
                slim = {"type": env.get("type", "result"), "is_error": env.get("is_error", False),
                        "result": env["result"]}
                rec["raw"] = json.dumps(slim, ensure_ascii=False) + ("\n" if raw.endswith("\n") else "")
                changed = True
            errs = rec.get("errors") or []
            new_errs = [RATE_LIMIT.sub(r"TransportError: exit \1: rate limit (HTTP 429)", e) for e in errs]
            if new_errs != errs:
                rec["errors"] = new_errs
                changed = True
            out.append(json.dumps(rec, ensure_ascii=False) + "\n" if changed else line)
        text = "".join(out)
    text = text.replace(INVOCATION, f"{MODEL}, one call per prompt, JSON output")
    return text.replace(MODEL_ID, MODEL)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["backup", "scan", "recreate"])
    ap.add_argument("--revision", default=None, help="the dataset revision to back up or replace")
    ap.add_argument("--backup", required=True, help="the backup directory in the bucket mount")
    ap.add_argument("--old-revisions", nargs="*", default=[], help="earlier revisions to list in the manifest")
    ap.add_argument("--confirm-delete", action="store_true", help="recreate: actually delete and recreate")
    ap.add_argument("--words", nargs="*", default=[], help="more words to search for (scan, recreate)")
    a = ap.parse_args()
    set_patterns(a.words)

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    backup = Path(a.backup)
    manifest_path = backup.with_name(backup.name + ".manifest.json")
    t0 = time.time()

    if a.mode == "backup":
        if not a.revision:
            raise SystemExit("--revision is required")
        files = hub_files(api, a.revision)
        tmp = Path(snapshot_download(DATASET, repo_type="dataset", revision=a.revision,
                                     local_dir="/tmp/world-src"))
        shutil.rmtree(tmp / ".cache", ignore_errors=True)
        check_copy(tmp, files)  # the download itself
        if backup.exists():
            raise SystemExit(f"{backup} exists already: refusing to overwrite a backup")
        backup.mkdir(parents=True)
        for name in sorted(files):
            dst = backup / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp / name, dst)
        checked = check_copy(backup, files)  # read back from the bucket
        manifest = {"dataset": DATASET, "revision": a.revision, "backup": str(backup),
                    "n_files": len(checked), "total_bytes": sum(f["size"] for f in checked.values()),
                    "files": checked,
                    "old_revisions": {r: {k: v["blob_id"] for k, v in hub_files(api, r).items()}
                                      for r in a.old_revisions},
                    "seconds": round(time.time() - t0, 1)}
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"BACKUP {DATASET}@{a.revision}: {manifest['n_files']} files, {manifest['total_bytes']} bytes "
              f"-> {backup} (read back: sizes and hashes equal the Hub's)", flush=True)
        return

    if a.mode == "scan":
        scan(backup)
        return

    # recreate
    if not a.revision:
        raise SystemExit("--revision is required (the revision the backup was made from)")
    manifest = json.loads(manifest_path.read_text())
    if manifest["revision"] != a.revision:
        raise SystemExit(f"the backup holds {manifest['revision']}, not {a.revision}")
    live = api.dataset_info(DATASET).sha
    if live != a.revision:
        raise SystemExit(f"the dataset is at {live}, not at the backed-up {a.revision}: stop")
    files = hub_files(api, a.revision)
    checked = check_copy(backup, files)
    if checked != manifest["files"]:
        raise SystemExit("the backup differs from its manifest: stop")
    print(f"BACKUP OK: {len(checked)} files, {sum(f['size'] for f in checked.values())} bytes", flush=True)

    new = Path("/tmp/world-new")
    shutil.rmtree(new, ignore_errors=True)
    changed = []
    for name in sorted(checked):
        src, dst = backup / name, new / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if name in VOCAB_FILES or not name.endswith((".json", ".jsonl", ".md", ".txt", ".yaml")):
            shutil.copyfile(src, dst)
            continue
        text = src.read_text(encoding="utf-8")
        out = clean(name, text)
        dst.write_text(out, encoding="utf-8")
        if out != text:
            changed.append(name)
    print(f"CLEANED: {len(changed)} files changed: {changed}", flush=True)
    left = scan(new)
    bad = {k: v for k, v in left.items() if k not in VOCAB_FILES}
    if bad:
        raise SystemExit(f"hits left after cleaning, nothing deleted: {sorted(bad)}")
    cleaned = {str(p.relative_to(new)): {"size": p.stat().st_size, "sha256": sha256(p)}
               for p in sorted(new.rglob("*")) if p.is_file()}
    if sorted(cleaned) != sorted(checked):
        raise SystemExit("the cleaned copy does not hold the same files: stop")
    if not a.confirm_delete:
        print("DRY RUN: --confirm-delete not given; nothing deleted", flush=True)
        return

    from huggingface_hub import CommitOperationAdd

    api.delete_repo(DATASET, repo_type="dataset")
    print(f"DELETED {DATASET}", flush=True)
    for i in range(6):  # the name can take a moment to free up after a delete
        try:
            api.create_repo(DATASET, repo_type="dataset", private=False)
            break
        except Exception as e:  # noqa: BLE001
            print(f"create_repo: {e!r}; retrying", flush=True)
            time.sleep(10 * (i + 1))
    else:
        raise SystemExit(f"could not create {DATASET}: the backup is in {backup}")
    ops = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(new / n)) for n in sorted(cleaned)]
    commit = api.create_commit(DATASET, repo_type="dataset", operations=ops,
                               commit_message="neoteny-world: the generation artefacts of the neoteny project")
    rev = commit.oid
    after = hub_files(api, rev)
    expect = set(cleaned)
    if not expect <= set(after):
        raise SystemExit(f"files missing after upload: {sorted(expect - set(after))}")
    for n in expect:
        if after[n]["size"] != cleaned[n]["size"]:
            raise SystemExit(f"{n}: size {after[n]['size']} on the Hub against {cleaned[n]['size']}")
        if after[n]["lfs_sha256"] and after[n]["lfs_sha256"] != cleaned[n]["sha256"]:
            raise SystemExit(f"{n}: sha256 differs on the Hub")
    report = {"dataset": DATASET, "replaced_revision": a.revision, "revision": rev,
              "n_files": len(after), "changed_by_cleaning": changed,
              "files": {n: {**cleaned[n], "unchanged": cleaned[n]["sha256"] == checked[n]["sha256"]}
                        for n in sorted(cleaned)},
              "seconds": round(time.time() - t0, 1)}
    backup.with_name(backup.name + ".recreate.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"RECREATED {DATASET} at {rev}: {len(after)} files", flush=True)


if __name__ == "__main__":
    sys.exit(main())
