"""Write web/tests/fixtures/embed_tokens.json (issue #38): token ids of the static embedding model's
tokenizer (HF tokenizers, as model2vec reads them: no special tokens, the unknown token dropped)
for the page's own lines and for edge cases, the reference of web/src/embed.ts in CI
(web/tests/session.node.ts).

    uv run python scripts/embed_fixture.py --model-dir DIR   # DIR: the pinned files of neoteny.demo.embed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neoteny.demo.embed import FILES, REPO, REVISION, StaticEmbedder

ROOT = Path(__file__).parents[1]
EDGE = [
    "", "   ", "My sister Inès lives in Lyon.", "Où est passée Zoë ? Ça va, Ünal!", "naïve café résumé façade",
    "I'm 32 now; it's 7:45 p.m. (roughly) — ok?", "e-mail: a.b@c.de, $5 + 3 = 8 | x^2 ~ y`", "tab\there\nnew line\r\n",
    "non breaking thin　ideo", "zero​width‍joiner﻿bom", "ctrl\x00\x07\x0b\x0c\x1f\x7f\x85end",
    "�replacement", "東京に住んでいます 我住在北京", "emoji 🐶🦉 and ½ ²", "ΣΊΣΥΦΟΣ İstanbul ǅemal",
    "supercalifragilisticexpialidocious" * 4, "zzzqqqxxx unbelievableness antidisestablishmentarianism",
    "“quoted” ‘single’ «guillemets» … – —", "#hashtag @mention under_score back\\slash",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "web" / "tests" / "fixtures" / "embed_tokens.json"))
    a = ap.parse_args()
    e = StaticEmbedder.from_dir(a.model_dir)
    ex = json.loads((ROOT / "web" / "public" / "examples.json").read_text())
    pre = json.loads((ROOT / "web" / "public" / "manifest.json").read_text())["coldStart"]["preamble"]
    texts = ex["facts"] + ex["questions"] + pre.splitlines() + EDGE
    out = {"about": "Token ids of the static embedding model (neoteny.demo.embed, HF tokenizers), the reference of "
                    "web/src/embed.ts; written by scripts/embed_fixture.py",
           "repo": REPO, "revision": REVISION, "files": FILES,
           "cases": [{"text": t, "ids": e.ids(t)} for t in texts]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(texts)} cases -> {a.out}")


if __name__ == "__main__":
    main()
