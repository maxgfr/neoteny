"""The view pool (SPEC §3.1).

For every stream item that asserts a fact (true or false):
- 24 train-frame renderings (statements, questions, usage sentences), for training (fold views),
- 2 held-out-frame questions and 1 held-out reversed question, for evaluation,
- 1 GLM natural paraphrase slot (task T2; null until T2 has run).
Items that are not facts (noise, boilerplate, human spans) get cut views: the same span with
different amounts of left context, given as left-context token counts and resolved at
tokenisation time.
"""

from __future__ import annotations

from neoteny.world.frames import FrameBank, render, split_question
from neoteny.world.generate import World, _rng
from neoteny.world.stream import Item

N_TRAIN_VIEWS = 24
N_HELDOUT_QUESTIONS = 2
N_REVERSED = 1
MAX_CUT_LEFT = 16


def _fact_views(item: Item, world: World, bank: FrameBank, rng) -> dict:
    fact = world.fact_by_id[item.fact]
    value = item.value
    train = bank.train(fact.relation)
    order = rng.sample(train, len(train))
    chosen = [order[i % len(order)] for i in range(N_TRAIN_VIEWS)]
    views = [{"frame": f.id, "kind": f.kind, "text": render(f.text, fact.entity_name, value)} for f in chosen]
    evalq = []
    hq = bank.get(fact.relation, "question", "heldout")
    for f in rng.sample(hq, min(N_HELDOUT_QUESTIONS, len(hq))):
        prompt, answer = split_question(render(f.text, fact.entity_name, value))
        evalq.append({"frame": f.id, "kind": "question", "prompt": prompt, "answer": answer})
    hr = bank.get(fact.relation, "reversed", "heldout")
    for f in rng.sample(hr, min(N_REVERSED, len(hr))):
        prompt, answer = split_question(render(f.text, fact.entity_name, value))
        evalq.append({"frame": f.id, "kind": "reversed", "prompt": prompt, "answer": answer})
    return {"item": item.id, "type": "fact", "views": views, "eval": evalq, "paraphrase": None}


def build_view_pool(items: dict[str, Item], world: World, canon: World, bank: FrameBank, seed: int) -> list[dict]:
    rng = _rng(seed, "views")
    pool = []
    for item_id in sorted(items, key=lambda k: (items[k].cls, int(k.rsplit(":", 1)[1]))):
        item = items[item_id]
        if item.fact is not None and item.cls != "BOILER":
            w = canon if item.cls == "REDUNDANT" else world
            pool.append(_fact_views(item, w, bank, rng))
        else:
            lefts = [rng.randint(0, MAX_CUT_LEFT) for _ in range(N_TRAIN_VIEWS)]
            pool.append({"item": item.id, "type": "cut", "cut_left_tokens": lefts})
    return pool
