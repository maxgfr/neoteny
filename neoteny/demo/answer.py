"""Where an answer of the demo ends (issue #31): one rule for the page and for every reading of the
demo build (neoteny.demo.reading, jobs/demo_eval.py, jobs/demo_session.py).

An answer is generated greedily in a fresh context (`<|bos|>` + question). Each generated token
carries the three-way readout of SPEC §11 (memory if the memory mass m ≥ θ_m; habit if the
closed-book confidence at temperature T_c is ≥ θ_h; unknown otherwise). The answer is the
generated tokens up to the first of:

1. a newline or the end of text: the token is not part of the answer;
2. *the copied span has ended*: after at least one memory token, a token that starts a new word
   (its text begins with a space) and whose readout is not memory; the token is not part of the
   answer. A token that continues a word is kept whatever its readout: the pointer often reads the
   first piece of a word and leaves the rest to the backbone ("del" + "ivery");
3. *a sentence end*: a token after which the answer, trailing spaces dropped, ends with `.`, `!`
   or `?`; the token is part of the answer;
4. `MAX_ANSWER_TOKENS` tokens.

Exact match then compares the answer with the gold value by `normalise_answer` (first line, case
and spacing folded, final punctuation dropped). Until issue #31 the readings compared the first
`len(tokens(" " + gold)) + 1` tokens instead, a cut that needs the gold answer and that the page
cannot apply; both are reported (`*_k` fields of the readings).

The page applies the same rule token by token (web/src/answer.ts); rules 2 and 3 only depend on
the tokens already generated, so cutting a longer greedy trace gives the page's answer.
"""

from __future__ import annotations

import torch

from neoteny.config import EOS

MAX_ANSWER_TOKENS = 16
SENTENCE_END = (".", "!", "?")


def readout_of(mass: float, conf: float, theta_m: float, theta_h: float) -> str:
    """The three-way readout of one token (SPEC §11)."""
    if mass >= theta_m:
        return "memory"
    return "habit" if conf >= theta_h else "unknown"


def answer_length(pieces: list[str], readouts: list[str], end: str = "max",
                  max_tokens: int = MAX_ANSWER_TOKENS) -> tuple[int, str]:
    """How many tokens of a greedy trace the answer keeps, and why it ends there: `left_memory`,
    `sentence`, `max`, or the trace's own `end` (`newline`, `eos`, `max`) when it ends first.
    `pieces` and `readouts` are those of the trace's tokens, the stopping newline or end of text
    excluded."""
    seen_memory = False
    text = ""
    n = min(len(pieces), max_tokens)
    for i in range(n):
        if seen_memory and readouts[i] != "memory" and pieces[i][:1].isspace():
            return i, "left_memory"
        text += pieces[i]
        seen_memory = seen_memory or readouts[i] == "memory"
        if text.rstrip().endswith(SENTENCE_END):
            return i + 1, "sentence"
    return (n, "max") if len(pieces) >= max_tokens else (n, end)


@torch.no_grad()
def greedy_traces(reader, prompts: list[list[int]], max_new: list[int], mode: str, tok, readout_consts: tuple[float, float, float],
                  newline_id: int, eos: int = EOS, batch: int = 128, read_ids: list[list[int] | None] | None = None) -> list[dict]:
    """Greedy traces (the page's generation, before the answer is cut): until a newline, the end
    of text or `max_new` tokens. Per prompt: `tokens`, `pieces` (the text each token adds),
    `mass` and `readout` of each token, `end` (newline, eos or max), and as `Reader.generate`
    the memory mass, closed-book confidence and logits at the first answer position (`mass0`,
    `conf0`, `logits0`). `readout_consts` = (T_c, θ_m, θ_h). `read_ids[i]`, when given, is the read
    set of prompt i chosen outside the model, the same at every step (issue #38)."""
    T_c, th_m, th_h = readout_consts
    res: list[dict] = [dict(tokens=[], pieces=[], mass=[], readout=[], end="max", mass0=0.0, conf0=0.0) for _ in prompts]
    for b0 in range(0, len(prompts), batch):
        idx = list(range(b0, min(len(prompts), b0 + batch)))
        seqs = {i: list(prompts[i]) for i in idx}
        live = list(idx)
        for step in range(max(max_new[i] for i in idx)):
            live = [i for i in live if step < max_new[i]]
            if not live:
                break
            d = (reader.next_dist([seqs[i] for i in live], mode) if read_ids is None
                 else reader.next_dist([seqs[i] for i in live], mode, [read_ids[i] for i in live]))
            nxt = d["probs"].argmax(-1)
            conf = torch.softmax(d["logits"].float() / T_c, -1).max(-1).values
            done = []
            for j, i in enumerate(live):
                r = res[i]
                t = int(nxt[j])
                m = float(d["mass"][j])
                if step == 0:
                    r["mass0"] = m
                    r["conf0"] = float(torch.softmax(d["logits"][j], -1).max())
                    r["logits0"] = d["logits"][j].cpu()
                if t == eos:
                    r["end"] = "eos"
                    done.append(i)
                    continue
                piece = tok.decode(r["tokens"] + [t])[len(tok.decode(r["tokens"])):]
                if t == newline_id or "\n" in piece:
                    r["end"] = "newline"
                    done.append(i)
                    continue
                r["tokens"].append(t)
                r["pieces"].append(piece)
                r["mass"].append(m)
                r["readout"].append(readout_of(m, float(conf[j]), th_m, th_h))
                seqs[i].append(t)
            live = [i for i in live if i not in done]
    return res


def cut(trace: dict, max_tokens: int = MAX_ANSWER_TOKENS) -> dict:
    """The answer of a greedy trace by the rule above: `tokens`, `text`, `n`, `stop`."""
    n, stop = answer_length(trace["pieces"], trace["readout"], trace["end"], max_tokens)
    return {"tokens": trace["tokens"][:n], "text": "".join(trace["pieces"][:n]), "n": n, "stop": stop}
