import json
import sys
from functools import partial

from neoteny.glm.client import GLMClient, extract_json, reply_text
from neoteny.glm.validate import frame_errors, validate_frames, validate_paraphrase

# A fake GLM: replies with the JSON found after "ECHO:" in the prompt, wrapped in prose.
FAKE = [sys.executable, "-c", "import sys; p=sys.argv[1]; print('Sure! ```json\\n' + p.split('ECHO:',1)[1] + '\\n```')"]


def test_extract_json():
    assert extract_json('blah {"a": [1, 2]} tail {"b": 1}') == {"a": [1, 2]}
    assert extract_json("```json\n[1, 2]\n```") == [1, 2]


def test_cache_resume_and_retries(tmp_path):
    cache = tmp_path / "c.jsonl"
    c = GLMClient(cache, command=FAKE, concurrency=2)
    v = partial(validate_frames, relation="r.x", kind="statement", n_min=2)
    good = 'ECHO:{"relation": "r.x", "kind": "statement", "frames": ["{E} owns {V}.", "The {V} belongs to {E}."]}'
    bad = 'ECHO:{"relation": "r.x", "kind": "statement", "frames": ["no slots here"]}'
    res = c.run_many([("g", good, v), ("b", bad, v)], progress=False)
    assert res["g"].ok and res["g"].value["frames"] == ["{E} owns {V}.", "The {V} belongs to {E}."]
    assert not res["b"].ok and res["b"].attempts == 3  # 1 + 2 retries
    # a new client on the same cache sends nothing again
    c2 = GLMClient(cache, command=[sys.executable, "-c", "raise SystemExit(1)"])
    assert c2.get(good, v).ok and c2.get(good, v).cached
    assert not c2.get(bad, v).ok and len(c2.attempts_for(bad)) == 3
    s = c2.stats()
    assert s["attempts"] == 4 and s["rejected_attempts"] == 3


def test_frame_rules():
    assert frame_errors("{E} has {V} oars.", "statement") == []
    assert frame_errors("What does {E} own? {V}.", "question") == []
    assert "digit" in frame_errors("{E} has 3 {V}.", "statement")
    assert frame_errors("{E} met Bob near {V}.", "statement") == ["capitalised word 'Bob'"]
    assert frame_errors("Which guild has {V}? {E}.", "reversed") == []
    assert frame_errors("{E} has {V}? yes", "question") != []
    assert frame_errors("{E} {E} {V}", "statement") != []


def test_paraphrase_rules():
    ok, errs = validate_paraphrase({"statement": "Talo flies a red flag.", "question": "What colour is the flag of Talo?", "answer": "red."}, "Talo", "red")
    assert errs == []
    _, errs = validate_paraphrase({"statement": "Talo flies a flag.", "question": "Is Talo red?", "answer": "blue"}, "Talo", "red")
    assert len(errs) == 3


def test_visitor_item_rules():
    from neoteny.glm.validate import validate_visitor_items, visitor_item_errors

    ok = {"fact": "My sister Inès lives in Lyon.", "question": "where does Inès live?", "answer": "Lyon."}
    clean, errs = visitor_item_errors(ok)
    assert errs == [] and clean["answer"] == "Lyon"
    assert visitor_item_errors({**ok, "answer": "Paris"})[1] == ["answer is not a verbatim span of the fact"]
    assert "question gives the answer away" in visitor_item_errors({**ok, "question": "Does Inès live in Lyon?"})[1]
    assert "answer is not a whole-word span of the fact" in visitor_item_errors({**ok, "answer": "Ly"})[1]
    assert "fact is not in the first person" in visitor_item_errors({**ok, "fact": "Inès lives in Lyon."})[1]
    assert "answer is a pronoun" in visitor_item_errors({"fact": "My dog loves me.", "question": "Who does the dog love?",
                                                        "answer": "me"})[1]
    assert "question does not end with a single '?'" in visitor_item_errors({**ok, "question": "where does Inès live"})[1]
    out, errs = validate_visitor_items({"items": [ok, ok, {**ok, "answer": "Paris"}]}, n_min=1)
    assert errs == [] and len(out["items"]) == 1 and len(out["dropped"]) == 2
    assert validate_visitor_items({"items": [ok]}, n_min=2)[1]


def test_visitor_prompts_have_no_example_data():
    from neoteny.glm.tasks import VISITOR_STYLES, VISITOR_TOPICS, visitor_jobs

    jobs = list(visitor_jobs())
    assert len(jobs) == len(VISITOR_TOPICS) * len(VISITOR_STYLES) == 32
    assert len({p for _, p, _ in jobs}) == 32
    assert all('"fact": "..."' in p for _, p, _ in jobs)


# A fake ccs with --output-format json: one JSON envelope whose `result` is the reply text.
FAKE_ENVELOPE = [sys.executable, "-c",
                 "import json, sys; p=sys.argv[1]; print(json.dumps({'type': 'result', 'is_error': False, "
                 "'result': 'Here: ' + p.split('ECHO:',1)[1], 'total_cost_usd': 0.0}))"]


def test_reply_text_from_envelope():
    env = json.dumps({"type": "result", "is_error": False, "result": '{"a": 1}'})
    assert reply_text(env + "\n") == '{"a": 1}'
    assert reply_text("plain reply {\"a\": 1}") == "plain reply {\"a\": 1}"  # cached T0/T1 replies
    try:
        reply_text(json.dumps({"type": "result", "is_error": True, "result": "rate limited"}))
    except RuntimeError as e:
        assert "rate limited" in str(e)
    else:
        raise AssertionError("an error envelope must raise")


def test_envelope_calls_and_old_cache(tmp_path):
    cache = tmp_path / "c.jsonl"
    v = partial(validate_paraphrase, entity="Talo", value="red")
    good = 'ECHO:{"statement": "Talo flies a red flag.", "question": "What colour is the flag of Talo?", "answer": "red"}'
    # a reply cached before the envelope (plain stdout) stays valid under the same sha256 key
    GLMClient(cache, command=FAKE).get(good, v)
    c = GLMClient(cache, command=[sys.executable, "-c", "raise SystemExit(1)"])
    assert c.get(good, v).ok and c.get(good, v).cached
    # new calls go through the envelope; the raw stdout and the reply text are both cached
    other = good.replace("Talo flies", "Talo hoists")
    c2 = GLMClient(cache, command=FAKE_ENVELOPE)
    r = c2.get(other, v)
    assert r.ok and not r.cached
    rec = c2.attempts_for(other)[-1]
    assert json.loads(rec["raw"])["type"] == "result" and rec["reply"].startswith("Here: ")


def test_transport_failures_do_not_use_up_replies(tmp_path):
    cache = tmp_path / "c.jsonl"
    v = partial(validate_paraphrase, entity="Talo", value="red")
    good = 'ECHO:{"statement": "Talo flies a red flag.", "question": "What colour is the flag of Talo?", "answer": "red"}'
    limited = [sys.executable, "-c", "import json; print(json.dumps({'type': 'result', 'is_error': True, "
               "'result': 'API Error: Request rejected (429)'})); raise SystemExit(1)"]
    c = GLMClient(cache, command=limited, transport_retries=2, backoff_s=0.0)
    r = c.get(good, v)
    assert not r.ok and r.attempts == 0 and "429" in r.errors[0]
    assert all(rec["transport"] for rec in c.attempts_for(good)) and len(c.attempts_for(good)) == 3
    # the next run sends the prompt again and its reply is accepted
    c2 = GLMClient(cache, command=FAKE_ENVELOPE)
    assert c2.get(good, v).ok
    s = c2.stats()
    assert s["transport_failures"] == 3 and s["rejected_replies"] == 0 and s["reply_attempts"] == 1
