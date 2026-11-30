import sys
from functools import partial

from neoteny.glm.client import GLMClient, extract_json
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
