"""Where an answer of the demo ends (issue #31): neoteny.demo.answer on the cases the page's test
also reads (web/tests/fixtures/answer_cut.json), so that the two implementations agree."""

import json
from pathlib import Path

import pytest

from neoteny.demo.answer import MAX_ANSWER_TOKENS, answer_length, cut

CASES = json.loads((Path(__file__).parents[1] / "web" / "tests" / "fixtures" / "answer_cut.json").read_text())


def test_limit_matches_the_page():
    assert CASES["max"] == MAX_ANSWER_TOKENS


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_cut(case):
    assert answer_length(case["pieces"], case["readouts"], case["end"]) == (case["n"], case["stop"])
    ans = cut({"tokens": list(range(len(case["pieces"]))), "pieces": case["pieces"], "readout": case["readouts"],
               "end": case["end"]})
    assert ans["text"] == "".join(case["pieces"][: case["n"]]) and ans["n"] == case["n"]
