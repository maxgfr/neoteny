"""Pre-registration mechanics (SPEC §5.7): the gates hash named on a job's command line, and the
derived or final copies of a registered gates.yaml."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from neoteny.config import GATES_PATH, HASHES_PATH, UNREGISTERED, check_registered, load_gates, registered_hashes, skeleton
from neoteny.jobsutil import gates_for_job


def fill(text: str, values: dict) -> str:
    for name, v in values.items():
        text, n = re.subn(rf"(?m)^(\s+{name}:\s+\{{kind: (?:derived|tuned),\s+value: )null(\}})", rf"\g<1>{json.dumps(v)}\g<2>", text)
        assert n == 1
    return text


def register(tmp: Path, text: str) -> tuple[Path, Path]:
    pre = tmp / "gates.yaml"
    pre.write_text(text)
    hashes = tmp / "HASHES"
    hashes.write_text(f"{hashlib.sha256(text.encode()).hexdigest()}  prereg/gates.yaml\n")
    return pre, hashes


def test_skeleton_undoes_fills():
    text = GATES_PATH.read_text()
    filled = fill(text, {"tau_open": 0.42, "conflict_enabled": True, "fold_views": 4, "adapter_capacity": "rank16"})
    assert filled != text
    assert skeleton(filled) == skeleton(text)


def test_derived_copy_is_registered(tmp_path):
    pre, hashes = register(tmp_path, GATES_PATH.read_text())
    copy = tmp_path / "gates.derived.yaml"
    copy.write_text(fill(pre.read_text(), {"tau_open": 0.5, "epsilon": 0.01}))
    g = load_gates(copy)
    check_registered(g, pre, hashes)
    assert g.registered


def test_declared_change_is_refused(tmp_path):
    pre, hashes = register(tmp_path, GATES_PATH.read_text())
    bad = tmp_path / "gates.bad.yaml"
    bad.write_text(pre.read_text().replace("g1_closed_em:      {kind: declared, value: 0.30}", "g1_closed_em:      {kind: declared, value: 0.20}"))
    with pytest.raises(ValueError):
        check_registered(load_gates(bad), pre, hashes)


def test_unhashed_prereg_is_refused(tmp_path):
    pre = tmp_path / "gates.yaml"
    pre.write_text(GATES_PATH.read_text())
    hashes = tmp_path / "HASHES"
    hashes.write_text("0" * 64 + "  prereg/gates.yaml\n")
    with pytest.raises(ValueError):
        check_registered(load_gates(pre), pre, hashes)


def test_job_needs_a_named_hash():
    g = load_gates()
    with pytest.raises(SystemExit):
        gates_for_job(None, None)
    with pytest.raises(SystemExit):
        gates_for_job(None, "0" * 64)
    assert not gates_for_job(None, UNREGISTERED).registered
    if g.sha256 in registered_hashes().values():
        assert gates_for_job(None, g.sha256).registered


def test_hashes_file_matches_the_repository():
    """Once prereg/HASHES names files, they are the files in the repository."""
    root = HASHES_PATH.parent.parent
    for name, sha in registered_hashes().items():
        p = root / name
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == sha, name


def test_rederived_gates_are_copies_of_the_registered_file():
    """prereg/gates.rederived-*.yaml (issue #47): the derived constants again, on a clean τ_open
    null; each is a copy of the hashed gates.yaml that fills derived values only."""
    for p in sorted(GATES_PATH.parent.glob("gates.rederived-*.yaml")):
        g = load_gates(p)
        if hashlib.sha256(GATES_PATH.read_bytes()).hexdigest() in registered_hashes().values():
            check_registered(g)
            assert g.registered, p.name
        assert all(g.constants[n].value is not None for n in g.constants if g.constants[n].kind == "derived"), p.name
