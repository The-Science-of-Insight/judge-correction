"""Tests for judge_label_budget: the tool reproduces every number of the case study's four rounds exactly when
its functions replace the analysis file's, and it refuses bad input. Run: python -m pytest -q
test_judge_label_budget.py (or python test_judge_label_budget.py)."""
from conftest import load_study
import importlib.util
import json
from pathlib import Path

import numpy as np

import judge_label_budget as jlb

HERE = Path(__file__).resolve().parent
TOOL_FUNCS = ("wilson_interval", "rogan_gladen_interval", "ppi_interval", "tuned_ppi_from_counts",
              "transfer_check", "plan_labels")


def _investigation_with_tool():
    spec = importlib.util.spec_from_file_location("investigate_lb", HERE / "investigate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in TOOL_FUNCS:
        setattr(mod, name, getattr(jlb, name))
    return mod


def _rerun(rid):
    mod = _investigation_with_tool()
    mod.SCALE = 1.0
    r = mod.ROUNDS[rid](np.random.default_rng([mod.SEED, int(rid[1])]))
    r.pop("seconds", None)
    return mod._clean(r)


def _saved(rid):
    r = dict(json.loads((HERE / "results.json").read_text())["results"][rid])
    r.pop("seconds", None)
    return r


def test_round1_reproduced():
    assert _rerun("R1") == _saved("R1")


def test_round2_reproduced():
    assert _rerun("R2") == _saved("R2")


def test_round3_reproduced():
    assert _rerun("R3") == _saved("R3")


def test_round4_reproduced():
    assert _rerun("R4") == _saved("R4")


def test_key_numbers():
    r = json.loads((HERE / "results.json").read_text())["results"]
    assert r["R1"]["min_coverage"]["naive"] == 0.0
    assert r["R3"]["cells_tuned_wider_than_human"] == 0
    assert r["R2"]["label_shift"]["rg_transfer"]["coverage"] >= 0.94


def test_estimate_matches_counts_path():
    rng = np.random.default_rng(1)
    z = (rng.random(1000) < 0.4).astype(int)
    j = np.where(z == 1, rng.random(1000) < 0.9, rng.random(1000) < 0.15).astype(int)
    human = [int(v) if i < 150 else None for i, v in enumerate(z)]
    rep = jlb.estimate(list(j), human)
    tab = jlb.counts(list(j), human)
    e, lo, hi, lam = jlb.tuned_ppi_from_counts(tab[None, :], [j[150:].sum()], [850])
    assert rep["n_labels"] == 150 and rep["counts"] == tab.tolist()
    assert abs(rep["tuned_ppi"]["estimate"] - e[0]) < 1e-12 and rep["tuned_ppi"]["lo"] <= rep["tuned_ppi"]["hi"]
    assert rep["warnings"] == []


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


def test_bad_input():
    assert _raises(jlb.estimate, [1, 0, 2], [1, None, None])           # judge not 0/1
    assert _raises(jlb.estimate, [1, 0, 1], [1, None])                 # length mismatch
    assert _raises(jlb.estimate, [1, 0, 1], [1, None, 5])              # label not 0/1
    assert _raises(jlb.estimate, [1, 0, 1], [1, None, None])           # one label only
    assert _raises(jlb.estimate, [1, 0], [1, 0])                       # every run labelled
    assert _raises(jlb.estimate, [], [])
    assert _raises(jlb.transfer_check, [[1, 1, 1, 1]], [[1, 1, 1, 1]], alpha=0.2)
    assert _raises(jlb.transfer_check, [1, 1, 1, 1], [[1, 1, 1, 1]])          # not 2D
    assert _raises(jlb.transfer_check, [[1, 1, 1]], [[1, 1, 1]])              # 3 columns
    assert _raises(jlb.plan_labels, [[10, 2, 3, 35]], 0.0)                    # width zero
    assert _raises(jlb.plan_labels, [[10, 2, 3, 35]], -0.1)                   # width negative
    assert _raises(jlb.plan_labels, [[10, 2, 3, 35]], float("nan"))           # width not finite
    assert _raises(jlb.plan_labels, [[10, 2, 3, 35]], float("inf"))
    assert _raises(jlb.plan_labels, [[1, 0, 0, 0]], 0.1)                      # pilot of one label
    assert _raises(jlb.plan_labels, [[0, 0, 0, 0]], 0.1)                      # empty pilot
    assert _raises(jlb.plan_labels, [10, 2, 3, 35], 0.1)                      # not 2D
    assert _raises(jlb.plan_labels, [[10, 2, 3, 35, 1]], 0.1)                 # 5 columns
    assert jlb.plan_labels([[10, 2, 3, 35]], 0.1)[0] >= 50                    # valid input still works


def test_cli_bad_csv(tmp_path=None):
    import tempfile
    d = Path(tmp_path or tempfile.mkdtemp())
    f = d / "runs.csv"
    f.write_text("judge,human\n1,1\n0,yes\n1,\n")
    assert jlb.main([str(f)]) == 2
    f.write_text("judge,human\n1,1\n0.5,0\n1,\n")
    assert jlb.main([str(f)]) == 2


def test_chance_warning_matches_rg_fallback():
    # 3 labelled passes all judged fail, 3 labelled fails all judged pass: no better than chance
    judge = [0, 0, 0, 1, 1, 1] + [1, 0] * 20
    human = [1, 1, 1, 0, 0, 0] + [None] * 40
    rep = jlb.estimate(judge, human)
    rg = rep["rogan_gladen"]
    fallback = rg["lo"] == 0.0 and rg["hi"] == 1.0
    assert fallback and any("no better than chance" in w for w in rep["warnings"])


def test_few_labels_warn_and_useless_judge():
    rng = np.random.default_rng(2)
    z = (rng.random(500) < 0.5).astype(int)
    j = (rng.random(500) < 0.5).astype(int)                           # judge unrelated to truth
    human = [int(v) if i < 40 else None for i, v in enumerate(z)]
    rep = jlb.estimate(list(j), human)
    assert any("only 40 labels" in w for w in rep["warnings"])
    assert 0 <= rep["tuned_ppi"]["lo"] <= rep["tuned_ppi"]["hi"] <= 1


if __name__ == "__main__":
    import sys
    fails = 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
        except Exception as e:  # noqa: BLE001
            fails += 1
            print("FAIL", t.__name__, e)
    print(f"{len(tests) - fails} passed, {fails} failed")
    sys.exit(1 if fails else 0)
