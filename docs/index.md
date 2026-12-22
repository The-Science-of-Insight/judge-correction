# judge-correction

[![CI](https://github.com/The-Science-of-Insight/judge-correction/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/judge-correction/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-judge-correction.svg)](https://pypi.org/project/soi-judge-correction/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/judge-correction/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, judge corrections were most reliable with the agent's own labels.**

judge_label_budget is a Python tool: given a judge's verdict on every run and human labels on some, it returns a corrected pass rate with an interval, a labels-only interval and warnings, plus a check on borrowed calibration and a rough label budget. Use it to report an agent's pass rate from a judge. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `judge_label_budget`. Import it as `judge_correction`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Agentic evaluation case study (2026-12-15): [overview](https://insight.agenticstandardmodel.ai/evals/2026-12-15/case/) · [paper](https://insight.agenticstandardmodel.ai/evals/2026-12-15/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/evals/2026-12-15/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/evals/2026-12-15/case/graph/).

## Install

```bash
pip install soi-judge-correction
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import judge_correction
```

```bash
judge-correction --help          # or: python -m judge_correction --help
```

| Function |
|---|
| `wilson_interval(k, m, z=Z95)` |
| `rogan_gladen_interval(p, q0, q1, n, m0, m1, z=Z95)` |
| `ppi_interval(p_all, n, d_mean, d_var, m, z=Z95)` |
| `tuned_ppi_from_counts(tab_lab, j_unlab, n_unlab, z=Z95)` |
| `transfer_check(lab_a, lab_b, alpha=0.05)` |
| `plan_labels(pilot_tab, target_width, z=Z95, cap=None)` |
| `counts(judge, human)` |
| `estimate(judge, human, min_labels=100)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
judge_label_budget 0.1.0: correct an automated judge's pass rate with a few human labels.

For teams that score every agent run with an automated judge (pass or fail) and have human labels on a random
subset of the same runs. It returns the judge's raw pass rate, a power-tuned prediction-powered estimate of the
true pass rate with a 95% interval, the human-only Wilson interval on the same labels, and the Rogan-Gladen
correction with the adjusted interval of Lee and colleagues; it checks whether a calibration set labelled on
another agent still describes the judge on this one, and plans how many labels a target interval width needs.

When to trust it (all from our own simulation, case study "label-budget", Agentic Evals, 2026-12-15; not
tested on real judges or real agents):
  * The labelled runs are a simple random sample of the runs the judge scored, drawn before looking at
    verdicts, and the human label is the truth you care about.
  * About 100 or more labels. With 50 labels the tuned interval covered as little as 90% in our grid; from 100
    labels it stayed at or above about 93%.
  * Labels come from the agent you are reporting on. A calibration set from another agent transferred well when
    only the pass rate changed, but not when the judge became more lenient or stricter on the new agent, and a
    50-label check missed that change in many evaluations (see transfer_check).

When not to trust it:
  * Rare events (pass or failure rates near 0 or 1): Wald intervals undercover; use a sparse-count method.
  * Labels chosen by the judge's verdict, by difficulty or adaptively: the estimates assume random labelling.
  * Stopping when the interval first looks narrow enough: intervals are fixed-sample, not anytime-valid.
  * plan_labels gives a rough size: in our simulation the planned number reached the target width in only
    30% to 57% of evaluations. Labelling in batches and stopping once the interval is narrow enough is not
    validated either: in our simulation its coverage fell to 88.4%. Use either only as a rough budget, and do
    not report the interval at which a batch rule stopped as a 95% interval.

Python API:
    from judge_label_budget import estimate, transfer_check, plan_labels
    rep = estimate(judge, human)     # judge: 0/1 per run; human: 0/1 or None (unlabelled) per run
    print(rep["tuned_ppi"])          # {"estimate", "lo", "hi", "lam"}
Command line:
    python judge_label_budget.py runs.csv      # columns judge,human (human blank when unlabelled)

numpy only. Its tests (test_judge_label_budget.py) reproduce every number of the case study's four rounds.
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/judge-correction/](https://the-science-of-insight.github.io/judge-correction/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
