"""Benchmark case for judge_label_budget: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import judge_label_budget as tool

SIZES = {"small": 200, "large": 5000}


def make(n, rng):
    truth = (rng.random(n) < 0.6).astype(int)
    judge = np.where(rng.random(n) < 0.1, 1 - truth, truth).tolist()
    human = [int(t) if rng.random() < 0.2 else None for t in truth]
    return lambda: tool.estimate(judge, human)
