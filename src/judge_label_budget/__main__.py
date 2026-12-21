"""python -m judge_label_budget and the judge-label-budget command: run the tool's own command line."""
import pathlib
import runpy
import sys


def run():
    """Run judge_label_budget's command line exactly as `python judge_label_budget.py` would."""
    try:
        runpy.run_path(str(pathlib.Path(__file__).with_name("__init__.py")), run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


if __name__ == "__main__":
    sys.exit(run())
