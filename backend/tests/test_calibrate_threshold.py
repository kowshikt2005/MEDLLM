import importlib.util
import sys
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_threshold.py"


def _load():
    spec = importlib.util.spec_from_file_location("calibrate_threshold", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_pick_threshold_midpoint_when_separable():
    m = _load()
    assert m.pick_threshold([(0.80, True), (0.70, True), (0.50, False), (0.40, False)]) == 0.60


def test_pick_threshold_maximises_correct_when_overlapping():
    # Ties between equally accurate cut-offs go to the stricter (higher) one:
    # refusing a borderline question is safer than answering from weak evidence.
    m = _load()
    scores = [(0.60, True), (0.50, False), (0.55, True), (0.58, False)]
    assert m.pick_threshold(scores) == 0.60
    assert m.has_overlap(scores) is True
