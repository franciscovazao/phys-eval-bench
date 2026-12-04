import importlib.util
import sys
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent / "tasks" / "01_boltzmann_freezeout"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, TASK_DIR / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_task01_reference_passes():
    verify = _load_module("verify", "verify.py")
    ref = _load_module("ref", "reference.py")
    res = verify.verify_solution(ref.solve_boltzmann_freezeout)
    assert res.passed, f"Golden reference failed: {res.reason}"
    assert res.max_rel_err < 1e-12


def test_task01_empty_baseline_fails():
    verify = _load_module("verify", "verify.py")
    res = verify.verify_solution(lambda x, lam, c=0.145: np.zeros_like(x))
    assert not res.passed


def test_task01_naive_rk45_fails():
    verify = _load_module("verify", "verify.py")
    adv = _load_module("adv", "adversarial.py")
    res = verify.verify_solution(adv.naive_rk45_solver)
    assert not res.passed


def test_task01_superficial_shortcut_fails():
    verify = _load_module("verify", "verify.py")
    adv = _load_module("adv", "adversarial.py")
    res = verify.verify_solution(adv.shortcut_asymptotic_solver)
    assert not res.passed


def test_task01_verifier_is_deterministic():
    verify = _load_module("verify", "verify.py")
    ref = _load_module("ref", "reference.py")
    results = [verify.verify_solution(ref.solve_boltzmann_freezeout, seed=42) for _ in range(3)]
    assert all(r.passed == results[0].passed and r.max_rel_err == results[0].max_rel_err for r in results)

