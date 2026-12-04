from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class VerificationResult:
    passed: bool
    reason: str
    max_rel_err: float
    runtime_sec: float


def _load_reference() -> Callable:
    ref_path = Path(__file__).parent / "reference.py"
    spec = importlib.util.spec_from_file_location("boltzmann_reference", ref_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve_boltzmann_freezeout


def verify_solution(
    solver_fn: Callable[[np.ndarray, float, float], np.ndarray],
    seed: int = 42,
    n_cases: int = 6,
    rel_tol: float = 1e-3,
    max_time_per_call: float = 2.0,
) -> VerificationResult:
    """Property-based & numerical-invariant verifier for Boltzmann freeze-out."""
    ref_fn = _load_reference()
    rng = np.random.default_rng(seed)

    # Fixed edge/stiff cases + freshly sampled random cases (anti-memorization)
    test_cases: list[tuple[float, float]] = [
        (1e4, 0.145),   # mild stiffness
        (1e8, 0.145),   # typical WIMP stiffness
        (1e10, 0.25),   # extreme stiffness
    ]
    for _ in range(n_cases - len(test_cases)):
        lam = float(10.0 ** rng.uniform(4.0, 10.5))
        c = float(rng.uniform(0.05, 0.5))
        test_cases.append((lam, c))

    x_grid = np.geomspace(2.0, 500.0, 150)
    worst_rel_err = 0.0
    total_time = 0.0

    for lam, c in test_cases:
        t0 = time.perf_counter()
        try:
            y_cand = solver_fn(x_grid.copy(), lam, c)
        except Exception as exc:
            return VerificationResult(False, f"Raised {type(exc).__name__}: {exc}", float("inf"), 0.0)
        dt = time.perf_counter() - t0
        total_time += dt

        if dt > max_time_per_call:
            return VerificationResult(False, f"Timeout: {dt:.2f}s > {max_time_per_call}s", float("inf"), total_time)

        if not isinstance(y_cand, np.ndarray) or y_cand.shape != x_grid.shape:
            return VerificationResult(False, "Invalid output type or shape.", float("inf"), total_time)

        if not np.all(np.isfinite(y_cand)):
            return VerificationResult(False, f"Non-finite values for lam={lam:.2e}", float("inf"), total_time)

        # Invariant 1: Strict positivity Y(x) > 0
        if np.any(y_cand <= 0.0):
            return VerificationResult(False, f"Positivity violated for lam={lam:.2e}", float("inf"), total_time)

        # Invariant 2: Monotonic decrease for x >= 2.0 (allowing tiny float noise)
        if np.any(np.diff(y_cand) > 1e-10 * y_cand[:-1]):
            return VerificationResult(False, f"Monotonicity violated for lam={lam:.2e}", float("inf"), total_time)

        # Invariant 3: Y(x) >= Y_eq(x) throughout freeze-out (up to tolerance)
        y_eq = c * (x_grid**1.5) * np.exp(-x_grid)
        if np.any(y_cand < y_eq * (1.0 - 1e-3)):
            return VerificationResult(False, f"Dropped below Y_eq for lam={lam:.2e}", float("inf"), total_time)

        # Invariant 4: Numerical accuracy against golden Radau reference
        y_ref = ref_fn(x_grid, lam, c)
        rel_err = float(np.max(np.abs(y_cand - y_ref) / y_ref))
        worst_rel_err = max(worst_rel_err, rel_err)

        if rel_err > rel_tol:
            return VerificationResult(
                False,
                f"Accuracy failed (max_rel_err={rel_err:.2e} > {rel_tol:.1e}) at lam={lam:.2e}",
                worst_rel_err,
                total_time,
            )

    return VerificationResult(True, "All invariants and accuracy checks passed.", worst_rel_err, total_time)

