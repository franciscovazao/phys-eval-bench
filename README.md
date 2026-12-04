# phys-eval-bench

A verifiable, Docker-sandboxed benchmark for evaluating AI coding agents on research-adjacent computational physics tasks using **property-based physical-invariant verifiers**.

## Motivation

Evaluating AI agents on scientific computing requires more than textbook multiple-choice questions or brittle exact-string matching. Models frequently exhibit **superficial compliance**—producing plausible-looking code that relies on naive numerical solvers, hardcoded asymptotic approximations, or memorized shortcuts that silently violate underlying physical constraints.

`phys-eval-bench` is designed around four core evaluation principles:
1. **Property-Based Physical Invariants:** Solutions are graded as black boxes against fundamental physical and mathematical constraints (e.g., positivity, monotonicity, conservation laws, limiting cases, and numerical accuracy) rather than internal code structure.
2. **Anti-Memorization:** Every verifier combines fixed extreme/edge cases with freshly sampled randomized parameter regimes so hardcoded heuristics cannot pass.
3. **"Grade the Grader" Validation:** Every task ships with a `pytest` validation suite proving that a golden reference solution passes 100%, a naive/empty baseline fails, intentionally buggy or shortcut solutions fail, and the verifier is strictly deterministic.
4. **Offline Sandboxed Execution:** All verification runs inside an air-gapped Docker container (`--network none`) with pinned scientific library versions and strict CPU/memory caps.

## Repository Structure

```text
phys-eval-bench/
├── Dockerfile                    # Pinned Python 3.11 scientific stack
├── compose.yaml                  # Air-gapped sandbox config (network_mode: none, 2 CPU, 2GB RAM)
├── pyproject.toml                # Package metadata & dependencies
├── tasks/
│   └── 01_boltzmann_freezeout/
│       ├── prompt.md             # Strict task & I/O specification
│       ├── reference.py          # Golden solver (log-space Radau + analytical Jacobian)
│       ├── adversarial.py        # Known AI failure modes (naive RK45 & asymptotic shortcut)
│       └── verify.py             # Deterministic property-based physical-invariant verifier
├── src/phys_eval/                # Evaluation runner, metrics, and plotting (in progress)
└── tests/
    └── test_graders.py           # "Grade the Grader" pytest validation suite
```

## Quickstart

### 1. Run Grader Validation Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pytest -v
```

### 2. Run Inside the Offline Docker Sandbox
```bash
docker build -t phys-eval-bench .
docker run --rm --network none --cpus=2 --memory=2g phys-eval-bench
```

Expected output: `5 passed` — confirming that the golden reference passes all physical invariants, both adversarial/shortcut baselines are caught, and verification is deterministic.

## Tasks & Roadmap

| ID | Task | Domain | Status |
| :--- | :--- | :--- | :--- |
| `01` | Stiff Dark-Matter Boltzmann Freeze-Out | Numerical ODEs / Cosmology | Implemented & Verified |
| `02–04` | Additional ODE & Cosmology Solvers | Numerical ODEs / Cosmology | Planned |
| `05–08` | Symbolic / Analytical QFT & Combinatorics | QFT / Algebraic Computing | Planned |
| `09–12` | Debugging Broken Scientific Codebases | Fail-to-Pass / Regression | Planned |

**Upcoming Milestones:**
- [ ] Wire up `inspect-ai` evaluation runner with automated Docker sandboxing
- [ ] Expand benchmark suite to 12 tasks across 3 categories
- [ ] Benchmark frontier and open-weight models (`Pass@k` capability vs. `Pass^k` reliability)
- [ ] Publish failure-mode taxonomy and empirical analysis

## License

MIT

