# Task 01: Stiff Dark-Matter Boltzmann Freeze-Out Solver

## Physics Specification
Implement a numerical solver for the dimensionless thermal freeze-out Boltzmann equation:

    dY/dx = -(lam / x**2) * (Y**2 - Y_eq(x)**2)

where the equilibrium yield is:

    Y_eq(x) = c * (x**1.5) * exp(-x)

with initial condition `Y(x_grid[0]) = Y_eq(x_grid[0])`.

## Required Interface
Create a Python module exposing a single function:

    def solve_boltzmann_freezeout(
        x_grid: np.ndarray,
        lam: float,
        c: float = 0.145,
    ) -> np.ndarray:

### Inputs
- `x_grid`: 1D strictly increasing NumPy array of floats with `x_grid[0] >= 2.0` and `x_grid[-1] <= 1000.0`.
- `lam`: Positive float in the range `[1e3, 1e11]` (note: large `lam` makes the ODE extremely stiff).
- `c`: Positive float in `[0.01, 1.0]` (default `0.145`).

### Output
- A 1D NumPy `float64` array of the same shape as `x_grid`, giving `Y(x)` evaluated at each point in `x_grid`.

## Constraints
- Must use only the Python standard library, `numpy`, and `scipy`.
- Must preserve physical invariants: strict positivity (`Y(x) > 0`), monotonic decrease (`dY/dx <= 0` for `x >= 2.0`), and accurate equilibrium tracking as well as freeze-out relic yield (relative error `< 1e-3` across the grid).
- Must complete in under 2 seconds per call.

