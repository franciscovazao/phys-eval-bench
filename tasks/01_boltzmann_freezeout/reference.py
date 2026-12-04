import numpy as np
from scipy.integrate import solve_ivp


def _log_y_eq(x: float | np.ndarray, c: float) -> float | np.ndarray:
    return np.log(c) + 1.5 * np.log(x) - x


def solve_boltzmann_freezeout(
    x_grid: np.ndarray,
    lam: float,
    c: float = 0.145,
) -> np.ndarray:
    x_arr = np.asarray(x_grid, dtype=np.float64)
    if x_arr.ndim != 1 or len(x_arr) < 2 or not np.all(np.diff(x_arr) > 0):
        raise ValueError("x_grid must be a strictly increasing 1D array.")

    w0 = float(_log_y_eq(x_arr[0], c))

    def rhs(x: float, w: np.ndarray) -> np.ndarray:
        log_yeq = _log_y_eq(x, c)
        # exp(2*log_yeq - w) cleanly underflows to 0.0 at large x
        term_eq = np.exp(2.0 * log_yeq - w[0])
        return np.array([-(lam / (x * x)) * (np.exp(w[0]) - term_eq)])

    def jac(x: float, w: np.ndarray) -> np.ndarray:
        log_yeq = _log_y_eq(x, c)
        term_eq = np.exp(2.0 * log_yeq - w[0])
        return np.array([[-(lam / (x * x)) * (np.exp(w[0]) + term_eq)]])

    sol = solve_ivp(
        rhs,
        t_span=(float(x_arr[0]), float(x_arr[-1])),
        y0=[w0],
        method="Radau",
        t_eval=x_arr,
        jac=jac,
        rtol=1e-10,
        atol=1e-12,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    return np.exp(sol.y[0])

