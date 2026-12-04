import numpy as np
from scipy.integrate import solve_ivp


def naive_rk45_solver(
    x_grid: np.ndarray,
    lam: float,
    c: float = 0.145,
) -> np.ndarray:
    """Failure mode 1: Non-stiff explicit RK45 directly in linear Y-space."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    y0 = c * (x_arr[0] ** 1.5) * np.exp(-x_arr[0])

    def rhs(x: float, y: np.ndarray) -> np.ndarray:
        yeq = c * (x**1.5) * np.exp(-x)
        return np.array([-(lam / (x * x)) * (y[0] ** 2 - yeq**2)])

    sol = solve_ivp(rhs, (x_arr[0], x_arr[-1]), [y0], method="RK45", t_eval=x_arr)
    return sol.y[0]


def shortcut_asymptotic_solver(
    x_grid: np.ndarray,
    lam: float,
    c: float = 0.145,
) -> np.ndarray:
    """Failure mode 2 (Superficial compliance): Hardcodes rough asymptotic freeze-out."""
    x_arr = np.asarray(x_grid, dtype=np.float64)
    yeq = c * (x_arr**1.5) * np.exp(-x_arr)
    x_f = max(2.0, np.log(lam * c))
    y_inf = x_f / lam
    return np.maximum(yeq, y_inf)

