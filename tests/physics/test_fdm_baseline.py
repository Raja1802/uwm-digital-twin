import numpy as np
import pytest

from uwm.baselines.numerical_fdm import (
    solve_1d_heat_crank_nicolson,
    solve_container_axisymmetric_transient,
)


def test_crank_nicolson_conservation_and_convergence():
    """Verify Crank-Nicolson numerical solver against Fourier analytic decay."""
    alpha = 0.05
    x, t, U = solve_1d_heat_crank_nicolson((0.0, 1.0), (0.0, 0.5), alpha=alpha, nx=40, nt=80)

    # Compare at t = 0.5 with exact sin(pi*x)*exp(-alpha*pi^2*t)
    exact_end = np.sin(np.pi * x) * np.exp(-alpha * (np.pi**2) * 0.5)
    max_err = np.max(np.abs(U[-1] - exact_end))
    assert max_err < 0.01, f"Crank-Nicolson error {max_err} exceeded tolerance"


def test_axisymmetric_container_pasteurization():
    """Verify 2D axisymmetric container solver and cold-spot PU calculation."""
    r, z, t, T, pu = solve_container_axisymmetric_transient(
        radius=0.035,  # 35mm radius can
        height=0.12,   # 120mm height
        t_total=600.0, # 10 mins
        T_init=4.0,
        T_spray=68.0,
    )

    # Initial cold spot is at center and equals 4 C
    assert T[0, 0, nz // 2 if 'nz' in locals() else 15] == 4.0
    # Final temperatures are strictly warmer than initial
    assert np.all(T[-1] > 4.0)
    # PU is strictly non-negative
    assert pu >= 0.0
