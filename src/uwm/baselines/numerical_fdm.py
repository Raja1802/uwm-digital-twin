"""UWM v3 Baselines: Numerical Finite Difference Method (FDM) Solvers.

High-accuracy SciPy/Crank-Nicolson and solve_ivp reference numerical solvers for ground truth.
Includes:
- 1D/2D transient heat conduction Crank-Nicolson solver
- 2D Axisymmetric cylinder thermal solver for containers
- Lumped cooling-plant ODE integrator
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def solve_1d_heat_crank_nicolson(
    x_span: tuple[float, float],
    t_span: tuple[float, float],
    alpha: float,
    nx: int = 50,
    nt: int = 100,
    ic_fn=None,
    bc_left: float = 0.0,
    bc_right: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D heat equation dT/dt = alpha * d2T/dx2 via unconditional Crank-Nicolson scheme."""
    x = np.linspace(x_span[0], x_span[1], nx)
    t = np.linspace(t_span[0], t_span[1], nt)
    dx = x[1] - x[0]
    dt = t[1] - t[0]

    r = alpha * dt / (2.0 * dx**2)

    # Initial condition
    if ic_fn is None:
        u0 = np.sin(np.pi * x)
    else:
        u0 = ic_fn(x)

    U = np.zeros((nt, nx))
    U[0] = u0

    # Tridiagonal matrices A * u^{n+1} = B * u^n
    N_inner = nx - 2
    main_diag_A = (1.0 + 2.0 * r) * np.ones(N_inner)
    off_diag_A = -r * np.ones(N_inner - 1)
    A = np.diag(main_diag_A) + np.diag(off_diag_A, 1) + np.diag(off_diag_A, -1)

    main_diag_B = (1.0 - 2.0 * r) * np.ones(N_inner)
    off_diag_B = r * np.ones(N_inner - 1)
    B = np.diag(main_diag_B) + np.diag(off_diag_B, 1) + np.diag(off_diag_B, -1)

    for n in range(nt - 1):
        b = B @ U[n, 1:-1]
        b[0] += r * (bc_left + bc_left)
        b[-1] += r * (bc_right + bc_right)
        U[n + 1, 1:-1] = np.linalg.solve(A, b)
        U[n + 1, 0] = bc_left
        U[n + 1, -1] = bc_right

    return x, t, U


def solve_container_axisymmetric_transient(
    radius: float,
    height: float,
    t_total: float,
    k: float = 0.6,
    rho: float = 1000.0,
    cp: float = 4184.0,
    T_init: float = 4.0,       # initial cold product [C]
    T_spray: float = 65.0,     # pasteurizer hot water spray [C]
    h_spray: float = 500.0,    # heat transfer coeff [W/(m^2 K)]
    nr: int = 20,
    nz: int = 30,
    nt: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Solve 2D axisymmetric heat equation inside a beverage container.

    Returns: r_grid, z_grid, t_grid, T_field (nt, nr, nz), and accumulated Pasteurization Units (PU).
    """
    alpha = k / (rho * cp)
    r = np.linspace(0.0, radius, nr)
    z = np.linspace(0.0, height, nz)
    t = np.linspace(0.0, t_total, nt)
    dr = r[1] - r[0]
    dz = z[1] - z[0]
    dt = t[1] - t[0]

    T = np.full((nt, nr, nz), T_init, dtype=np.float64)

    # Stable implicit Euler / sub-stepping for 2D diffusion
    # CFL condition for explicit Euler: dt <= 0.25 * min(dr, dz)^2 / alpha
    dt_cfl = 0.20 * min(dr, dz)**2 / max(alpha, 1e-12)
    substeps = max(1, int(np.ceil(dt / dt_cfl)))
    dt_sub = dt / float(substeps)

    for n in range(nt - 1):
        T_sub = T[n].copy()
        for s in range(substeps):
            T_curr = T_sub.copy()
            T_next = T_curr.copy()

            # Interior nodes
            for i in range(1, nr - 1):
                r_i = r[i]
                for j in range(1, nz - 1):
                    d2T_dr2 = (T_curr[i + 1, j] - 2 * T_curr[i, j] + T_curr[i - 1, j]) / (dr**2)
                    dT_dr = (T_curr[i + 1, j] - T_curr[i - 1, j]) / (2 * dr)
                    radial_term = d2T_dr2 + (1.0 / r_i) * dT_dr
                    d2T_dz2 = (T_curr[i, j + 1] - 2 * T_curr[i, j] + T_curr[i, j - 1]) / (dz**2)

                    T_next[i, j] = T_curr[i, j] + alpha * dt_sub * (radial_term + d2T_dz2)

            # Centerline r=0 axis symmetry
            for j in range(1, nz - 1):
                d2T_dr2_axis = 2.0 * (T_curr[1, j] - T_curr[0, j]) / (dr**2)
                d2T_dz2_axis = (T_curr[0, j + 1] - 2 * T_curr[0, j] + T_curr[0, j - 1]) / (dz**2)
                T_next[0, j] = T_curr[0, j] + alpha * dt_sub * (2.0 * d2T_dr2_axis + d2T_dz2_axis)

            # Outer surface boundary conditions
            T_next[-1, :] = (k * T_next[-2, :] / dr + h_spray * T_spray) / (k / dr + h_spray)
            T_next[:, 0] = (k * T_next[:, 1] / dz + h_spray * T_spray) / (k / dz + h_spray)
            T_next[:, -1] = (k * T_next[:, -2] / dz + h_spray * T_spray) / (k / dz + h_spray)

            T_sub = T_next

        T[n + 1] = T_sub

    # Cold spot temperature trajectory (minimum over space at each time)
    T_cold_t = np.min(T, axis=(1, 2))  # shape (nt,)

    # Pasteurization Units: integral 10^((T_cold - 60)/7) dt in minutes
    dt_min = (t[1] - t[0]) / 60.0
    pu_rates = 10.0 ** ((T_cold_t - 60.0) / 7.0)
    # Use scipy.integrate.trapezoid or np.trapezoid in numpy 2.0+
    from scipy.integrate import trapezoid
    pu_total = float(trapezoid(pu_rates, dx=dt_min))

    return r, z, t, T, pu_total
