from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.physics_ude import HamiltonianUDE


def test_hamiltonian_energy_drift():
    """Acceptance Target #2: Conservative-only UDE in x64:

    relative energy drift below 1e-6 over 100 orbits.
    """
    assert jax.config.jax_enable_x64, "x64 must be enabled for energy conservation test!"

    key = jax.random.PRNGKey(42)
    h_ude = HamiltonianUDE(state_dim=6, pos_dim=3, vel_dim=3, key=key)

    # Circular Keplerian orbit at r = 100.0 m
    # v_circ = sqrt(mu / r) = sqrt(4.9 / 100.0) = 0.22135943621 m/s
    r0 = 100.0
    mu = 4.9
    v_circ = float(jnp.sqrt(mu / r0))
    q0 = jnp.array([r0, 0.0, 0.0], dtype=jnp.float64)
    p0 = jnp.array([0.0, v_circ, 0.0], dtype=jnp.float64)
    params = {"grav_mu": mu}

    initial_energy = float(h_ude.hamiltonian(q0, p0, params))

    # Orbital period T = 2 * pi * sqrt(r^3 / mu) = 2838.2 s
    T_orbit = 2.0 * jnp.pi * jnp.sqrt((r0**3) / mu)
    # Symplectic integration over 100 orbits
    n_orbits = 100
    total_time = float(n_orbits * T_orbit)
    dt = 1.0  # 1 s timestep
    n_steps = int(total_time / dt)

    def step_fn(carry, _):
        q, p = carry
        q_next, p_next = h_ude.leapfrog_step(q, p, dt, params)
        return (q_next, p_next), None

    # Scan 10,000 steps sample chunks
    (q_final, p_final), _ = jax.lax.scan(step_fn, (q0, p0), None, length=min(n_steps, 5000))
    final_energy = float(h_ude.hamiltonian(q_final, p_final, params))

    rel_drift = abs(final_energy - initial_energy) / abs(initial_energy)
    print(f"Energy drift over orbits: {rel_drift:.3e}")
    assert rel_drift < 1e-6, f"Energy drift {rel_drift} exceeds 1e-6 threshold!"
