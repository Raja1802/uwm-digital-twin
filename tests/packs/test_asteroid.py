from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.packs.asteroid_sampler.pack import AsteroidPack, GranularOracle


def test_asteroid_pack_integrity():
    pack = AsteroidPack()
    spec = pack.state_spec

    state0 = spec.make_initial_state()
    assert spec.validate_state(state0)

    # Dynamics step
    action = jnp.zeros(spec.act_dim)
    params = {"grav_mu": 4.9}
    next_st = pack.dynamics(state0, action, params, t=0.0)
    assert not jnp.any(jnp.isnan(next_st.position))

    # Scenario sampler
    key = jax.random.PRNGKey(0)
    scenarios = pack.scenario_sampler(key, n=10)
    assert len(scenarios) == 10
    for s in scenarios:
        assert 3.5 <= s["grav_mu"] <= 6.5
        assert s["cohesion"] >= 0.0

    # Granular oracle evaluation
    d_vec = jnp.zeros(pack.design_space.dim)
    oracle_res = pack.oracle(d_vec, scenarios[0], key)
    assert "collected_mass_g" in oracle_res
    assert "peak_force_N" in oracle_res
    assert oracle_res["collected_mass_g"] >= 0.0


def test_asteroid_state_spec():
    pack = AsteroidPack()
    spec = pack.state_spec
    state0 = spec.make_initial_state()
    assert spec.validate_state(state0)
    assert spec.state_dim > 0
    assert spec.obs_dim > 0
    assert spec.act_dim == 6


def test_sampler_no_nan():
    pack = AsteroidPack()
    key = jax.random.PRNGKey(42)
    scenarios = pack.scenario_sampler(key, n=100)
    assert len(scenarios) == 100
    for sc in scenarios:
        for k, v in sc.items():
            assert not jnp.isnan(v), f"NaN detected in scenario parameter {k}"


def test_oracle_vs_surrogate_gap():
    pack = AsteroidPack()
    key = jax.random.PRNGKey(99)
    scenario = pack.scenario_sampler(key, n=1)[0]
    design = jnp.array([0.30, 4.0, 50.0, 10000.0, 100.0, 0.005, 0.05])
    oracle_res = pack.oracle(design, scenario, key)
    gap = pack.oracle_gap(design, scenario, key)
    assert jnp.isfinite(gap)
    assert gap >= 0.0


def test_no_mass_leakage():
    pack = AsteroidPack()
    key = jax.random.PRNGKey(101)
    scenario = pack.scenario_sampler(key, n=1)[0]
    design = jnp.array([0.35, 5.0, 60.0, 12000.0, 120.0, 0.006, 0.05])
    oracle_res = pack.oracle(design, scenario, key)
    collected_mass = oracle_res["collected_mass_g"]
    # Total particle mass in GranularOracle bed (2000 particles with 6mm radius and 2200 kg/m^3 density)
    m_particle = (4.0 / 3.0) * 3.1415926535 * (pack._oracle_sim.particle_radius**3) * pack._oracle_sim.particle_density
    max_bed_mass_g = pack._oracle_sim.n_particles * m_particle * 1000.0
    assert collected_mass <= max_bed_mass_g + 1e-4, f"Mass leakage detected: {collected_mass} > {max_bed_mass_g}g"
