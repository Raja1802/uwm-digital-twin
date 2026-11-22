from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from uwm.engine.world_twin import WorldTwin, counterfactual_rollout, fault_inject, shadow_mode, system_tick
from uwm.packs.asteroid_sampler.pack import AsteroidPack


def test_world_twin_system_tick_and_shadow():
    pack = AsteroidPack()
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k_st = jax.random.split(key, 4)

    twin = WorldTwin(pack, key=k1)
    state = pack.state_spec.make_initial_state(k_st)

    # Verify runtime stack parameter budget (<= 100,000)
    total_params = twin.count_parameters()
    print(f"Total WorldTwin runtime parameters: {total_params}")
    assert total_params <= 100000, f"WorldTwin parameters {total_params} exceeds 100k budget!"

    # 1. Single system tick
    sensor = state.position + 0.1
    next_st, action, surprise, diag = system_tick(
        twin, state, raw_event=None, noisy_sensor=sensor, dt=0.01, key=k2
    )

    assert not jnp.any(jnp.isnan(next_st.position))
    assert action.shape == (pack.state_spec.act_dim,)
    assert float(surprise[0]) >= 0.0
    assert "surprise" in diag

    # 2. Shadow mode execution
    telemetry_stream = [
        (0.1, "[0.1] pos_x=0.0[m], pos_y=0.0[m], pos_z=299.9[m]"),
        (0.2, "[0.2] pos_x=0.0[m], pos_y=0.0[m], pos_z=299.8[m]"),
    ]
    history = shadow_mode(twin, state, telemetry_stream, key=k3)
    assert len(history) == 2
    assert history[0][0].mode == 0  # shadow mode flag


def test_world_twin_counterfactual_and_fault():
    pack = AsteroidPack()
    key = jax.random.PRNGKey(1)
    k1, k2, k_st = jax.random.split(key, 3)

    twin = WorldTwin(pack, key=k1)
    state = pack.state_spec.make_initial_state(k_st)

    # Counterfactual rollout
    actions = jnp.zeros((10, pack.state_spec.act_dim), dtype=jnp.float32)
    rollout = counterfactual_rollout(twin, state, actions, dt=0.01, key=k2)
    assert rollout.shape == (10, 6)

    # Fault injection
    faulted = fault_inject(twin, state, {"material_props": [1e6, 5.0, 0.95]})
    assert pytest.approx(float(faulted.material_props[2]), abs=1e-5) == 0.95
