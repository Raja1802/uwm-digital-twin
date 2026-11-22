"""Unit tests for EpisodicStore (Layer 7)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.hierarchical_memory import EpisodicStore


def test_episodic_write_retrieve_roundtrip(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    state_dim = 6
    act_dim = 3
    capacity = 10
    store = EpisodicStore(capacity=capacity, state_dim=state_dim, act_dim=act_dim)

    state = jax.random.normal(k1, (state_dim,))
    shock = jnp.array([0.5])
    action = jax.random.normal(k2, (act_dim,))
    outcome = jnp.array([-1.2])

    store = store.write(state, shock, action, outcome)
    assert store.write_ptr == 1
    assert jnp.allclose(store.states[0], state)
    assert jnp.allclose(store.shocks[0], shock)
    assert jnp.allclose(store.actions[0], action)
    assert jnp.allclose(store.outcomes[0], outcome)


def test_episodic_retrieve_top_k(prng_key):
    k1, k2 = jax.random.split(prng_key)
    state_dim = 4
    act_dim = 2
    capacity = 20
    store = EpisodicStore(capacity=capacity, state_dim=state_dim, act_dim=act_dim)

    # Insert 15 items
    target_state = jnp.array([1.0, 0.0, 0.0, 0.0])
    store = store.write(target_state, 0.1, jnp.zeros(act_dim), 1.0)

    for i in range(1, 15):
        s = jax.random.normal(jax.random.fold_in(k1, i), (state_dim,))
        store = store.write(s, 0.0, jnp.zeros(act_dim), 0.0)

    top_states, top_scores = store.retrieve_top_k(target_state, k=3)
    assert top_states.shape == (3, state_dim)
    assert top_scores.shape == (3,)
    # Target state should be the top match with similarity close to 1.0
    assert jnp.allclose(top_states[0], target_state, atol=1e-5)
    assert jnp.isclose(top_scores[0], 1.0, atol=1e-5)


def test_episodic_circular_overwrite(prng_key):
    state_dim = 4
    act_dim = 2
    capacity = 5
    store = EpisodicStore(capacity=capacity, state_dim=state_dim, act_dim=act_dim)

    # Write 8 items (capacity=5, so 3 items overwrite)
    for i in range(8):
        s = jnp.ones(state_dim) * i
        store = store.write(s, float(i), jnp.zeros(act_dim), float(i))

    assert store.write_ptr == 8
    # Slot 0 should have item 5, Slot 1 has item 6, Slot 2 has item 7
    assert jnp.allclose(store.states[0], jnp.ones(state_dim) * 5)
    assert jnp.allclose(store.states[1], jnp.ones(state_dim) * 6)
    assert jnp.allclose(store.states[2], jnp.ones(state_dim) * 7)
    # Slot 3 has item 3, Slot 4 has item 4
    assert jnp.allclose(store.states[3], jnp.ones(state_dim) * 3)
    assert jnp.allclose(store.states[4], jnp.ones(state_dim) * 4)
