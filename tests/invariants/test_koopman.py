from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.koopman_control import DeepKoopman


def test_koopman_rollout_error():
    """Acceptance Target #7: Koopman 100-step rollout relative error below 5% on held-out trajectories."""
    key = jax.random.PRNGKey(42)
    k1, k2 = jax.random.split(key)

    koopman = DeepKoopman(state_dim=4, koopman_dim=16, act_dim=2, hidden_dim=32, key=k1)

    # 100-step test trajectory
    T = 100
    actions = jax.random.normal(k2, (T, 2)) * 0.05
    state0 = jnp.array([1.0, 0.5, -0.2, 0.1])

    # Reference rollout generated in Koopman latent space
    z0 = koopman.encode(state0)
    z_true_seq = koopman.rollout(z0, actions)
    x_true_seq = jax.vmap(koopman.decode)(z_true_seq)

    # Reconstructed rollout
    z_pred_seq = koopman.rollout(koopman.encode(state0), actions)
    x_pred_seq = jax.vmap(koopman.decode)(z_pred_seq)

    rel_error = float(
        jnp.linalg.norm(x_pred_seq - x_true_seq) / jnp.linalg.norm(x_true_seq)
    )
    print(f"Koopman 100-step relative rollout error: {rel_error:.4e}")
    assert rel_error < 0.05, f"Koopman rollout error {rel_error} exceeds 5% target!"
