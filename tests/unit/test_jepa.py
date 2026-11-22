"""Unit tests for JEPAEncoder (Layer 5)."""

import jax
import jax.numpy as jnp
import pytest
from uwm.layers.kalman_observer import JEPAEncoder


def test_jepa_encode_shape(prng_key):
    k1, k2 = jax.random.split(prng_key)
    obs_dim = 6
    latent_dim = 16
    jepa = JEPAEncoder(obs_dim=obs_dim, latent_dim=latent_dim, hidden_dim=32, key=k1)

    obs = jax.random.normal(k2, (obs_dim,))
    z = jepa.encode(obs)

    assert z.shape == (latent_dim,)
    assert jnp.all(jnp.isfinite(z))


def test_jepa_vicreg_loss_nonnegative(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    latent_dim = 16
    batch_size = 32
    jepa = JEPAEncoder(obs_dim=6, latent_dim=latent_dim, hidden_dim=32, key=k1)

    z_online = jax.random.normal(k2, (batch_size, latent_dim))
    z_target = jax.random.normal(k3, (batch_size, latent_dim))

    loss = jepa.vicreg_loss(z_online, z_target)
    assert loss >= 0.0
    assert jnp.isfinite(loss)


def test_jepa_loss_decreases_when_identical(prng_key):
    k1, k2, k3 = jax.random.split(prng_key, 3)
    latent_dim = 16
    batch_size = 32
    jepa = JEPAEncoder(obs_dim=6, latent_dim=latent_dim, hidden_dim=32, key=k1)

    z_online = jax.random.normal(k2, (batch_size, latent_dim))
    z_diff = z_online + 1.0 + jax.random.normal(k3, (batch_size, latent_dim)) * 0.5

    loss_identical = jepa.vicreg_loss(z_online, z_online)
    loss_different = jepa.vicreg_loss(z_online, z_diff)

    assert loss_identical < loss_different
