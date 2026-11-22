"""UWM v3 PINN Neural Network Architectures.

Modified MLP architectures with Fourier Feature embeddings, residual skip connections,
and ensemble wrappers for physics-guided thermal modeling.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class FourierFeatureEmbedding(eqx.Module):
    """Random Fourier Feature projection layer: gamma(v) = [cos(2*pi*B*v), sin(2*pi*B*v)]."""

    B: Float[Array, "num_features in_dim"]

    def __init__(
        self,
        in_dim: int,
        num_features: int,
        scale: float = 1.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.B = jax.random.normal(key, (num_features, in_dim)) * scale

    def __call__(self, x: Float[Array, "in_dim"]) -> Float[Array, "out_dim"]:
        proj = 2.0 * jnp.pi * (self.B @ x)
        return jnp.concatenate([jnp.cos(proj), jnp.sin(proj)], axis=-1)


class ThermalPINNNetwork(eqx.Module):
    """Physics-Informed Neural Network with Fourier embedding and residual MLP blocks."""

    fourier: FourierFeatureEmbedding | None
    in_proj: eqx.nn.Linear
    layers: list[eqx.nn.Linear]
    out_proj: eqx.nn.Linear
    in_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)
    use_fourier: bool = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 1,
        hidden_dim: int = 64,
        depth: int = 4,
        use_fourier: bool = True,
        fourier_features: int = 32,
        fourier_scale: float = 2.0,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_fourier = use_fourier

        k_fourier, k_in, k_out, *k_layers = jax.random.split(key, depth + 3)

        if use_fourier:
            self.fourier = FourierFeatureEmbedding(
                in_dim, fourier_features, scale=fourier_scale, key=k_fourier
            )
            first_dim = fourier_features * 2
        else:
            self.fourier = None
            first_dim = in_dim

        self.in_proj = eqx.nn.Linear(first_dim, hidden_dim, key=k_in)
        self.layers = [
            eqx.nn.Linear(hidden_dim, hidden_dim, key=k_layers[i]) for i in range(depth)
        ]
        self.out_proj = eqx.nn.Linear(hidden_dim, out_dim, key=k_out)

    def __call__(self, x: Float[Array, "in_dim"]) -> Float[Array, "out_dim"]:
        if self.use_fourier and self.fourier is not None:
            h = self.fourier(x)
        else:
            h = x

        h = jax.nn.tanh(self.in_proj(h))
        for layer in self.layers:
            # Residual connection
            h_new = jax.nn.tanh(layer(h))
            h = h + h_new

        return self.out_proj(h)


class DeepEnsemblePINN(eqx.Module):
    """Ensemble of PINN networks for conformal prediction and epistemic uncertainty quantification."""

    models: list[ThermalPINNNetwork]
    n_members: int = eqx.field(static=True)

    def __init__(
        self,
        n_members: int,
        in_dim: int,
        out_dim: int = 1,
        hidden_dim: int = 64,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.n_members = n_members
        keys = jax.random.split(key, n_members)
        self.models = [
            ThermalPINNNetwork(in_dim, out_dim, hidden_dim, depth, key=keys[i])
            for i in range(n_members)
        ]

    def predict_mean_std(
        self,
        x: Float[Array, "in_dim"],
    ) -> tuple[Float[Array, "out_dim"], Float[Array, "out_dim"]]:
        """Return ensemble mean prediction and standard deviation."""
        preds = jnp.stack([m(x) for m in self.models], axis=0)  # (N_members, out_dim)
        mean = jnp.mean(preds, axis=0)
        std = jnp.std(preds, axis=0)
        return mean, std
