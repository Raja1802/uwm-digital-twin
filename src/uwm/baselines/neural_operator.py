"""UWM v3 Baselines: Lightweight Fourier Neural Operator (FNO).

Implements a 1D/2D Spectral Fourier Neural Operator in JAX/Equinox as a baseline
for spatio-temporal continuous thermal field prediction.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


class SpectralConv1d(eqx.Module):
    """1D Fourier Spectral Convolution Layer."""
    modes: int = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    out_channels: int = eqx.field(static=True)
    weights_real: Float[Array, "in_channels out_channels modes"]
    weights_imag: Float[Array, "in_channels out_channels modes"]

    def __init__(self, in_channels: int, out_channels: int, modes: int, *, key: jax.Array) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        k1, k2 = jax.random.split(key)
        scale = 1.0 / (in_channels * out_channels)
        self.weights_real = jax.random.uniform(k1, (in_channels, out_channels, modes), minval=-scale, maxval=scale)
        self.weights_imag = jax.random.uniform(k2, (in_channels, out_channels, modes), minval=-scale, maxval=scale)

    def __call__(self, x: Float[Array, "channels length"]) -> Float[Array, "out_channels length"]:
        length = x.shape[1]
        x_ft = jnp.fft.rfft(x, axis=1)

        # Complex weights
        w = self.weights_real + 1j * self.weights_imag  # [C_in, C_out, modes]

        # Truncate to lower Fourier modes
        m = min(self.modes, x_ft.shape[1])
        x_modes = x_ft[:, :m]  # [C_in, m]

        # Mode multiplication: out[c_out, k] = sum_c_in x[c_in, k] * w[c_in, c_out, k]
        out_ft = jnp.zeros((self.out_channels, x_ft.shape[1]), dtype=jnp.complex64)
        prod = jnp.einsum("im,iom->om", x_modes, w[:, :, :m])
        out_ft = out_ft.at[:, :m].set(prod)

        # Inverse FFT back to spatial domain
        out = jnp.fft.irfft(out_ft, n=length, axis=1)
        return out


class FourierNeuralOperator1D(eqx.Module):
    """Lightweight 1D FNO for transient 1D heat profiles and continuous field surrogates."""
    lifting: eqx.nn.Linear
    spectral_layers: list[SpectralConv1d]
    bypasses: list[eqx.nn.Linear]
    projection: eqx.nn.Linear
    hidden_channels: int = eqx.field(static=True)

    def __init__(
        self,
        in_dim: int = 2,
        out_dim: int = 1,
        hidden_channels: int = 32,
        modes: int = 8,
        n_layers: int = 3,
        *,
        key: jax.Array,
    ) -> None:
        self.hidden_channels = hidden_channels
        keys = jax.random.split(key, n_layers * 2 + 2)

        self.lifting = eqx.nn.Linear(in_dim, hidden_channels, key=keys[0])

        spectral_list = []
        bypass_list = []
        for i in range(n_layers):
            s_key = keys[1 + i * 2]
            b_key = keys[2 + i * 2]
            spectral_list.append(SpectralConv1d(hidden_channels, hidden_channels, modes, key=s_key))
            bypass_list.append(eqx.nn.Linear(hidden_channels, hidden_channels, key=b_key))

        self.spectral_layers = spectral_list
        self.bypasses = bypass_list
        self.projection = eqx.nn.Linear(hidden_channels, out_dim, key=keys[-1])

    def __call__(self, grid_x: Float[Array, "length in_dim"]) -> Float[Array, "length out_dim"]:
        # grid_x: [L, in_dim] -> lift to [L, hidden_channels]
        h = jax.vmap(self.lifting)(grid_x)  # [L, C]

        for s_layer, b_layer in zip(self.spectral_layers, self.bypasses):
            # Spectral conv expects [C, L]
            h_trans = jnp.swapaxes(h, 0, 1)  # [C, L]
            s_out = jnp.swapaxes(s_layer(h_trans), 0, 1)  # [L, C]
            b_out = jax.vmap(b_layer)(h)  # [L, C]
            h = jax.nn.gelu(s_out + b_out)

        out = jax.vmap(self.projection)(h)
        return out
