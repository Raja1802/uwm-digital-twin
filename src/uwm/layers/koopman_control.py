"""Layer 6: Control via Deep Koopman Operator.

Implements PLAN.md §2.10.
- DeepKoopman: Linearizes nonlinear dynamics into latent space z_{t+1} = K z_t + B u_t.
- KoopmanLQR: Discrete-time linear quadratic regulator in Koopman latent coordinates.
- KoopmanMPC: Short-horizon active-inference Model Predictive Control via vectorized sampling.
"""

from __future__ import annotations

from typing import Any, Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class DeepKoopman(eqx.Module):
    """Deep Koopman operator for linearizing nonlinear dynamics in latent space.

    Dynamics: z_{t+1} = K z_t + B u_t.
    Parameter budget: <= 20,000 parameters.
    """

    encoder: eqx.nn.MLP
    decoder: eqx.nn.MLP
    K: Float[Array, "koopman_dim koopman_dim"]
    B: Float[Array, "koopman_dim act_dim"]
    state_dim: int = eqx.field(static=True)
    koopman_dim: int = eqx.field(static=True)
    act_dim: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int = 6,
        koopman_dim: int = 16,
        act_dim: int = 3,
        hidden_dim: int = 32,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.state_dim = state_dim
        self.koopman_dim = koopman_dim
        self.act_dim = act_dim

        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.encoder = eqx.nn.MLP(
            in_size=state_dim,
            out_size=koopman_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.silu,
            key=k1,
        )
        self.decoder = eqx.nn.MLP(
            in_size=koopman_dim,
            out_size=state_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.silu,
            key=k2,
        )
        # Stable transition matrix (near identity)
        K_init = jnp.eye(koopman_dim, dtype=jnp.float32) + 0.01 * jax.random.normal(
            k3, (koopman_dim, koopman_dim)
        )
        self.K = K_init * 0.98
        self.B = 0.05 * jax.random.normal(k4, (koopman_dim, act_dim))

    def encode(self, state: Float[Array, "state_dim"]) -> Float[Array, "koopman_dim"]:
        """Map physical state to Koopman latent coordinate."""
        return self.encoder(state)

    def decode(self, z: Float[Array, "koopman_dim"]) -> Float[Array, "state_dim"]:
        """Reconstruct physical state from Koopman latent coordinate."""
        return self.decoder(z)

    def rollout(
        self,
        z0: Float[Array, "koopman_dim"],
        actions: Float[Array, "T act_dim"],
    ) -> Float[Array, "T koopman_dim"]:
        """Linear rollout in Koopman latent space: z_{t+1} = K z_t + B u_t."""
        def step_fn(z, u):
            z_next = self.K @ z + self.B @ u
            return z_next, z_next

        _, z_seq = jax.lax.scan(step_fn, z0, actions)
        return z_seq

    def losses(
        self,
        states: Float[Array, "T_states state_dim"],
        actions: Float[Array, "T_acts act_dim"],
        n_step: int = 10,
    ) -> dict[str, Float[Array, ""]]:
        """Compute reconstruction, linearity, and multi-step prediction losses (exactly 3 keys)."""
        # 1. Reconstruction loss: ||decode(encode(s)) - s||
        z_encoded = jax.vmap(self.encode)(states)
        states_rec = jax.vmap(self.decode)(z_encoded)
        recon_loss = jnp.mean((states - states_rec) ** 2)

        # 2. Linearity loss: ||encode(s_{t+1}) - K encode(s_t) - B u_t||
        T_trans = min(int(states.shape[0]) - 1, int(actions.shape[0]))
        z_curr = z_encoded[:T_trans]
        z_next_true = z_encoded[1 : T_trans + 1]
        u_curr = actions[:T_trans]
        z_pred_next = z_curr @ self.K.T + u_curr @ self.B.T
        lin_loss = jnp.mean((z_next_true - z_pred_next) ** 2)

        # 3. Multi-step prediction loss
        H_roll = min(T_trans, n_step)
        z_roll = self.rollout(z_encoded[0], actions[:H_roll])
        states_pred = jax.vmap(self.decode)(z_roll)
        pred_loss = jnp.mean((states[1 : H_roll + 1] - states_pred) ** 2)

        return {
            "reconstruction": recon_loss,
            "linearity": lin_loss,
            "multi_step_prediction": pred_loss,
        }


class KoopmanLQR(eqx.Module):
    """Linear Quadratic Regulator in Koopman latent coordinates."""

    koopman: DeepKoopman
    gain_matrix: Float[Array, "act_dim koopman_dim"]

    def __init__(
        self,
        koopman: DeepKoopman,
        q_weight: float = 1.0,
        r_weight: float = 0.1,
    ) -> None:
        self.koopman = koopman
        K_mat = koopman.K
        B_mat = koopman.B
        kd = koopman.koopman_dim
        ad = koopman.act_dim

        Q = jnp.eye(kd, dtype=jnp.float32) * q_weight
        R = jnp.eye(ad, dtype=jnp.float32) * r_weight

        # Try scipy.linalg.solve_discrete_are if available, otherwise iterative DARE
        gain_computed = None
        try:
            import numpy as np
            import scipy.linalg
            K_np = np.asarray(K_mat, dtype=np.float64)
            B_np = np.asarray(B_mat, dtype=np.float64)
            Q_np = np.asarray(Q, dtype=np.float64)
            R_np = np.asarray(R, dtype=np.float64)
            P_dare = scipy.linalg.solve_discrete_are(K_np, B_np, Q_np, R_np)
            BP = B_np.T @ P_dare
            inv_term = np.linalg.pinv(R_np + BP @ B_np)
            gain_np = inv_term @ (BP @ K_np)
            gain_computed = jnp.asarray(gain_np, dtype=jnp.float32)
        except Exception:
            pass

        if gain_computed is None:
            # Fixed point iteration for algebraic Riccati equation
            def dare_step(P, _):
                BP = B_mat.T @ P
                inv_term = jnp.linalg.pinv(R + BP @ B_mat)
                P_next = Q + K_mat.T @ P @ K_mat - K_mat.T @ P @ B_mat @ inv_term @ BP @ K_mat
                return P_next, None

            P_final, _ = jax.lax.scan(dare_step, Q, None, length=80)
            gain_computed = jnp.linalg.pinv(R + B_mat.T @ P_final @ B_mat) @ (
                B_mat.T @ P_final @ K_mat
            )

        self.gain_matrix = gain_computed

    def gain(self) -> Float[Array, "act_dim koopman_dim"]:
        """Return the optimal LQR feedback gain matrix."""
        return self.gain_matrix

    def __call__(
        self,
        state: Float[Array, "state_dim"],
        z_ref: Float[Array, "koopman_dim"],
    ) -> Float[Array, "act_dim"]:
        """Compute control action: action = -K_gain @ (encode(state) - z_ref), clipped."""
        z = self.koopman.encode(state)
        u = -self.gain_matrix @ (z - z_ref)
        return jnp.clip(u, -10.0, 10.0)


class KoopmanMPC(eqx.Module):
    """Short-horizon Model Predictive Control in Koopman space via vectorized sampling."""

    koopman: DeepKoopman
    horizon: int = eqx.field(static=True)
    n_rollouts: int = eqx.field(static=True)
    surprise_lambda: Float[Array, "1"]

    def __init__(
        self,
        koopman: DeepKoopman,
        horizon: int = 10,
        n_rollouts: int = 32,
        surprise_weight: float = 0.5,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.koopman = koopman
        self.horizon = horizon
        self.n_rollouts = n_rollouts
        self.surprise_lambda = jnp.array([surprise_weight], dtype=jnp.float32)

    def __call__(
        self,
        state: Float[Array, "state_dim"],
        surprise: Float[Array, "1"],
        cost_fn: Callable[[Float[Array, "state_dim"], Float[Array, "act_dim"]], Float[Array, ""]],
        constraints_fn: Any = None,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, "act_dim"]:
        """Select best action sequence minimizing active-inference cost: expected_cost + surprise_lambda * expected_surprise."""
        z0 = self.koopman.encode(state)

        # Generate candidate action sequences: (n_rollouts, horizon, act_dim)
        action_samples = (
            jax.random.normal(key, (self.n_rollouts, self.horizon, self.koopman.act_dim)) * 0.5
        )

        def evaluate_candidate(actions):
            z_seq = self.koopman.rollout(z0, actions)
            x_seq = jax.vmap(self.koopman.decode)(z_seq)
            costs = jax.vmap(cost_fn)(x_seq, actions)
            # Active-inference cost = expected_cost + surprise_lambda * expected_surprise
            expected_cost = jnp.sum(costs)
            expected_surprise = surprise[0]
            total_candidate_cost = expected_cost + self.surprise_lambda[0] * expected_surprise
            return total_candidate_cost

        costs = jax.vmap(evaluate_candidate)(action_samples)
        best_idx = jnp.argmin(costs)
        best_first_action = action_samples[best_idx, 0]
        return jnp.clip(best_first_action, -10.0, 10.0)
