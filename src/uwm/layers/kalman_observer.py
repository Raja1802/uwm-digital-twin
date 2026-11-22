"""Layer 5: Perception and Assimilation.

Implements PLAN.md §2.9.
- JEPAEncoder: Latent predictive encoder with VICReg regularization (variance + covariance + invariance).
- DifferentiableEKF: Differentiable Extended Kalman Filter with dropout handling and NIS surprise.
- EnsembleEKF: Ensemble Kalman Filter vectorizing over ensemble members.
"""

from __future__ import annotations

from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class JEPAEncoder(eqx.Module):
    """JEPA-style latent predictive encoder with VICReg regularization.

    Parameter budget: <= 15,000 parameters.
    """

    encoder: eqx.nn.MLP
    predictor: eqx.nn.MLP
    obs_dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)

    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 16,
        hidden_dim: int = 48,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        k1, k2 = jax.random.split(key)
        self.encoder = eqx.nn.MLP(
            in_size=obs_dim,
            out_size=latent_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.gelu,
            key=k1,
        )
        self.predictor = eqx.nn.MLP(
            in_size=latent_dim,
            out_size=latent_dim,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.gelu,
            key=k2,
        )

    def encode(self, obs: Float[Array, "obs_dim"]) -> Float[Array, "latent_dim"]:
        """Map raw observation to latent embedding."""
        return self.encoder(obs)

    def predict(self, z_t: Float[Array, "latent_dim"]) -> Float[Array, "latent_dim"]:
        """Predict next latent state."""
        return self.predictor(z_t)

    def vicreg_loss(
        self,
        z_online: Float[Array, "B latent_dim"],
        z_target: Float[Array, "B latent_dim"],
        *,
        gamma: float = 1.0,
        lambda_inv: float = 1.0,
        lambda_var: float = 25.0,
        lambda_cov: float = 1.0,
    ) -> Float[Array, ""]:
        """VICReg loss: Invariance + Variance + Covariance. No reconstruction.

        var loss = mean(max(0, gamma - std(z)))
        cov loss = off-diagonal cov entries
        inv loss = mean((z_online - z_target)**2)
        """
        # 1. Invariance (MSE)
        sim_loss = jnp.mean((z_online - z_target) ** 2)

        # 2. Variance (prevent collapse)
        std_online = jnp.sqrt(jnp.var(z_online, axis=0) + 1e-4)
        std_loss = jnp.mean(jax.nn.relu(gamma - std_online))

        # 3. Covariance (decorrelate dimensions)
        B = z_online.shape[0]
        z_centered = z_online - jnp.mean(z_online, axis=0, keepdims=True)
        cov = (z_centered.T @ z_centered) / jnp.maximum(1, B - 1)
        # Off-diagonal penalty
        off_diag = cov - jnp.diag(jnp.diag(cov))
        cov_loss = jnp.sum(off_diag**2) / self.latent_dim

        return lambda_inv * sim_loss + lambda_var * std_loss + lambda_cov * cov_loss


class DifferentiableEKF(eqx.Module):
    """Differentiable Extended Kalman Filter (EKF).

    Handles sensor dropouts, outputs surprise metric = normalized innovation squared.
    predict(): μ_pred = F μ, P_pred = F P Fᵀ + Q.
    update(): innovation = obs - H μ_pred; S = H P Hᵀ + R; K = P Hᵀ S⁻¹;
              μ_new = μ_pred + K*innov; P_new = (I-KH)P.
              NIS = innovᵀ S⁻¹ innov (normalized).
              Handle obs_valid=False: skip update, return NIS=0.
    """

    Q: Float[Array, "state_dim state_dim"]  # process noise covariance
    R: Float[Array, "obs_dim obs_dim"]  # measurement noise covariance
    state_dim: int = eqx.field(static=True)
    obs_dim: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        q_init: float = 1e-4,
        r_init: float = 1e-2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.Q = jnp.eye(state_dim, dtype=jnp.float32) * q_init
        self.R = jnp.eye(obs_dim, dtype=jnp.float32) * r_init

    def predict(
        self,
        mean: Float[Array, "state_dim"],
        cov: Float[Array, "state_dim state_dim"],
        F_jac: Float[Array, "state_dim state_dim"],
    ) -> tuple[Float[Array, "state_dim"], Float[Array, "state_dim state_dim"]]:
        """Kalman prediction / time update step: μ_pred = F μ, P_pred = F P Fᵀ + Q."""
        pred_mean = F_jac @ mean
        pred_cov = F_jac @ cov @ F_jac.T + self.Q
        return pred_mean, pred_cov

    def update(
        self,
        mean: Float[Array, "state_dim"],
        cov: Float[Array, "state_dim state_dim"],
        obs: Float[Array, "obs_dim"],
        H: Float[Array, "obs_dim state_dim"],
        obs_valid: bool = True,
    ) -> tuple[
        Float[Array, "state_dim"],
        Float[Array, "state_dim state_dim"],
        Float[Array, "1"],
    ]:
        """Kalman measurement update with dropout handling and surprise output."""
        obs_cast = jnp.asarray(obs, dtype=mean.dtype)

        def _perform_update(_):
            innov = obs_cast - H @ mean
            S = H @ cov @ H.T + self.R
            S_inv = jnp.linalg.pinv(S)
            K = cov @ H.T @ S_inv

            new_mean = (mean + K @ innov).astype(mean.dtype)
            I_KH = jnp.eye(self.state_dim, dtype=cov.dtype) - K @ H
            new_cov = (I_KH @ cov @ I_KH.T + K @ self.R @ K.T).astype(cov.dtype)

            # Normalized innovation squared (NIS)
            nis = jnp.squeeze(innov.T @ S_inv @ innov)
            surprise = jnp.array([jnp.maximum(0.0, nis)], dtype=mean.dtype)
            return new_mean, new_cov, surprise

        def _skip_update(_):
            return mean, cov, jnp.array([0.0], dtype=mean.dtype)

        return jax.lax.cond(obs_valid, _perform_update, _skip_update, operand=None)


class EnsembleEKF(eqx.Module):
    """Ensemble Kalman Filter option vmapping DifferentiableEKF over n_members."""

    base_ekf: DifferentiableEKF
    n_members: int = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        n_members: int = 8,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.n_members = n_members
        self.base_ekf = DifferentiableEKF(state_dim, obs_dim, key=key)

    def __call__(
        self,
        means: Float[Array, "n_members state_dim"],
        covs: Float[Array, "n_members state_dim state_dim"],
        obs: Float[Array, "obs_dim"],
        H: Float[Array, "obs_dim state_dim"],
        F_jac: Float[Array, "state_dim state_dim"],
        obs_valid: bool = True,
    ) -> tuple[
        Float[Array, "state_dim"],
        Float[Array, "state_dim state_dim"],
        Float[Array, "1"],
    ]:
        """Update ensemble members and return ensemble mean, covariance, and surprise."""
        def update_member(m, c):
            p_mean, p_cov = self.base_ekf.predict(m, c, F_jac)
            return self.base_ekf.update(p_mean, p_cov, obs, H, obs_valid)

        updated_means, updated_covs, surprises = jax.vmap(update_member)(means, covs)

        ens_mean = jnp.mean(updated_means, axis=0)
        ens_cov = jnp.mean(updated_covs, axis=0)
        # Disagreement across members: std of member means
        disagreement = jnp.mean(jnp.std(updated_means, axis=0))
        total_surprise = jnp.mean(surprises) + disagreement

        return ens_mean, ens_cov, jnp.array([total_surprise], dtype=jnp.float32)


class UnscentedKalmanFilter(eqx.Module):
    """Unscented Kalman Filter (UKF) with deterministic Merwe scaled sigma points.

    Evaluates nonlinear transformations directly on 2*L + 1 sigma points without
    truncation or Jacobian approximations, preserving higher-order statistical moments.
    """

    Q: Float[Array, "state_dim state_dim"]
    R: Float[Array, "obs_dim obs_dim"]
    state_dim: int = eqx.field(static=True)
    obs_dim: int = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    beta: float = eqx.field(static=True)
    kappa: float = eqx.field(static=True)

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        alpha: float = 1e-3,
        beta: float = 2.0,
        kappa: float = 0.0,
        q_init: float = 1e-4,
        r_init: float = 1e-2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa
        self.Q = jnp.eye(state_dim, dtype=jnp.float32) * q_init
        self.R = jnp.eye(obs_dim, dtype=jnp.float32) * r_init

    def compute_sigma_points(
        self,
        mean: Float[Array, "state_dim"],
        cov: Float[Array, "state_dim state_dim"],
    ) -> tuple[Float[Array, "n_sigma state_dim"], Float[Array, "n_sigma"], Float[Array, "n_sigma"]]:
        """Generate Merwe scaled sigma points and weights."""
        L = self.state_dim
        lam = self.alpha**2 * (L + self.kappa) - L
        gamma = jnp.sqrt(L + lam)

        # Cholesky factorization of covariance with jitter for numerical stability
        jitter = jnp.eye(L) * 1e-6
        sqrt_cov = jnp.linalg.cholesky(cov + jitter)

        sigma_points = [mean]
        for i in range(L):
            col = sqrt_cov[:, i]
            sigma_points.append(mean + gamma * col)
            sigma_points.append(mean - gamma * col)

        sigmas = jnp.stack(sigma_points, axis=0)

        # Compute weights
        n_sig = 2 * L + 1
        w_m = jnp.full((n_sig,), 1.0 / (2.0 * (L + lam)), dtype=jnp.float32)
        w_c = jnp.full((n_sig,), 1.0 / (2.0 * (L + lam)), dtype=jnp.float32)

        w_m = w_m.at[0].set(lam / (L + lam))
        w_c = w_c.at[0].set(lam / (L + lam) + (1.0 - self.alpha**2 + self.beta))

        return sigmas, w_m, w_c

    def predict(
        self,
        mean: Float[Array, "state_dim"],
        cov: Float[Array, "state_dim state_dim"],
        dynamics_fn: Any,
    ) -> tuple[Float[Array, "state_dim"], Float[Array, "state_dim state_dim"]]:
        """Propagate sigma points through nonlinear dynamics function."""
        sigmas, w_m, w_c = self.compute_sigma_points(mean, cov)
        sigmas_f = jax.vmap(dynamics_fn)(sigmas)

        pred_mean = jnp.sum(w_m[:, None] * sigmas_f, axis=0)
        diff = sigmas_f - pred_mean[None, :]
        pred_cov = jnp.sum(w_c[:, None, None] * (diff[:, :, None] @ diff[:, None, :]), axis=0) + self.Q
        return pred_mean, pred_cov

    def update(
        self,
        pred_mean: Float[Array, "state_dim"],
        pred_cov: Float[Array, "state_dim state_dim"],
        obs: Float[Array, "obs_dim"],
        meas_fn: Any,
    ) -> tuple[Float[Array, "state_dim"], Float[Array, "state_dim state_dim"], Float[Array, "1"]]:
        """Assimilate observation with nonlinear measurement mapping."""
        sigmas, w_m, w_c = self.compute_sigma_points(pred_mean, pred_cov)
        sigmas_h = jax.vmap(meas_fn)(sigmas)

        pred_obs = jnp.sum(w_m[:, None] * sigmas_h, axis=0)
        diff_y = sigmas_h - pred_obs[None, :]
        P_yy = jnp.sum(w_c[:, None, None] * (diff_y[:, :, None] @ diff_y[:, None, :]), axis=0) + self.R

        diff_x = sigmas - pred_mean[None, :]
        P_xy = jnp.sum(w_c[:, None, None] * (diff_x[:, :, None] @ diff_y[:, None, :]), axis=0)

        K = P_xy @ jnp.linalg.pinv(P_yy)
        innov = obs - pred_obs
        updated_mean = pred_mean + K @ innov
        updated_cov = pred_cov - K @ P_yy @ K.T

        nis = innov @ jnp.linalg.pinv(P_yy) @ innov
        return updated_mean, updated_cov, jnp.array([nis], dtype=jnp.float32)
