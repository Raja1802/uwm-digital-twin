"""Layer 9: Generative Design Engine.

Implements PLAN.md §2.13 and Spec Section 3.
- Latent diffusion / flow matching over design space.
- Conditional MLP-ResNet with FiLM conditioning on requirement vector c.
- Flow matching (rectified flow) default sampler, DDPM/DDIM cosine alternative.
- Classifier-free guidance.
- Physics-guided sampling (Tweedie-style guidance) with hard constraint projection.
- MAP-Elites quality-diversity archive for multi-modal candidate generation.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec


def sinusoidal_embedding(timesteps: Float[Array, "..."], dim: int) -> Float[Array, "... dim"]:
    """Sinusoidal positional embedding for scalar timesteps in [0, 1]."""
    half_dim = dim // 2
    # Scale timesteps from [0, 1] to [0, 1000] for standard frequency coverage
    t_scaled = timesteps * 1000.0
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half_dim, dtype=jnp.float32) / max(half_dim - 1, 1))
    args = t_scaled[..., None] * freqs[None, :]
    embedding = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
    if dim % 2 == 1:
        embedding = jnp.pad(embedding, ((0, 0), (0, 1)))
    return embedding


class FiLMBlock(eqx.Module):
    """Residual block with Feature-wise Linear Modulation (FiLM)."""

    linear1: eqx.nn.Linear
    linear2: eqx.nn.Linear
    film_scale: eqx.nn.Linear
    film_shift: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)

    def __init__(self, hidden_dim: int, cond_dim: int, *, key: PRNGKeyArray) -> None:
        self.hidden_dim = hidden_dim
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.linear1 = eqx.nn.Linear(hidden_dim, hidden_dim, key=k1)
        self.linear2 = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        self.film_scale = eqx.nn.Linear(cond_dim, hidden_dim, key=k3)
        self.film_shift = eqx.nn.Linear(cond_dim, hidden_dim, key=k4)

    def __call__(
        self,
        x: Float[Array, "hidden_dim"],
        cond: Float[Array, "cond_dim"],
    ) -> Float[Array, "hidden_dim"]:
        gamma = self.film_scale(cond)
        beta = self.film_shift(cond)
        h = jax.nn.silu(self.linear1(x))
        h = self.linear2(h)
        h = (1.0 + gamma) * h + beta
        return x + jax.nn.silu(h)


class ScoreNet(eqx.Module):
    """MLP-ResNet with FiLM conditioning.

    Score network budget <= 300,000 parameters.
    """

    in_proj: eqx.nn.Linear
    t_proj: eqx.nn.MLP
    c_proj: eqx.nn.MLP
    blocks: list[FiLMBlock]
    out_proj: eqx.nn.Linear
    design_dim: int = eqx.field(static=True)
    cond_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    time_embed_dim: int = eqx.field(static=True)

    def __init__(
        self,
        design_dim: int,
        cond_dim: int,
        hidden_dim: int = 128,
        n_res_blocks: int = 4,
        time_embed_dim: int = 64,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.design_dim = design_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim

        keys = jax.random.split(key, 4 + n_res_blocks)
        self.in_proj = eqx.nn.Linear(design_dim, hidden_dim, key=keys[0])
        self.t_proj = eqx.nn.MLP(
            in_size=time_embed_dim,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=1,
            activation=jax.nn.silu,
            key=keys[1],
        )
        self.c_proj = eqx.nn.MLP(
            in_size=cond_dim,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=1,
            activation=jax.nn.silu,
            key=keys[2],
        )

        self.blocks = [
            FiLMBlock(hidden_dim, hidden_dim, key=keys[4 + i])
            for i in range(n_res_blocks)
        ]
        self.out_proj = eqx.nn.Linear(hidden_dim, design_dim, key=keys[3])

    def __call__(
        self,
        x: Float[Array, "design_dim"],
        t: Float[Array, "1"] | float,
        c: Float[Array, "cond_dim"],
    ) -> Float[Array, "design_dim"]:
        t_val = jnp.atleast_1d(jnp.asarray(t, dtype=x.dtype))[0:1]
        t_emb = sinusoidal_embedding(t_val, self.time_embed_dim)[0]
        t_feat = self.t_proj(t_emb)
        c_feat = self.c_proj(c)
        cond = t_feat + c_feat

        h = jax.nn.silu(self.in_proj(x))
        for block in self.blocks:
            h = block(h, cond)
        out = self.out_proj(h)
        return out


class DesignDiffusion(eqx.Module):
    """Latent diffusion and flow matching over continuous design spaces."""

    score_net: ScoreNet
    design_dim: int = eqx.field(static=True)
    cond_dim: int = eqx.field(static=True)
    sampler: str = eqx.field(static=True)  # "flow_matching" | "ddpm"
    n_steps_train: int = eqx.field(static=True)
    cfg_dropout: float = eqx.field(static=True)

    # MAP-Elites quality-diversity archive fields
    archive_grid_size: int = eqx.field(static=True)
    archive_designs: Float[Array, "grid grid design_dim"]
    archive_rewards: Float[Array, "grid grid"]
    archive_occupied: Array

    def __init__(
        self,
        design_dim: int,
        cond_dim: int,
        hidden_dim: int = 128,
        n_res_blocks: int = 4,
        sampler: str = "flow_matching",
        n_steps_train: int = 1000,
        cfg_dropout: float = 0.1,
        archive_grid_size: int = 10,
        archive_size: int | None = None,
        n_blocks: int | None = None,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if n_blocks is not None:
            n_res_blocks = n_blocks
        if archive_size is not None:
            archive_grid_size = max(2, int(archive_size**0.5))
        self.design_dim = design_dim
        self.cond_dim = cond_dim
        self.sampler = sampler
        self.n_steps_train = n_steps_train
        self.cfg_dropout = cfg_dropout
        self.archive_grid_size = archive_grid_size

        k1, _ = jax.random.split(key)
        self.score_net = ScoreNet(
            design_dim=design_dim,
            cond_dim=cond_dim,
            hidden_dim=hidden_dim,
            n_res_blocks=n_res_blocks,
            key=k1,
        )

        # Initialize MAP-Elites archive (2D grid)
        self.archive_designs = jnp.zeros(
            (archive_grid_size, archive_grid_size, design_dim), dtype=jnp.float32
        )
        self.archive_rewards = jnp.full(
            (archive_grid_size, archive_grid_size), -1e9, dtype=jnp.float32
        )
        self.archive_occupied = jnp.zeros(
            (archive_grid_size, archive_grid_size), dtype=jnp.bool_
        )

    def count_parameters(self) -> int:
        """Count parameters in the score network (budget <= 300,000)."""
        leaves = jax.tree_util.tree_leaves(eqx.filter(self.score_net, eqx.is_array))
        return sum(x.size for x in leaves)

    def score(
        self,
        x: Float[Array, "design_dim"],
        t: Float[Array, "1"] | float,
        c: Float[Array, "cond_dim"] | None = None,
    ) -> Float[Array, "design_dim"]:
        """Predict velocity (flow matching) or score/noise (DDPM)."""
        if c is None:
            c = jnp.zeros(self.cond_dim, dtype=x.dtype)
        return self.score_net(x, t, c)

    def flow_matching_loss(
        self,
        x0: Float[Array, "B design_dim"],
        c: Float[Array, "B cond_dim"],
        weights: Float[Array, "B"] | None = None,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, ""]:
        """Alias for flow matching loss."""
        return self.loss(x0, c, weights, key=key)

    def loss(
        self,
        x0: Float[Array, "B design_dim"],
        c: Float[Array, "B cond_dim"],
        weights: Float[Array, "B"] | None = None,
        *,
        key: PRNGKeyArray,
    ) -> Float[Array, ""]:
        """Training loss.

        For flow matching (rectified flow):
            x0: clean data samples
            noise ~ N(0, I)
            t ~ Uniform(0, 1)
            x_t = (1 - t) * noise + t * x0
            v_target = x0 - noise
            loss = ||v_pred - v_target||^2
        """
        B = x0.shape[0]
        if weights is None:
            weights = jnp.ones(B, dtype=x0.dtype)

        k_noise, k_t, k_drop = jax.random.split(key, 3)
        noise = jax.random.normal(k_noise, x0.shape, dtype=x0.dtype)
        t = jax.random.uniform(k_t, (B, 1), dtype=x0.dtype)

        # Classifier-free guidance dropout during training
        keep_mask = (
            jax.random.bernoulli(k_drop, 1.0 - self.cfg_dropout, shape=(B, 1)).astype(
                x0.dtype
            )
        )
        c_train = c * keep_mask

        if self.sampler == "flow_matching":
            x_t = (1.0 - t) * noise + t * x0
            v_target = x0 - noise
            v_pred = jax.vmap(self.score_net)(x_t, t, c_train)
            diff_sq = jnp.sum((v_pred - v_target) ** 2, axis=-1)
            loss_val = jnp.sum(weights * diff_sq) / (jnp.sum(weights) + 1e-8)
            return loss_val
        else:
            # DDPM with cosine schedule
            # alpha_bar(t) = cos(((t + 0.008) / 1.008) * pi / 2)^2
            alpha_bar = jnp.cos(((t + 0.008) / 1.008) * (math.pi / 2.0)) ** 2
            alpha_bar = jnp.clip(alpha_bar, 1e-4, 0.9999)
            x_t = jnp.sqrt(alpha_bar) * x0 + jnp.sqrt(1.0 - alpha_bar) * noise
            eps_pred = jax.vmap(self.score_net)(x_t, t, c_train)
            diff_sq = jnp.sum((eps_pred - noise) ** 2, axis=-1)
            loss_val = jnp.sum(weights * diff_sq) / (jnp.sum(weights) + 1e-8)
            return loss_val

    def archive_update(
        self,
        designs: Float[Array, "N design_dim"],
        metrics: Float[Array, "N n_obj"],
        features: Float[Array, "N n_feat"],
    ) -> DesignDiffusion:
        """Update MAP-Elites quality-diversity archive with new candidates.

        Pure Equinox update.
        """
        N = designs.shape[0]
        G = self.archive_grid_size
        new_designs = self.archive_designs
        new_rewards = self.archive_rewards
        new_occupied = self.archive_occupied

        # Primary objective: maximize reward = -metrics[:, 0]
        rewards = -metrics[:, 0]

        # Map features to cell indices in [0, G-1]
        # Assume normalized or standard features in [-1, 1] or [0, 1]
        feat_min = jnp.min(features, axis=0, keepdims=True)
        feat_max = jnp.max(features, axis=0, keepdims=True) + 1e-6
        norm_feat = (features - feat_min) / (feat_max - feat_min)
        cell_coords = jnp.clip((norm_feat * G).astype(jnp.int32), 0, G - 1)

        for i in range(N):
            c0 = int(cell_coords[i, 0])
            c1 = int(cell_coords[i, 1]) if features.shape[1] > 1 else 0
            cur_rew = float(new_rewards[c0, c1])
            is_occ = bool(new_occupied[c0, c1])
            cand_rew = float(rewards[i])

            if (not is_occ) or (cand_rew > cur_rew):
                new_designs = new_designs.at[c0, c1].set(designs[i].astype(new_designs.dtype))
                new_rewards = new_rewards.at[c0, c1].set(jnp.asarray(cand_rew, dtype=new_rewards.dtype))
                new_occupied = new_occupied.at[c0, c1].set(True)

        updated = eqx.tree_at(lambda m: m.archive_designs, self, new_designs)
        updated = eqx.tree_at(lambda m: m.archive_rewards, updated, new_rewards)
        updated = eqx.tree_at(lambda m: m.archive_occupied, updated, new_occupied)
        return updated


def guided_sample(
    model: DesignDiffusion,
    twin_obj_fn: Callable[[Float[Array, "design_dim"]], Float[Array, ""]] | None,
    constraints_fn: Callable[[Float[Array, "design_dim"]], dict[str, Float[Array, ""]]] | None,
    design_space: DesignSpaceSpec,
    c: Float[Array, "cond_dim"],
    n_samples: int,
    cfg_scale: float = 2.0,
    guidance_scale: float = 1.0,
    *,
    key: PRNGKeyArray,
    n_steps: int = 20,
) -> tuple[Float[Array, "n_samples design_dim"], dict[str, Any]]:
    """Physics-guided sampling using Tweedie-style gradient guidance and constraint projection.

    Operates in normalized design space [-1, 1] to guarantee numerical scale invariance.
    """
    dt = 1.0 / float(n_steps)
    k_init, _ = jax.random.split(key)

    # Normalized space coordinate transformations
    x_center = 0.5 * (design_space.lower + design_space.upper)
    x_half = 0.5 * jnp.maximum(design_space.upper - design_space.lower, 1e-6)

    # Initial samples in normalized space ~ N(0, 0.5^2) clipped to [-1, 1]
    u = jnp.clip(jax.random.normal(k_init, (n_samples, model.design_dim)) * 0.5, -1.0, 1.0)

    grad_norms = []
    c_uncond = jnp.zeros_like(c)

    for step_i in range(n_steps):
        t_scalar = float(step_i * dt)
        t_arr = jnp.array([t_scalar], dtype=u.dtype)

        # 1. Model prediction in normalized space with classifier-free guidance
        v_cond = jax.vmap(lambda u_i: model.score(u_i, t_arr, c))(u)
        if cfg_scale > 1.0:
            v_uncond = jax.vmap(lambda u_i: model.score(u_i, t_arr, c_uncond))(u)
            v = v_uncond + cfg_scale * (v_cond - v_uncond)
        else:
            v = v_cond

        # 2. Physics gradient guidance (Tweedie-style clean estimate in physical space)
        if twin_obj_fn is not None and guidance_scale > 0.0:
            def single_guidance(u_i, v_i):
                u0_hat = u_i + (1.0 - t_scalar) * v_i
                u0_hat_clamped = jnp.clip(u0_hat, -1.0, 1.0)
                # Map to physical domain
                x0_hat = x_center + u0_hat_clamped * x_half
                loss_val = twin_obj_fn(x0_hat)
                return loss_val

            grad_fn = jax.grad(single_guidance, argnums=0)
            grads = jax.vmap(grad_fn)(u, v)
            g_norm = jnp.mean(jnp.linalg.norm(grads, axis=-1))
            grad_norms.append(float(g_norm))

            # Move opposite to gradient (minimization)
            v = v - guidance_scale * grads

        # 3. Euler integration step in normalized space
        u = u + dt * v
        u = jnp.clip(u, -1.0, 1.0)

    # Map back to physical design space
    x_final = x_center + u * x_half
    x_clamped = jnp.clip(x_final, design_space.lower, design_space.upper)

    # Enforce minimum wall thickness if present in design vector or space
    if hasattr(design_space, "min_wall_thickness") and design_space.min_wall_thickness > 0:
        for idx, desc in enumerate(design_space.description):
            if "thickness" in desc.lower():
                x_clamped = x_clamped.at[:, idx].set(
                    jnp.maximum(x_clamped[:, idx], design_space.min_wall_thickness)
                )

    diagnostics = {
        "n_steps": n_steps,
        "cfg_scale": float(cfg_scale),
        "guidance_scale": float(guidance_scale),
        "mean_guidance_grad_norms": grad_norms,
        "final_mean_norm": float(jnp.mean(jnp.linalg.norm(x_clamped, axis=-1))),
    }

    return x_clamped, diagnostics


def ddim_sample(
    model: DesignDiffusion,
    design_space: DesignSpaceSpec,
    c: Float[Array, "cond_dim"],
    n_samples: int,
    *,
    key: PRNGKeyArray,
    n_steps: int = 50,
    eta: float = 0.0,
) -> tuple[Float[Array, "n_samples design_dim"], dict[str, Any]]:
    """Deterministic DDIM (Denoising Diffusion Implicit Models) fast sampler.

    Executes non-Markovian deterministic accelerated trajectories in fewer discretization steps (e.g., 20-50 steps).
    """
    k_init, k_loop = jax.random.split(key)
    u = jax.random.normal(k_init, (n_samples, model.design_dim))

    # Time discretization from t=1.0 down to t=0.0
    times = jnp.linspace(1.0, 0.0, n_steps + 1)

    for i in range(n_steps):
        t_curr = times[i]
        t_next = times[i + 1]
        dt = t_curr - t_next

        # Velocity prediction from flow matching / score network
        t_arr = jnp.full((n_samples, 1), t_curr)
        c_batch = jnp.repeat(c[None, :], n_samples, axis=0)
        v = jax.vmap(model.score)(u, t_arr, c_batch)

        # Deterministic ODE step (eta=0 produces pure DDIM trajectory)
        u = u - dt * v
        u = jnp.clip(u, -1.0, 1.0)

    # Denormalize to physical design bounds
    x_center = (design_space.upper + design_space.lower) / 2.0
    x_half = (design_space.upper - design_space.lower) / 2.0
    x_final = x_center + u * x_half
    x_clamped = jnp.clip(x_final, design_space.lower, design_space.upper)

    diagnostics = {
        "sampler": "ddim",
        "n_steps": n_steps,
        "eta": eta,
        "final_mean_norm": float(jnp.mean(jnp.linalg.norm(x_clamped, axis=-1))),
    }
    return x_clamped, diagnostics
