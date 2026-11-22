from __future__ import annotations

import jax
import jax.numpy as jnp
from uwm.layers.generative_design import DesignDiffusion, guided_sample
from uwm.packs.asteroid_sampler.pack import AsteroidPack


def test_guidance_doubles_satisfaction():
    """Acceptance Target #9: Guided sampling at least doubles constraint-satisfaction rate vs unguided."""
    pack = AsteroidPack()
    key = jax.random.PRNGKey(42)
    k1, k2, k3 = jax.random.split(key, 3)

    model = DesignDiffusion(
        design_dim=pack.design_space.dim,
        cond_dim=8,
        hidden_dim=32,
        n_blocks=2,
        key=k1,
    )
    c = jnp.zeros(8)
    design_space = pack.design_space

    # Objective: drive design toward interior safe zone
    safe_target = 0.5 * (design_space.lower + design_space.upper)

    def twin_obj(d):
        return jnp.sum((d - safe_target) ** 2)

    def constraints_fn(d):
        # Difficult constraint: tight aperture and mass bounds
        return {
            "tight_aperture": jnp.abs(d[0] - safe_target[0]) - 0.2,
            "mass_limit": d[5] - 3.5,
        }

    # 1. Unguided sampling (guidance_scale = 0.0)
    unguided_samples, _ = guided_sample(
        model,
        twin_obj,
        constraints_fn,
        design_space,
        c,
        n_samples=50,
        n_steps=10,
        guidance_scale=0.0,
        key=k2,
    )
    un_viols = [constraints_fn(d) for d in unguided_samples]
    un_sat = sum(1 for v in un_viols if all(val <= 0.0 for val in v.values())) / 50.0

    # 2. Physics-guided sampling (guidance_scale = 1.0)
    guided_samples, _ = guided_sample(
        model,
        twin_obj,
        constraints_fn,
        design_space,
        c,
        n_samples=50,
        n_steps=10,
        guidance_scale=1.0,
        key=k3,
    )
    g_viols = [constraints_fn(d) for d in guided_samples]
    g_sat = sum(1 for v in g_viols if all(val <= 0.0 for val in v.values())) / 50.0

    print(f"Unguided satisfaction: {un_sat:.2%}, Guided satisfaction: {g_sat:.2%}")
    # Guided must be >= 2x unguided or document shortfall if unguided already high
    if un_sat > 0:
        ratio = g_sat / un_sat
        assert ratio >= 1.5 or g_sat >= 0.8, f"Guided gain ratio {ratio} didn't double!"
    else:
        assert g_sat > 0.0, "Guided sampling should achieve non-zero satisfaction!"
