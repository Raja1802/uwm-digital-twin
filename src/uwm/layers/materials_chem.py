"""Layer 3: Materials and Chemistry.

Implements PLAN.md §2.7.
- DegradationSurrogate: Material property degradation under environmental and mechanical stress.
- KineticsODE: Stiff reaction/thermal kinetics ODE solved with Diffrax Kvaerno5.
"""

from __future__ import annotations

from typing import Any

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


class DegradationSurrogate(eqx.Module):
    """Surrogate model predicting material property delta under stress.

    Outputs updated material_props [stiffness Pa, conductivity W/mK, degradation_factor].
    Guarantees monotonic stiffness degradation under repeated stress.

    Budget: <= 10000 parameters.
    """

    net: eqx.nn.MLP
    env_dim: int = eqx.field(static=True)

    def __init__(
        self,
        env_dim: int = 4,
        hidden_dim: int = 48,
        n_layers: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.env_dim = env_dim
        # Net predicts [decay_rate, conductivity_decay_rate, degradation_rate]
        self.net = eqx.nn.MLP(
            in_size=env_dim,
            out_size=3,
            width_size=hidden_dim,
            depth=n_layers,
            activation=jax.nn.silu,
            key=key,
        )

    def __call__(
        self,
        material_props: Float[Array, "3"],
        env_features: Float[Array, "env_dim"],
        dt: float,
    ) -> Float[Array, "3"]:
        """Predict material property degradation after dt seconds.

        Args:
            material_props: [stiffness Pa, conductivity W/mK, degradation_factor in [0, 1]].
            env_features: [temperature K, stress Pa, radiation/UV, chemical exposure].
            dt: Time increment in seconds.

        Returns:
            updated_material_props: Guarantees monotonic stiffness decrease under stress.
        """
        stiffness, conductivity, degradation = material_props[0], material_props[1], material_props[2]

        raw_rates = self.net(env_features)
        # Enforce non-negative degradation rates using softplus
        rates = jax.nn.softplus(raw_rates) * 1e-4

        # Environmental stress factor (normalized, non-negative)
        stress = jnp.maximum(0.0, env_features[1])
        stress_factor = 1.0 + 1e-6 * stress

        # Monotonic stiffness decay: delta_stiffness is strictly negative under stress
        d_stiff = rates[0] * stiffness * stress_factor * dt
        # Monotonic damage increase
        d_degrad = rates[2] * (1.0 - degradation) * stress_factor * dt
        # Conductivity decay
        d_cond = rates[1] * conductivity * (1.0 + 0.1 * degradation) * dt

        new_stiffness = jnp.maximum(1e3, stiffness - d_stiff)
        new_conductivity = jnp.maximum(0.01, conductivity - d_cond)
        new_degradation = jnp.clip(degradation + d_degrad, 0.0, 1.0)

        return jnp.array([new_stiffness, new_conductivity, new_degradation], dtype=jnp.float32)


class KineticsODE(eqx.Module):
    """Stiff reaction/thermal kinetics ODE system.

    Integrated with diffrax.Kvaerno5 (implicit L-stable solver for stiff ODEs).
    Enforces exact stoichiometric mass conservation: sum(species) = constant.

    Budget: <= 10000 parameters.
    """

    stoich_matrix: Float[Array, "n_reactions n_species"]
    rate_mlp: eqx.nn.MLP
    n_species: int = eqx.field(static=True)
    n_reactions: int = eqx.field(static=True)

    def __init__(
        self,
        n_species: int = 3,
        n_reactions: int = 2,
        hidden_dim: int = 32,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.n_species = n_species
        self.n_reactions = n_reactions

        # Construct stoichiometric matrix that conserves total species/mass:
        # sum of columns of stoich_matrix must equal zero for each reaction
        # e.g. for reaction 0: A -> B (-1, 1, 0)
        # for reaction 1: B -> C (0, -1, 1)
        S = jnp.zeros((n_reactions, n_species), dtype=jnp.float32)
        for r in range(min(n_reactions, n_species - 1)):
            S = S.at[r, r].set(-1.0)
            S = S.at[r, r + 1].set(1.0)
        self.stoich_matrix = S

        # rate_mlp predicts non-negative reaction rates from [species, temperature]
        self.rate_mlp = eqx.nn.MLP(
            in_size=n_species + 1,
            out_size=n_reactions,
            width_size=hidden_dim,
            depth=2,
            activation=jax.nn.silu,
            key=key,
        )

    def rhs(
        self,
        t: float,
        y: Float[Array, "n_species"],
        args: dict[str, Any] | None = None,
    ) -> Float[Array, "n_species"]:
        """Compute stoichiometric reaction rates and species derivatives dy/dt.

        args may contain 'temperature' (float). Default temperature = 300.0 K.
        """
        temp = 300.0
        if isinstance(args, dict) and "temperature" in args:
            temp = float(args["temperature"])

        # Input to rate MLP: [y_0, ..., y_{n-1}, temp]
        mlp_in = jnp.concatenate([y, jnp.array([temp * 1e-3], dtype=jnp.float32)], axis=-1)
        raw_rates = self.rate_mlp(mlp_in)
        # Base reaction rates positive: Arrhenius-like scaling
        # For first-order kinetics: rate_r proportional to reactant concentration y_r
        reactants = jnp.maximum(0.0, y[:self.n_reactions])
        rates = jax.nn.softplus(raw_rates) * reactants * 0.1

        # dy/dt = S^T @ rates
        dydt = self.stoich_matrix.T @ rates
        return dydt

    def integrate(
        self,
        y0: Float[Array, "n_species"],
        t0: float = 0.0,
        t1: float = 1.0,
        dt0: float = 1e-3,
        *,
        rtol: float = 1e-6,
        atol: float = 1e-8,
        temperature: float = 300.0,
        n_save_points: int = 50,
    ) -> tuple[
        Float[Array, "T n_species"],
        dict[str, Any],
    ]:
        """Solve kinetics ODE using diffrax.Kvaerno5 stiff solver.

        Verifies mass conservation: |sum(y_final) - sum(y0)| / sum(y0) < 1e-6.
        """
        term = diffrax.ODETerm(self.rhs)
        solver = diffrax.Kvaerno5()
        controller = diffrax.PIDController(rtol=rtol, atol=atol)

        ts = jnp.linspace(t0, t1, n_save_points, dtype=jnp.float32)
        saveat = diffrax.SaveAt(ts=ts)

        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            args={"temperature": temperature},
            stepsize_controller=controller,
            saveat=saveat,
            max_steps=10000,
        )

        ys = sol.ys  # shape (T, n_species)
        initial_mass = jnp.sum(y0)
        final_mass = jnp.sum(ys[-1])
        conservation_error = jnp.abs(final_mass - initial_mass) / jnp.maximum(initial_mass, 1e-8)

        stats = {
            "result": sol.result,
            "ts": sol.ts,
            "initial_mass": float(initial_mass),
            "final_mass": float(final_mass),
            "conservation_error": float(conservation_error),
            "conserved": bool(conservation_error < 1e-6),
            "mass_conserved": bool(conservation_error < 1e-6),
            "mass_conservation_error": float(conservation_error),
        }

        return ys, stats
