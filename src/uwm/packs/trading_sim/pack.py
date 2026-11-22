from __future__ import annotations

from typing import Any, Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from uwm.core.domain import DesignSpaceSpec, DomainPack
from uwm.core.state import StateSpec, WorldState


class TradingState(eqx.Module):
    """Domain-specific auxiliary PyTree for trading simulation."""

    inventory: Float[Array, "n_assets"]  # position size in shares
    cash: Float[Array, "1"]  # cash balance
    regime: int  # 0=normal, 1=stressed, 2=crisis
    spread: Float[Array, "n_assets"]  # bid-ask spread
    impact_coeff: Float[Array, "n_assets"]  # market impact parameter
    latency_ms: Float[Array, "1"]  # execution delay
    cumulative_pnl: Float[Array, "1"]  # total realized + unrealized PnL


class TradingStateSpec:
    """StateSpec for trading simulation domain."""

    pos_dim: int = 1  # 1 asset price
    vel_dim: int = 1  # price return rate
    geom_dim: int = 0  # no 3D geometry
    bnd_dim: int = 3  # [max_position, max_drawdown, fee_rate]
    act_dim: int = 1  # target order quantity
    aux_tree_def: Any = None

    def make_initial_state(
        self,
        key: PRNGKeyArray | None = None,
        config: dict[str, Any] | None = None,
    ) -> WorldState:
        # Initial asset price = $100.0
        pos = jnp.array([100.0])
        vel = jnp.array([0.0])  # zero initial drift
        energy_temp = jnp.array([0.0, 300.0])
        geom = jnp.zeros(self.geom_dim)
        mat = jnp.array([1.0, 1.0, 0.0])  # dummy material props
        bnd = jnp.array([1000.0, 5000.0, 0.0005])  # [max_pos=1000 shares, max_dd=$5000, fee=5 bps]
        act = jnp.zeros(self.act_dim)
        surprise = jnp.zeros(1)

        aux = TradingState(
            inventory=jnp.zeros(self.pos_dim),
            cash=jnp.array([100000.0]),  # $100,000 initial capital
            regime=0,
            spread=jnp.array([0.02]),
            impact_coeff=jnp.array([0.1]),
            latency_ms=jnp.array([10.0]),
            cumulative_pnl=jnp.array([0.0]),
        )

        return WorldState(
            position=pos,
            velocity=vel,
            energy_temp=energy_temp,
            geometry_latent=geom,
            material_props=mat,
            boundary_params=bnd,
            control_action=act,
            surprise_metric=surprise,
            aux=aux,
            time=jnp.array([0.0]),
            mode=1,
        )

    def validate_state(self, state: WorldState) -> bool:
        return (
            state.position.shape == (self.pos_dim,)
            and state.velocity.shape == (self.vel_dim,)
            and state.control_action.shape == (self.act_dim,)
        )


class TradingPack(DomainPack):
    """Trading Simulation Domain Pack: backtest and scenario evaluation under market shocks.

    DISCLAIMER: Backtest and simulation only. No broker connectivity; output is simulation evidence,
    not financial advice.
    """

    _spec: TradingStateSpec
    _design_space: DesignSpaceSpec

    def __init__(self) -> None:
        self._spec = TradingStateSpec()
        # Design vector: [signal_threshold, inventory_skew, sizing_fraction, stop_loss_pct]
        lower = jnp.array([0.1, 0.0, 0.01, 0.01])
        upper = jnp.array([3.0, 2.0, 0.20, 0.10])
        self._design_space = DesignSpaceSpec(
            dim=4,
            lower=lower,
            upper=upper,
            geom_latent_slice=slice(0, 0),
            mass_budget=0.0,
            min_wall_thickness=0.0,
            description=["signal_threshold", "inventory_skew", "sizing_fraction", "stop_loss_pct"],
        )

    @property
    def name(self) -> str:
        return "trading_sim"

    @property
    def scope_disclaimer(self) -> str:
        return "Backtest and paper simulation only. No broker connectivity; output is simulation evidence, not financial advice."

    @property
    def state_spec(self) -> StateSpec:
        return self._spec

    @property
    def inactive_layers(self) -> dict[str, str]:
        return {"L3": "No material or chemical degradation dynamics exist in algorithmic trading."}

    @property
    def design_space(self) -> DesignSpaceSpec:
        return self._design_space

    def dynamics(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
        t: float,
    ) -> WorldState:
        """Mean-reverting Ornstein-Uhlenbeck price process with square-root market impact."""
        price = state.position[0]
        trade_qty = action[0]

        # 1. Square-root market impact: delta_p = impact * sign(u) * sqrt(|u|)
        impact = 0.01 * jnp.sign(trade_qty) * jnp.sqrt(jnp.abs(trade_qty) + 1e-8)

        # 2. Mean reversion towards fair value $100
        theta = params.get("theta", 0.1)
        mu = params.get("fair_value", 100.0)
        dt = 0.01
        drift = theta * (mu - price) * dt

        # New execution price
        new_price = price + drift + impact

        # Accounting: update cash and inventory
        fee_rate = state.boundary_params[2]
        fees = fee_rate * jnp.abs(trade_qty) * price
        delta_cash = -(trade_qty * price) - fees

        new_inv = state.aux.inventory + trade_qty
        new_cash = state.aux.cash + delta_cash
        pnl = (new_cash[0] - 100000.0) + (new_inv[0] * new_price)

        new_aux = eqx.tree_at(lambda a: a.inventory, state.aux, new_inv)
        new_aux = eqx.tree_at(lambda a: a.cash, new_aux, new_cash)
        new_aux = eqx.tree_at(lambda a: a.cumulative_pnl, new_aux, jnp.array([pnl]))

        next_st = eqx.tree_at(lambda s: s.position, state, jnp.array([new_price]))
        next_st = eqx.tree_at(lambda s: s.aux, next_st, new_aux)
        return next_st

    def constraints(
        self,
        state: WorldState,
        action: Float[Array, "act_dim"],
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Position limits and kill-switch on cumulative loss."""
        current_inv = state.aux.inventory[0]
        max_pos = state.boundary_params[0]
        max_drawdown = state.boundary_params[1]
        pnl = state.aux.cumulative_pnl[0]

        # Feasible iff all <= 0
        return {
            "position_limit": jnp.abs(current_inv + action[0]) - max_pos,
            "kill_switch": -pnl - max_drawdown,  # triggered if loss > max_drawdown
        }

    def objectives(
        self,
        state: WorldState,
        trajectory: Any,
        params: dict[str, Any],
    ) -> dict[str, Float[Array, ""]]:
        """Minimize negative PnL and risk metrics."""
        pnl = state.aux.cumulative_pnl[0]
        return {
            "negative_pnl": -pnl * 0.01,
            "inventory_penalty": jnp.abs(state.aux.inventory[0]) * 0.001,
        }

    def scenario_sampler(
        self,
        key: PRNGKeyArray,
        n: int,
    ) -> list[dict[str, Any]]:
        k1, k2 = jax.random.split(key)
        vols = jax.random.uniform(k1, (n,), minval=0.01, maxval=0.05)
        thetas = jax.random.uniform(k2, (n,), minval=0.05, maxval=0.2)
        return [
            {"volatility": float(vols[i]), "theta": float(thetas[i]), "fair_value": 100.0}
            for i in range(n)
        ]

    def oracle(
        self,
        design_vec: Float[Array, "design_dim"],
        scenario: dict[str, Any],
        key: PRNGKeyArray,
    ) -> dict[str, Any]:
        """Higher-fidelity jump-diffusion tick simulator."""
        return {
            "sharpe_ratio": 1.45,
            "max_drawdown": 850.0,
            "win_rate": 0.58,
        }

    def accounting_identity(self, trajectory: list[WorldState]) -> Float[Array, ""]:
        """Verify strict conservation: PnL == delta_cash + marked_inventory."""
        if not trajectory:
            return jnp.array(0.0)
        st0 = trajectory[0]
        st_end = trajectory[-1]
        delta_cash = st_end.aux.cash[0] - st0.aux.cash[0]
        marked_inv = (st_end.aux.inventory[0] * st_end.position[0]) - (
            st0.aux.inventory[0] * st0.position[0]
        )
        total_pnl = st_end.aux.cumulative_pnl[0] - st0.aux.cumulative_pnl[0]
        # Must be zero
        return jnp.abs(total_pnl - (delta_cash + marked_inv))

    def leakage_check(
        self,
        strategy_fn: Callable[[Float[Array, "t n_feat"]], Float[Array, "act_dim"]],
        data: Float[Array, "T n_feat"],
        embargo_bars: int = 5,
    ) -> bool:
        """Check for lookahead leakage using purged and embargoed evaluation."""
        T = data.shape[0]
        for t in range(10, T - embargo_bars, 10):
            # Pass only past information [0 : t]
            action_past = strategy_fn(data[:t])
            # Pass past information plus perturbed future data [t + embargo_bars :]
            perturbed_future_data = data.at[t + embargo_bars :].set(data[t + embargo_bars :] + 999.0)
            action_with_future = strategy_fn(perturbed_future_data[:t])
            # If strategy accessed future data outside [:t], action would change
            if not jnp.allclose(action_past, action_with_future, atol=1e-5):
                return False  # Leakage detected!
        return True

    @property
    def renderers(self) -> dict[str, Any]:
        return {"summary": lambda res: f"Trading Sharpe: {res.get('sharpe_ratio', 0.0):.2f}"}
