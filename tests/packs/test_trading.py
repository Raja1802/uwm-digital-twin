from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from uwm.packs.trading_sim.pack import TradingPack


def test_accounting_identity():
    """Acceptance Target #16: Trading accounting identity must hold strictly."""
    pack = TradingPack()
    state = pack.state_spec.make_initial_state()

    trajectory = [state]
    cur = state
    # Simulate 20 trades
    for i in range(20):
        action = jnp.array([10.0 if i % 2 == 0 else -10.0])
        cur = pack.dynamics(cur, action, {}, t=float(i))
        trajectory.append(cur)

    err = float(pack.accounting_identity(trajectory))
    print(f"Accounting conservation error: {err:.4e}")
    assert err < 1e-5, f"Accounting identity error {err} exceeds 1e-5 target!"


def test_no_lookahead_leakage():
    """Acceptance Target #15: No lookahead leakage in trading signals."""
    pack = TradingPack()

    # Causal strategy: action depends strictly on moving average of past prices
    def causal_strategy(data_window):
        # Only uses data_window[:t]
        last_price = data_window[-1, 0]
        mean_price = jnp.mean(data_window[:, 0])
        return jnp.array([10.0 if last_price < mean_price else -10.0])

    T = 50
    dummy_market_data = jnp.tile(jnp.linspace(95.0, 105.0, T)[:, None], (1, 4))
    leakage_free = pack.leakage_check(causal_strategy, dummy_market_data, embargo_bars=5)
    assert leakage_free, "Causal strategy failed leakage check!"


def test_kill_switch_fires():
    """Acceptance Target #17: Kill switch halts trading on loss breach."""
    pack = TradingPack()
    state = pack.state_spec.make_initial_state()

    # Inject massive loss exceeding max_drawdown ($5000)
    loss_state = jax.tree_util.tree_map(lambda x: x, state)
    loss_state = eqx.tree_at(
        lambda s: s.aux.cumulative_pnl, loss_state, jnp.array([-6000.0])
    )

    cons = pack.constraints(loss_state, jnp.array([10.0]), {})
    # kill_switch constraint = -pnl - max_drawdown = 6000 - 5000 = +1000 > 0 (violation!)
    assert cons["kill_switch"] > 0.0


def test_trading_documentation_and_disclaimer():
    pack = TradingPack()
    assert "L3" in pack.inactive_layers
    assert len(pack.inactive_layers["L3"]) > 10
    assert "not financial advice" in pack.scope_disclaimer.lower()
