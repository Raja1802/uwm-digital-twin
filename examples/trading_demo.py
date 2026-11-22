#!/usr/bin/env python3
"""Example: Trading simulation under volatility shocks."""

from pathlib import Path
import jax
from uwm.engine.ask import compile_mission_spec, run_ask_pipeline


def main():
    query = "which position-sizing policy survives a volatility shock, max drawdown below 5000"
    print(f"Running query: {query}")

    spec = compile_mission_spec(query)
    run_dir = Path("runs") / "example_trading_run"

    key = jax.random.PRNGKey(101)
    record = run_ask_pipeline(spec, run_dir, key=key)

    print("Trading Decision Record complete!")
    print(f"  Decision Report: {record.get('report_html')}")


if __name__ == "__main__":
    main()
