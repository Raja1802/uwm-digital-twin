#!/usr/bin/env python3
"""Example: Asteroid Sampler autonomous generative design and verification."""

from pathlib import Path
import jax
from uwm.engine.ask import compile_mission_spec, run_ask_pipeline


def main():
    query = "design a sample collector for a 500 m asteroid, at least 60 g, contact speed below 0.2 m/s, mass below 5 kg"
    print(f"Running query: {query}")

    spec = compile_mission_spec(query)
    run_dir = Path("runs") / "example_asteroid_run"

    key = jax.random.PRNGKey(42)
    record = run_ask_pipeline(spec, run_dir, key=key)

    print("Decision Record complete!")
    print(f"  Best objective: {record.get('best_objective')}")
    print(f"  Report HTML:    {record.get('report_html')}")


if __name__ == "__main__":
    main()
