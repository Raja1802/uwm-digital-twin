#!/usr/bin/env python3
"""Example: What-if counterfactual scenario rollout."""

from pathlib import Path
import jax
from uwm.engine.ask import compile_mission_spec, run_ask_pipeline


def main():
    query = "what-if solar flare increases atmospheric drag by 25%"
    print(f"Running query: {query}")

    spec = compile_mission_spec(query)
    run_dir = Path("runs") / "example_whatif_run"

    key = jax.random.PRNGKey(202)
    record = run_ask_pipeline(spec, run_dir, key=key)

    print("What-If Analysis complete!")
    print(f"  Rollout steps: {record.get('rollout_steps')}")
    print(f"  Report HTML:   {record.get('report_html')}")


if __name__ == "__main__":
    main()
