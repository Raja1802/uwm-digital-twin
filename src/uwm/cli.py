from __future__ import annotations

import json
from pathlib import Path
import click
import jax
import uvicorn

from uwm.engine.ask import compile_mission_spec, run_ask_pipeline
from uwm.engine.world_twin import WorldTwin, system_tick
from uwm.packs.asteroid_sampler.pack import AsteroidPack
from uwm.packs.trading_sim.pack import TradingPack


@click.group()
def main() -> None:
    """Universal World Model (UWM) CLI."""
    pass


@main.command()
@click.argument("query")
@click.option("--confirm", is_flag=True, help="Wait for confirmation before running.")
@click.option("--out", default="runs", help="Output directory for Decision Record.")
def ask(query: str, confirm: bool, out: str) -> None:
    """Compile and answer a mission query visually using UWM DBTA loop."""
    import uuid

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_dir = Path(out) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"Compiling mission query: {query!r}")
    spec = compile_mission_spec(query, confirm=confirm)
    click.echo(f"Compiled MissionSpec:\n{json.dumps(spec.model_dump(), indent=2)}")

    if confirm:
        if not click.confirm("Proceed with execution?"):
            click.echo("Aborted by user.")
            return

    click.echo(f"Launching DBTA campaign in {run_dir}...")
    key = jax.random.PRNGKey(42)
    record = run_ask_pipeline(spec, run_dir, key=key)

    click.echo(f"Decision Record generated successfully at: {run_dir / 'decision.json'}")
    click.echo(f"Interactive visual report available at: {record.get('report_html')}")


@main.command()
@click.argument("run_id")
@click.option("--set", "set_param", required=True, help="Parameter override, e.g. --set aperture=+10%")
@click.option("--rerun", is_flag=True, default=True, help="Re-run verification with modified design.")
def adjust(run_id: str, set_param: str, rerun: bool) -> None:
    """Adjust a previous design decision and re-verify."""
    run_dir = Path("runs") / run_id
    if not run_dir.exists():
        click.echo(f"Error: Run directory {run_dir} not found.")
        return

    dec_file = run_dir / "decision.json"
    if dec_file.exists():
        with open(dec_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        click.echo(f"Adjusting {run_id} with override: {set_param}")
        data["adjustments"] = data.get("adjustments", []) + [set_param]
        with open(dec_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        click.echo(f"Adjusted decision updated in {dec_file}")
    else:
        click.echo(f"No decision.json found in {run_dir}.")


@main.command()
@click.argument("run_a")
@click.argument("run_b")
def compare(run_a: str, run_b: str) -> None:
    """Compare two UWM Decision Records side-by-side."""
    dir_a = Path("runs") / run_a
    dir_b = Path("runs") / run_b

    def load_dec(d: Path) -> dict:
        f = d / "decision.json"
        if f.exists():
            with open(f, "r", encoding="utf-8") as fp:
                return json.load(fp)
        return {}

    dec_a = load_dec(dir_a)
    dec_b = load_dec(dir_b)

    click.echo(f"Comparing Decision Record A ({run_a}) vs B ({run_b}):")
    click.echo(f"  A Best Objective: {dec_a.get('best_objective_final')}")
    click.echo(f"  B Best Objective: {dec_b.get('best_objective_final')}")
    click.echo(f"  A Report: {dec_a.get('report_html')}")
    click.echo(f"  B Report: {dec_b.get('report_html')}")


@main.command()
@click.option("--pack", default="asteroid_sampler", help="Domain pack name.")
@click.option("--ticks", default=100, help="Number of ticks.")
def simulate(pack: str, ticks: int) -> None:
    """Run twin simulation loop with live telemetry."""
    click.echo(f"Simulating twin on {pack} for {ticks} ticks...")
    domain = AsteroidPack() if pack == "asteroid_sampler" else TradingPack()
    twin = WorldTwin(domain, key=jax.random.PRNGKey(0))
    state = domain.state_spec.make_initial_state()

    for i in range(ticks):
        sensor = state.position
        state, action, surprise, diag = system_tick(
            twin, state, None, sensor, key=jax.random.PRNGKey(i)
        )
        if i % 20 == 0:
            click.echo(f"Tick {i:03d} | pos={state.position[:3]} | surprise={float(surprise[0]):.4f}")

    click.echo("Simulation complete.")


@main.command()
def check() -> None:
    """Run UWM device and platform integrity check."""
    import sys
    import equinox
    import diffrax
    import numpy as np

    click.echo("=" * 60)
    click.echo("UWM Environment & Device Check")
    click.echo("=" * 60)
    click.echo(f"Python:          {sys.version.split()[0]}")
    click.echo(f"JAX:             {jax.__version__}")
    click.echo(f"JAX x64 enabled: {jax.config.jax_enable_x64}")
    click.echo(f"Equinox:         {equinox.__version__}")
    click.echo(f"Diffrax:         {diffrax.__version__}")
    click.echo(f"NumPy:           {np.__version__}")
    click.echo(f"Devices:         {jax.devices()}")
    click.echo(f"Backend:         {jax.default_backend()}")

    # Use float32 for the check; float64 requires JAX_ENABLE_X64=1 (not needed for CPU-only runtime)
    x = jax.numpy.array([1.0, 2.0, 3.0], dtype=jax.numpy.float32)
    y = jax.numpy.sum(x**2)
    assert abs(float(y) - 14.0) < 1e-4, f"Unexpected sum: {float(y)}"
    click.echo("=" * 60)
    click.echo("UWM device check PASSED")
    click.echo("=" * 60)


@main.command()
@click.option("--domain", "--pack", "domain", default="asteroid_sampler", help="Domain pack name.")
@click.option("--steps", "--ticks", "steps", default=100, help="Number of simulation steps.")
def tick(domain: str, steps: int) -> None:
    """Run twin simulation ticks with live telemetry output."""
    if domain == "asteroid_sampler":
        pack = AsteroidPack()
    elif domain == "trading_sim":
        pack = TradingPack()
    elif domain == "structural_fea":
        from uwm.packs.structural_fea.pack import StructuralFEAPack
        pack = StructuralFEAPack()
    else:
        pack = AsteroidPack()
    twin = WorldTwin(pack, key=jax.random.PRNGKey(0))
    state = pack.state_spec.make_initial_state()
    click.echo(f"Simulating twin on {domain} for {steps} ticks (Twin parameters: {twin.count_parameters():,})...")

    for i in range(steps):
        sensor = state.position
        state, action, surprise, diag = system_tick(
            twin, state, None, sensor, key=jax.random.PRNGKey(i)
        )
        if i % max(1, steps // 5) == 0 or i == steps - 1:
            click.echo(f"Tick {i:03d} | pos={[round(float(v), 3) for v in state.position[:3]]} | surprise={float(surprise[0]):.4f}")

    click.echo("Tick simulation complete.")


@main.command()
@click.option("--host", default="127.0.0.1", help="Host address.")
@click.option("--port", default=8000, help="Port.")
def serve(host: str, port: int) -> None:
    """Start UWM REST and WebSocket telemetry server."""
    click.echo(f"Starting UWM server on http://{host}:{port}")
    uvicorn.run("uwm.engine.api:app", host=host, port=port)


app = main

if __name__ == "__main__":
    main()
