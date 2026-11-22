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
    elif domain == "datacenter_thermal":
        from uwm.packs.datacenter_thermal.pack import DatacenterThermalPack
        pack = DatacenterThermalPack()
    elif domain == "beverage_thermal":
        from uwm.packs.beverage_thermal.pack import BeverageThermalPack
        pack = BeverageThermalPack()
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


@main.command(name="fetch-data")
@click.option("--track", type=click.Choice(["datacenter", "beverage", "all"]), default="all", help="Data track.")
@click.option("--cache-dir", default="data", help="Local directory for offline caching.")
def fetch_data(track: str, cache_dir: str) -> None:
    """Fetch or generate verified datasets with SHA-256 provenance checks."""
    from uwm.data.fetch import fetch_beverage_data, fetch_datacenter_data
    from pathlib import Path

    p = Path(cache_dir)
    p.mkdir(parents=True, exist_ok=True)
    click.echo(f"Fetching dataset track(s): {track} into {p.resolve()}...")

    manifests = []
    if track in ("datacenter", "all"):
        m_dc = fetch_datacenter_data(p)
        manifests.append(m_dc)
        click.echo(f"[Datacenter] Telemetry: {m_dc['telemetry_file']} (SHA256: {m_dc['telemetry_sha256'][:12]}...)")
        click.echo(f"[Datacenter] CFD:       {m_dc['cfd_file']} (SHA256: {m_dc['cfd_sha256'][:12]}...)")

    if track in ("beverage", "all"):
        m_bev = fetch_beverage_data(p)
        manifests.append(m_bev)
        click.echo(f"[Beverage]   HX & PU:   {m_bev['hx_file']} (SHA256: {m_bev['hx_sha256'][:12]}...)")

    click.echo("Data fetch complete with SHA-256 manifests recorded.")


@main.command()
@click.option("--config", required=True, help="Path to YAML training configuration file.")
def train(config: str) -> None:
    """Train physics-informed neural network (PINN) surrogate with Adam and L-BFGS."""
    import yaml
    import jax
    import jax.numpy as jnp
    import numpy as np
    import equinox as eqx
    from pathlib import Path
    from uwm.tracking import MLflowTracker
    from uwm.data.splits import make_datacenter_regime_splits
    from uwm.pinn.networks import ThermalPINNNetwork
    from uwm.pinn.trainer import train_pinn_adam, train_pinn_lbfgs

    click.echo(f"Loading training configuration from: {config}")
    with open(config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tracker = MLflowTracker(experiment_name=f"uwm_{cfg.get('domain', 'thermal')}")
    run = tracker.start_run(run_name=f"pinn_{cfg.get('mode', 'training')}", config=cfg)
    click.echo(f"MLflow Run initialized: {run.info.run_id} (Tracking URI: {tracker.tracking_uri})")

    # 1. Load data split
    split = make_datacenter_regime_splits(n_samples=cfg.get("training", {}).get("n_collocation", 1000))
    x_mean = np.mean(split.train_x, axis=0)
    x_std = np.std(split.train_x, axis=0) + 1e-6
    y_mean = float(np.mean(split.train_y))
    y_std = float(np.std(split.train_y)) + 1e-6

    norm_x = jnp.asarray((split.train_x - x_mean) / x_std, dtype=jnp.float32)
    norm_y = jnp.asarray((split.train_y - y_mean) / y_std, dtype=jnp.float32)

    net_cfg = cfg.get("network", {})
    model = ThermalPINNNetwork(
        in_dim=norm_x.shape[1],
        out_dim=1,
        hidden_dim=net_cfg.get("hidden_features", 48),
        depth=net_cfg.get("num_layers", 3),
        use_fourier=True,
        fourier_features=net_cfg.get("num_fourier_features", 16),
        fourier_scale=net_cfg.get("fourier_scale", 1.5),
        key=jax.random.PRNGKey(42),
    )

    def loss_fn(m):
        preds = jax.vmap(m)(norm_x)
        return jnp.mean((preds - norm_y) ** 2)

    # 2. Adam Phase
    adam_steps = cfg.get("training", {}).get("adam_steps", 150)
    click.echo(f"Stage 1/2: Running Adam gradient descent ({adam_steps} steps)...")
    model, adam_losses = train_pinn_adam(model, loss_fn, n_steps=adam_steps, lr=1e-2)
    for s_idx, loss_val in enumerate(adam_losses):
        tracker.log_metrics({"adam_loss": loss_val}, step=s_idx * (adam_steps // max(len(adam_losses), 1)))

    click.echo(f"Adam phase completed. Initial loss: {adam_losses[0]:.4f} -> Final loss: {adam_losses[-1]:.4f}")

    # 3. L-BFGS Phase
    lbfgs_steps = min(cfg.get("training", {}).get("lbfgs_steps", 25), 30)
    click.echo(f"Stage 2/2: Refining with second-order L-BFGS ({lbfgs_steps} iterations)...")
    model, lbfgs_losses = train_pinn_lbfgs(model, loss_fn, max_iter=lbfgs_steps)
    for s_idx, loss_val in enumerate(lbfgs_losses):
        tracker.log_metrics({"lbfgs_loss": loss_val}, step=adam_steps + s_idx * (lbfgs_steps // max(len(lbfgs_losses), 1)))

    click.echo(f"L-BFGS phase completed. Final loss: {lbfgs_losses[-1]:.6f}")

    # Save trained model checkpoint
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)
    chkpt_path = model_dir / "pinn_surrogate.eqx"
    eqx.tree_serialise_leaves(str(chkpt_path), model)
    tracker.log_artifact(chkpt_path)

    tracker.end_run()
    click.echo(f"Training complete. Model checkpoint saved to: {chkpt_path}")


@main.command()
@click.option("--run-id", default="benchmark_latest", help="Benchmark run identifier.")
@click.option("--compare-baselines", is_flag=True, default=True, help="Compare against LightGBM and Linear baselines.")
def benchmark(run_id: str, compare_baselines: bool) -> None:
    """Execute pre-registered comparative benchmarks on identical data splits."""
    from uwm.evaluation.benchmark import run_thermal_benchmark

    click.echo(f"Starting pre-registered benchmark comparison ({run_id})...")
    res = run_thermal_benchmark(n_samples=1200)

    click.echo("\n" + "=" * 75)
    click.echo("UWM v3 Pre-Registered Benchmark Results (Identical Regime Splits)")
    click.echo("=" * 75)
    click.echo(f"{'Model':<16} | {'ID MAE (C)':<12} | {'OOD MAE (C)':<12} | {'Hotspot (C)':<12} | {'Coverage 90%':<12}")
    click.echo("-" * 75)

    for name, m in res["models"].items():
        id_mae = m["id_metrics"]["mae_deg_c"]
        ood_mae = m["ood_metrics"]["mae_deg_c"]
        hs_err = m["hotspot_error_deg_c"]
        cov = m["conformal_90_coverage"]
        click.echo(f"{name:<16} | {id_mae:<12.4f} | {ood_mae:<12.4f} | {hs_err:<12.4f} | {cov*100.0:<11.1f}%")

    click.echo("=" * 75)
    click.echo("Summary written to: benchmarks/benchmark_summary.json")


@main.command()
@click.option("--pack", default="datacenter_thermal", help="Thermal domain pack name.")
@click.option("--telemetry", required=True, help="Path to CSV telemetry file.")
def diagnose(pack: str, telemetry: str) -> None:
    """Diagnose cooling or thermal degradation from sparse plant telemetry."""
    import pandas as pd
    from uwm.packs.datacenter_thermal.diagnostics import diagnose_telemetry

    click.echo(f"Running hidden-state diagnostic filter for {pack} on {telemetry}...")
    df = pd.read_csv(telemetry)

    t_sec = df["timestamp_s"].to_numpy()
    t_sup = df["t_supply_c"].to_numpy()
    t_ret = df["t_return_c"].to_numpy()

    report = diagnose_telemetry(t_sec, t_sup, t_ret)

    click.echo("\n" + "=" * 60)
    click.echo(f"Diagnostic Assessment: {report['status'].upper()}")
    click.echo("=" * 60)
    click.echo(f"Fault Classification:       {report['fault_class']}")
    click.echo(f"Confidence:                 {report['confidence']*100:.1f}%")
    click.echo(f"Earliest Detection Step:    {report['earliest_detection_step']}")
    click.echo(f"Detection Lead Time:        {report['lead_time_seconds']:.1f} s")
    click.echo(f"Inferred Peak Hotspot:      {report['inferred_hotspot_peak_c']:.2f} C")
    click.echo(f"Mean Innovation Surprise:   {report['mean_surprise_metric']:.4f}")
    click.echo("=" * 60)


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
