from __future__ import annotations

import json
import time
from pathlib import Path
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from uwm.engine.world_twin import WorldTwin, system_tick
from uwm.packs.asteroid_sampler.pack import AsteroidPack


def bench_param_count(twin: WorldTwin) -> int:
    """Audit runtime stack parameter count (Layers 1-8). Target: <= 100,000."""
    total_params = twin.count_parameters()
    print(f"WorldTwin Runtime Stack Parameters: {total_params:,} (budget: 100,000)")
    assert total_params <= 100000, f"Exceeded 100k budget: {total_params}"
    return total_params


def bench_tick_latency(twin: WorldTwin, n_warmup: int = 100, n_timed: int = 1000) -> dict[str, float]:
    """Measure single-tick execution latency on CPU. Target: p95 < 10 ms."""
    pack = twin.pack
    state = pack.state_spec.make_initial_state(jax.random.PRNGKey(0))
    sensor = state.position

    tick_fn = eqx.filter_jit(system_tick)

    # JIT compile and warm up
    print(f"Warming up JIT compiler ({n_warmup} iterations)...", flush=True)
    k = jax.random.PRNGKey(0)
    k, subk = jax.random.split(k)
    state, _, _, _ = tick_fn(twin, state, None, sensor, dt=0.01, key=subk)
    state.position.block_until_ready()

    warmup_keys = jax.random.split(k, n_warmup - 1)

    @eqx.filter_jit
    def warmup_scan(s, keys):
        def step(cur_s, key_i):
            next_s, _, _, _ = tick_fn(twin, cur_s, None, sensor, dt=0.01, key=key_i)
            return next_s, None
        return jax.lax.scan(step, s, keys)[0]

    state = warmup_scan(state, warmup_keys)
    state.position.block_until_ready()
    print("Warmup complete. Starting timed runs...", flush=True)

    # Timed runs
    print(f"Timing {n_timed} ticks...", flush=True)
    latencies_ms = []
    k = jax.random.PRNGKey(1)
    for _ in range(n_timed):
        k, subk = jax.random.split(k)
        t_start = time.perf_counter()
        state, _, _, _ = tick_fn(twin, state, None, sensor, dt=0.01, key=subk)
        # Block until JAX computation completes
        state.position.block_until_ready()
        t_elapsed = (time.perf_counter() - t_start) * 1000.0  # ms
        latencies_ms.append(t_elapsed)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    p99 = float(np.percentile(latencies_ms, 99))
    mean = float(np.mean(latencies_ms))

    print(f"Tick Latencies: mean={mean:.2f}ms, p50={p50:.2f}ms, p95={p95:.2f}ms, p99={p99:.2f}ms", flush=True)
    return {"mean_ms": mean, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}


def main():
    pack = AsteroidPack()
    twin = WorldTwin(pack, key=jax.random.PRNGKey(42))

    params = bench_param_count(twin)
    latency_stats = bench_tick_latency(twin)

    results = {
        "device": str(jax.devices()[0]),
        "total_parameters": params,
        "param_budget": 100000,
        "latency_target_p95_ms": 10.0,
        "latencies": latency_stats,
        "target_met": bool(latency_stats["p95_ms"] <= 10.0 and params <= 100000),
    }

    out_file = Path("benchmarks") / "latency_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Benchmark results written to {out_file}")


if __name__ == "__main__":
    main()
