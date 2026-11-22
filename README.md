# Universal World Model (UWM)

A hardware-agnostic, low-power world-model engine in Python (JAX, Equinox, Diffrax, Optax).

## Architecture

- **Digital Twin Runtime (Layers 1-8)**: physics-informed differentiable state-space engine (< 10 ms/tick, < 100k parameters).
- **Generative Design-Build-Test-Adjust (Layers 9-11)**: latent diffusion / flow matching with physics Tweedie guidance, multi-fidelity verification, and interactive 3D Decision Records.
- **Domain Packs**:
  - `asteroid_sampler`: Bennu-like touch-and-go regolith collection with granular DEM oracle.
  - `trading_sim`: Simulation-only market impact, regime-switching fair value, and kill-switch assurance.

## Quickstart

```bash
# Verify environment
python scripts/device_check.py

# Run tests
pytest -v

# Ask a design question
uwm ask "design a sample collector for a 500 m asteroid, at least 60 g, contact speed below 0.2 m/s, mass below 5 kg"
```
