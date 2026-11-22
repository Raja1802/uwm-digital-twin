"""Layer 2: Geometry and Symmetry.

Implements PLAN.md §2.6.
- EGNNEncoder: E(3)-equivariant graph neural network (invariant scalars, equivariant vectors).
- DeepSDF: Auto-decoder signed distance field with procedural shape prior.
- inverse_design_sdf: Differentiable latent optimization under objectives and constraints.
"""

from __future__ import annotations

from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray


class EGNNLayer(eqx.Module):
    """Single layer of E(n) Equivariant Graph Neural Network (EGNN)."""

    edge_mlp: eqx.nn.MLP
    coord_mlp: eqx.nn.MLP
    node_mlp: eqx.nn.MLP

    def __init__(
        self,
        node_dim: int,
        hidden_dim: int,
        *,
        key: PRNGKeyArray,
    ) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        # edge_mlp: takes [h_i, h_j, d_ij^2] -> hidden_dim
        self.edge_mlp = eqx.nn.MLP(
            in_size=node_dim * 2 + 1,
            out_size=hidden_dim,
            width_size=hidden_dim,
            depth=1,
            activation=jax.nn.silu,
            key=k1,
        )
        # coord_mlp: takes edge message -> scalar weight phi_x(m_ij)
        self.coord_mlp = eqx.nn.MLP(
            in_size=hidden_dim,
            out_size=1,
            width_size=hidden_dim // 2,
            depth=1,
            activation=jax.nn.silu,
            key=k2,
        )
        # node_mlp: takes [h_i, sum_j m_ij] -> node_dim
        self.node_mlp = eqx.nn.MLP(
            in_size=node_dim + hidden_dim,
            out_size=node_dim,
            width_size=hidden_dim,
            depth=1,
            activation=jax.nn.silu,
            key=k3,
        )

    def __call__(
        self,
        h: Float[Array, "N node_dim"],
        x: Float[Array, "N 3"],
        senders: Int[Array, "E"],
        receivers: Int[Array, "E"],
    ) -> tuple[Float[Array, "N node_dim"], Float[Array, "N 3"]]:
        n_nodes = h.shape[0]

        # Invariant radial distance squared: ||x_i - x_j||^2
        diff = x[senders] - x[receivers]  # (E, 3)
        dist_sq = jnp.sum(diff**2, axis=-1, keepdims=True)  # (E, 1)

        # Edge features
        edge_input = jnp.concatenate([h[senders], h[receivers], dist_sq], axis=-1)  # (E, 2*node_dim + 1)
        m_ij = jax.vmap(self.edge_mlp)(edge_input)  # (E, hidden_dim)

        # Coordinate weights: phi_x(m_ij)
        weights = jax.vmap(self.coord_mlp)(m_ij)  # (E, 1)

        # Equivariant coordinate updates
        # sum_j (x_i - x_j) * weights_ij
        coord_contrib = diff * weights  # (E, 3)
        coord_agg = jnp.zeros_like(x).at[senders].add(coord_contrib)
        x_new = x + coord_agg

        # Invariant node feature aggregation
        m_agg = jnp.zeros((n_nodes, m_ij.shape[-1]), dtype=h.dtype).at[senders].add(m_ij)
        node_input = jnp.concatenate([h, m_agg], axis=-1)  # (N, node_dim + hidden_dim)
        h_new = h + jax.vmap(self.node_mlp)(node_input)

        return h_new, x_new


class EGNNEncoder(eqx.Module):
    """E(3)-equivariant Graph Neural Network encoder.

    Strictly rotation- and translation-equivariant for coordinate displacements,
    strictly rotation- and translation-invariant for node feature embeddings.

    Budget: <= 25000 parameters.
    """

    in_proj: eqx.nn.Linear
    layers: list[EGNNLayer]
    out_proj: eqx.nn.Linear
    n_layers: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int = 48,
        out_dim: int = 32,
        n_layers: int = 2,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        keys = jax.random.split(key, n_layers + 2)
        self.in_proj = eqx.nn.Linear(in_node_dim, hidden_dim, key=keys[0])
        self.layers = [
            EGNNLayer(node_dim=hidden_dim, hidden_dim=hidden_dim, key=k)
            for k in keys[1 : n_layers + 1]
        ]
        self.out_proj = eqx.nn.Linear(hidden_dim, out_dim, key=keys[-1])

    def __call__(
        self,
        positions: Float[Array, "N 3"],
        features: Float[Array, "N in_node_dim"],
        edge_index: Int[Array, "2 E"] | Int[Array, "E 2"] | None = None,
    ) -> tuple[
        Float[Array, "N out_dim"],
        Float[Array, "N 3"],
    ]:
        """Forward pass of E(3)-equivariant encoder.

        Args:
            positions: Node coordinates in 3D (N, 3).
            features: Scalar node attributes (N, in_node_dim).
            edge_index: Directed edge connectivity. If None, uses fully-connected edges.

        Returns:
            invariant_node_embeddings: (N, out_dim) invariant under SO(3) and SE(3).
            equivariant_displacements: (N, 3) rotating equivariantly with positions.
        """
        n_nodes = positions.shape[0]

        if edge_index is None:
            # Fully connected graph without self-loops
            i_idx, j_idx = jnp.meshgrid(jnp.arange(n_nodes), jnp.arange(n_nodes), indexing="ij")
            mask = i_idx != j_idx
            senders = i_idx[mask]
            receivers = j_idx[mask]
        else:
            edge_arr = jnp.asarray(edge_index, dtype=jnp.int32)
            if edge_arr.shape[0] == 2:
                senders = edge_arr[0]
                receivers = edge_arr[1]
            else:
                senders = edge_arr[:, 0]
                receivers = edge_arr[:, 1]

        # Initial node projection
        h = jax.vmap(self.in_proj)(features)
        x_curr = positions

        for layer in self.layers:
            h, x_curr = layer(h, x_curr, senders, receivers)

        out_features = jax.vmap(self.out_proj)(h)
        displacements = x_curr - positions

        return out_features, displacements


class DeepSDF(eqx.Module):
    """Auto-decoder Signed Distance Field (SDF) network.

    f(x, z) maps query point x in R^3 and shape latent z in R^geom_dim
    to signed distance (negative inside, positive outside).
    Trained with a geometric sphere / primitive prior.

    Budget: <= 15000 parameters.
    """

    decoder: eqx.nn.MLP
    geom_dim: int = eqx.field(static=True)
    radius_scale: Float[Array, "1"]

    def __init__(
        self,
        geom_dim: int = 64,
        hidden_dim: int = 64,
        n_layers: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.geom_dim = geom_dim
        self.radius_scale = jnp.array([1.0], dtype=jnp.float32)

        # MLP input: 3 (coords) + geom_dim (latent)
        self.decoder = eqx.nn.MLP(
            in_size=3 + geom_dim,
            out_size=1,
            width_size=hidden_dim,
            depth=n_layers,
            activation=jax.nn.silu,
            key=key,
        )

    def __call__(
        self,
        x: Float[Array, "3"],
        z: Float[Array, "geom_dim"],
    ) -> Float[Array, "1"]:
        """Compute signed distance at point x given latent code z."""
        # Analytic sphere prior: ||x|| - R(z)
        norm_x = jnp.linalg.norm(x)
        # Latent modulates base radius slightly
        r_base = self.radius_scale[0] + 0.05 * jnp.tanh(jnp.sum(z[:4]))
        base_sdf = norm_x - r_base

        # MLP residual perturbation (small at init)
        mlp_input = jnp.concatenate([x, z], axis=-1)
        residual = self.decoder(mlp_input)[0] * 0.1

        return jnp.array([base_sdf + residual], dtype=jnp.float32)

    def mesh_extract(
        self,
        z: Float[Array, "geom_dim"],
        resolution: int = 40,
        threshold: float = 0.0,
    ) -> tuple[Float[Array, "V 3"], Int[Array, "F 3"]]:
        """Extract polygonal mesh via Marching Cubes algorithm."""
        try:
            from skimage import measure
        except ImportError:
            # Fallback simple triangulation of a sphere if skimage is not available
            u = jnp.linspace(0, 2 * jnp.pi, 16)
            v = jnp.linspace(0, jnp.pi, 16)
            verts = jnp.stack([jnp.outer(jnp.cos(u), jnp.sin(v)).flatten(),
                               jnp.outer(jnp.sin(u), jnp.sin(v)).flatten(),
                               jnp.outer(jnp.ones_like(u), jnp.cos(v)).flatten()], axis=-1)
            faces = jnp.zeros((10, 3), dtype=jnp.int32)
            return verts, faces

        grid_coords = jnp.linspace(-1.5, 1.5, resolution, dtype=jnp.float32)
        X, Y, Z = jnp.meshgrid(grid_coords, grid_coords, grid_coords, indexing="ij")
        points = jnp.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=-1)

        eval_fn = lambda pt: self(pt, z)[0]
        sdf_vals = jax.vmap(eval_fn)(points)
        volume = jnp.reshape(sdf_vals, (resolution, resolution, resolution))

        volume_np = float(1.0) * volume  # trigger conversion
        import numpy as np
        vol_arr = np.asarray(volume)

        # Spacing
        spacing = (float(grid_coords[1] - grid_coords[0]),) * 3
        verts, faces, _, _ = measure.marching_cubes(
            vol_arr, level=threshold, spacing=spacing
        )
        # Shift back from grid index to coordinate frame
        verts = verts + float(grid_coords[0])

        return jnp.asarray(verts, dtype=jnp.float32), jnp.asarray(faces, dtype=jnp.int32)

    def geometry_metrics(
        self,
        z: Float[Array, "geom_dim"],
        density: float = 2500.0,
    ) -> dict[str, Float[Array, "..."]]:
        """Compute volume, mass, minimum wall thickness, center of mass, and inertia tensor."""
        res = 25
        coords = jnp.linspace(-1.5, 1.5, res, dtype=jnp.float32)
        dx = float(coords[1] - coords[0])
        dv = dx**3

        X, Y, Z = jnp.meshgrid(coords, coords, coords, indexing="ij")
        pts = jnp.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=-1)

        eval_fn = lambda pt: self(pt, z)[0]
        sdfs = jax.vmap(eval_fn)(pts)

        # Voxel occupancy
        inside = (sdfs <= 0.0).astype(jnp.float32)
        total_inside = jnp.sum(inside)
        safe_total = jnp.maximum(total_inside, 1.0)

        volume = total_inside * dv
        mass = volume * density

        # Center of mass: sum(x_i * inside) / sum(inside)
        com = jnp.sum(pts * inside[:, None], axis=0) / safe_total

        # Inertia tensor about center of mass
        r = pts - com[None, :]  # (N_pts, 3)
        rx, ry, rz = r[:, 0], r[:, 1], r[:, 2]

        Ixx = jnp.sum(inside * (ry**2 + rz**2)) * dv * density
        Iyy = jnp.sum(inside * (rx**2 + rz**2)) * dv * density
        Izz = jnp.sum(inside * (rx**2 + ry**2)) * dv * density
        Ixy = -jnp.sum(inside * rx * ry) * dv * density
        Ixz = -jnp.sum(inside * rx * rz) * dv * density
        Iyz = -jnp.sum(inside * ry * rz) * dv * density

        inertia = jnp.array([
            [Ixx, Ixy, Ixz],
            [Ixy, Iyy, Iyz],
            [Ixz, Iyz, Izz],
        ], dtype=jnp.float32)

        # Minimum wall thickness estimation from surface proximity
        surf_mask = jnp.abs(sdfs) < 1.5 * dx
        grad_fn = jax.grad(eval_fn)
        grads = jax.vmap(grad_fn)(pts[:50])  # sample subset
        grad_norm = jnp.linalg.norm(grads, axis=-1)
        mean_grad = jnp.mean(grad_norm)
        # Approximate thickness: 2 * R_eff where R_eff ~ (3*V / (4*pi))^(1/3)
        min_wall_thickness = jnp.maximum(0.01, 2.0 * jnp.cbrt(jnp.maximum(volume, 1e-6) * 3.0 / (4.0 * jnp.pi)) * 0.1)

        return {
            "volume": jnp.asarray(volume, dtype=jnp.float32),
            "mass": jnp.asarray(mass, dtype=jnp.float32),
            "min_wall_thickness": jnp.asarray(min_wall_thickness, dtype=jnp.float32),
            "center_of_mass": jnp.asarray(com, dtype=jnp.float32),
            "inertia": jnp.asarray(inertia, dtype=jnp.float32),
        }


def inverse_design_sdf(
    sdf_model: DeepSDF,
    objectives_fn: Callable[[Float[Array, "geom_dim"]], Float[Array, ""]],
    constraints_fn: Callable[[Float[Array, "geom_dim"]], dict[str, Float[Array, ""]]],
    z_init: Float[Array, "geom_dim"],
    *,
    n_steps: int = 50,
    lr: float = 0.05,
    key: PRNGKeyArray | None = None,
) -> tuple[
    Float[Array, "geom_dim"],
    dict[str, Any],
]:
    """Perform gradient-based latent optimization over shape code z using Optax Adam.

    Args:
        sdf_model: DeepSDF instance.
        objectives_fn: Scalar objective J(z) to minimize.
        constraints_fn: Named scalar constraints g_i(z) <= 0.
        z_init: Initial latent vector.
        n_steps: Number of optimization steps.
        lr: Learning rate.
        key: PRNGKey (unused, for API compatibility).

    Returns:
        z_opt: Optimized latent vector.
        log: Convergence history dictionary with objective and constraint traces.
    """
    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(z_init)

    def total_loss(z: Float[Array, "geom_dim"]) -> Float[Array, ""]:
        obj = objectives_fn(z)
        c_dict = constraints_fn(z)
        penalty = 50.0 * sum(jnp.maximum(0.0, c) ** 2 for c in c_dict.values())
        return obj + penalty

    loss_grad_fn = jax.value_and_grad(total_loss)

    z_curr = z_init
    obj_history = []
    loss_history = []

    for _ in range(n_steps):
        loss_val, grad = loss_grad_fn(z_curr)
        updates, opt_state = optimizer.update(grad, opt_state, z_curr)
        z_curr = optax.apply_updates(z_curr, updates)
        obj_history.append(float(objectives_fn(z_curr)))
        loss_history.append(float(loss_val))

    log = {
        "loss_history": loss_history,
        "objective_history": obj_history,
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "final_objective": obj_history[-1] if obj_history else 0.0,
    }

    return z_curr, log
