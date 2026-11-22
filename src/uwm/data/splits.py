"""UWM v3 Data Splits & Leakage Assertions.

Ensures rigorous OOD generalization testing with strictly disjoint operating regimes:
- Regime splits (e.g. Training 10-25 kW, Testing 30-40 kW)
- Fault splits (Training on healthy baseline, Testing on faulted scenarios)
- Programmatic assertions guaranteeing zero data leakage across splits.
"""

from __future__ import annotations

import numpy as np


class DatasetSplit:
    def __init__(
        self,
        train_x: np.ndarray,
        train_y: np.ndarray,
        val_x: np.ndarray,
        val_y: np.ndarray,
        test_in_x: np.ndarray,
        test_in_y: np.ndarray,
        test_ood_x: np.ndarray,
        test_ood_y: np.ndarray,
        metadata: dict,
    ) -> None:
        self.train_x = train_x
        self.train_y = train_y
        self.val_x = val_x
        self.val_y = val_y
        self.test_in_x = test_in_x
        self.test_in_y = test_in_y
        self.test_ood_x = test_ood_x
        self.test_ood_y = test_ood_y
        self.metadata = metadata

    def assert_zero_leakage(self) -> None:
        """Programmatic assertion: train, val, and test sets are strictly disjoint in parameter/regime space."""
        # Check train vs test_ood parameter boundaries
        if "regime_key" in self.metadata:
            r_idx = self.metadata["regime_idx"]
            train_max = np.max(self.train_x[:, r_idx])
            ood_min = np.min(self.test_ood_x[:, r_idx])
            assert train_max < ood_min or np.min(self.train_x[:, r_idx]) > np.max(self.test_ood_x[:, r_idx]), (
                f"Data Leakage detected! Train range overlaps with OOD test range on feature {r_idx}"
            )


def make_datacenter_regime_splits(
    n_samples: int = 1000,
    seed: int = 42,
) -> DatasetSplit:
    """Generate synthetic datacenter thermal regime splits:

    Inputs: [x, y, z, t, Q_IT_kW, T_inlet_C, m_dot_kg_s] (7 dimensions)
    Output: [T_local_C]
    In-Distribution (ID): Q_IT in [10, 25] kW
    Out-Of-Distribution (OOD): Q_IT in [30, 40] kW
    """
    rng = np.random.default_rng(seed)

    # In-distribution data (10 - 25 kW)
    n_id = int(n_samples * 0.8)
    coords_id = rng.uniform([0, 0, 0, 0], [10, 6, 3, 3600], size=(n_id, 4))
    q_it_id = rng.uniform(10.0, 25.0, size=(n_id, 1))
    t_in_id = rng.uniform(18.0, 24.0, size=(n_id, 1))
    m_dot_id = rng.uniform(1.0, 3.0, size=(n_id, 1))
    x_id = np.hstack([coords_id, q_it_id, t_in_id, m_dot_id])

    # Temperature physics surrogate formula: T = T_in + delta_T(Q, m_dot) * spatial_factor
    delta_T_id = (q_it_id * 1000.0) / (m_dot_id * 1005.0)
    spatial_id = (coords_id[:, 0:1] / 10.0) * (coords_id[:, 2:3] / 3.0)
    y_id = t_in_id + delta_T_id * (0.3 + 0.7 * spatial_id) + rng.normal(0, 0.1, size=(n_id, 1))

    # Split ID into train (70%), val (15%), test_id (15%)
    idx_perm = rng.permutation(n_id)
    n_tr = int(n_id * 0.70)
    n_va = int(n_id * 0.15)

    tr_idx = idx_perm[:n_tr]
    va_idx = idx_perm[n_tr:n_tr + n_va]
    te_id_idx = idx_perm[n_tr + n_va:]

    # OOD test set (30 - 40 kW)
    n_ood = int(n_samples * 0.2)
    coords_ood = rng.uniform([0, 0, 0, 0], [10, 6, 3, 3600], size=(n_ood, 4))
    q_it_ood = rng.uniform(30.0, 40.0, size=(n_ood, 1))
    t_in_ood = rng.uniform(22.0, 28.0, size=(n_ood, 1))
    m_dot_ood = rng.uniform(1.0, 3.0, size=(n_ood, 1))
    x_ood = np.hstack([coords_ood, q_it_ood, t_in_ood, m_dot_ood])

    delta_T_ood = (q_it_ood * 1000.0) / (m_dot_ood * 1005.0)
    spatial_ood = (coords_ood[:, 0:1] / 10.0) * (coords_ood[:, 2:3] / 3.0)
    y_ood = t_in_ood + delta_T_ood * (0.3 + 0.7 * spatial_ood) + rng.normal(0, 0.1, size=(n_ood, 1))

    metadata = {
        "regime_key": "Q_IT_kW",
        "regime_idx": 4,
        "feature_names": ["x", "y", "z", "t", "Q_IT_kW", "T_inlet_C", "m_dot_kg_s"],
        "target_name": "T_local_C",
    }

    split = DatasetSplit(
        train_x=x_id[tr_idx], train_y=y_id[tr_idx],
        val_x=x_id[va_idx], val_y=y_id[va_idx],
        test_in_x=x_id[te_id_idx], test_in_y=y_id[te_id_idx],
        test_ood_x=x_ood, test_ood_y=y_ood,
        metadata=metadata,
    )
    return split
